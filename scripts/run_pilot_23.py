"""Record every direct afferent of the 96 MBONs, replaying historical and new blank probes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from flygwt import config,lif
from check_pilot_16 import events
import run_pilot_22 as prev

f = prev.f
OUT = prev.OUT.parent/"pilot_23"
SEED, BOOT_SEED, N = 2026121701,2026121702,192
TYPES = ("kc","other_positive","other_negative","target_positive","target_negative")


def raw_path(pilot,b):
    directory = OUT/"raw" if pilot==23 else OUT/"training"/f"pilot_{pilot}"
    return directory/f"block_{b:03}.npz"


def write_or_compare(name,df):
    path = OUT/name
    if path.exists():
        from io import BytesIO
        expected = BytesIO()
        df.to_csv(expected,index=False,encoding="utf8")
        assert expected.getvalue()==path.read_bytes()
    else:
        df.to_csv(path,index=False,encoding="utf8")


def anatomy(ids,net):
    roster = pd.read_csv(prev.OUT/"readout_cells.csv")
    ann = pd.read_csv(config.data_dir()/"Supplemental_file1_neuron_annotations.tsv",sep="\t",
                      usecols=["root_id","cell_class","cell_type","side","super_class"]).set_index("root_id")
    kc = roster[roster.pool=="KC"].model_index.to_numpy()
    mb = roster[roster.pool=="MBON"].model_index.to_numpy()
    assert set(ids[kc])==set(ann.index[ann.cell_class=="Kenyon_Cell"]) and len(kc)==5177
    assert set(ids[mb])==set(ann.index[ann.cell_class=="MBON"]) and len(mb)==96
    target = np.zeros(net.n,bool)
    target[mb] = True
    ix = np.flatnonzero(target[net.indices])
    post = net.indices[ix]
    pre = np.searchsorted(net.indptr,ix,side="right")-1
    signed = np.rint(net.weights[ix]/f.PARAM.w_syn).astype(np.int64)
    assert np.allclose(net.weights[ix],signed*f.PARAM.w_syn,atol=1e-12,rtol=0) and np.all(signed!=0)
    category = np.where(np.isin(pre,kc),0,np.where(target[pre],3,1)+(signed<0))
    edges = pd.DataFrame(dict(pre=pre,post=post,pre_root_id=ids[pre],post_root_id=ids[post],
                              category=category,csr_index=ix,signed_synapses=signed,weight_mV=net.weights[ix]))
    assert not edges.duplicated(["pre","post"]).any()
    old = pd.read_csv(f.OUT/"kc_mbon_edges.csv")
    assert np.array_equal(edges.loc[category==0,["pre","post","signed_synapses"]],old[["pre","post","signed_synapses"]])
    sources = np.unique(pre)
    registry = ann.reindex(ids[sources]).reset_index()
    registry.insert(0,"model_index",sources)
    registry["source_group"] = np.where(np.isin(sources,kc),"KC",np.where(target[sources],"MBON","other"))
    registry["annotation_present"] = np.isin(ids[sources],ann.index)
    write_or_compare("edges.csv",edges)
    write_or_compare("sources.csv",registry)
    f.old.freeze(OUT/"anatomy.json",dict(network_cells=net.n,all_sources=len(sources),edges=len(edges),
        targets=len(mb),KC_sources=len(kc),non_KC_sources=int((~np.isin(sources,kc)).sum()),
        non_KC_missing_annotation=int((~registry.annotation_present).sum()),
        non_KC_empty_cell_class=int((registry.source_group.ne("KC")&registry.cell_class.isna()).sum()),
        edge_categories=list(TYPES),edges_per_category=np.bincount(category,minlength=5).tolist(),
        unique_sources_by_category=[int(edges.loc[category==i,"pre"].nunique()) for i in range(5)],
        targets_by_category=[int(edges.loc[category==i,"post"].nunique()) for i in range(5)],
        autapses=int((pre==post).sum())))
    return sources,mb


def simulate(pilot,b,stamp,historical_sha):
    seed = SEED if pilot==23 else f.old.OLD[pilot]
    raw = dict(seed=[seed,b],stamp=stamp)
    prep = f.p6.PREP
    assert prep.params.bg_rate==0 and np.all(prep.rest==prep.params.v0)
    if pilot!=23:
        path = f.old.rawdir(pilot)/f"block_{b:03}.npz"
        assert f.sha(path)==historical_sha
        with np.load(path) as z:
            assert z["seed"].tolist()==[seed,b]
            archive = {k:z[k] for k in z.files if k.startswith(("ref_","probe_"))}
        mb_steps = 0
    durations = f.DURATIONS if pilot==23 else (250,)
    for j,ref in enumerate(f.ODORS):
        if pilot==23:
            groups = f.p6.p2.GROUPS
            t,n = f.p6.combine(*(f.p6.draw(seed,b,1,groups[f"{ref}_{s}"],50,5000) for s in f.p6.SIDES))
            inside = t>=1250
            t,n = t[inside]-1250,n[inside]
        else:
            t,n = events(archive,"ref","input",j)
            t = t+2500
            assert len(events(archive,"probe","input",j)[0])==0
        raw["drive_"+ref+"_t"],raw["drive_"+ref+"_n"] = t,n
        rt,rn = [],[]
        state = f.p6.engine.initial(prep)
        previous = 0
        for d in durations:
            end = d*10
            keep = (t>=previous)&(t<end)
            state,steps,neurons = f.p6.engine.advance(state,prep,end-previous,(t[keep]-previous,n[keep]))
            a,c = f.prior.prev.retained(steps,neurons)
            rt.append(a+previous)
            rn.append(c)
            _,steps,neurons = f.p6.engine.advance(state,prep,5000,f.p6.EMPTY)
            pt,pn = f.prior.prev.retained(steps,neurons)
            raw[f"blank_{d}_{ref}_t"],raw[f"blank_{d}_{ref}_n"] = pt,pn
            if pilot!=23:
                for phase,actual_t,actual_n,shift in (("ref",a,c,2500),("probe",pt,pn,0)):
                    ot,on = events(archive,phase,"spike",j)
                    before,after = MBON_MASK[on],MBON_MASK[actual_n]
                    assert np.array_equal(ot[before]+shift,actual_t[after]) and np.array_equal(on[before],actual_n[after])
                    mb_steps += int(before.sum())
            previous = end
        raw["ref_"+ref+"_t"],raw["ref_"+ref+"_n"] = np.concatenate(rt),np.concatenate(rn)
    if pilot!=23:
        raw["old_sha256"],raw["matched_MBON_events"] = historical_sha,mb_steps
    path = raw_path(pilot,b)
    with path.with_suffix(".tmp").open("wb") as h:
        np.savez_compressed(h,**raw)
    path.with_suffix(".tmp").replace(path)


def initialize(folder,groups,seen,motor,mb):
    global MBON_MASK
    f.p16.setup(folder,groups,seen,motor)
    MBON_MASK = np.zeros(len(f.p16.KEEP),bool)
    MBON_MASK[mb] = True


def trials(raw,historical=False):
    for d in ((250,) if historical else f.DURATIONS):
        for ref in f.ODORS:
            rt,rn = f.prior.get(raw,"ref_"+ref)
            stop = np.searchsorted(rt,d*10)
            pt,pn = f.prior.get(raw,f"blank_{d}_{ref}")
            yield d,ref,np.r_[rt[:stop],pt+d*10],np.r_[rn[:stop],pn]


def main(training,workers):
    parent = f.old.read_json(prev.OUT/"protocol.json")
    lock = f.old.read_json(prev.OUT/"frozen_readers.json")
    assert parent["materialization"]==783 and parent["lif_params"]==asdict(f.PARAM)
    assert parent["lif_sha256"]==f.sha(Path(lif.__file__)) and parent["engine_sha256"]==f.sha(Path(f.p6.engine.__file__))
    assert parent["frozen_sha256"]==f.sha(prev.OUT/"frozen_readers.json") and lock["weights_sha256"]==f.sha(prev.OUT/"weights.npz")
    assert parent["source_sha256"]==f.p6.p2.pilot1.inputs(config.data_dir(),f.p6.p2.P1/"sources")
    assert SEED not in [*f.old.OLD.values(),f.old.SEED,f.SEED,f.prior.SEED,prev.SEED,f.old.read_json(f.prior.prev.OUT/"protocol.json")["seed"]]
    ids,net = f.p16.p9.read_model()
    for name in ("readout_cells.csv","stimulus_motor_registry.csv"):
        assert f.sha(prev.OUT/name)==lock["parent_files"][name]
        table = pd.read_csv(prev.OUT/name)
        assert np.array_equal(ids[table.model_index],table.root_id)
        if training:
            copyfile(prev.OUT/name,OUT/name)
    sources,mb = anatomy(ids,net)
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    motor = np.array([groups[r].item() for r in f.p16.MOTORS])
    measured = np.unique(np.r_[sources,mb,motor,pd.read_csv(OUT/"readout_cells.csv").model_index])
    files = {name:f.sha(OUT/name) for name in ("PLAN.md","readout_cells.csv","stimulus_motor_registry.csv","edges.csv","sources.csv","anatomy.json")}
    spec = {k:parent[k] for k in ("materialization","annotation","lif_params","lif_sha256","engine_sha256","source_sha256",
            "refractory_zero","rest_ms","probe_ms","post_ms","step_ms","native_rate_Hz","cells_per_antenna","window_from_onset_ms")}
    spec.update(files=files,runner_sha256=f.sha(Path(__file__)),parent_protocol_sha256=f.sha(prev.OUT/"protocol.json"),
                historical_seeds={str(k):v for k,v in f.old.OLD.items()},recorded_cells=len(measured),
                validation_seed=SEED,bootstrap_seed=BOOT_SEED,bootstrap_draws=10000,validation_blocks=N,
                history_manifest_sha256=f.sha(f.OUT/"training_manifest.csv"),probes=["blank"])
    assert spec["history_manifest_sha256"]==lock["parent_files"]["training_manifest.csv"]
    spec_path = OUT/("training_protocol.json" if training else "protocol.json")
    if not training:
        readers = f.old.read_json(OUT/"frozen_readers.json")
        assert readers["training_protocol_sha256"]==f.sha(OUT/"training_protocol.json") and readers["weights_sha256"]==f.sha(OUT/"weights.npz")
        assert readers["plan_sha256"]==files["PLAN.md"]
        spec["frozen_sha256"] = f.sha(OUT/"frozen_readers.json")
    spec.update(reference_durations_ms=[250] if training else list(f.DURATIONS),
                reference_input="historical stored events" if training else "paired 50 Hz master [125,500) ms",
                reference_odors=list(f.ODORS))
    f.old.freeze(spec_path,spec)
    stamp = f.sha(spec_path)
    original = pd.read_csv(f.OUT/"training_manifest.csv").set_index(["pilot","block"])
    jobs = []
    for pilot in (list(f.old.OLD) if training else [23]):
        raw_path(pilot,1).parent.mkdir(parents=True,exist_ok=True)
        seed = SEED if pilot==23 else f.old.OLD[pilot]
        for b in range(1,(N if pilot==23 else 96)+1):
            path = raw_path(pilot,b)
            if path.exists():
                with np.load(path) as z:
                    assert z["seed"].tolist()==[seed,b] and str(z["stamp"])==stamp
            else:
                jobs.append((pilot,b,stamp,None if pilot==23 else original.at[(pilot,b),"sha256"]))
    if jobs:
        with TemporaryDirectory(prefix="fly23_") as folder:
            for key in ("indptr","indices","weights"):
                np.save(Path(folder)/(key+".npy"),getattr(net,key))
            del net
            with ProcessPoolExecutor(workers,initializer=initialize,initargs=(folder,groups,measured,motor,mb)) as pool:
                for i,job in enumerate(as_completed([pool.submit(simulate,*args) for args in jobs]),1):
                    job.result()
                    if i%24==0:
                        print("Completed",i,"/",len(jobs),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("training","validation"))
    parser.add_argument("--workers",default=8,type=int)
    args = parser.parse_args()
    main(args.phase=="training",args.workers)
