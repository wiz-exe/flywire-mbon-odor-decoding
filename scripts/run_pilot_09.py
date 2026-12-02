"""Held-out DM1 replication and matched VA2 ORN-to-PN branch interventions."""
import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

import run_pilot_08 as p8
from flygwt import config, lif

p6, p7 = p8.p6, p8.p7
OUT = p7.ROOT / "results/pilot_09"
BIN = p7.BIN
SEEDS = {"A": 2026120301, "B": 2026120302}
N = 96
ARMS = ("intact", "ipsi_off", "ipsi_matched", "contra_off", "contra_matched")


def trials(odor, block):
    probes = [(odor, side, 50) for side in p6.SIDES]
    if odor == "B" and block == 1:
        probes += [("sham","none",0),("DNa03","left",100),("DNa03","right",100)]
    return [(arm, *stim) for arm in (ARMS if odor == "B" else ("intact",)) for stim in probes]


def raw_path(odor, block):
    return OUT/"raw"/odor/f"block_{block:03}.npz"


def read_model():
    data = config.data_dir()
    ids, pre, post, signed = lif.read_shiu_files(data/"shiu/Connectivity_783.parquet", data/"shiu/Completeness_783.csv")
    return ids, lif.build_network(pre, post, signed, len(ids), lif.LIFParams())


def branch_masks(ids, net, groups, cells):
    df = pd.read_csv(p8.OUT/"va2_partner_edges.csv.gz", dtype={"pre":str,"post":str}, keep_default_na=False)
    edges = df[df.selected & df.target_class.eq("ALPN")].copy().sort_values(["pre","post"]).reset_index(drop=True)
    assert edges.B_PN.all() and not edges.duplicated(["pre","post"]).any()
    assert set(edges.neuropil)=={"AL_L","AL_R"}
    edges["lobe"] = edges.neuropil.map({"AL_L":"left","AL_R":"right"})
    edges["branch"] = np.where(edges.source_side==edges.lobe,"ipsi","contra")
    roots = pd.Index(ids)
    edges["pre_index"] = roots.get_indexer(edges.pre.astype("int64"))
    edges["post_index"] = roots.get_indexer(edges.post.astype("int64"))
    assert (edges[["pre_index","post_index"]]>=0).all().all()
    pn_indices = cells.loc[cells.B_PN,"model_index"].to_numpy()
    assert set(edges.post_index)==set(pn_indices)
    for side in p6.SIDES:
        assert set(edges.loc[edges.source_side==side,"pre_index"])==set(groups["B_"+side])
    positions = []
    for row in edges.itertuples():
        lo, hi = net.indptr[row.pre_index:row.pre_index+2]
        targets = net.indices[lo:hi]
        j = np.searchsorted(targets, row.post_index)
        assert j<len(targets) and targets[j]==row.post_index
        positions.append(int(lo+j))
    edges["csr_index"] = positions
    for pre, g in edges.groupby("pre_index"):
        lo,hi=net.indptr[pre:pre+2]
        assert set(net.indices[lo:hi]).intersection(pn_indices)==set(g.post_index)
    edges["intact"] = net.weights[positions]
    assert np.array_equal(edges.intact.to_numpy(), edges.syn_count.to_numpy()*lif.LIFParams().w_syn)
    grouped = edges.groupby("pre").syn_count.transform("sum")
    for branch in ("ipsi","contra"):
        removed = edges.syn_count.where(edges.branch.eq(branch),0).groupby(edges.pre).transform("sum")
        assert ((removed>0)&(removed<grouped)).all()
        edges[branch+"_off"] = edges.intact.where(edges.branch.ne(branch),0.)
        edges[branch+"_matched"] = edges.intact * ((grouped-removed)/grouped)
    sums=edges.groupby(["pre","source_side"])[list(ARMS)].sum()
    for branch in ("ipsi","contra"):
        dif=sums[branch+"_off"]-sums[branch+"_matched"]
        assert np.allclose(dif,0,atol=1e-12,rtol=0)
        sums[branch+"_matching_error_mV"]=dif
        sums[branch+"_removed_count"]=np.rint((sums.intact-sums[branch+"_off"])/lif.LIFParams().w_syn).astype(int)
    return edges,sums.reset_index()


def prepare():
    parent=p7.read_json(p8.OUT/"protocol.json")
    assert parent["materialization"]==783 and parent["B_transfer_eligible"]
    assert parent["lif_params"]==asdict(lif.LIFParams()) and parent["lif_sha256"]==p7.sha(Path(lif.__file__))
    parent7=p7.read_json(p7.OUT/"protocol.json")
    assert parent["parent_protocol_sha256"]==p7.sha(p7.OUT/"protocol.json")
    assert parent7["source_code_sha256"]==p7.sha(Path(p6.__file__))
    assert parent7["helper_sha256"][Path(p6.engine.__file__).name]==p7.sha(Path(p6.engine.__file__))
    assert parent7["helper_sha256"][Path(p6.p2.__file__).name]==p7.sha(Path(p6.p2.__file__))
    assert parent["source_sha256"]==p6.p2.pilot1.inputs(config.data_dir(),p6.p2.P1/"sources")
    for name in ("readouts.csv","va2_partner_edges.csv.gz","va2_orn_audit.csv"):
        assert parent["anatomy_hashes"][name]==p7.sha(p8.OUT/name)
    decoder_hash=p7.sha(p8.OUT/"frozen_decoders.json")
    for b in range(1,25):
        with np.load(p8.raw_path("validation",b)) as raw:
            assert str(raw["decoder_hash"])==decoder_hash and str(raw["protocol_hash"])==p7.sha(p8.OUT/"protocol.json")
    for name in ["frozen_decoders.json","readouts.csv"]:
        dest=OUT/name
        content=(p8.OUT/name).read_bytes()
        if dest.exists() and dest.read_bytes()!=content:
            raise ValueError(f"Changed frozen file: {dest}")
        dest.write_bytes(content)
    assert len(p7.read_json(OUT/"frozen_decoders.json")["models"]["relay"]["channels"])==153
    cells=p8.anatomy.frame(OUT/"readouts.csv").set_index("channel")
    groupfile=p6.OUT/"cell_ids.csv"
    assert p7.sha(groupfile)==p7.read_json(p6.OUT/"protocol.json")["ids_sha256"]
    groups=p6.make_groups(p8.anatomy.frame(groupfile))
    ids,net=read_model()
    assert np.array_equal(ids[cells.model_index],cells.root_id.astype("int64"))
    sources=p8.anatomy.frame(p7.OUT/"orn_inputs.csv")
    assert p7.sha(p7.OUT/"orn_inputs.csv")==parent7["membership_sha256"]["orn_inputs.csv"]
    for (odor,side),s in sources.groupby(["odor","side"]):
        assert np.array_equal(ids[groups[odor+"_"+side]],s.sort_values("rank").root_id.astype("int64"))
    masks,matches=branch_masks(ids,net,groups,cells)
    masks.to_csv(OUT/"branch_weights.csv",index=False)
    matches.to_csv(OUT/"weight_matching_by_orn.csv",index=False)
    spec={key:parent[key] for key in ["materialization","lif_params","lif_sha256","source_sha256","nerve_refractory_zero","windows_ms"]}
    spec.update(seeds=SEEDS,blocks_per_odor=N,arms=list(ARMS),n_recorded=len(cells),pulse_ms=250,
                runner_sha256=p7.sha(Path(__file__)),plan_sha256=p7.sha(OUT/"PLAN.md"),
                parent_protocol_sha256=p7.sha(p8.OUT/"protocol.json"),decoder_sha256=decoder_hash,
                frozen_files={n:p7.sha(OUT/n) for n in ["frozen_decoders.json","readouts.csv","branch_weights.csv","weight_matching_by_orn.csv"]},
                trials={o:{str(b):[list(t) for t in trials(o,b)] for b in (1,2)} for o in SEEDS},
                trial_design="Block 2 schedule applies to all subsequent blocks.")
    p7.freeze(OUT/"protocol.json",spec)
    return net,groups,cells,masks


def initialize(storage,groups,channels):
    global PREPS, CHANNELS
    p6.setup(storage,groups)
    PREPS={"intact":p6.PREP}
    for arm in ARMS[1:]:
        PREPS[arm]=replace(p6.PREP,weights=np.load(Path(storage)/(arm+".npy"),mmap_mode="r"))
    CHANNELS=np.full(p6.p2.NETWORK.n,-1,np.int32)
    CHANNELS[channels]=np.arange(len(channels))


def simulate(job):
    odor,b,stamp=job
    seed=SEEDS[odor]
    # Rest with no drive is a fixed point shared by all five models.
    rest,pre_steps,_=p6.engine.advance(p6.engine.initial(p6.PREP),p6.PREP,BIN,p6.EMPTY)
    assert pre_steps.size==0
    arrays={k:[] for k in ("spike_trial","spike_step","spike_channel","input_trial","input_step","input_neuron")}
    for i,(arm,stim,side,hz) in enumerate(trials(odor,b)):
        times,neurons=p6.stimulus(seed,b,stim,side,hz,p6.p2.GROUPS)
        _,steps,spikers=p6.engine.advance(rest,PREPS[arm],2*BIN,(times,neurons))
        chan=CHANNELS[spikers]
        keep=chan>=0
        arrays["spike_trial"].append(np.full(keep.sum(),i,np.int8))
        arrays["spike_step"].append(steps[keep])
        arrays["spike_channel"].append(chan[keep])
        arrays["input_trial"].append(np.full(len(times),i,np.int8))
        arrays["input_step"].append(times)
        arrays["input_neuron"].append(neurons)
    path=raw_path(odor,b)
    with path.with_suffix(".tmp").open("wb") as fh:
        np.savez_compressed(fh,**{k:np.concatenate(v) for k,v in arrays.items()},
                            seed=[seed,b],protocol_hash=stamp)
    path.with_suffix(".tmp").replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    net,groups,cells,masks=prepare()
    stamp=p7.sha(OUT/"protocol.json")
    with tempfile.TemporaryDirectory(prefix="fly09_") as storage:
        for key in ("indptr","indices","weights"):
            np.save(Path(storage)/(key+".npy"),getattr(net,key))
        for arm in ARMS[1:]:
            weights=net.weights.copy()
            weights[masks.csr_index]=masks[arm]
            assert np.count_nonzero(weights!=net.weights)==np.count_nonzero(masks[arm]!=masks.intact)
            np.save(Path(storage)/(arm+".npy"),weights)
        del net,weights
        with ProcessPoolExecutor(args.workers,initializer=initialize,initargs=(storage,groups,cells.model_index.to_numpy())) as pool:
            for odor in SEEDS:
                raw_path(odor,1).parent.mkdir(parents=True,exist_ok=True)
                jobs=[]
                for b in range(1,N+1):
                    path=raw_path(odor,b)
                    if path.exists():
                        with np.load(path) as raw:
                            if raw["seed"].tolist()!=[SEEDS[odor],b] or str(raw["protocol_hash"])!=stamp:
                                raise ValueError(f"Incompatible checkpoint {path}")
                    else:
                        jobs.append((odor,b,stamp))
                list(pool.map(simulate,jobs))
                print(odor,N,"blocks complete",flush=True)


if __name__=="__main__":
    main()
