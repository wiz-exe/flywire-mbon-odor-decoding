"""Run prespecified matched DM1 relay trials and the anatomical VA2 audit."""
import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import run_pilot_07 as p7
import pilot_08_anatomy as anatomy
from flygwt import config, io, lif

p6 = p7.p6
OUT = anatomy.OUT
SEEDS = {"calibration":2026120201,"validation":2026120202}
BLOCKS = {"calibration":32,"validation":24}
BIN = p7.BIN
POOLS = {"relay":"role","relay_DNa03":"relay_DNa03","relay_DNa02":"relay_DNa02"}


def conditions(phase):
    return p7.LATERAL[:2] if phase=="calibration" else p7.conditions("validation")


def raw_path(phase, block):
    return OUT/"raw"/phase/f"block_{block:02}.npz"


def prepare():
    parent=p7.read_json(p7.OUT/"protocol.json")
    assert parent["materialization"]==783
    assert parent["runner_sha256"]==p7.sha(Path(p7.__file__))
    assert parent["source_code_sha256"]==p7.sha(Path(p6.__file__))
    assert parent["lif_sha256"]==p7.sha(Path(lif.__file__))
    for tool in [p6.engine,p6.p2]:
        path=Path(tool.__file__)
        assert parent["helper_sha256"][path.name]==p7.sha(path)
    for name,h in parent["membership_sha256"].items():
        assert p7.sha(p7.OUT/name)==h
    data=config.data_dir()
    assert parent["source_sha256"]==p6.p2.pilot1.inputs(data,p6.p2.P1/"sources")
    ids,src,dst,w=lif.read_shiu_files(data/"shiu/Connectivity_783.parquet",data/"shiu/Completeness_783.csv")
    net=lif.build_network(src,dst,w,len(ids),lif.LIFParams())
    del src,dst,w
    old=anatomy.frame(p7.OUT/"readouts.csv")
    sources=anatomy.frame(p7.OUT/"orn_inputs.csv")
    p6cells=anatomy.frame(p6.OUT/"cell_ids.csv")
    assert p7.sha(p6.OUT/"cell_ids.csv")==p7.read_json(p6.OUT/"protocol.json")["ids_sha256"]
    groups=p6.make_groups(p6cells)
    for (odor,side),g in sources.groupby(["odor","side"]):
        assert np.array_equal(g.sort_values("rank").model_index,groups[odor+"_"+side])
    ann=anatomy.annotations()
    proof=io.load_root_ids(data/"proofread_root_ids_783.npy")
    cells=anatomy.select(net,ids,ann,proof,old,sources,lif.LIFParams().w_syn)
    audit=anatomy.audit_va2(ids,ann,proof,old,sources)
    prior_decoders=p7.sha(p7.OUT/"frozen_decoders.json")
    for b in range(1,25):
        with np.load(p7.raw_path("validation",b)) as raw:
            assert str(raw["decoder_hash"])==prior_decoders
    assert np.array_equal(ids[p6cells.loc[p6cells.selected,"model_index"]],p6cells.loc[p6cells.selected,"root_id"].astype("int64"))
    spec={k:parent[k] for k in ["materialization","annotation_release","lif_params","lif_sha256","source_sha256",
                                  "nerve_refractory_zero","windows_ms"]}
    spec.update(parent_protocol_sha256=p7.sha(p7.OUT/"protocol.json"),parent_decoders_sha256=prior_decoders,
                script_sha256=p7.sha(Path(__file__)),anatomy_code_sha256=p7.sha(Path(anatomy.__file__)),
                plan_sha256=p7.sha(OUT/"PLAN.md"),blocks=BLOCKS,seeds=SEEDS,
                conditions={s:list(map(list,conditions(s))) for s in SEEDS},B_transfer_eligible=audit["all_labels_match"],
                anatomy_hashes={n:p7.sha(OUT/n) for n in ["candidate_inventory.csv","candidate_edges.csv","readouts.csv",
                    "va2_orn_audit.csv","va2_provenance.json","va2_all_outputs_by_neuropil.csv","va2_partner_edges.csv.gz",
                    "va2_neuropil_by_target_side.csv"]})
    p7.freeze(OUT/"protocol.json",spec)
    return net, groups, cells


def initialize(storage,groups,recorded):
    global CHANNELS, ZERO
    p6.p2.worker_setup(storage,groups)
    CHANNELS=np.full(p6.p2.NETWORK.n,-1,np.int32)
    CHANNELS[recorded]=np.arange(len(recorded))
    ZERO=np.concatenate([groups[key] for key in p7.read_json(OUT/"protocol.json")["nerve_refractory_zero"]])


def simulate(job):
    phase,b,stamp,frozen=job
    arrays={k:[] for k in ["spike_trial","spike_channel","spike_step","input_trial","input_neuron","input_step"]}
    params=lif.LIFParams()
    for i,(role,side,hz) in enumerate(conditions(phase)):
        t,neurons=p6.stimulus(SEEDS[phase],b,role,side,hz,p6.p2.GROUPS)
        result=lif.simulate_with_input_spikes(p6.p2.NETWORK,params,750.,neurons,t+BIN,
                                             params.f_poi*params.w_syn,zero_refractory=ZERO)
        channels=CHANNELS[result.neuron]
        mask=channels>=0
        arrays["spike_channel"].append(channels[mask])
        arrays["spike_step"].append((result.step[mask]-BIN).astype(np.int32))
        arrays["spike_trial"].append(np.full(mask.sum(),i,np.int8))
        arrays["input_step"].append(t)
        arrays["input_neuron"].append(neurons)
        arrays["input_trial"].append(np.full(len(t),i,np.int8))
    path=raw_path(phase,b)
    with path.with_suffix(".tmp").open("wb") as fh:
        np.savez_compressed(fh,**{k:np.concatenate(v) for k,v in arrays.items()},seed=[SEEDS[phase],b],
                            protocol_hash=stamp,decoder_hash=frozen)
    path.with_suffix(".tmp").replace(path)


def fit(cells):
    paths=[raw_path("calibration",b) for b in range(1,33)]
    values=[]
    for path in paths:
        with np.load(path) as raw:
            values.append(p7.pulse_counts(raw,2,len(cells)))
    data=np.stack(values)
    models={}
    for name,col in POOLS.items():
        mask=cells.role.eq("relay") if name=="relay" else cells[col]
        channels=cells.index[mask].tolist()
        a,b=data[:,0,channels],data[:,1,channels]
        w=(a.mean(axis=0)-b.mean(axis=0))/(1+(a.var(axis=0,ddof=1)+b.var(axis=0,ddof=1))/2)
        models[name]=dict(channels=channels,center=((a.mean(axis=0)+b.mean(axis=0))/2).tolist(),weight=w.tolist())
    old=anatomy.frame(p7.OUT/"readouts.csv").set_index("channel")
    new=pd.Series(cells.index,index=cells.root_id)
    prior=p7.read_json(p7.OUT/"frozen_decoders.json")
    for odor in p6.ODORS:
        ref=prior["models"][odor]["ALPN"].copy()
        ref["channels"]=new.loc[old.loc[ref["channels"],"root_id"]].tolist()
        models["PN07_"+odor]=ref
    return dict(models=models,calibration_sha256={p.name:p7.sha(p) for p in paths},protocol_hash=p7.sha(OUT/"protocol.json"))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=8)
    args=ap.parse_args()
    net,groups,cells=prepare()
    print("Relay union / to 03 / to 02:",int(cells.role.eq("relay").sum()),int(cells.relay_DNa03.sum()),
          int(cells.relay_DNa02.sum()),flush=True)
    stamp=p7.sha(OUT/"protocol.json")
    with tempfile.TemporaryDirectory(prefix="fly08_") as storage:
        for name in ("indptr","indices","weights"):
            np.save(Path(storage)/(name+".npy"),getattr(net,name))
        del net
        with ProcessPoolExecutor(args.workers,initializer=initialize,initargs=(storage,groups,cells.model_index.to_numpy())) as pool:
            frozen=""
            for phase,n in BLOCKS.items():
                raw_path(phase,1).parent.mkdir(parents=True,exist_ok=True)
                jobs=[]
                for b in range(1,n+1):
                    path=raw_path(phase,b)
                    if path.exists():
                        with np.load(path) as raw:
                            if (raw["seed"].tolist()!=[SEEDS[phase],b] or str(raw["protocol_hash"])!=stamp
                                    or str(raw["decoder_hash"])!=frozen):
                                raise ValueError(f"Incompatible checkpoint {path}")
                    else:
                        jobs.append((phase,b,stamp,frozen))
                list(pool.map(simulate,jobs))
                if phase=="calibration":
                    p7.freeze(OUT/"frozen_decoders.json",fit(cells))
                    frozen=p7.sha(OUT/"frozen_decoders.json")
                print(phase,n,"completed",flush=True)


if __name__=="__main__":
    main()
