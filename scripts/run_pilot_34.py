"""Pilot 34 anatomical lock and native recordings for both reader training and validation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from flygwt import config, lif
import run_pilot_33 as previous

f, native, recorders = previous.f, previous.native, previous.recorders
OUT = previous.OUT.parent / "pilot_34"
N, RECIPIENT, DONOR, BOOT = 1536, 2026122801, 2026122802, 2026122803
TRAIN = pd.read_csv(previous.OUT / "training_manifest.csv")
LEFT, MID, RIGHT = 3750, 5000, 6250


def path(block, role):
    return OUT / role / f"block_{block:03}.npz"


def lock_anatomy(ids, net):
    old = f.old.read_json(previous.OUT / "protocol.json")
    assert old["materialization"] == 783 and old["engine_sha256"] == f.sha(Path(f.p6.engine.__file__))
    assert old["lif_sha256"] == f.sha(Path(lif.__file__))
    assert old["source_sha256"] == f.p6.p2.pilot1.inputs(config.data_dir(), f.p6.p2.P1 / "sources")
    assert old["pooled_weights_sha256"] == f.sha(previous.OUT / "pooled_weights.npz")
    for file in OUT.parent.glob("pilot_*/protocol.json"):
        if file.parent != OUT:
            spec = f.old.read_json(file)
            assert all(spec.get(k) not in (RECIPIENT,DONOR,BOOT) for k in ("seed","donor_seed","bootstrap_seed"))
    lock = OUT / "anatomy_lock.json"
    if lock.exists():
        info = f.old.read_json(lock)
        assert info["plan"] == f.sha(OUT / "PLAN.md") and info["parent"] == f.sha(previous.OUT / "protocol.json")
        assert all(f.sha(OUT / name) == sha for name,sha in info["files"].items())
        return info
    mb = pd.read_csv(previous.OUT / "targets.csv")
    assert np.array_equal(ids[mb.model_index], mb.root_id)
    src = mb.model_index.to_numpy()
    ix = np.concatenate([np.arange(net.indptr[i],net.indptr[i+1]) for i in src])
    ix = ix[~np.isin(net.indices[ix],src)]
    def edges(indices):
        pre = np.searchsorted(net.indptr,indices,side="right")-1
        post = net.indices[indices]
        signed = np.rint(net.weights[indices]/f.PARAM.w_syn).astype(int)
        assert np.all(signed) and np.allclose(net.weights[indices],signed*f.PARAM.w_syn,atol=1e-12,rtol=0)
        df = pd.DataFrame(dict(pre=pre,post=post,pre_root_id=ids[pre],post_root_id=ids[post],csr_index=indices,
                               signed_synapses=signed,weight_mV=net.weights[indices]))
        assert not df.duplicated(["pre","post"]).any()
        return df
    direct = edges(ix)
    rank = direct.assign(abs_input=direct.signed_synapses.abs()).groupby("post").agg(
        absolute_synapses=("abs_input","sum"),mbon_sources=("pre","size")).rename_axis("model_index").reset_index()
    rank["root_id"] = ids[rank.model_index]
    ann = pd.read_csv(config.data_dir()/"Supplemental_file1_neuron_annotations.tsv",sep="\t",
                      usecols=["root_id","cell_class","cell_type","side","super_class"])
    rank = rank.sort_values(["absolute_synapses","root_id"],ascending=[False,True]).merge(ann,on="root_id",how="left",validate="one_to_one")
    rank.insert(0,"rank",np.arange(1,len(rank)+1))
    rank["absolute_input_mV"] = rank.absolute_synapses*f.PARAM.w_syn
    targets = rank.iloc[:96].sort_values("model_index")
    marked = np.zeros(net.n,bool)
    marked[targets.model_index] = True
    inputs = edges(np.flatnonzero(marked[net.indices]))
    inputs["from_mbon"] = inputs.pre.isin(src)
    tables = {"candidate_ranking.csv":rank,"targets.csv":targets,"mbons.csv":mb,
              "target_inputs.csv.gz":inputs,"mbon_to_targets.csv":inputs[inputs.from_mbon]}
    for name,df in tables.items():
        df.to_csv(OUT/name,index=False)
    info = dict(materialization=783,annotation=old["annotation"],candidates=len(rank),targets=len(targets),
                mbon_edges=int(inputs.from_mbon.sum()),all_target_edges=len(inputs),plan=f.sha(OUT/"PLAN.md"),
                files={name:f.sha(OUT/name) for name in tables}, parent=f.sha(previous.OUT/"protocol.json"),
                mbon_reader=old["pooled_weights_sha256"],training_manifest=f.sha(previous.OUT/"training_manifest.csv"),
                mbon_inputs=f.sha(previous.p29.anatomy/"edges.csv"),lif_params=old["lif_params"])
    assert info["mbon_inputs"]==old["anatomy_files"]["edges.csv"]
    f.old.freeze(lock,info)
    print("Anatomy frozen",info["candidates"],info["mbon_edges"],info["all_target_edges"],flush=True)
    return info


def initialize(folder,groups,seen,motors,targets):
    native.setup(folder,groups,seen,motors,targets)


def record(block,role,seed,stamp):
    native.SEED = recorders.DONOR = seed
    native.path = recorders.path = lambda b, *args: path(b,role)
    if role=="donor":
        recorders.donor_record(block,stamp)
    else:
        native.simulate(block,stamp)


def acquire(stage,workers):
    ids,net = f.p16.p9.read_model()
    info = lock_anatomy(ids,net)
    mb,targets = [pd.read_csv(OUT/name).model_index.to_numpy() for name in ("mbons.csv","targets.csv")]
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    motors = np.array([groups[r].item() for r in f.p16.MOTORS])
    assert not np.intersect1d(np.r_[mb,targets],np.concatenate([groups[r] for r in f.old.read_json(previous.OUT/"protocol.json")["refractory_zero"]])).size
    if stage=="anatomy":
        return
    if stage=="train":
        stamp = f.sha(OUT/"anatomy_lock.json")
        jobs = [(int(row.block),f"training_{row.pilot}",int(row.seed),stamp) for row in TRAIN.itertuples()]
        seen = np.r_[mb,targets]
    else:
        lock = f.old.read_json(OUT/"frozen_reader.json")
        assert lock["anatomy"]==f.sha(OUT/"anatomy_lock.json") and lock["reader"]==f.sha(OUT/"target_reader.npz")
        protocol = dict(materialization=783,parent=33,seed=RECIPIENT,donor_seed=DONOR,bootstrap_seed=BOOT,blocks=N,
                        thresholds=lock["thresholds"],reader=f.sha(OUT/"frozen_reader.json"),anatomy=lock["anatomy"],
                        parent_protocol=info["parent"],lif_params=info["lif_params"],plan=info["plan"],
                        native_runner=f.sha(Path(native.__file__)),donor_runner=f.sha(Path(recorders.__file__)),
                        runner=f.sha(Path(__file__)),windows_steps=[[LEFT,MID],[MID,RIGHT]],delay_steps=18)
        f.old.freeze(OUT/"protocol.json",protocol)
        stamp = f.sha(OUT/"protocol.json")
        jobs = [(b,role,seed,stamp) for b in range(1,N+1) for role,seed in (("recipient",RECIPIENT),("donor",DONOR))]
        inputs = pd.read_csv(OUT/"target_inputs.csv.gz",usecols=["pre"]).pre
        sources = pd.read_csv(previous.p29.anatomy/"sources.csv").model_index
        seen = np.unique(np.r_[sources,inputs,mb,targets])
    pending = []
    for b,role,seed,tag in jobs:
        dst = path(b,role)
        dst.parent.mkdir(exist_ok=True)
        if dst.exists():
            with np.load(dst) as z:
                assert str(z["stamp"])==tag and z["seed"].tolist()==[seed,b]
        else:
            pending.append((b,role,seed,tag))
    print(stage,"scheduled",len(pending),flush=True)
    if not pending:
        return
    with TemporaryDirectory(prefix="fly34_") as folder:
        for name in ("indptr","indices","weights"):
            np.save(Path(folder)/(name+".npy"),getattr(net,name))
        del net
        with ProcessPoolExecutor(workers,initializer=initialize,initargs=(folder,groups,seen,motors,np.r_[mb,targets])) as pool:
            tasks = [pool.submit(record,*job) for job in pending]
            for i,job in enumerate(as_completed(tasks),1):
                job.result()
                if i%64==0 or i==len(tasks):
                    print(stage,i,len(tasks),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["anatomy","train","test"])
    cli.add_argument("--workers",type=int,default=12)
    args=cli.parse_args()
    acquire(args.stage,args.workers)
