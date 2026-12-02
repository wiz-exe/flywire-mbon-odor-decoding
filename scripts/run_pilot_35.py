"""Freeze the delayed signed-input reader and record independent Pilot 35 blocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from flygwt import config, lif
from check_pilot_25 import presentations
import run_pilot_34 as parent

OUT = parent.OUT.parent / "pilot_35"
N, RECIPIENT, DONOR, BOOT = 1536, 2026122901, 2026122902, 2026122903
LEFT, MID, RIGHT, DELAY = 3750, 5000, 6250, 18
f = parent.f


def path(b,role):
    return OUT / role / f"block_{b:03}.npz"


def anatomy():
    mb,target = [pd.read_csv(OUT/name).model_index.to_numpy() for name in ("mbons.csv","targets.csv")]
    edge = pd.read_csv(OUT/"mbon_to_targets.csv",float_precision="round_trip")
    i,j = np.searchsorted(mb,edge.pre),np.searchsorted(target,edge.post)
    weights = np.zeros((96,96),np.int64)
    weights[i,j] = edge.signed_synapses
    assert np.array_equal(mb[i],edge.pre) and np.array_equal(target[j],edge.post)
    assert np.count_nonzero(weights)==len(edge)==1929
    assert np.allclose(edge.weight_mV,edge.signed_synapses*f.PARAM.w_syn,rtol=0,atol=1e-12)
    return mb,target,weights


def delayed_counts(step,slot):
    """Integer emission counts classified by arrival window, before any target gating."""
    arrival=step+DELAY
    keep=(arrival>=LEFT)&(arrival<RIGHT)
    idx=(arrival[keep]>=MID).astype(np.int64)*96+slot[keep]
    return np.bincount(idx,minlength=192).reshape(2,96)


def normalized(values):
    norm=np.abs(values).sum(axis=-1,keepdims=True)
    return values/np.maximum(norm,1)


def freeze():
    old=f.old.read_json(parent.OUT/"protocol.json")
    basis=f.old.read_json(parent.OUT/"anatomy_lock.json")
    assert old["anatomy"]==f.sha(parent.OUT/"anatomy_lock.json")
    assert old["lif_params"]==basis["lif_params"]==asdict(f.PARAM) and old["materialization"]==783
    origin=f.old.read_json(parent.previous.OUT/"protocol.json")
    assert origin["engine_sha256"]==f.sha(Path(f.p6.engine.__file__)) and origin["lif_sha256"]==f.sha(Path(lif.__file__))
    assert origin["source_sha256"]==f.p6.p2.pilot1.inputs(config.data_dir(),f.p6.p2.P1/"sources")
    assert old["native_runner"]==f.sha(Path(parent.native.__file__)) and old["donor_runner"]==f.sha(Path(parent.recorders.__file__))
    assert old["runner"]==f.sha(Path(parent.__file__))
    specpath=OUT/"protocol.json"
    for other in OUT.parent.glob("pilot_*/protocol.json"):
        if other!=specpath:
            spec=f.old.read_json(other)
            assert not {spec.get(k) for k in ("seed","donor_seed","bootstrap_seed")}.intersection([RECIPIENT,DONOR,BOOT])
    target_lock=f.old.read_json(parent.OUT/"frozen_reader.json")
    assert f.sha(parent.OUT/"frozen_reader.json")==old["reader"]
    files={name:(parent.OUT/name,basis["files"][name]) for name in ("mbons.csv","targets.csv","mbon_to_targets.csv","target_inputs.csv.gz")}
    files.update(target_reader=(parent.OUT/"target_reader.npz",target_lock["reader"]),
                 mbon_reader=(parent.previous.OUT/"pooled_weights.npz",basis["mbon_reader"]))
    hashes={}
    for name,(src,h) in files.items():
        assert f.sha(src)==h
        dst=OUT/(name+".npz" if name.endswith("reader") else name)
        if not dst.exists():
            copyfile(src,dst)
        assert f.sha(dst)==h
        hashes[dst.name]=h
    assert basis["mbon_inputs"]==f.sha(parent.previous.p29.anatomy/"edges.csv")
    inputs=dict(files=hashes,mbon_inputs=basis["mbon_inputs"],prior_anatomy=old["anatomy"],annotation=basis["annotation"])
    f.old.freeze(OUT/"anatomy_lock.json",inputs)
    if specpath.exists():
        s=f.old.read_json(specpath)
        assert s["reader"]==f.sha(OUT/"input_reader.npz") and s["plan"]==f.sha(OUT/"PLAN.md")
        assert s["training"]==f.sha(OUT/"training_inputs.npz") and s["runner"]==f.sha(Path(__file__))
        return s
    assert not path(1,"recipient").parent.exists() and not path(1,"donor").parent.exists()
    mb,target,weights=anatomy()
    assert basis["training_manifest"]==f.sha(parent.previous.OUT/"training_manifest.csv")
    values,rows=[],[]
    for row in parent.TRAIN.itertuples():
        source=OUT.parent/row.source
        assert f.sha(source)==row.sha256
        with np.load(source) as z:
            assert np.array_equal(z["targets"],mb) and z["seed"].tolist()==[row.seed,row.block] and str(z["stamp"])==row.protocol
            for d,odor,t,n in presentations(z):
                use=(t>=LEFT-DELAY)&(t<RIGHT-DELAY)&np.isin(n,mb)
                window=delayed_counts(t[use],np.searchsorted(mb,n[use]))@weights
                values.append(window)
                rows.append(dict(pilot=row.pilot,block=row.block,seed=row.seed,duration_ms=d,input_odor=odor))
    values=np.asarray(values,dtype=np.int32)
    trials=pd.DataFrame(rows)
    assert values.shape==(4608,2,96) and trials.groupby(["pilot","duration_ms","input_odor"]).size().eq(384).all()
    x=normalized(values).reshape(-1,96)
    center=x.mean(axis=0)
    x-=center
    y=np.repeat(np.where(trials.input_odor=="A",1.,-1.),2)
    coef=np.linalg.solve(.5*x.T@x+np.eye(96),.5*x.T@y)
    residual=float(max(abs(.5*x.T@(x@coef-y)+coef)))
    assert residual<1e-10
    np.savez_compressed(OUT/"input_reader.npz",mean=center,coef=coef,target_indices=target)
    np.savez_compressed(OUT/"training_inputs.npz",signed_synapse_units=values,target_indices=target,mV_per_unit=f.PARAM.w_syn)
    trials.to_csv(OUT/"training_trials.csv",index=False)
    spec=dict(materialization=783,parent=34,parent_protocol=f.sha(parent.OUT/"protocol.json"),anatomy=f.sha(OUT/"anatomy_lock.json"),
              seed=RECIPIENT,donor_seed=DONOR,bootstrap_seed=BOOT,blocks=N,lif_params=old["lif_params"],delay_steps=DELAY,
              windows_steps=[[LEFT,MID],[MID,RIGHT]],plan=f.sha(OUT/"PLAN.md"),reader=f.sha(OUT/"input_reader.npz"),
              training=f.sha(OUT/"training_inputs.npz"),training_trials=f.sha(OUT/"training_trials.csv"),training_manifest=basis["training_manifest"],
              row_weight=.5,ridge=1.,threshold=0.,tie_tolerance=1e-10,zero_vector="tie",normal_equation_max_error=residual,
              natural_presentations=4608,runner=f.sha(Path(__file__)),controls=hashes,bootstrap_draws=10000,quantiles=[.0125,.9875])
    f.old.freeze(specpath,spec)
    print("Frozen signed-input reader on 4,608 natural presentations",flush=True)
    return spec


def record(b,role,seed,tag):
    parent.OUT=OUT
    parent.record(b,role,seed,tag)


def acquire(workers):
    freeze()
    tag=f.sha(OUT/"protocol.json")
    jobs=[]
    for b in range(1,N+1):
        for role,seed in (("recipient",RECIPIENT),("donor",DONOR)):
            dst=path(b,role)
            dst.parent.mkdir(exist_ok=True)
            if dst.exists():
                with np.load(dst) as z:
                    assert str(z["stamp"])==tag and z["seed"].tolist()==[seed,b]
            else:
                jobs.append((b,role,seed,tag))
    if not jobs:
        return
    ids,net=f.p16.p9.read_model()
    mb,target,_=anatomy()
    for name in ("mbons.csv","targets.csv"):
        t=pd.read_csv(OUT/name)
        assert np.array_equal(ids[t.model_index],t.root_id)
    groups=f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    motors=np.array([groups[r].item() for r in f.p16.MOTORS])
    pre=pd.read_csv(OUT/"target_inputs.csv.gz",usecols=["pre"]).pre
    sources=pd.read_csv(parent.previous.p29.anatomy/"sources.csv").model_index
    seen=np.unique(np.r_[mb,target,pre,sources])
    with TemporaryDirectory(prefix="fly35_") as folder:
        for name in ("indptr","indices","weights"):
            np.save(Path(folder)/(name+".npy"),getattr(net,name))
        del net
        with ProcessPoolExecutor(workers,initializer=parent.initialize,initargs=(folder,groups,seen,motors,np.r_[mb,target])) as pool:
            tasks=[pool.submit(record,*job) for job in jobs]
            for i,task in enumerate(as_completed(tasks),1):
                task.result()
                if i%128==0 or i==len(tasks):
                    print("Native recordings",i,len(tasks),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=12)
    acquire(cli.parse_args().workers)
