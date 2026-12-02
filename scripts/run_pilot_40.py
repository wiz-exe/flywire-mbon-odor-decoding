"""Generate historical full-afferent recordings and new paired validation blocks for Pilot 40."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from flygwt import lif, config
import run_pilot_38 as p38
import run_pilot_39 as p39

P38,P39=p38.OUT,p39.OUT
OUT=P38.parent/"pilot_40"
N,RECIPIENT,DONOR,BOOT=1536,2027010101,2027010102,2027010103
base=p38.acq.parent
f=p38.f
TRAIN=base.TRAIN
ANATOMY=base.previous.p29.anatomy


def path(block,role):
    return OUT/role/f"block_{block:03}.npz"


def rosters():
    mb,target=[pd.read_csv(OUT/file).model_index.to_numpy() for file in ("mbons.csv","targets.csv")]
    groups=f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    motors=np.array([groups[r].item() for r in f.p16.MOTORS])
    source=pd.read_csv(ANATOMY/"sources.csv").model_index.to_numpy()
    readout=pd.read_csv(ANATOMY/"readout_cells.csv").model_index.to_numpy()
    older=np.unique(np.r_[motors,source,readout])
    pre=pd.read_csv(OUT/"target_inputs.csv.gz",usecols=["pre"]).pre.unique()
    return mb,target,groups,motors,older,pre


def training_lock():
    old=f.old.read_json(P38/"protocol.json")
    lock=f.old.read_json(P39/"protocol.json")
    assert old["materialization"]==lock["materialization"]==783 and old["lif_params"]==asdict(f.PARAM)
    assert old["delay_steps"]==18 and old["native_acquisition"]==f.sha(Path(p38.acq.__file__))
    original=f.old.read_json(base.previous.OUT/"protocol.json")
    assert original["source_sha256"]==f.p6.p2.pilot1.inputs(config.data_dir(),f.p6.p2.P1/"sources")
    assert original["lif_sha256"]==f.sha(Path(lif.__file__)) and original["engine_sha256"]==f.sha(Path(f.p6.engine.__file__))
    ancestral=f.old.read_json(base.OUT/"protocol.json")
    for name,mod in (("runner",base),("native_runner",base.native),("donor_runner",base.recorders)):
        assert ancestral[name]==f.sha(Path(mod.__file__))
    assert old["training_manifest"]==f.sha(base.previous.OUT/"training_manifest.csv")
    assert TRAIN.groupby("pilot").size().to_dict()=={27:384,28:384}
    for filename in OUT.parent.glob("pilot_*/protocol.json"):
        if filename.parent!=OUT:
            p=f.old.read_json(filename)
            assert not {p.get(k) for k in ("seed","donor_seed","bootstrap_seed")}.intersection((RECIPIENT,DONOR,BOOT))
    files=dict(old["controls"],**{"recovery_reader.npz":old["projection"],"fixed_correction.npz":old["correction"],
                                 "anatomy_lock.json":old["anatomy"]})
    for name,sha in files.items():
        assert sha==lock["sources"][name]==f.sha(P38/name)
        if not (OUT/name).exists():
            copyfile(P38/name,OUT/name)
        assert f.sha(OUT/name)==sha
    mb,target,_,_,older,pre=rosters()
    assert len(older)==f.old.read_json(OUT.parent/"pilot_27"/"protocol.json")["recorded_cells"]
    spec=dict(pilot=40,materialization=783,training_manifest=old["training_manifest"],plan=f.sha(OUT/"PLAN.md"),
              parent39=f.sha(P39/"protocol.json"),parent38=f.sha(P38/"protocol.json"),controls=files,
              runner=f.sha(Path(__file__)),old_recorded_cells=len(older),presynaptic_cells=len(pre),
              missing_presynaptic_cells=int(np.count_nonzero(~np.isin(pre,older))),expanded_recorded_cells=len(np.unique(np.r_[older,pre,target,mb])),
              training_blocks=len(TRAIN),training_presentations=4608,training_windows=9216)
    f.old.freeze(OUT/"training_lock.json",spec)


def record(job):
    block,role,seed,stamp=job
    base.OUT=OUT
    base.record(block,role,seed,stamp)


def run(stage,workers):
    training_lock()
    if stage=="train":
        stamp=f.sha(OUT/"training_lock.json")
        jobs=[(int(r.block),f"training_{r.pilot}",int(r.seed),stamp) for r in TRAIN.itertuples()]
    else:
        lock=f.old.read_json(OUT/"protocol.json")
        assert lock["mean_sha"]==f.sha(OUT/"frozen_mean.npz") and lock["training_lock"]==f.sha(OUT/"training_lock.json")
        stamp=f.sha(OUT/"protocol.json")
        jobs=[(b,r,s,stamp) for b in range(1,N+1) for r,s in (("recipient",RECIPIENT),("donor",DONOR))]
    todo=[]
    for b,role,seed,tag in jobs:
        file=path(b,role)
        file.parent.mkdir(exist_ok=True)
        if file.exists():
            with np.load(file) as z:
                assert str(z["stamp"])==tag and z["seed"].tolist()==[seed,b]
        else:
            todo.append((b,role,seed,tag))
    if not todo:
        return
    mb,target,groups,motors,older,pre=rosters()
    seen=np.unique(np.r_[older,pre,mb,target])
    ids,net=f.p16.p9.read_model()
    for name in ("mbons.csv","targets.csv"):
        table=pd.read_csv(OUT/name)
        assert np.array_equal(ids[table.model_index],table.root_id)
    print(stage,"records scheduled",len(todo),flush=True)
    with TemporaryDirectory(prefix="fly40_") as folder:
        for name in ("indptr","indices","weights"):
            np.save(Path(folder)/(name+".npy"),getattr(net,name))
        del net
        with ProcessPoolExecutor(workers,initializer=base.initialize,initargs=(folder,groups,seen,motors,np.r_[mb,target])) as pool:
            jobs=[pool.submit(record,job) for job in todo]
            for i,job in enumerate(as_completed(jobs),1):
                job.result()
                if i%128==0 or i==len(jobs):
                    print(stage,i,len(jobs),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["train","test"])
    cli.add_argument("--workers",type=int,default=12)
    args=cli.parse_args()
    run(args.stage,args.workers)

