"""Freeze the offered-input reader, then run the independent MBON replication."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from flygwt import config,lif
import pilot_21_features as f

OUT = f.OUT.parent/"pilot_22"
SEED, BOOT_SEED, BLOCKS = 2026121601,2026121602,192
READERS = ("KC","input","MBON","offered")


def raw_path(block):
    return OUT/"raw"/f"block_{block:03}.npz"


def freeze_readers(parent):
    original = f.old.read_json(f.OUT/"frozen_readers.json")
    assert parent["frozen_sha256"]==f.sha(f.OUT/"frozen_readers.json")
    for name,digest in original["files"].items():
        assert f.sha(f.OUT/name)==digest
    assert original["features_sha256"]==f.sha(Path(f.__file__))
    assert SEED not in [parent["seed"],*original["training_seeds"],f.prior.SEED,
                        f.old.read_json(f.prior.prev.OUT/"protocol.json")["seed"],f.old.SEED]
    lock_path = OUT/"frozen_readers.json"
    expected = dict(plan_sha256=f.sha(OUT/"PLAN.md"),parent_protocol_sha256=f.sha(f.OUT/"protocol.json"),
                    parent_lock_sha256=parent["frozen_sha256"],parent_files=original["files"],
                    feature_code_sha256=original["features_sha256"],runner_sha256=f.sha(Path(__file__)),
                    threshold=original["threshold"],tie_tolerance=original["tie_tolerance"],alpha=original["alpha"],
                    training_seeds=original["training_seeds"],training_presentations=384,bootstrap_seed=BOOT_SEED,
                    bootstrap_draws=10000,seed=SEED,blocks=BLOCKS,primary_reader="MBON",window_ms=[375,500])
    if lock_path.exists():
        f.old.freeze(lock_path,dict(**expected,weights_sha256=f.sha(OUT/"weights.npz")))
        return
    with np.load(f.OUT/"weights.npz") as z:
        weights = dict(z)
    with np.load(f.OUT/"training_features.npz") as z:
        x = f.normalize(z["attempted"])
    rows = pd.read_csv(f.OUT/"training_trials.csv")
    assert len(rows)==len(x)==384 and rows.groupby(["pilot","block"]).reference.nunique().eq(2).all()
    assert set(rows.pilot)=={16,17}
    y = np.where(rows.reference=="A",1.,-1.)
    mean = x.mean(axis=0)
    centered = x-mean
    coef = centered.T@np.linalg.solve(centered@centered.T+np.eye(len(y)),y)
    assert np.max(abs(centered.T@(centered@coef-y)+coef))<1e-9
    weights.update(offered_mean=mean,offered_coef=coef)
    np.savez_compressed(OUT/"weights.npz",**weights)
    f.old.freeze(lock_path,dict(**expected,weights_sha256=f.sha(OUT/"weights.npz")))


def simulate(block,stamp):
    prep = f.p6.PREP
    assert prep.params.bg_rate==0 and np.all(prep.rest==prep.params.v0)
    raw = dict(seed=[SEED,block],stamp=stamp)
    for ref in f.ODORS:
        groups = f.p6.p2.GROUPS
        t,n = f.p6.combine(*(f.p6.draw(SEED,block,1,groups[f"{ref}_{s}"],50,5000) for s in f.p6.SIDES))
        inside = (t>=1250)&(t<5000)
        t,n = t[inside]-1250,n[inside]
        raw["drive_"+ref+"_t"],raw["drive_"+ref+"_n"] = t,n
        rt,rn = [],[]
        state = f.p6.engine.initial(prep)
        previous = 0
        for d in f.DURATIONS:
            end = d*10
            part = (t>=previous)&(t<end)
            state,steps,neurons = f.p6.engine.advance(state,prep,end-previous,(t[part]-previous,n[part]))
            a,b = f.prior.prev.retained(steps,neurons)
            rt.append(a+previous)
            rn.append(b)
            _,steps,neurons = f.p6.engine.advance(state,prep,5000,f.p6.EMPTY)
            key = f"blank_{d}_{ref}"
            raw[key+"_t"],raw[key+"_n"] = f.prior.prev.retained(steps,neurons)
            previous = end
        raw["ref_"+ref+"_t"],raw["ref_"+ref+"_n"] = np.concatenate(rt),np.concatenate(rn)
    path = raw_path(block)
    with path.with_suffix(".tmp").open("wb") as h:
        np.savez_compressed(h,**raw)
    path.with_suffix(".tmp").replace(path)


def trials(raw):
    for d in f.DURATIONS:
        for ref in f.ODORS:
            rt,rn = f.prior.get(raw,"ref_"+ref)
            cut = np.searchsorted(rt,d*10)
            pt,pn = f.prior.get(raw,f"blank_{d}_{ref}")
            yield d,ref,np.r_[rt[:cut],pt+d*10],np.r_[rn[:cut],pn]


def main(workers):
    parent = f.old.read_json(f.OUT/"protocol.json")
    freeze_readers(parent)
    assert parent["materialization"]==783 and parent["lif_params"]==asdict(f.PARAM)
    assert parent["lif_sha256"]==f.sha(Path(lif.__file__)) and parent["engine_sha256"]==f.sha(Path(f.p6.engine.__file__))
    assert f.old.read_json(f.p16.OUT/"protocol.json")["reader06_sha256"]==f.sha(Path(f.p6.__file__))
    assert parent["source_sha256"]==f.p6.p2.pilot1.inputs(config.data_dir(),f.p6.p2.P1/"sources")
    ids,net = f.p16.p9.read_model()
    for name in ("readout_cells.csv","stimulus_motor_registry.csv"):
        table = pd.read_csv(f.OUT/name)
        assert np.array_equal(ids[table.model_index],table.root_id)
        copyfile(f.OUT/name,OUT/name)
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    motor = np.array([groups[r].item() for r in f.p16.MOTORS])
    keep = np.union1d(pd.read_csv(OUT/"readout_cells.csv").model_index,motor)
    assert len(keep)==parent["recorded_cells"]
    spec = dict(parent,seed=SEED,blocks=BLOCKS,probes=["blank"],trials_per_block=6,streams={"reference":1},
                plan_sha256=f.sha(OUT/"PLAN.md"),runner_sha256=f.sha(Path(__file__)),
                frozen_sha256=f.sha(OUT/"frozen_readers.json"),parent_protocol_sha256=f.sha(f.OUT/"protocol.json"),
                primary="MBON",secondary="accepted minus offered chance-adjusted paired accuracy")
    f.old.freeze(OUT/"protocol.json",spec)
    stamp = f.sha(OUT/"protocol.json")
    raw_path(1).parent.mkdir(exist_ok=True)
    todo = []
    for b in range(1,BLOCKS+1):
        if raw_path(b).exists():
            with np.load(raw_path(b)) as z:
                assert str(z["stamp"])==stamp and z["seed"].tolist()==[SEED,b]
        else:
            todo.append(b)
    if todo:
        with TemporaryDirectory(prefix="fly22_") as folder:
            for key in ("indptr","indices","weights"):
                np.save(Path(folder)/(key+".npy"),getattr(net,key))
            del net
            with ProcessPoolExecutor(workers,initializer=f.p16.setup,initargs=(folder,groups,keep,motor)) as pool:
                for i,job in enumerate(as_completed([pool.submit(simulate,b,stamp) for b in todo]),1):
                    job.result()
                    if i%24==0:
                        print("Completed",i,"/",len(todo),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    main(parser.parse_args().workers)
