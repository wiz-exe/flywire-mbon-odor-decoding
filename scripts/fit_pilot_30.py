"""Freeze a late-window MBON reader from natural Pilot 27 and 28 recipients."""
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
import run_pilot_27 as p27
import run_pilot_28 as p28
import run_pilot_29 as p29

OUT = p29.OUT.parent / "pilot_30"
f = p29.f


def fit():
    lock = OUT/"frozen_reader.json"
    if lock.exists():
        info = f.old.read_json(lock)
        assert info["fit_code"]==f.sha(Path(__file__)) and info["plan"]==f.sha(OUT/"PLAN.md")
        for name,digest in info["files"].items():
            assert f.sha(OUT/name)==digest
        return info
    assert not any((OUT/"recipient").glob("block_*.npz"))
    copyfile(p29.OUT/"targets.csv",OUT/"targets.csv")
    copyfile(p29.OUT/"weights.npz",OUT/"early_weights.npz")
    target = pd.read_csv(OUT/"targets.csv").model_index.to_numpy()
    assert len(target)==96 and np.all(np.diff(target)>0)
    lookup = np.full(f.old.read_json(p29.anatomy/"anatomy.json")["network_cells"],-1,np.int32)
    lookup[target] = np.arange(96)
    rows, features, manifest = [],[],[]
    for pilot,base,name,col in ((27,p27,"raw_manifest.csv","raw_sha"),(28,p28,"block_manifest.csv","recipient_sha")):
        spec = f.old.read_json(base.OUT/"protocol.json")
        stamp = f.sha(base.OUT/"protocol.json")
        assert spec["targets_sha256"]==f.sha(OUT/"targets.csv")==f.sha(base.OUT/"targets.csv")
        ledger = pd.read_csv(base.OUT/name).set_index("block")
        assert ledger.index.tolist()==list(range(1,385))
        for b,row in ledger.iterrows():
            src = base.path(b)
            assert f.sha(src)==row[col]
            with np.load(src) as z:
                assert str(z["stamp"])==stamp and z["seed"].tolist()==[spec["seed"],b]
                assert np.array_equal(z["targets"],target)
                raw = {k:z[k] for k in z.files if k.startswith(("ref_","blank_"))}
            manifest.append(dict(pilot=pilot,block=b,seed=spec["seed"],source=src.relative_to(OUT.parent).as_posix(),sha256=row[col],protocol=stamp))
            for d,odor,t,n in p29.native.p.parent.trials(raw):
                use = (t>=5000)&(t<6250)&(lookup[n]>=0)
                features.append(np.bincount(lookup[n[use]],minlength=96))
                rows.append(dict(pilot=pilot,block=b,duration_ms=d,input_odor=odor))
    trials = pd.DataFrame(rows)
    assert (trials.groupby(["pilot","duration_ms","input_odor"]).size()==384).all() and len(trials)==4608
    counts = np.array(features,dtype=np.int16)
    x = counts/np.maximum(1,counts.sum(axis=1,keepdims=True))
    y = np.where(trials.input_odor=="A",1.,-1.)
    mean = x.mean(axis=0)
    centered = x-mean
    coef = np.linalg.solve(centered.T@centered+np.eye(96),centered.T@y)
    error = np.max(abs(centered.T@(centered@coef-y)+coef))
    assert error<1e-9
    trials["spikes"] = counts.sum(axis=1)
    trials.to_csv(OUT/"training_trials.csv",index=False)
    pd.DataFrame(manifest).to_csv(OUT/"training_manifest.csv",index=False)
    np.savez_compressed(OUT/"training_counts.npz",counts=counts,target_indices=target)
    np.savez_compressed(OUT/"weights.npz",MBON_mean=mean,MBON_coef=coef,target_indices=target)
    files = ["weights.npz","early_weights.npz","training_trials.csv","training_manifest.csv","training_counts.npz","targets.csv"]
    info = dict(blocks=768,presentations=4608,window_ms=[500,625],ridge=1,normal_equation_error=error,
                fit_code=f.sha(Path(__file__)),plan=f.sha(OUT/"PLAN.md"),files={k:f.sha(OUT/k) for k in files})
    f.old.freeze(lock,info)
    print("Late reader frozen:",len(trials),"natural presentations;",info["files"]["weights.npz"],flush=True)
    return info


if __name__=="__main__":
    fit()
