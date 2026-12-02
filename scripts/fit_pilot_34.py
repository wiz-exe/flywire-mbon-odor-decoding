"""Fit and lock the target reader after matching natural training records to their originals."""
from pathlib import Path
import numpy as np
import pandas as pd
from run_pilot_34 import OUT, TRAIN, LEFT, MID, RIGHT, f, path, previous


def codes(t,n,indices,start=LEFT,stop=RIGHT):
    take = (t>=start)&(t<stop)&np.isin(n,indices)
    return (t[take]-start)*96+np.searchsorted(indices,n[take])


def fit():
    lockfile = OUT/"frozen_reader.json"
    if lockfile.exists():
        lock = f.old.read_json(lockfile)
        assert lock["reader"]==f.sha(OUT/"target_reader.npz") and lock["fit_code"]==f.sha(Path(__file__))
        return
    assert not (OUT/"recipient").exists() and not (OUT/"donor").exists()
    mb,target = [pd.read_csv(OUT/n).model_index.to_numpy() for n in ("mbons.csv","targets.csv")]
    anatomy = f.old.read_json(OUT/"anatomy_lock.json")
    assert anatomy["training_manifest"]==f.sha(previous.OUT/"training_manifest.csv")
    assert len(TRAIN)==768 and TRAIN.groupby("pilot").block.nunique().tolist()==[384,384]
    archive = f.old.read_json(previous.OUT/"frozen_readers.json")
    assert archive["files"]["training_manifest.csv"]==anatomy["training_manifest"]
    counts,rows,checks = [],[],[]
    for row in TRAIN.itertuples():
        old = OUT.parent/row.source
        new = path(row.block,f"training_{row.pilot}")
        assert f.sha(old)==row.sha256
        with np.load(old) as original,np.load(new) as regenerated:
            assert str(regenerated["stamp"])==f.sha(OUT/"anatomy_lock.json") and str(original["stamp"])==row.protocol
            assert np.array_equal(original["targets"],mb) and np.array_equal(regenerated["targets"],np.r_[mb,target])
            assert regenerated["seed"].tolist()==original["seed"].tolist()==[row.seed,row.block]
            for odor in "AB":
                for field in ("t","n"):
                    k=f"drive_{odor}_{field}"
                    assert np.array_equal(original[k],regenerated[k])
            matched=0
            for d in f.DURATIONS:
                for odor in "AB":
                    key=f"{d}_{odor}"
                    for field in ("v","g","r"):
                        assert np.array_equal(original[field+"_"+key],regenerated[field+"_"+key][:96])
                    def series(raw):
                        return raw["blank_"+key+"_t"]+d*10,raw["blank_"+key+"_n"]
                    t,n=series(regenerated)
                    expected=codes(*series(original),mb)
                    assert np.array_equal(expected,codes(t,n,mb))
                    matched+=len(expected)
                    windows=[np.bincount(codes(t,n,target,start,stop)%96,minlength=96) for start,stop in ((LEFT,MID),(MID,RIGHT))]
                    counts.append(windows)
                    rows.append(dict(pilot=row.pilot,block=row.block,duration_ms=d,input_odor=odor,
                                     early_spikes=windows[0].sum(),late_spikes=windows[1].sum()))
        checks.append(dict(pilot=row.pilot,block=row.block,seed=row.seed,archive_sha=row.sha256,
                           training_sha=f.sha(new),mbon_spikes=matched,exact=True))
    counts=np.array(counts,dtype=np.int16)
    trials=pd.DataFrame(rows)
    assert counts.shape==(4608,2,96) and trials.groupby(["pilot","duration_ms","input_odor"]).size().eq(384).all()
    y=np.tile(np.where(trials.input_odor=="A",1.,-1.),2)
    x=np.vstack([counts[:,w] for w in range(2)])
    x=x/np.maximum(1,x.sum(axis=1,keepdims=True))
    center=x.mean(axis=0)
    x-=center
    coef=np.linalg.solve(.5*x.T@x+np.eye(96),.5*x.T@y)
    residual=float(abs(.5*x.T@(x@coef-y)+coef).max())
    assert residual<1e-10
    np.savez_compressed(OUT/"target_reader.npz",mean=center,coef=coef,target_indices=target)
    np.savez_compressed(OUT/"training_counts.npz",counts=counts,target_indices=target,windows_ms=[[375,500],[500,625]])
    trials.to_csv(OUT/"training_trials.csv",index=False)
    pd.DataFrame(checks).to_csv(OUT/"training_identity.csv",index=False)
    f.old.freeze(lockfile,dict(reader=f.sha(OUT/"target_reader.npz"),anatomy=f.sha(OUT/"anatomy_lock.json"),
        fit_code=f.sha(Path(__file__)),training_counts=f.sha(OUT/"training_counts.npz"),
        training_identity=f.sha(OUT/"training_identity.csv"),training_trials=f.sha(OUT/"training_trials.csv"),
        presentations=len(trials),natural_blocks=len(checks),training_rows=len(y),row_weight=.5,ridge_alpha=1,
        thresholds=dict(threshold=0,tolerance=1e-10,silence="tie"),normal_equation_error=residual))
    print("Reader frozen; all natural training records matched",len(trials),flush=True)


if __name__=="__main__":
    fit()
