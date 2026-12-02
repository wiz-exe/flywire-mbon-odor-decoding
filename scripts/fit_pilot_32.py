"""Fit one fixed reader on half-weighted early and late natural MBON counts."""
from pathlib import Path
from shutil import copyfile
import numpy as np
import pandas as pd
import run_pilot_31 as parent
from fit_pilot_31 import WINDOWS

OUT = parent.OUT.parent/"pilot_32"
f = parent.f
WEIGHTS = {"early":"early_weights.npz","late":"weights.npz","pooled":"pooled_weights.npz"}


def fit():
    lock = OUT/"frozen_readers.json"
    if lock.exists():
        info = f.old.read_json(lock)
        assert info["plan"]==f.sha(OUT/"PLAN.md") and info["fit_code"]==f.sha(Path(__file__))
        for name,digest in info["files"].items():
            assert f.sha(OUT/name)==digest
        return info
    assert not any((OUT/role).exists() for role in ("recipient","donor"))
    prior = parent.OUT
    history = f.old.read_json(prior/"frozen_readers.json")
    names = ["targets.csv","training_manifest.csv","training_trials.csv","training_counts.npz",WEIGHTS["early"],WEIGHTS["late"]]
    for name in names:
        assert f.sha(prior/name)==history["files"][name]
        copyfile(prior/name,OUT/name)
    trials = pd.read_csv(OUT/"training_trials.csv")
    y = np.where(trials.input_odor=="A",1.,-1.)
    assert len(y)==4608 and set(trials.input_odor)=={"A","B"}
    assert trials.groupby(["pilot","duration_ms","input_odor"]).size().eq(384).all()
    with np.load(OUT/"training_counts.npz") as z:
        targets = z["target_indices"]
        assert len(targets)==96 and np.array_equal(targets,pd.read_csv(OUT/"targets.csv").model_index)
        matrices = []
        for w in WINDOWS:
            c = z[w]
            assert c.shape==(4608,96) and np.array_equal(c.sum(axis=1),trials[w+"_spikes"])
            matrices.append(c/np.maximum(1,c.sum(axis=1,keepdims=True)))
    x = np.vstack(matrices)
    labels = np.tile(y,2)
    mean = x.mean(axis=0)
    centered = x-mean
    coef = np.linalg.solve(.5*(centered.T@centered)+np.eye(96),.5*(centered.T@labels))
    residual = float(max(abs(.5*centered.T@(centered@coef-labels)+coef)))
    assert residual<1e-10
    np.savez_compressed(OUT/WEIGHTS["pooled"],MBON_coef=coef,MBON_mean=mean,target_indices=targets)
    files = [*names,WEIGHTS["pooled"]]
    info = dict(plan=f.sha(OUT/"PLAN.md"),fit_code=f.sha(Path(__file__)),pilot31_lock=f.sha(prior/"frozen_readers.json"),
                windows_ms=history["windows_ms"],blocks=768,presentations=len(y),training_rows=len(labels),
                row_weight=.5,total_weight=len(y),ridge=1,threshold=0,tie_tolerance=1e-10,
                normal_equation_error=residual,files={n:f.sha(OUT/n) for n in files})
    f.old.freeze(lock,info)
    print("Frozen time-blind reader, training presentations:",len(y),flush=True)
    return info


if __name__=="__main__":
    fit()
