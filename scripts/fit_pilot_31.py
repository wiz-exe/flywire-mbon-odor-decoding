"""Fit both temporal readers on identical, checksum-verified natural presentations."""
from pathlib import Path
from shutil import copyfile
import numpy as np
import pandas as pd
import run_pilot_30 as parent

OUT = parent.OUT.parent/"pilot_31"
f = parent.f
WINDOWS = {"early":(3750,5000),"late":(5000,6250)}
WEIGHTS = {"early":"early_weights.npz","late":"weights.npz"}


def fit():
    lock = OUT/"frozen_readers.json"
    if lock.exists():
        info = f.old.read_json(lock)
        assert info["fit_code"]==f.sha(Path(__file__)) and info["plan"]==f.sha(OUT/"PLAN.md")
        for name,digest in info["files"].items():
            assert f.sha(OUT/name)==digest
        return info
    assert not any((OUT/r).exists() for r in ("recipient","donor"))
    prior = parent.OUT
    p30 = f.old.read_json(prior/"frozen_reader.json")
    for name in ("training_manifest.csv","training_trials.csv","training_counts.npz","targets.csv","weights.npz"):
        assert f.sha(prior/name)==p30["files"][name]
    for name in ("training_manifest.csv","targets.csv"):
        copyfile(prior/name,OUT/name)
    target = pd.read_csv(OUT/"targets.csv").model_index.to_numpy()
    lookup = np.full(f.old.read_json(parent.p29.anatomy/"anatomy.json")["network_cells"],-1,np.int32)
    lookup[target] = np.arange(96)
    manifest = pd.read_csv(OUT/"training_manifest.csv")
    assert manifest.groupby("pilot").block.agg(list).to_dict()=={i:list(range(1,385)) for i in (27,28)}
    rows,counts = [],{w:[] for w in WINDOWS}
    for entry in manifest.itertuples():
        folder = "raw" if entry.pilot==27 else "recipient"
        base = OUT.parent/f"pilot_{entry.pilot}"
        src = base/folder/f"block_{entry.block:03}.npz"
        assert src==OUT.parent/entry.source and f.sha(src)==entry.sha256
        assert entry.protocol==f.sha(base/"protocol.json") and entry.seed==f.old.read_json(base/"protocol.json")["seed"]
        with np.load(src) as z:
            assert z["seed"].tolist()==[entry.seed,entry.block] and str(z["stamp"])==entry.protocol
            assert np.array_equal(z["targets"],target)
            raw = {k:z[k] for k in z.files if k.startswith(("blank_","ref_"))}
        for d,odor,t,n in parent.native.p.parent.trials(raw):
            rows.append((entry.pilot,entry.block,d,odor))
            for w,(start,stop) in WINDOWS.items():
                lo,hi = np.searchsorted(t,[start,stop])
                cells = lookup[n[lo:hi]]
                counts[w].append(np.bincount(cells[cells>=0],minlength=96))
    keys = ["pilot","block","duration_ms","input_odor"]
    trials = pd.DataFrame(rows,columns=keys)
    historical = pd.read_csv(prior/"training_trials.csv")
    assert trials.equals(historical[keys]) and len(trials)==4608
    y = np.where(trials.input_odor=="A",1.,-1.)
    errors = {}
    for w in WINDOWS:
        c = counts[w] = np.array(counts[w],np.int16)
        x = c/np.maximum(1,c.sum(axis=1,keepdims=True))
        mean = x.mean(axis=0)
        centered = x-mean
        coef = np.linalg.solve(centered.T@centered+np.eye(96),centered.T@y)
        errors[w] = float(np.max(abs(centered.T@(centered@coef-y)+coef)))
        assert errors[w]<1e-9
        if w=="late":
            with np.load(prior/"training_counts.npz") as reference,np.load(prior/"weights.npz") as model:
                assert np.array_equal(reference["counts"],c) and np.array_equal(reference["target_indices"],target)
                assert np.array_equal(mean,model["MBON_mean"]) and np.allclose(coef,model["MBON_coef"],rtol=0,atol=1e-13)
                late_error = float(np.max(abs(coef-model["MBON_coef"])))
        trials[w+"_spikes"] = c.sum(axis=1)
        np.savez_compressed(OUT/WEIGHTS[w],MBON_mean=mean,MBON_coef=coef,target_indices=target)
    trials.to_csv(OUT/"training_trials.csv",index=False)
    np.savez_compressed(OUT/"training_counts.npz",**counts,target_indices=target)
    files = ["training_manifest.csv","training_trials.csv","training_counts.npz","targets.csv",*WEIGHTS.values()]
    info = dict(plan=f.sha(OUT/"PLAN.md"),fit_code=f.sha(Path(__file__)),blocks=len(manifest),presentations=len(trials),
                windows_ms={w:[a/10,b/10] for w,(a,b) in WINDOWS.items()},ridge=1,tolerance=1e-10,
                normal_equation_errors=errors,late_max_coef_error_vs_pilot30=late_error,
                pilot30_lock=f.sha(prior/"frozen_reader.json"),files={n:f.sha(OUT/n) for n in files})
    f.old.freeze(lock,info)
    print("Both readers frozen;",len(trials),"paired training presentations; late coefficient error",late_error,flush=True)
    return info


if __name__=="__main__":
    fit()
