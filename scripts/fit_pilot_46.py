"""Freeze a late target-spike donor ranking trained on paired Pilot 38 interventions."""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pilot_42 import freeze, read_json, save_npz, sha
from analyze_pilot_44 import DURATIONS, direction_hit
from run_pilot_39 import CONDITIONS, WINDOWS
from run_pilot_41 import GRID, TOL


OUT = Path(__file__).resolve().parents[1] / "results" / "pilot_46"
P38, P44 = (OUT.parent / f"pilot_{p}" for p in (38,44))
TRAIN_BLOCKS, FOLD_SEED = 6144, 2027010604


def training_data():
    scores = read_json(P44/"score_check.json")
    assert scores["blocks"]==TRAIN_BLOCKS and scores["trials"]==sha(P44/"trials.csv.gz")
    assert scores["counts"]==sha(P44/"target_counts.npz") and scores["protocol"]==sha(P44/"protocol.json")
    roster = pd.read_csv(P38/"targets.csv")
    with np.load(P44/"target_counts.npz") as z:
        x = z["target_counts"]
        np.testing.assert_array_equal(z["target_indices"], roster.model_index)
        np.testing.assert_array_equal(z["target_root_ids"], roster.root_id)
    keys = ["block","duration_ms","input_odor","condition","test_window"]
    table = pd.read_csv(P44/"trials.csv.gz",usecols=[*keys,"state_odor"])
    order = pd.MultiIndex.from_product([range(1,TRAIN_BLOCKS+1),DURATIONS,list("AB"),CONDITIONS,WINDOWS],names=keys)
    assert pd.MultiIndex.from_frame(table[keys]).equals(order)
    assert x.shape==(len(table),96) and np.issubdtype(x.dtype,np.integer) and np.all(x>=0)
    donors = table.loc[(table.test_window=="late") & table.condition.isin(("donor_same","donor_opposite"))]
    expected_odor = np.where(donors.condition=="donor_same",donors.input_odor,donors.input_odor.map({"A":"B","B":"A"}))
    assert np.array_equal(donors.state_odor,expected_odor)
    a,b = (donors.loc[donors.state_odor==odor] for odor in "AB")
    pairs = ["block","duration_ms","input_odor"]
    assert a[pairs].reset_index(drop=True).equals(b[pairs].reset_index(drop=True))
    assert len(a)==TRAIN_BLOCKS*6
    return x[a.index].astype(np.int32)-x[b.index], a[pairs].reset_index(drop=True), roster


def symmetric_ridge(delta, penalties):
    # Both old and new donor assignments occur equally often. The intercept is fixed at zero.
    canonical = np.asarray(delta,dtype=np.float64)
    design = np.vstack((canonical,-canonical))
    labels = np.repeat([1.,-1.],len(canonical))
    scale = np.sqrt(np.mean(np.square(design),axis=0))
    scale[scale==0] = 1.
    design /= scale
    gram = design.T@design/len(design)
    rhs = design.T@labels/len(design)
    coefficients = np.column_stack([np.linalg.solve(gram+p*np.eye(gram.shape[0]),rhs) for p in penalties])
    return scale, coefficients


def fit():
    spec = read_json(OUT/"protocol.json")
    assert spec["plan"]==sha(OUT/"PLAN.md")
    assert spec["training_pilot"]==38 and spec["training_blocks"]==TRAIN_BLOCKS and spec["training_pairs"]==TRAIN_BLOCKS*6
    assert spec["fold_seed"]==FOLD_SEED and spec["folds"]==6 and spec["difference_tolerance"]==TOL
    np.testing.assert_allclose(spec["penalties"],GRID,rtol=2e-15,atol=0)
    # The protocol locks the input data and weights before the Pilot 34/35 test is scored.
    sources = {key:value for key,value in spec["source_files"].items()
               if key.startswith(("pilot_38/", "pilot_44/"))}
    assert all(sha(OUT.parent/key)==value for key,value in sources.items())
    lock_path = OUT/"training_lock.json"
    if lock_path.exists():
        lock = read_json(lock_path)
        assert lock["protocol"]==sha(OUT/"protocol.json") and lock["fit_code"]==sha(Path(__file__))
        assert lock["reader"]==sha(OUT/"donor_reader.npz")
        assert all(sha(OUT/name)==digest for name,digest in lock["training_files"].items())
        return
    assert not (OUT/"score_check.json").exists() and not (OUT/"trials.csv.gz").exists()
    delta,pairs,roster = training_data()
    block_fold = np.empty(TRAIN_BLOCKS,dtype=np.int8)
    perm = np.random.default_rng(FOLD_SEED).permutation(TRAIN_BLOCKS)
    block_fold[perm] = np.arange(TRAIN_BLOCKS)%6
    assert np.all(np.bincount(block_fold)==TRAIN_BLOCKS//6)
    fold = block_fold[pairs.block.to_numpy()-1]
    manifest = pd.read_csv(P38/"block_manifest.csv")
    assert np.array_equal(manifest.block,np.arange(1,TRAIN_BLOCKS+1))
    manifest[["block","recipient_drive_sha","donor_drive_sha"]].assign(fold=block_fold).to_csv(
        OUT/"training_folds.csv",index=False)
    cv_scores = np.empty((len(delta),len(GRID)))
    for held in range(6):
        held_rows = fold==held
        scale,coef = symmetric_ridge(delta[~held_rows],GRID)
        cv_scores[held_rows] = (delta[held_rows]/scale)@coef
    hits = direction_hit(cv_scores)
    rates = hits.mean(axis=0)
    chosen = int(np.argmax(rates))  # GRID is in descending order.
    cv = pd.DataFrame(dict(penalty=GRID, positive=(hits==1).sum(axis=0), negative=(hits==0).sum(axis=0),
                      tied=(hits==.5).sum(axis=0), rate=rates, chosen=np.arange(len(GRID))==chosen))
    cv.to_csv(OUT/"training_cv.csv",index=False)
    scale,coef = symmetric_ridge(delta,[GRID[chosen]])
    coef = coef[:,0]
    raw = coef/scale
    idx,ids = roster.model_index.to_numpy(),roster.root_id.to_numpy()
    save_npz(OUT/"training_contrasts.npz", dict(delta=delta,target_indices=idx,block=pairs.block.to_numpy(),
             duration_ms=pairs.duration_ms.to_numpy(),input_odor=pairs.input_odor.to_numpy(dtype="U1")))
    save_npz(OUT/"training_scores.npz", dict(fold=fold,penalties=GRID,oof_scores=cv_scores))
    save_npz(OUT/"donor_reader.npz",dict(target_indices=idx,target_root_ids=ids,raw_coef=raw,
             coef=coef,scale=scale,intercept=0.,penalty=GRID[chosen],tolerance=TOL))
    roster[["root_id","model_index","cell_type","side"]].assign(
        contrast_rms=scale,scaled_coef=coef,raw_coef=raw).to_csv(OUT/"donor_weights.csv",index=False)
    names = ("training_folds.csv","training_cv.csv","training_scores.npz","training_contrasts.npz","donor_weights.csv")
    freeze(lock_path,dict(protocol=sha(OUT/"protocol.json"),plan=spec["plan"],fit_code=sha(Path(__file__)),
           reader=sha(OUT/"donor_reader.npz"),training_files={name:sha(OUT/name) for name in names},
           source_files=sources,training_blocks=TRAIN_BLOCKS,training_pairs=len(delta),mirrored_rows=2*len(delta),
           fold_seed=FOLD_SEED,folds=6,penalty=float(GRID[chosen]),oof_rate=float(rates[chosen]),tolerance=TOL,
           intercept=0.,canonical_orientation="physical A donor minus physical B donor",training_window="late"))
    print(f"Frozen reader: penalty {GRID[chosen]:g}, grouped out-of-fold rate {rates[chosen]:.6f}",flush=True)


if __name__=="__main__":
    fit()
