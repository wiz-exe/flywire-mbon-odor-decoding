"""Train the time-resolved donor reader on the frozen Pilot 46 training blocks and folds."""
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from analyze_pilot_42 import freeze, read_json, save_npz, sha
from analyze_pilot_44 import DURATIONS, direction_hit
from fit_pilot_46 import GRID, TOL


OUT = Path(__file__).resolve().parents[1] / "results" / "pilot_47"
P46 = OUT.parent / "pilot_46"
N, BINS, WIDTH = 6144, 5, 96
EDGES = np.arange(500,626,25)


def load_bins(stage):
    provenance = read_json(OUT/f"{stage}_extraction.json")
    assert provenance["plan"] == sha(OUT/"PLAN.md") and provenance["protocol"] == sha(OUT/"protocol.json")
    assert provenance["bins"] == sha(OUT/f"{stage}_bins.npz")
    assert provenance["index"] == sha(OUT/f"{stage}_pairs_index.csv.gz")
    with np.load(OUT/f"{stage}_bins.npz") as z:
        np.testing.assert_array_equal(z["block"],np.arange(1,N+1))
        np.testing.assert_array_equal(z["duration_ms"],DURATIONS)
        np.testing.assert_array_equal(z["input_odor"],list("AB"))
        np.testing.assert_array_equal(z["bin_edges_ms"],EDGES)
        delta = z["differences"]
        idx, ids = z["target_indices"],z["target_root_ids"]
    assert delta.shape==(N,3,2,BINS,WIDTH) and np.issubdtype(delta.dtype,np.signedinteger)
    pairs = pd.read_csv(OUT/f"{stage}_pairs_index.csv.gz")
    keys = ["block","duration_ms","input_odor"]
    order = pd.MultiIndex.from_product([range(1,N+1),DURATIONS,list("AB")],names=keys)
    assert pd.MultiIndex.from_frame(pairs[keys]).equals(order)
    return delta.reshape(-1,BINS,WIDTH),idx,ids,pairs


def ridge_from_groups(grams, sums, sizes, penalties):
    # The two mirrored observations (d,+1), (-d,-1) have identical Gram and RHS contributions.
    # Only included folds contribute to the RMS scales and the normal equations.
    normal = grams.sum(axis=0)/sizes.sum()
    scale = np.sqrt(normal.diagonal()).copy()
    scale[scale==0] = 1.
    normal /= np.outer(scale,scale)
    rhs = sums.sum(axis=0)/sizes.sum()/scale
    eye = np.eye(len(scale))
    coef = np.column_stack([np.linalg.solve(normal+penalty*eye,rhs) for penalty in penalties])
    return scale,coef


def fit():
    spec = read_json(OUT/"protocol.json")
    assert spec["plan"]==sha(OUT/"PLAN.md") and spec["difference_tolerance"]==TOL
    assert spec["training_pilot"]==38 and spec["training_blocks"]==N and spec["folds"]==6
    np.testing.assert_array_equal(np.asarray(spec["bin_edges_steps"])*spec["dt_ms"],EDGES)
    np.testing.assert_allclose(spec["penalties"],GRID,rtol=2e-15,atol=0)
    prior_lock = read_json(P46/"training_lock.json")
    assert prior_lock["training_files"]["training_folds.csv"] == sha(P46/"training_folds.csv")
    assert prior_lock["training_files"]["training_contrasts.npz"] == sha(P46/"training_contrasts.npz")
    assert prior_lock["reader"] == sha(P46/"donor_reader.npz")
    lock_path = OUT/"training_lock.json"
    if lock_path.exists():
        lock = read_json(lock_path)
        assert lock["protocol"]==sha(OUT/"protocol.json") and lock["fit_code"]==sha(Path(__file__))
        assert lock["training_extraction"]==sha(OUT/"training_extraction.json")
        assert lock["reader"]==sha(OUT/"temporal_reader.npz") and lock["total_reader"]==prior_lock["reader"]
        assert all(sha(OUT/name)==value for name,value in lock["training_files"].items())
        return
    assert not (OUT/"test_bins.npz").exists() and not (OUT/"test_extraction.json").exists()
    delta,idx,ids,pairs = load_bins("training")
    with np.load(P46/"training_contrasts.npz") as total:
        np.testing.assert_array_equal(delta.sum(axis=1),total["delta"])
        for key in ("block","duration_ms","input_odor"):
            np.testing.assert_array_equal(total[key],pairs[key])
    with np.load(P46/"donor_reader.npz") as total:
        np.testing.assert_array_equal(total["target_indices"],idx)
        np.testing.assert_array_equal(total["target_root_ids"],ids)
    copyfile(P46/"training_folds.csv",OUT/"training_folds.csv")
    folds = pd.read_csv(OUT/"training_folds.csv")
    np.testing.assert_array_equal(folds.block,np.arange(1,N+1))
    fold = folds.fold.to_numpy()[pairs.block.to_numpy()-1]
    x = delta.reshape(len(pairs),BINS*WIDTH)
    sizes = np.bincount(fold)
    assert np.array_equal(sizes,np.full(6,len(x)//6))
    sums = np.empty((6,x.shape[1]))
    grams = np.empty((6,x.shape[1],x.shape[1]))
    for part in range(6):
        data = x[fold==part].astype(np.float64)
        sums[part],grams[part] = data.sum(axis=0),data.T@data
    cv_scores = np.empty((len(x),len(GRID)))
    for part in range(6):
        training = np.arange(6)!=part
        scale,coef = ridge_from_groups(grams[training],sums[training],sizes[training],GRID)
        cv_scores[fold==part] = x[fold==part]@(coef/scale[:,None])
    hits = direction_hit(cv_scores)
    rates = hits.mean(axis=0)
    chosen = int(rates.argmax())
    cv = pd.DataFrame(dict(penalty=GRID,positive=(hits==1).sum(axis=0),negative=(hits==0).sum(axis=0),
                      tied=(hits==.5).sum(axis=0),rate=rates,chosen=np.arange(len(GRID))==chosen))
    cv.to_csv(OUT/"training_cv.csv",index=False)
    scale,coef = ridge_from_groups(grams,sums,sizes,[GRID[chosen]])
    coef = coef[:,0]
    raw = coef/scale
    save_npz(OUT/"training_scores.npz",dict(fold=fold,penalties=GRID,oof_scores=cv_scores))
    save_npz(OUT/"temporal_reader.npz",dict(raw_coef=raw,coef=coef,scale=scale,intercept=0.,target_indices=idx,
             target_root_ids=ids,bin_edges_ms=EDGES,penalty=GRID[chosen],tolerance=TOL))
    pd.DataFrame(dict(bin_start_ms=np.repeat(EDGES[:-1],WIDTH),bin_end_ms=np.repeat(EDGES[1:],WIDTH),
                 root_id=np.tile(ids,BINS),model_index=np.tile(idx,BINS),contrast_rms=scale,
                 scaled_coef=coef,raw_coef=raw)).to_csv(OUT/"temporal_weights.csv",index=False)
    files = ["training_folds.csv","training_scores.npz","training_cv.csv","temporal_weights.csv"]
    freeze(lock_path,dict(protocol=sha(OUT/"protocol.json"),plan=spec["plan"],fit_code=sha(Path(__file__)),
           reader=sha(OUT/"temporal_reader.npz"),total_reader=prior_lock["reader"],training_files={f:sha(OUT/f) for f in files},
           training_extraction=sha(OUT/"training_extraction.json"),fold_source=prior_lock["training_files"]["training_folds.csv"],
           pairs=len(pairs),mirrored_rows=2*len(pairs),penalty=float(GRID[chosen]),oof_rate=float(rates[chosen]),
           orientation="physical donor A minus physical donor B",feature_order="time bin, then target roster index"))
    print(f"Temporal reader frozen: penalty {GRID[chosen]:g}, OOF rate {rates[chosen]:.6f}",flush=True)


if __name__=="__main__":
    fit()
