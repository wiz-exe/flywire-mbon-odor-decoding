"""Fit a physical donor-odor ranking to raw, delay-aligned Pilot 38 MBON event counts."""
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from analyze_pilot_42 import freeze, read_json, save_npz, sha
from analyze_pilot_44 import DURATIONS, direction_hit
from check_pilot_42 import digest_vectors
from fit_pilot_46 import FOLD_SEED, GRID, TOL, TRAIN_BLOCKS, symmetric_ridge
from fit_pilot_48 import KEYS, PAIRS, RESULTS
from run_pilot_39 import CONDITIONS, WINDOWS


OUT,P38,P47,P48 = (RESULTS/f"pilot_{p}" for p in (49,38,47,48))


def training_rows():
    model = read_json(P38/"protocol.json")
    raw = read_json(P38/"raw_check.json")
    audit = read_json(P38/"verification.json")
    prior = read_json(P48/"training_lock.json")
    raw_pairs = read_json(P48/"training_raw_audit.json")["38"]
    assert model["materialization"]==783 and model["blocks"]==TRAIN_BLOCKS
    assert model["delay_steps"]==18 and model["lif_params"]["dt"]==.1
    assert model["windows_steps"][1]==[5000,6250] and model["lif_params"]["t_dly"]==1.8
    assert raw["protocol"]==sha(P38/"protocol.json") and raw["arrival_archive"]==sha(P38/"arrival_counts.npz")
    assert raw["aligned_vectors"]==audit["arrival_boundary_vectors_exact"]==TRAIN_BLOCKS*36
    assert raw_pairs["checksum_verified_transfer_files"]==TRAIN_BLOCKS
    assert raw_pairs["pairs"]==TRAIN_BLOCKS*6 and raw_pairs["all_late_pairs_exact_in_integer_units"]
    for name in ("mbons.csv","targets.csv","mbon_to_targets.csv"):
        assert model["controls"][name]==sha(P38/name)

    table = pd.read_csv(P38/"trials.csv.gz",usecols=[*KEYS,"state_odor","source_total"])
    full_order = pd.MultiIndex.from_product([range(1,TRAIN_BLOCKS+1),DURATIONS,list("AB"),CONDITIONS,WINDOWS],names=KEYS)
    assert pd.MultiIndex.from_frame(table[KEYS]).equals(full_order)
    donors = table.loc[(table.test_window=="late") & table.condition.isin(("donor_same","donor_opposite"))]
    assert np.array_equal(donors.state_odor,np.where(donors.condition=="donor_same",
                          donors.input_odor,donors.input_odor.map({"A":"B","B":"A"})))
    a,b = (donors.loc[donors.state_odor==odor] for odor in "AB")
    pairs = a[PAIRS].reset_index(drop=True)
    assert pairs.equals(b[PAIRS].reset_index(drop=True)) and len(pairs)==TRAIN_BLOCKS*6
    assert prior["physical_trial_index"]==sha(P47/"training_pairs_index.csv.gz")
    physical = pd.read_csv(P47/"training_pairs_index.csv.gz")
    assert physical.pilot.eq(38).all() and physical[PAIRS].equals(pairs)
    roster = pd.read_csv(P38/"mbons.csv")
    assert len(roster)==96 and roster.model_index.is_unique and roster.root_id.is_unique
    with np.load(P38/"arrival_counts.npz") as data:
        np.testing.assert_array_equal(roster.model_index,data["source_indices"])
        counts = data["counts"]
        assert counts.shape==(len(table),len(roster)) and np.issubdtype(counts.dtype,np.integer) and np.all(counts>=0)
        np.testing.assert_array_equal(counts.sum(axis=1),table.source_total)
    for odor,rows in (("A",a),("B",b)):
        key = "donor_"+odor+"_trial_row"
        np.testing.assert_array_equal(physical[key],rows.index)
        pairs[key] = rows.index.to_numpy()
        assert digest_vectors(counts[rows.index])==raw_pairs["source_"+odor]
    # Keep raw event counts on their common cell scale; normalization by total firing would change the estimand.
    delta = counts[a.index].astype(np.int32)-counts[b.index]
    target = pd.read_csv(P38/"targets.csv")
    edges = pd.read_csv(P38/"mbon_to_targets.csv")
    assert not edges.duplicated(["pre","post"]).any() and len(edges)==1929 and edges.from_mbon.all()
    src = pd.Index(roster.model_index).get_indexer(edges.pre)
    dst = pd.Index(target.model_index).get_indexer(edges.post)
    assert np.all(src>=0) and np.all(dst>=0)
    np.testing.assert_array_equal(roster.root_id.to_numpy()[src],edges.pre_root_id)
    np.testing.assert_array_equal(target.root_id.to_numpy()[dst],edges.post_root_id)
    weights = np.zeros((len(roster),len(target)),np.int64)
    weights[src,dst] = edges.signed_synapses
    assert prior["training_files"]["training_contrasts.npz"]==sha(P48/"training_contrasts.npz")
    with np.load(P48/"training_contrasts.npz") as archive:
        for key in (*PAIRS,"donor_A_trial_row","donor_B_trial_row"):
            np.testing.assert_array_equal(archive[key],pairs[key])
        np.testing.assert_array_equal(archive["target_indices"],target.model_index)
        np.testing.assert_array_equal(archive["target_root_ids"],target.root_id)
        np.testing.assert_array_equal(delta@weights,archive["delta"])
    return delta,pairs,roster


def fit():
    spec = read_json(OUT/"protocol.json")
    assert spec["plan"]==sha(OUT/"PLAN.md") and spec["difference_tolerance"]==TOL
    assert spec["training_blocks"]==TRAIN_BLOCKS and spec["fold_seed"]==FOLD_SEED and spec["folds"]==6
    np.testing.assert_allclose(spec["penalties"],GRID,atol=0,rtol=2e-15)
    # Check only training inputs; Pilot 36 test records are read by the separate scoring stage.
    files = {path:digest for path,digest in spec["source_files"].items()
             if path.startswith(("pilot_38/","pilot_48/training_","pilot_48/input_reader","pilot_47/training_"))}
    assert all(sha(RESULTS/path)==digest for path,digest in files.items())
    original = read_json(P48/"training_lock.json")
    fold_sha = original["training_files"]["training_folds.csv"]
    assert sha(P48/"training_folds.csv")==fold_sha and sha(P48/"input_reader.npz")==original["reader"]
    lockfile = OUT/"training_lock.json"
    if lockfile.exists():
        lock = read_json(lockfile)
        assert lock["protocol"]==sha(OUT/"protocol.json") and lock["fit_code"]==sha(Path(__file__))
        assert lock["reader"]==sha(OUT/"source_reader.npz") and lock["fold_source"]==fold_sha
        assert all(sha(OUT/name)==digest for name,digest in lock["training_files"].items())
        return
    assert not (OUT/"trials.csv.gz").exists() and not (OUT/"score_check.json").exists()
    delta,pairs,roster = training_rows()
    copyfile(P48/"training_folds.csv",OUT/"training_folds.csv")
    folds = pd.read_csv(OUT/"training_folds.csv")
    manifest = pd.read_csv(P38/"block_manifest.csv")
    columns = ["block","recipient_drive_sha","donor_drive_sha"]
    assert folds[columns].equals(manifest[columns])
    np.testing.assert_array_equal(folds.block,np.arange(1,TRAIN_BLOCKS+1))
    fold = folds.fold.to_numpy()[pairs.block.to_numpy()-1]
    split = np.bincount(fold)
    assert np.array_equal(split,np.full(6,len(delta)//6))
    cv_scores = np.empty((len(delta),len(GRID)))
    for group in range(6):
        held = fold==group
        scale,coef = symmetric_ridge(delta[~held],GRID)
        cv_scores[held] = (delta[held]/scale)@coef
    hits = direction_hit(cv_scores)
    rates = hits.mean(axis=0)
    best = int(rates.argmax())
    cv = pd.DataFrame(dict(penalty=GRID,positive=(hits==1).sum(axis=0),negative=(hits==0).sum(axis=0),
                      tied=(hits==.5).sum(axis=0),rate=rates,chosen=np.arange(len(GRID))==best))
    cv.to_csv(OUT/"training_cv.csv",index=False)
    scale,coef = symmetric_ridge(delta,[GRID[best]])
    coef = coef[:,0]
    raw = coef/scale
    indices,ids = roster.model_index.to_numpy(),roster.root_id.to_numpy()
    save_npz(OUT/"source_reader.npz",dict(raw_coef=raw,coef=coef,scale=scale,intercept=0.,penalty=GRID[best],
             tolerance=TOL,source_indices=indices,source_root_ids=ids))
    save_npz(OUT/"training_contrasts.npz",dict(delta=delta,source_indices=indices,source_root_ids=ids,
             block=pairs.block.to_numpy(),duration_ms=pairs.duration_ms.to_numpy(),input_odor=pairs.input_odor.to_numpy(dtype="U1"),
             donor_A_trial_row=pairs.donor_A_trial_row.to_numpy(),donor_B_trial_row=pairs.donor_B_trial_row.to_numpy()))
    save_npz(OUT/"training_scores.npz",dict(fold=fold,penalties=GRID,oof_scores=cv_scores))
    roster[["root_id","model_index","cell_type","side"]].assign(contrast_rms=scale,scaled_coef=coef,raw_coef=raw).to_csv(
        OUT/"source_weights.csv",index=False)
    names = ("training_cv.csv","training_folds.csv","training_scores.npz","training_contrasts.npz","source_weights.csv")
    freeze(lockfile,dict(protocol=sha(OUT/"protocol.json"),plan=spec["plan"],fit_code=sha(Path(__file__)),
           reader=sha(OUT/"source_reader.npz"),training_files={name:sha(OUT/name) for name in names},source_files=files,
           fold_source=fold_sha,input_reader=original["reader"],training_archive=sha(P38/"arrival_counts.npz"),
           raw_count_audit=sha(P48/"training_raw_audit.json"),physical_odor_index=original["physical_trial_index"],
           training_blocks=TRAIN_BLOCKS,training_pairs=len(pairs),mirrored_rows=2*len(pairs),fold_seed=FOLD_SEED,
           penalty=float(GRID[best]),oof_rate=float(rates[best]),orientation="physical donor A minus donor B",
           source_units="unnormalized counts of MBON spike arrivals",delay_steps=18,window_ms=[500,625],
           previous_chemical_training_contrasts_exact=len(pairs),intercept=0.))
    print(f"Frozen raw source reader: penalty {GRID[best]:g}, OOF rate {rates[best]:.6f}, verified pairs {len(pairs)}",flush=True)


if __name__=="__main__":
    fit()
