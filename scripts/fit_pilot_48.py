"""Freeze a paired physical-donor decoder on the signed chemical inputs of Pilot 38 targets."""
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from analyze_pilot_42 import freeze, read_json, save_npz, sha
from analyze_pilot_44 import DURATIONS, direction_hit
from fit_pilot_46 import FOLD_SEED, GRID, TOL, TRAIN_BLOCKS, symmetric_ridge
from run_pilot_39 import CONDITIONS, WINDOWS


RESULTS = Path(__file__).resolve().parents[1]/"results"
OUT, P38, P39, P46, P47 = (RESULTS/f"pilot_{p}" for p in (48,38,39,46,47))
KEYS = ["block","duration_ms","input_odor","condition","test_window"]
PAIRS = ["block","duration_ms","input_odor"]


def training_rows():
    training = read_json(P39/"protocol.json")
    original = read_json(P38/"protocol.json")
    recount = read_json(P39/"raw_check.json")
    verified = read_json(P39/"verification.json")
    assert training["materialization"] == original["materialization"] == 783
    assert training["delay_steps"] == original["delay_steps"] == 18
    assert training["windows_steps"] == [[3750,5000],[5000,6250]]
    assert recount["inputs"] == sha(P39/"signed_inputs.npz")
    assert verified["protocol"] == recount["protocol"] == sha(P39/"protocol.json")
    assert verified["independently_rebuilt_vectors"] == recount["mbon_signed_vectors_exact"] == 36*TRAIN_BLOCKS
    assert original["blocks"] == training["blocks"] == TRAIN_BLOCKS
    upstream = training["sources"]
    for name in ("protocol.json","trials.csv.gz","targets.csv","mbons.csv","mbon_to_targets.csv",
                 "block_manifest.csv","arrival_counts.npz"):
        assert sha(P38/name)==upstream[name],name
    table = pd.read_csv(P39/"trials.csv.gz",usecols=[*KEYS,"state_odor"])
    old = pd.read_csv(P38/"trials.csv.gz",usecols=[*KEYS,"state_odor"])
    order = pd.MultiIndex.from_product([range(1,TRAIN_BLOCKS+1),DURATIONS,list("AB"),CONDITIONS,WINDOWS],names=KEYS)
    assert pd.MultiIndex.from_frame(table[KEYS]).equals(order)
    assert table[[*KEYS,"state_odor"]].equals(old[[*KEYS,"state_odor"]])
    donors = table.loc[(table.test_window=="late") & table.condition.isin(("donor_same","donor_opposite"))]
    expected = np.where(donors.condition=="donor_same",donors.input_odor,donors.input_odor.map({"A":"B","B":"A"}))
    assert np.array_equal(donors.state_odor,expected)
    a,b = (donors.loc[donors.state_odor==odor] for odor in "AB")
    pairs = a[PAIRS].reset_index(drop=True)
    assert pairs.equals(b[PAIRS].reset_index(drop=True)) and len(pairs)==6*TRAIN_BLOCKS
    physical = read_json(P47/"training_extraction.json")
    assert physical["physical_donor_drives_verified"]==TRAIN_BLOCKS
    index_file = P47/"training_pairs_index.csv.gz"
    assert sha(index_file)==physical["index"]
    mapped = pd.read_csv(index_file)
    assert mapped.pilot.eq(38).all() and mapped[PAIRS].equals(pairs)
    for odor,rows in (("A",a),("B",b)):
        key = "donor_"+odor+"_trial_row"
        np.testing.assert_array_equal(mapped[key],rows.index)
        pairs[key] = rows.index.to_numpy()

    roster = pd.read_csv(P38/"targets.csv")
    sources = pd.read_csv(P38/"mbons.csv")
    assert len(roster)==len(sources)==96 and roster.model_index.is_unique and roster.root_id.is_unique
    idx = roster.model_index.to_numpy()
    ids = roster.root_id.to_numpy()
    with np.load(P46/"donor_reader.npz") as spike_reader:
        np.testing.assert_array_equal(spike_reader["target_indices"],idx)
        np.testing.assert_array_equal(spike_reader["target_root_ids"],ids)
    with np.load(P39/"signed_inputs.npz") as vectors:
        np.testing.assert_array_equal(vectors["target_indices"],idx)
        unit = float(vectors["mV_per_unit"])
        assert unit==original["lif_params"]["w_syn"] and unit>0
        deltas = []
        for name in ("all_signed","mbon_signed"):
            inputs = vectors[name]
            assert inputs.shape==(len(table),len(roster)) and np.issubdtype(inputs.dtype,np.signedinteger)
            # Keep the integer sign and avoid overflow in the subtraction.
            deltas.append(inputs[a.index].astype(np.int64)-inputs[b.index])
        delta,isolated = deltas
        np.testing.assert_array_equal(delta,isolated)

    # Cross-check source and target IDs and units directly against the signed connection rows.
    edges = pd.read_csv(P38/"mbon_to_targets.csv")
    assert len(edges)==training["selected_mbon_edges"] and edges.from_mbon.all()
    assert not edges.duplicated(["pre","post"]).any()
    pre = pd.Index(sources.model_index).get_indexer(edges.pre)
    post = pd.Index(roster.model_index).get_indexer(edges.post)
    assert pre.min()>=0 and post.min()>=0
    np.testing.assert_array_equal(sources.root_id.to_numpy()[pre],edges.pre_root_id)
    np.testing.assert_array_equal(ids[post],edges.post_root_id)
    np.testing.assert_allclose(edges.signed_synapses*unit,edges.weight_mV,atol=2e-12,rtol=0)
    weights = np.zeros((len(sources),len(roster)),dtype=np.int64)
    weights[pre,post] = edges.signed_synapses
    with np.load(P38/"arrival_counts.npz") as raw:
        np.testing.assert_array_equal(sources.model_index,raw["source_indices"])
        aligned = raw["counts"]
        assert aligned.shape==(len(table),len(sources)) and np.issubdtype(aligned.dtype,np.integer)
        np.testing.assert_array_equal((aligned[a.index].astype(np.int64)-aligned[b.index])@weights,delta)
    return delta,pairs,roster,unit


def fit():
    spec = read_json(OUT/"protocol.json")
    assert spec["plan"]==sha(OUT/"PLAN.md") and spec["difference_tolerance"]==TOL
    assert spec["training_blocks"]==TRAIN_BLOCKS and spec["folds"]==6 and spec["fold_seed"]==FOLD_SEED
    np.testing.assert_allclose(spec["penalties"],GRID,rtol=2e-15,atol=0)
    # Validate training-source anchors only. Held-out trial data are opened by the separate scorer.
    sources = {name:digest for name,digest in spec["source_files"].items()
               if name.startswith(("pilot_38/","pilot_39/","pilot_46/","pilot_47/training_"))}
    assert all(sha(RESULTS/name)==digest for name,digest in sources.items())
    prior_lock = read_json(P46/"training_lock.json")
    folds_sha = prior_lock["training_files"]["training_folds.csv"]
    assert sha(P46/"training_folds.csv")==folds_sha and sha(P46/"donor_reader.npz")==prior_lock["reader"]
    lockfile = OUT/"training_lock.json"
    if lockfile.exists():
        lock = read_json(lockfile)
        assert lock["protocol"]==sha(OUT/"protocol.json") and lock["fit_code"]==sha(Path(__file__))
        assert lock["reader"]==sha(OUT/"input_reader.npz") and lock["fold_source"]==folds_sha
        assert all(sha(OUT/file)==digest for file,digest in lock["training_files"].items())
        return
    assert not (OUT/"trials.csv.gz").exists() and not (OUT/"score_check.json").exists()
    delta,pairs,roster,unit = training_rows()
    copyfile(P46/"training_folds.csv",OUT/"training_folds.csv")
    folds = pd.read_csv(OUT/"training_folds.csv")
    manifest = pd.read_csv(P38/"block_manifest.csv")
    assert folds[["block","recipient_drive_sha","donor_drive_sha"]].equals(manifest[["block","recipient_drive_sha","donor_drive_sha"]])
    np.testing.assert_array_equal(folds.block,np.arange(1,TRAIN_BLOCKS+1))
    fold = folds.fold.to_numpy()[pairs.block.to_numpy()-1]
    assert np.array_equal(np.bincount(fold),np.full(6,len(delta)//6))
    cv_scores = np.empty((len(delta),len(GRID)))
    for part in range(6):
        held = fold==part
        scale,coef = symmetric_ridge(delta[~held],GRID)
        cv_scores[held] = (delta[held]/scale)@coef
    hits = direction_hit(cv_scores)
    rates = hits.mean(axis=0)
    best = int(rates.argmax())
    pd.DataFrame(dict(penalty=GRID,positive=(hits==1).sum(axis=0),negative=(hits==0).sum(axis=0),
                      tied=(hits==.5).sum(axis=0),rate=rates,chosen=np.arange(len(GRID))==best)).to_csv(
                      OUT/"training_cv.csv",index=False)
    scale,coef = symmetric_ridge(delta,[GRID[best]])
    coef = coef[:,0]
    raw = coef/scale
    indices,ids = roster.model_index.to_numpy(),roster.root_id.to_numpy()
    save_npz(OUT/"input_reader.npz",dict(raw_coef=raw,coef=coef,scale=scale,intercept=0.,penalty=GRID[best],
             tolerance=TOL,target_indices=indices,target_root_ids=ids,mV_per_unit=unit))
    save_npz(OUT/"training_contrasts.npz",dict(delta=delta,block=pairs.block.to_numpy(),duration_ms=pairs.duration_ms.to_numpy(),
             input_odor=pairs.input_odor.to_numpy(dtype="U1"),donor_A_trial_row=pairs.donor_A_trial_row.to_numpy(),
             donor_B_trial_row=pairs.donor_B_trial_row.to_numpy(),target_indices=indices,target_root_ids=ids,mV_per_unit=unit))
    save_npz(OUT/"training_scores.npz",dict(fold=fold,penalties=GRID,oof_scores=cv_scores))
    roster[["root_id","model_index","cell_type","side"]].assign(contrast_rms=scale,scaled_coef=coef,raw_coef=raw).to_csv(
        OUT/"input_weights.csv",index=False)
    files = ("training_cv.csv","training_folds.csv","training_scores.npz","training_contrasts.npz","input_weights.csv")
    freeze(lockfile,dict(protocol=sha(OUT/"protocol.json"),plan=spec["plan"],fit_code=sha(Path(__file__)),
           reader=sha(OUT/"input_reader.npz"),training_files={name:sha(OUT/name) for name in files},source_files=sources,
           physical_trial_index=sha(P47/"training_pairs_index.csv.gz"),physical_odor_audit=sha(P47/"training_extraction.json"),
           train_archive=sha(P39/"signed_inputs.npz"),fold_source=folds_sha,spike_reader=prior_lock["reader"],
           training_blocks=TRAIN_BLOCKS,training_pairs=len(delta),mirrored_rows=2*len(delta),fold_seed=FOLD_SEED,
           penalty=float(GRID[best]),oof_rate=float(rates[best]),orientation="physical A donor minus physical B donor",
           window_ms=[500,625],target_count=len(roster),all_minus_mbon_residual_equal_in_pairs=len(delta),
           mbon_contrasts_rebuilt_from_arrivals=len(delta),common_non_mbon_contribution_cancels_exactly=True,
           input_units="signed synapse count summed over incoming spike arrivals",mV_per_unit=unit,intercept=0.))
    print(f"Frozen input reader: penalty {GRID[best]:g}, grouped OOF {rates[best]:.6f}, exact contrasts {len(delta)}",flush=True)


if __name__=="__main__":
    fit()
