"""Fit the Pilot 51 single-donor logistic procedure to absolute target spike counts."""
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

import fit_pilot_51 as baseline
from analyze_pilot_42 import freeze, read_json, save_npz, sha
from analyze_pilot_44 import DURATIONS
from check_pilot_42 import digest_vectors
from extract_pilot_42 import locked
from fit_pilot_46 import FOLD_SEED, GRID, TOL, TRAIN_BLOCKS
from fit_pilot_48 import KEYS, PAIRS, RESULTS
from run_pilot_39 import CONDITIONS, WINDOWS


OUT, P38, P44, P47, P51 = (RESULTS / f"pilot_{p}" for p in (53, 38, 44, 47, 51))


def training_data():
    original = read_json(P38 / "protocol.json")
    recount = read_json(P44 / "raw_audit.json")
    archive = read_json(P44 / "score_check.json")
    physical = read_json(P47 / "training_extraction.json")
    checked = read_json(P44 / "verification.json")
    assert original["materialization"] == 783 and original["blocks"] == TRAIN_BLOCKS
    assert original["windows_steps"][-1] == [5000, 6250] and original["lif_params"]["dt"] == .1
    locked(P44 / "protocol.json", archive["protocol"])
    assert read_json(P44 / "protocol.json")["target_delay_steps"] == 0
    locked(P44 / "raw_audit.json", checked["raw_audit"])
    locked(P44 / "trials.csv.gz", archive["trials"])
    locked(P44 / "target_counts.npz", archive["counts"])
    assert archive["counts"] == physical["original_whole_window_counts"] and archive["trials"] == physical["source_trial_table"]
    assert recount["all_native_target_presentations_exact"] == archive["native_target_times_and_cells_exact"] == 6 * TRAIN_BLOCKS
    assert recount["raw_archive_checksums_validated"] == 4 * TRAIN_BLOCKS
    locked(P38 / "block_manifest.csv", recount["pilot38_manifest"])
    locked(P47 / "training_pairs_index.csv.gz", physical["pairs"])
    columns = [*KEYS, "state_odor"]
    table = pd.read_csv(P44 / "trials.csv.gz", usecols=[*columns, "target_total"])
    native = pd.read_csv(P38 / "trials.csv.gz", usecols=columns)
    assert table[columns].equals(native[columns])
    expected = pd.MultiIndex.from_product(
        [range(1, TRAIN_BLOCKS + 1), DURATIONS, list("AB"), CONDITIONS, WINDOWS], names=KEYS
    )
    assert expected.equals(pd.MultiIndex.from_frame(table[KEYS]))
    donors = table.loc[(table.test_window == "late") & table.condition.isin(("donor_same", "donor_opposite"))].copy()
    donors["archive_row"] = donors.index
    opposite = donors.input_odor.map({"A": "B", "B": "A"})
    np.testing.assert_array_equal(donors.state_odor, np.where(donors.condition == "donor_same", donors.input_odor, opposite))
    pairs = pd.read_csv(P47 / "training_pairs_index.csv.gz")
    assert len(pairs) == 6 * TRAIN_BLOCKS and pairs.pilot.eq(38).all()
    for odor in "AB":
        selected = donors.loc[donors.state_odor == odor]
        assert pairs[PAIRS].equals(selected[PAIRS].reset_index(drop=True))
        np.testing.assert_array_equal(pairs[f"donor_{odor}_trial_row"], selected.archive_row)
    assert donors.groupby(["input_odor", "duration_ms", "state_odor"]).size().eq(TRAIN_BLOCKS).all()
    roster = pd.read_csv(P38 / "targets.csv")
    assert len(roster) == 96 and roster.model_index.is_unique and roster.root_id.is_unique
    with np.load(P44 / "target_counts.npz") as stored:
        np.testing.assert_array_equal(stored["target_indices"], roster.model_index)
        np.testing.assert_array_equal(stored["target_root_ids"], roster.root_id)
        raw = stored["target_counts"]
    assert raw.shape == (len(native), len(roster)) and np.issubdtype(raw.dtype, np.integer) and np.all(raw >= 0)
    assert digest_vectors(raw) == recount["target_counts_sha"]
    np.testing.assert_array_equal(raw.sum(axis=1), table.target_total)
    return raw[donors.index], donors.reset_index(drop=True), roster


def train_folds(x, y, fold):
    logits = np.empty((len(y), len(GRID)))
    centers, scales, params, opt = [], [], [], []
    for part in range(6):
        held = fold == part
        design, center, scale = baseline.standardize(x[~held])
        held_x = (x[held] - center) / scale
        centers.append(center)
        scales.append(scale)
        start = None
        fits = []
        for j, penalty in enumerate(GRID):
            coef, info = baseline.logistic_fit(design, y[~held], penalty, start)
            start = coef
            fits.append(coef)
            logits[held, j] = held_x @ coef[:-1] + coef[-1]
            opt.append(dict(fit=f"fold_{part}", penalty=penalty, rows=len(design), **info))
        params.append(np.stack(fits))
        print(f"Completed grouped fold {part + 1}/6", flush=True)
    assert np.isfinite(logits).all()
    save_npz(OUT / "training_scores.npz", dict(fold=fold, penalties=GRID, oof_logits=logits,
             fold_centers=np.stack(centers), fold_scales=np.stack(scales), fold_coef_and_intercept=np.stack(params)))
    tied = np.abs(logits) <= TOL
    correct_a = (logits[y] > TOL).sum(axis=0)
    correct_b = (logits[~y] < -TOL).sum(axis=0)
    ties_a, ties_b = tied[y].sum(axis=0), tied[~y].sum(axis=0)
    retain_a = (correct_a + .5 * ties_a) / y.sum()
    retain_b = (correct_b + .5 * ties_b) / (~y).sum()
    balanced = (retain_a + retain_b) / 2
    # Equal class sizes make integer half-hit totals exact. GRID is strongest first.
    assert y.sum() == (~y).sum() and np.all(np.diff(GRID) < 0)
    best = (2 * (correct_a + correct_b) + ties_a + ties_b).argmax()
    assert best == balanced.argmax()
    pd.DataFrame(dict(penalty=GRID, retain_A=retain_a, retain_B=retain_b, balanced=balanced,
                      correct_A=correct_a, correct_B=correct_b, tied_A=ties_a, tied_B=ties_b,
                      chosen=np.arange(len(GRID)) == best)).to_csv(OUT / "training_cv.csv", index=False)
    return float(GRID[best]), float(balanced[best]), opt


def fit():
    spec = read_json(OUT / "protocol.json")
    locked(OUT / "PLAN.md", spec["plan"])
    assert spec["fold_seed"] == FOLD_SEED and spec["folds"] == 6
    assert spec["training_blocks"] == TRAIN_BLOCKS and spec["training_presentations"] == 12 * TRAIN_BLOCKS
    assert spec["threshold_tolerance"] == TOL and spec["logit_cutoff"] == 0 and spec["probability_cutoff"] == .5
    np.testing.assert_allclose(spec["penalties"], GRID, atol=0, rtol=2e-15)
    prefixes = ("pilot_38/", "pilot_44/", "pilot_47/training_", "pilot_51/training_")
    training_sources = {name: digest for name, digest in spec["source_files"].items() if name.startswith(prefixes)}
    for name, digest in training_sources.items():
        locked(RESULTS / name, digest)
    previous = read_json(P51 / "training_lock.json")
    locked(Path(baseline.__file__), previous["fit_code"])
    fold_sha = previous["training_files"]["training_folds.csv"]
    locked(P51 / "training_folds.csv", fold_sha)
    lock_path = OUT / "training_lock.json"
    if lock_path.exists():
        old = read_json(lock_path)
        locked(OUT / "protocol.json", old["protocol"])
        locked(OUT / "logistic_reader.npz", old["reader"])
        locked(Path(__file__), old["fit_code"])
        assert old["baseline_fit_code"] == previous["fit_code"] and old["fold_source"] == fold_sha
        for name, digest in old["training_files"].items():
            locked(OUT / name, digest)
        return
    assert not (OUT / "score_check.json").exists() and not (OUT / "presentations.csv.gz").exists()
    x, states, roster = training_data()
    copyfile(P51 / "training_folds.csv", OUT / "training_folds.csv")
    groups = pd.read_csv(OUT / "training_folds.csv")
    manifest = pd.read_csv(P38 / "block_manifest.csv")
    cols = ["block", "recipient_drive_sha", "donor_drive_sha"]
    assert groups[cols].equals(manifest[cols]) and np.array_equal(groups.block, np.arange(1, TRAIN_BLOCKS + 1))
    fold = groups.fold.to_numpy()[states.block.to_numpy() - 1]
    y = states.state_odor.eq("A").to_numpy()
    counts = pd.crosstab(fold, y)
    assert counts.shape == (6, 2) and np.all(counts.to_numpy() == TRAIN_BLOCKS)
    penalty, accuracy, opt = train_folds(x, y, fold)
    design, center, scale = baseline.standardize(x)
    coef, info = baseline.logistic_fit(design, y, penalty)
    opt.append(dict(fit="full", penalty=penalty, rows=len(design), **info))
    slope, bias = coef[:-1], coef[-1]
    raw = slope / scale
    offset = bias - center @ raw
    np.testing.assert_allclose(design @ coef, x @ raw + offset, rtol=2e-10, atol=2e-10)
    indices, ids = roster.model_index.to_numpy(), roster.root_id.to_numpy()
    save_npz(OUT / "logistic_reader.npz", dict(center=center, scale=scale, coef=slope, intercept=bias,
             raw_coef=raw, raw_intercept=offset, tolerance=TOL, penalty=penalty, target_indices=indices, target_root_ids=ids))
    save_npz(OUT / "training_features.npz", dict(target_counts=x, donor_A=y.astype(np.int8),
             archive_row=states.archive_row.to_numpy(), block=states.block.to_numpy(), duration_ms=states.duration_ms.to_numpy(),
             input_odor=states.input_odor.to_numpy(dtype="U1"), condition=states.condition.to_numpy(dtype="U15"),
             fold=fold, target_indices=indices, target_root_ids=ids))
    pd.DataFrame(opt).to_csv(OUT / "optimization.csv", index=False)
    roster[["root_id", "model_index", "cell_type", "side"]].assign(feature_mean=center, feature_sd=scale,
             scaled_coef=slope, raw_coef=raw).to_csv(OUT / "logistic_weights.csv", index=False)
    outputs = ("training_folds.csv", "training_features.npz", "training_scores.npz", "training_cv.csv",
               "optimization.csv", "logistic_weights.csv")
    freeze(lock_path, dict(protocol=sha(OUT / "protocol.json"), plan=spec["plan"], fit_code=sha(Path(__file__)),
           baseline_fit_code=previous["fit_code"], source_files=training_sources, reader=sha(OUT / "logistic_reader.npz"),
           training_files={name: sha(OUT / name) for name in outputs}, fold_source=fold_sha,
           training_blocks=TRAIN_BLOCKS, training_states=len(y), donor_A=int(y.sum()), donor_B=int((~y).sum()),
           penalty=penalty, oof_balanced=accuracy, logit_threshold=0., logit_tolerance=TOL, positive_class="physical donor A",
           intercept_penalized=False, max_abs_gradient=max(q["max_abs_gradient"] for q in opt),
           gradient_tolerance=baseline.GRADIENT_TOL, optimizer=previous["optimizer"], feature_digest=digest_vectors(x),
           feature_units="emitted spikes per target in [500,625) ms; zero delay", training_count_archive=sha(P44 / "target_counts.npz"),
           physical_donor_map=sha(P47 / "training_pairs_index.csv.gz"), raw_audit=sha(P44 / "raw_audit.json")))
    print(f"Frozen target reader: penalty {penalty:g}, OOF balanced accuracy {accuracy:.6f}", flush=True)


if __name__ == "__main__":
    fit()
