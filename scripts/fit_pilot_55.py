"""Freeze a single-presentation logistic reader for five successive target-spike bins."""
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

import fit_pilot_51 as baseline
from analyze_pilot_42 import freeze, read_json, save_npz, sha
from extract_pilot_42 import locked
from fit_pilot_46 import GRID, TOL


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT, P38, P53 = (RESULTS / f"pilot_{n}" for n in (55, 38, 53))
PROTOCOL = "a876fc550753c3843eb15b4515d8e32c3bab5e75a1aed5e91a19a32139a91f18"
KEYS = ["pilot", "block", "duration_ms", "input_odor", "state_odor"]


def fit_grid(x, y, folds):
    logits = np.empty((len(y), len(GRID)))
    centers, scales, parameters, diagnostics = [], [], [], []
    for part in range(6):
        held = folds == part
        design, center, scale = baseline.standardize(x[~held])
        centers.append(center)
        scales.append(scale)
        held_design = (x[held] - center) / scale
        fold_parameters = []
        coef = None
        for j, penalty in enumerate(GRID):
            coef, info = baseline.logistic_fit(design, y[~held], penalty, coef)
            fold_parameters.append(coef.copy())
            logits[held, j] = held_design @ coef[:-1] + coef[-1]
            diagnostics.append(dict(fit=f"fold_{part}", penalty=penalty, rows=len(design), **info))
        parameters.append(fold_parameters)
        print(f"Completed grouped training fold {part + 1}/6", flush=True)
    assert np.isfinite(logits).all() and y.sum() == (~y).sum() and np.all(np.diff(GRID) < 0)
    correct_a = (logits[y] > TOL).sum(axis=0)
    correct_b = (logits[~y] < -TOL).sum(axis=0)
    ties_a = (np.abs(logits[y]) <= TOL).sum(axis=0)
    ties_b = (np.abs(logits[~y]) <= TOL).sum(axis=0)
    recall_a = (correct_a + ties_a / 2) / y.sum()
    recall_b = (correct_b + ties_b / 2) / (~y).sum()
    balanced = (recall_a + recall_b) / 2
    # Exact half-credit units avoid floating point tie-breaking between penalties.
    best = int(np.argmax(2 * (correct_a + correct_b) + ties_a + ties_b))
    assert balanced[best] == balanced.max()
    pd.DataFrame(dict(penalty=GRID, retain_A=recall_a, retain_B=recall_b, balanced=balanced,
                      correct_A=correct_a, correct_B=correct_b, tied_A=ties_a, tied_B=ties_b,
                      chosen=np.arange(len(GRID)) == best)).to_csv(OUT / "training_cv.csv", index=False)
    save_npz(OUT / "training_scores.npz", dict(fold=folds, penalties=GRID, oof_logits=logits,
             fold_centers=np.stack(centers), fold_scales=np.stack(scales), fold_coef_and_intercept=np.array(parameters)))
    return float(GRID[best]), float(balanced[best]), diagnostics


def fit():
    locked(OUT / "protocol.json", PROTOCOL)
    spec = read_json(OUT / "protocol.json")
    locked(OUT / "PLAN.md", spec["plan"])
    np.testing.assert_allclose(GRID, spec["penalties"], rtol=2e-15, atol=0)
    assert spec["threshold_tolerance"] == TOL and spec["logit_cutoff"] == 0 and spec["probability_cutoff"] == .5
    former = read_json(P53 / "training_lock.json")
    locked(P53 / "training_lock.json", spec["source_files"]["pilot_53/training_lock.json"])
    locked(Path(baseline.__file__), former["baseline_fit_code"])
    extraction = read_json(OUT / "training_extraction.json")
    assert extraction["protocol"] == PROTOCOL and extraction["plan"] == spec["plan"]
    locked(OUT / "training_bins.npz", extraction["bins"])
    locked(OUT / "training_index.csv.gz", extraction["index"])
    frozen = OUT / "training_lock.json"
    if frozen.is_file():
        previous = read_json(frozen)
        assert previous["protocol"] == PROTOCOL
        locked(Path(__file__), previous["fit_code"])
        locked(OUT / "logistic_reader.npz", previous["reader"])
        for name, checksum in previous["training_files"].items():
            locked(OUT / name, checksum)
        return
    assert not (OUT / "score_check.json").exists()
    roster = pd.read_csv(P38 / "targets.csv")
    table = pd.read_csv(OUT / "training_index.csv.gz")
    expected = pd.MultiIndex.from_product([[38], range(1, 6145), [125, 250, 375], ["A", "B"], ["A", "B"]], names=KEYS)
    assert expected.equals(pd.MultiIndex.from_frame(table[KEYS]))
    idx, roots = roster.model_index.to_numpy(), roster.root_id.to_numpy()
    edges = np.array(spec["bin_edges_ms"])
    with np.load(OUT / "training_bins.npz") as data:
        for name in KEYS:
            np.testing.assert_array_equal(data[name], table[name])
        for name, values in (("target_indices", idx), ("target_root_ids", roots), ("bin_edges_ms", edges)):
            np.testing.assert_array_equal(data[name], values)
        counts = data["counts"]
    assert counts.shape == (spec["training_presentations"], spec["bins"], spec["targets"])
    assert np.issubdtype(counts.dtype, np.integer) and counts.min() >= 0
    x = counts.reshape(len(table), spec["features"])
    locked(P53 / "training_folds.csv", former["fold_source"])
    copyfile(P53 / "training_folds.csv", OUT / "training_folds.csv")
    groups = pd.read_csv(OUT / "training_folds.csv")
    manifest = pd.read_csv(P38 / "block_manifest.csv")
    keys = ["block", "recipient_drive_sha", "donor_drive_sha"]
    assert groups[keys].equals(manifest[keys]) and np.array_equal(groups.block, np.arange(1, 6145))
    folds = groups.fold.to_numpy()[table.block.to_numpy() - 1]
    y = table.state_odor.eq("A").to_numpy()
    assert np.array_equal(pd.crosstab(folds, y), np.full((6, 2), 6144))
    penalty, accuracy, diagnostics = fit_grid(x, y, folds)
    design, center, scale = baseline.standardize(x)
    fitted, info = baseline.logistic_fit(design, y, penalty)
    diagnostics.append(dict(fit="full", penalty=penalty, rows=len(y), **info))
    coef, intercept = fitted[:-1], float(fitted[-1])
    raw_coef = coef / scale
    raw_intercept = intercept - center @ raw_coef
    np.testing.assert_allclose(design @ fitted, x @ raw_coef + raw_intercept, rtol=2e-10, atol=2e-10)
    save_npz(OUT / "logistic_reader.npz", dict(center=center, scale=scale, coef=coef, intercept=intercept,
             raw_coef=raw_coef, raw_intercept=raw_intercept, penalty=penalty, tolerance=TOL,
             target_indices=idx, target_root_ids=roots, bin_edges_ms=edges))
    weights = pd.concat([roster[["root_id", "model_index", "cell_type", "side"]].assign(start_ms=a, stop_ms=b)
                         for a, b in zip(edges[:-1], edges[1:])], ignore_index=True)
    weights.assign(feature_mean=center, feature_scale=scale, scaled_coef=coef, raw_coef=raw_coef).to_csv(
        OUT / "logistic_weights.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUT / "optimization.csv", index=False)
    files = ["training_bins.npz", "training_index.csv.gz", "training_extraction.json", "training_folds.csv",
             "training_cv.csv", "training_scores.npz", "logistic_weights.csv", "optimization.csv"]
    freeze(frozen, dict(protocol=PROTOCOL, plan=spec["plan"], fit_code=sha(Path(__file__)),
           training_files={k: sha(OUT / k) for k in files}, reader=sha(OUT / "logistic_reader.npz"),
           baseline_fit_code=former["baseline_fit_code"], fold_source=former["fold_source"],
           training_blocks=len(groups), training_states=len(y), donor_A=int(y.sum()), donor_B=int((~y).sum()),
           penalty=penalty, oof_balanced=accuracy, logit_threshold=0., logit_tolerance=TOL,
           gradient_tolerance=baseline.GRADIENT_TOL, max_abs_gradient=max(d["max_abs_gradient"] for d in diagnostics),
           intercept_penalized=False, positive_class="physical donor A", features=480,
           feature_order=spec["feature_order"], bin_edges_ms=edges.tolist()))
    print(f"Frozen temporal reader, penalty {penalty:g}, grouped accuracy {accuracy:.6f}", flush=True)


if __name__ == "__main__":
    fit()
