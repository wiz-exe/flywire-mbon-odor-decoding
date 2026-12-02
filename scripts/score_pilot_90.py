"""Prepare one frozen continuous score per archived presentation and reader."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from analyze_pilot_42 import GZIP, read_json, save_npz, sha
from analyze_pilot_51 import calls
from analyze_pilot_53 import logistic_scores
from score_pilot_50 import PRESENTATION, TOL


RESULTS = Path(__file__).resolve().parents[1] / "results"
P48, P49, P50, P51, P52, P89, OUT = (RESULTS / f"pilot_{n}" for n in (48, 49, 50, 51, 52, 89, 90))
N = 6144
READERS = ("pilot51", "pilot48")
DURATIONS = (125, 250, 375)


def canonical(table, cohort):
    expected = pd.MultiIndex.from_product(
        [[cohort], range(1, N + 1), DURATIONS, list("AB"), list("AB")], names=PRESENTATION)
    assert expected.equals(pd.MultiIndex.from_frame(table[PRESENTATION]))
    assert table.test_window.eq("late").all()
    np.testing.assert_array_equal(table.condition, np.where(table.input_odor == table.state_odor,
                                                          "donor_same", "donor_opposite"))


def aligned_features(folder, table, axes):
    with np.load(folder / "test_features.npz", allow_pickle=False) as f:
        for key in PRESENTATION:
            np.testing.assert_array_equal(f[key], table[key])
        for key, values in axes.items():
            np.testing.assert_array_equal(f[key], values)
        total, mbon = f["all_signed"], f["mbon_signed"]
    assert total.shape == mbon.shape == (12 * N, 96)
    assert all(np.issubdtype(x.dtype, np.integer) for x in (total, mbon))
    residual = total.astype(np.int64) - mbon
    np.testing.assert_array_equal(residual[::2], residual[1::2])
    return total, mbon


def legacy_scores(total, mbon, model):
    # Single-presentation absolute scores include the complete recipient background, as in P50.
    scores = total @ model["raw_coef"]
    from_scaled = (total / model["scale"]) @ model["coef"]
    np.testing.assert_allclose(scores, from_scaled, rtol=1e-12, atol=2e-10)
    mbon_delta = (mbon[::2].astype(np.int64) - mbon[1::2]) @ model["raw_coef"]
    from_absolute = scores[::2] - scores[1::2]
    np.testing.assert_allclose(from_absolute, mbon_delta, rtol=1e-10, atol=2e-10)
    np.testing.assert_array_equal(calls(from_absolute), calls(mbon_delta))
    return scores, from_absolute


def historical_check(model, threshold, axes):
    log = read_json(P52 / "score_check.json")
    assert sha(P52 / "presentations.csv.gz") == log["presentations"]
    assert sha(P52 / "test_features.npz") == log["features"]
    assert sha(P49 / "donor_pairs.csv.gz") == read_json(P49 / "score_check.json")["pairs"]
    old = pd.read_csv(P52 / "presentations.csv.gz", float_precision="round_trip")
    canonical(old, 36)
    total, mbon = aligned_features(P52, old, axes)
    scores, delta = legacy_scores(total, mbon, model)
    np.testing.assert_allclose(scores, old.chemical_score, atol=2e-10, rtol=1e-12)
    np.testing.assert_array_equal(calls(scores - threshold), old.chemical_call)
    keys = ["block", "duration_ms", "input_odor"]
    pairs = pd.read_csv(P49 / "donor_pairs.csv.gz", usecols=[*keys, "chemical_delta", "chemical_hit"],
                        float_precision="round_trip")
    assert old.iloc[::2][keys].reset_index(drop=True).equals(pairs[keys])
    np.testing.assert_allclose(delta, pairs.chemical_delta, rtol=1e-10, atol=2e-10)
    signs = calls(delta)
    np.testing.assert_array_equal(np.where(signs == "tie", .5, signs == "A"), pairs.chemical_hit)
    return dict(prior_single_calls_checked=len(old), prior_pair_calls_checked=len(pairs),
                pilot49_matched_order_rate=float(pairs.chemical_hit.mean()))


def main():
    protocol = read_json(OUT / "protocol.json")
    assert sha(OUT / "PLAN.md") == protocol.get("plan", protocol.get("plan_sha256"))
    decision = read_json(P89 / "decision.json")
    extraction = read_json(P89 / "extraction.json")
    oldscore = read_json(P89 / "score_check.json")
    inputs = P89 / "test_features.npz"
    archive = P89 / "presentations.csv.gz"
    assert sha(P89 / "score_check.json") == decision["files"]["score_check.json"]
    assert sha(archive) == decision["files"]["presentations.csv.gz"]
    assert sha(inputs) == extraction["features"] == read_json(P89 / "raw_check.json")["features_sha256"]
    assert decision["extraction_sha256"] == sha(P89 / "extraction.json")
    assert extraction["source_emission_steps"] == [4982, 6232] and extraction["source_delay_steps"] == 18
    assert extraction["materialization"] == 783 and decision["presentations"] == N * 12
    table = pd.read_csv(archive, usecols=[*PRESENTATION, "condition", "test_window",
                                         "chemical_score", "chemical_call", "chemical_hit"],
                        float_precision="round_trip")
    canonical(table, 89)
    roster_file = RESULTS / "pilot_36/targets.csv"
    assert sha(roster_file) == oldscore["target_roster_sha256"]
    roster = pd.read_csv(roster_file)
    axes = dict(target_indices=roster.model_index.to_numpy(), target_root_ids=roster.root_id.to_numpy())
    assert len(roster) == 96 and all(len(np.unique(v)) == 96 for v in axes.values())
    features, mbon = aligned_features(P89, table, axes)

    logistic = P51 / "logistic_reader.npz"
    check51 = oldscore["test_reader_checks"]["chemical"]
    assert sha(logistic) == check51["reader_sha256"] == read_json(P51 / "training_lock.json")["reader"]
    assert check51["tolerance"] == TOL and check51["threshold"] == 0
    recomputed, standardized_error = logistic_scores(logistic, features, axes["target_indices"], axes["target_root_ids"])
    # All subsequent measurements receive these round-tripped *archived* values.
    p51 = table.chemical_score.to_numpy()
    np.testing.assert_allclose(p51, recomputed, rtol=1e-12, atol=1e-12)
    prediction = calls(p51)
    np.testing.assert_array_equal(prediction, calls(recomputed))
    np.testing.assert_array_equal(prediction, table.chemical_call)
    np.testing.assert_array_equal(np.where(prediction == "tie", .5, prediction == table.state_odor), table.chemical_hit)

    legacy = P48 / "input_reader.npz"
    threshold_file = P50 / "thresholds.npz"
    check50 = read_json(P50 / "score_check.json")
    assert sha(legacy) == read_json(P48 / "training_lock.json")["reader"] == check50["chemical_reader"]
    assert sha(threshold_file) == read_json(P50 / "training_lock.json")["thresholds"] == check50["thresholds"]
    with np.load(legacy, allow_pickle=False) as model, np.load(threshold_file, allow_pickle=False) as cuts:
        for key, values in axes.items():
            np.testing.assert_array_equal(model[key], values)
        assert model["intercept"].item() == 0 and model["mV_per_unit"].item() == .275
        assert model["tolerance"].item() == cuts["tolerance"].item() == TOL and (model["scale"] > 0).all()
        np.testing.assert_array_equal(model["raw_coef"], model["coef"] / model["scale"])
        threshold = cuts["chemical_threshold"].item()
        assert threshold == check50["readers_thresholds"]["chemical"]
        historical = historical_check(model, threshold, axes)
        p48, delta = legacy_scores(features, mbon, model)
    assert np.isfinite(p51).all() and np.isfinite(p48).all()
    scores_file = OUT / "scores.npz"
    save_npz(scores_file, dict(pilot51=p51.reshape(N, 6, 2), pilot48=p48.reshape(N, 6, 2),
                              readers=np.array(READERS), thresholds=np.array([0., threshold]), tolerance=TOL,
                              block=np.arange(1, N+1), duration_ms=np.repeat(DURATIONS, 2),
                              input_odor=np.tile(list("AB"), 3), donor_odor=np.array(list("AB"))))
    table = table[[*PRESENTATION, "condition", "test_window"]].copy()
    table["pilot51_score"], table["pilot48_score"] = p51, p48
    outfile = OUT / "presentation_scores.csv.gz"
    table.to_csv(outfile, index=False, compression=GZIP, lineterminator="\n")
    reread = pd.read_csv(outfile, float_precision="round_trip", usecols=["pilot51_score", "pilot48_score"])
    np.testing.assert_array_equal(reread.pilot51_score, p51)
    np.testing.assert_array_equal(reread.pilot48_score, p48)
    audit = dict(protocol_sha256=sha(OUT / "protocol.json"), plan_sha256=sha(OUT / "PLAN.md"), code_sha256=sha(Path(__file__)),
                 pilot89_decision_sha256=sha(P89 / "decision.json"), source_presentations_sha256=sha(archive),
                 features_sha256=sha(inputs), axes_sha256=sha(roster_file), pilot51_reader_sha256=sha(logistic),
                 pilot48_reader_sha256=sha(legacy), thresholds_sha256=sha(threshold_file), tolerance=TOL,
                 thresholds=dict(pilot51=0., pilot48=threshold), blocks=N, presentations=N*12,
                 pilot51_archived_calls_exact=N*12, pilot51_archived_scores_bitwise_equal=bool(np.array_equal(p51,recomputed)),
                 pilot51_archive_recomputation_max_error=float(np.abs(p51-recomputed).max()),
                 pilot51_standardized_vs_raw_max_error=standardized_error, archived_scores_source="round-trip Pilot 89 chemical_score",
                 matched_background_cancels_in_pairs=len(delta), pilot48_mbon_only_vs_total_pair_decisions_identical=True,
                 scores_sha256=sha(scores_file), presentation_scores_sha256=sha(outfile), **historical)
    (OUT / "score_audit.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf8")
    print(f"Preserved {len(p51):,} Pilot 89 logits and scored the same presentations with the frozen Pilot 48 reader.")


if __name__ == "__main__":
    main()
