"""Score the original Pilot 48 chemical and Pilot 46 emission readers on Pilot 89."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pilot_42 import GZIP, read_json, sha
from analyze_pilot_44 import direction_hit
from score_pilot_90 import canonical, PRESENTATION, TOL


RESULTS = Path(__file__).resolve().parents[1] / "results"
P46, P48, P89, P90, OUT = [RESULTS / f"pilot_{n}" for n in (46, 48, 89, 90, 91)]
N = 6144


def load_readers(axes):
    historical = read_json(P48 / "score_check.json")
    assert historical["decision_tolerance"] == TOL == 1e-10
    weights, hashes = {}, {}
    for label, model, original in (
        ("chemical", P48 / "input_reader.npz", "new_reader"),
        ("target_spikes", P46 / "donor_reader.npz", "target_reader"),
    ):
        hashes[label] = sha(model)
        assert hashes[label] == read_json(model.parent / "training_lock.json")["reader"] == historical[original]
        with np.load(model, allow_pickle=False) as z:
            assert z["tolerance"].item() == TOL and z["intercept"].item() == 0
            assert np.isfinite(z["coef"]).all() and np.all(z["scale"] > 0)
            for key in axes:
                np.testing.assert_array_equal(z[key], axes[key])
            raw = z["raw_coef"]
            assert raw.shape == (96,)
            np.testing.assert_array_equal(raw, z["coef"] / z["scale"])
            weights[label] = raw
            if label == "chemical":
                assert z["mV_per_unit"].item() == .275
    return weights, hashes


def chemical_control(scores, pair_frame, table):
    """The chemical branch of the new comparison was known from Pilot 90."""
    receipt = read_json(P90 / "score_audit.json")
    decision = read_json(P90 / "decision.json")
    assert sha(P90 / "score_audit.json") == decision["score_audit_sha256"]
    assert sha(P90 / "scores.npz") == receipt["scores_sha256"]
    assert receipt["features_sha256"] == sha(P89 / "test_features.npz")
    with np.load(P90 / "scores.npz",allow_pickle=False) as old:
        np.testing.assert_array_equal(old["block"], np.arange(1,N+1))
        np.testing.assert_array_equal(old["duration_ms"], table.duration_ms.iloc[:12:2])
        np.testing.assert_array_equal(old["input_odor"], table.input_odor.iloc[:12:2])
        np.testing.assert_array_equal(old["donor_odor"], ["A","B"])
        observed = old["pilot48"]
        assert observed.shape == (N,6,2)
        historical = observed.ravel()
    np.testing.assert_allclose(scores, historical, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(pair_frame.chemical_hit, direction_hit(historical[::2] - historical[1::2]))
    count_path = P90 / "rank_counts.csv"
    assert sha(count_path) == decision["files"]["rank_counts.csv"]
    old_counts = pd.read_csv(count_path,dtype={"duration_ms":str})
    old_counts = old_counts.query("reader=='pilot48' and metric=='same_block'").set_index(["duration_ms","input_odor"])
    for row in old_counts.itertuples():
        duration, odor = row.Index
        selected = pair_frame if odor == "all" else pair_frame.loc[
            pair_frame.input_odor.eq(odor) & pair_frame.duration_ms.eq(int(duration))]
        hits = selected.chemical_hit
        assert (len(hits),hits.eq(1).sum(),hits.eq(.5).sum(),hits.eq(0).sum()) == (row.total,row.wins,row.ties,row.losses)
    assert int(pair_frame.chemical_hit.eq(1).sum()) == 22763 and len(pair_frame) == 36864
    return float(np.max(np.abs(historical-scores)))


def main():
    spec = read_json(OUT / "protocol.json")
    assert sha(OUT / "PLAN.md") == spec.get("plan",spec.get("plan_sha256"))
    assert spec["blocks"] == N and spec["pairs"] == 6*N and spec["difference_tolerance"] == TOL
    assert spec["windows_steps"] == [[5000,6250]]
    native = read_json(P89 / "extraction.json")
    raw_audit = read_json(P89 / "raw_check.json")
    assert native["materialization"] == 783 and native["blocks"] == N and native["presentations"] == 12*N
    assert native["dt_ms"] == .1 and native["source_delay_steps"] == 18
    assert native["source_emission_steps"] == [4982,6232] and native["target_emission_steps"] == [5000,6250]
    assert raw_audit["source_arrival_and_target_emission_steps"] == [5000,6250]
    archive = P89 / "test_features.npz"
    assert sha(archive) == native["features"] == raw_audit["features_sha256"]
    index_file = P89 / "test_index.csv.gz"
    assert sha(index_file) == native["index"] and native["physical_order"] == PRESENTATION
    table = pd.read_csv(index_file)
    canonical(table,89)
    assert len(table) == 12*N
    lock = read_json(P48 / "training_lock.json")
    cell_file = RESULTS / "pilot_38/targets.csv"
    assert sha(cell_file) == lock["source_files"]["pilot_38/targets.csv"]
    cells = pd.read_csv(cell_file)
    axes = dict(target_indices=cells.model_index.to_numpy(),target_root_ids=cells.root_id.to_numpy())
    assert all(len(np.unique(v))==len(v)==96 for v in axes.values())
    weights, model_hashes = load_readers(axes)

    pairs = table.loc[::2, ["pilot","block","duration_ms","input_odor","test_window"]].reset_index(drop=True)
    b = table.loc[1::2, pairs.columns].reset_index(drop=True)
    assert pairs.equals(b)
    pairs["donor_A_row"] = np.arange(0,len(table),2)
    pairs["donor_B_row"] = pairs.donor_A_row+1
    with np.load(archive, allow_pickle=False) as z:
        for key in PRESENTATION:
            np.testing.assert_array_equal(z[key],table[key])
        for key in axes:
            np.testing.assert_array_equal(z[key],axes[key])
        for label, field in (("chemical","all_signed"),("target_spikes","target_counts")):
            x = z[field]
            assert x.shape == (N*12,96) and np.issubdtype(x.dtype,np.integer)
            if label == "target_spikes":
                assert (x>=0).all()
            # Original Pilot 48 takes the physical A-minus-B difference in integer
            # feature space, then projects onto the frozen unstandardized coefficients.
            differences = x[::2].astype(np.int64)-x[1::2]
            absolute_scores = x @ weights[label]
            delta = differences @ weights[label]
            assert np.isfinite(absolute_scores).all() and np.isfinite(delta).all()
            independent = absolute_scores[::2]-absolute_scores[1::2]
            np.testing.assert_allclose(delta,independent,atol=2e-10,rtol=1e-11)
            hits = direction_hit(delta)
            np.testing.assert_array_equal(hits,direction_hit(independent))
            pairs[label+"_A"], pairs[label+"_B"] = absolute_scores[::2], absolute_scores[1::2]
            pairs[label+"_delta"], pairs[label+"_hit"] = delta, hits
            if label == "chemical":
                isolated = z["mbon_signed"]
                np.testing.assert_array_equal(differences, isolated[::2].astype(np.int64)-isolated[1::2])
                previous_error = chemical_control(absolute_scores,pairs,table)

    pairs["chemical_minus_target_spikes_hit"] = pairs.chemical_hit - pairs.target_spikes_hit
    path = OUT / "donor_pairs.csv.gz"
    pairs.to_csv(path,index=False,compression=GZIP,lineterminator="\n")
    totals = {}
    for reader in weights:
        hit = pairs[reader+"_hit"]
        totals[reader] = dict(correct=int(hit.eq(1).sum()), tied=int(hit.eq(.5).sum()), incorrect=int(hit.eq(0).sum()))
    audit = dict(protocol_sha256=sha(OUT/"protocol.json"), plan_sha256=sha(OUT/"PLAN.md"), code_sha256=sha(Path(__file__)),
                 cohort=89, blocks=N, pairs=len(pairs), presentations=len(table), materialization=783,
                 readers_sha256=model_hashes, features_sha256=sha(archive), index_sha256=sha(index_file),
                 target_roster_sha256=sha(cell_file), pilot89_decision_sha256=sha(P89/"decision.json"),
                 pilot90_decision_sha256=sha(P90/"decision.json"), pairs_sha256=sha(path), tolerance=TOL,
                 source_arrival_steps=[5000,6250], source_emission_steps=[4982,6232], target_emission_steps=[5000,6250],
                 labels="physical state_odor A minus physical state_odor B", reader_counts=totals,
                 chemical_decisions_matched_to_pilot90=len(pairs), chemical_previously_known_wins=22763,
                 pilot90_absolute_score_max_error=previous_error, chemical_non_mbon_cancellation_pairs=len(pairs),
                 delta_and_absolute_pair_credits_exact=True)
    (OUT / "score_audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
    print(f"Scored {len(pairs):,} donor pairs. Pilot 90 control and both historical ranking rules matched.",flush=True)


if __name__ == "__main__":
    main()
