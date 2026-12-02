"""Replay the frozen Figure 2 readers on the original and independent matched presentations."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from analyze_pilot_42 import GZIP, sha
from analyze_pilot_51 import calls
from analyze_pilot_53 import logistic_scores
from score_pilot_50 import PRESENTATION, TOL


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "pilot_89"
ORIGINAL = RESULTS / "pilot_54"
READERS = ("source", "chemical", "spike")
FEATURES = ("source_counts", "all_signed", "target_counts")
MODELS = {"source": RESULTS / "pilot_49/source_reader.npz",
          "chemical": RESULTS / "pilot_51/logistic_reader.npz",
          "spike": RESULTS / "pilot_53/logistic_reader.npz"}
CUTS = RESULTS / "pilot_50/thresholds.npz"
PRIMARY = "chemical_minus_spike_ba"
BLOCKS = 6144


def read(path):
    return json.loads(path.read_bytes())


def model_axes():
    old = read(ORIGINAL / "score_check.json")
    for name, path in MODELS.items():
        assert sha(path) == old["readers"][name] == read(path.parent / "training_lock.json")["reader"]
    assert sha(CUTS) == old["thresholds"] == read(CUTS.parent / "training_lock.json")["thresholds"]
    axes = {}
    for role, fname in (("target", "targets.csv"), ("source", "mbons.csv")):
        frame = pd.read_csv(RESULTS / "pilot_36" / fname)
        assert len(frame) == 96 and frame.model_index.is_unique and frame.root_id.is_unique
        axes[role + "_indices"] = frame.model_index.to_numpy()
        axes[role + "_root_ids"] = frame.root_id.to_numpy()
    return axes


def get_scores(folder, cohort, axes):
    features, index = folder / "test_features.npz", folder / "test_index.csv.gz"
    extraction = read(folder / "extraction.json")
    assert extraction["features"] == sha(features) and extraction["index"] == sha(index)
    assert extraction["protocol"] == sha(folder / "protocol.json") and extraction["presentations"] == BLOCKS * 12
    assert extraction["plan"] == sha(folder / "PLAN.md")
    assert extraction["target_emission_steps"] == [5000, 6250] and extraction["source_emission_steps"] == [4982, 6232]
    assert extraction["source_delay_steps"] == 18 and extraction["dt_ms"] == .1
    table = pd.read_csv(index)
    canonical = pd.MultiIndex.from_product([[cohort], range(1, BLOCKS+1), [125, 250, 375], list("AB"), list("AB")],
                                          names=PRESENTATION)
    assert canonical.equals(pd.MultiIndex.from_frame(table[PRESENTATION]))
    if "test_window" in table:
        assert table.test_window.eq("late").all()
    physical = np.where(table.state_odor == table.input_odor, "donor_same", "donor_opposite")
    np.testing.assert_array_equal(table.condition, physical)
    logs = {}
    with np.load(features, allow_pickle=False) as data:
        for key, vector in axes.items():
            np.testing.assert_array_equal(vector, data[key])
        for key in PRESENTATION:
            np.testing.assert_array_equal(table[key], data[key])
        for reader, feature in zip(READERS, FEATURES, strict=True):
            x = data[feature]
            assert x.shape == (BLOCKS * 12, 96) and np.issubdtype(x.dtype, np.integer)
            if reader == "source":
                assert (x >= 0).all()
                with np.load(MODELS[reader]) as model, np.load(CUTS) as cuts:
                    for key in ("source_indices", "source_root_ids"):
                        np.testing.assert_array_equal(model[key], axes[key])
                    assert cuts["tolerance"].item() == model["tolerance"].item() == TOL
                    assert model["intercept"].item() == 0 and np.all(model["scale"] > 0)
                    threshold = float(cuts["source_threshold"])
                    score = x @ model["raw_coef"]
                    standardized = (x / model["scale"]) @ model["coef"]
                    np.testing.assert_array_equal(calls(score-threshold), calls(standardized-threshold))
                    np.testing.assert_allclose(score, standardized, atol=1e-10, rtol=1e-10)
                    error = np.abs(standardized - score).max()
            else:
                if reader == "spike":
                    assert (x >= 0).all()
                score, error = logistic_scores(MODELS[reader], x, axes["target_indices"], axes["target_root_ids"])
                threshold = 0.
            assert np.isfinite(score).all()
            verdict = calls(score - threshold)
            table[reader + "_score"] = score
            table[reader + "_call"] = verdict
            table[reader + "_hit"] = np.where(verdict == "tie", 0.5, verdict == table.state_odor)
            logs[reader] = dict(threshold=threshold, tolerance=TOL, reader_sha256=sha(MODELS[reader]),
                                max_scaled_vs_raw_score_difference=float(error))
    return table, logs


def stats(table, pilot, seed, draws):
    """Integer double-credits keep ties and class-specific hit counts exact during resampling."""
    hits = table[[name+"_hit" for name in READERS]].to_numpy().reshape(BLOCKS, 6, 2, 3)
    assert np.isin(hits, [0, 0.5, 1]).all()
    counts = (2 * hits).astype(np.uint8).sum(axis=1)
    # Each block carries six physical A and six physical B presentations, and all three readers.
    empirical = counts.mean(axis=0) / 12
    rng = np.random.default_rng(seed)
    assert draws == 10_000
    sampling = np.empty((draws, 2, 3))
    for start in range(0, draws, 40):
        size = min(40, draws-start)
        indices = rng.integers(BLOCKS, size=(size, BLOCKS))
        frequencies = np.bincount((indices + np.arange(size)[:, None] * BLOCKS).ravel(), minlength=size*BLOCKS)
        sampling[start:start+size] = (frequencies.reshape(size, BLOCKS).astype(float) @
                                      counts.reshape(BLOCKS, -1) / (12*BLOCKS)).reshape(size, 2, 3)
    ba = empirical.mean(axis=0)
    boot_ba = sampling.mean(axis=1)
    metrics, confusions = [], []
    block = pd.DataFrame({"pilot": pilot, "block": np.arange(1, BLOCKS+1)})
    result = dict(pilot=pilot, blocks=BLOCKS, presentations=len(table), bootstrap_seed=seed, bootstrap_draws=draws)
    for i, reader in enumerate(READERS):
        low, high = np.quantile(boot_ba[:, i], [.025, .975])
        actual = table[reader+"_hit"].to_numpy()
        assert np.isclose(actual.mean(), ba[i], atol=1e-14)
        row = dict(pilot=pilot, reader=reader, presentations=len(table), weighted_correct=actual.sum(),
                   correct=int((actual==1).sum()), ties=int((actual==.5).sum()), accuracy=actual.mean(),
                   balanced_accuracy=ba[i], lo95=low, hi95=high)
        for j, odor in enumerate("AB"):
            subset = table[table.state_odor == odor]
            votes = subset[reader+"_call"].value_counts()
            credit = float(votes.get(odor,0) + .5*votes.get("tie",0))
            assert len(subset) == 6*BLOCKS and np.isclose(credit/len(subset), empirical[j, i], atol=1e-14)
            lo, hi = np.quantile(sampling[:, j, i], [.025, .975])
            row.update({f"recall_{odor}": empirical[j,i], f"recall_{odor}_lo95": lo, f"recall_{odor}_hi95": hi})
            block[reader+"_recall_"+odor] = counts[:, j, i] / 12
            confusions.append(dict(pilot=pilot, reader=reader, donor_odor=odor, presentations=len(subset),
                                   call_A=int(votes.get("A",0)), call_B=int(votes.get("B",0)),
                                   call_tie=int(votes.get("tie",0)), weighted_correct=credit))
        block[reader+"_ba"] = counts[:, :, i].sum(axis=1) / 24
        result[reader+"_ba"], result[reader+"_lo95"], result[reader+"_hi95"] = ba[i], low, high
        metrics.append(row)
    ci, si = READERS.index("chemical"), READERS.index("spike")
    block[PRIMARY] = block.chemical_ba - block.spike_ba
    delta = float(block[PRIMARY].mean())
    lower, upper = np.quantile(boot_ba[:, ci]-boot_ba[:, si], [.025, .975])
    assert np.isclose(delta, ba[ci] - ba[si], atol=1e-14)
    result.update({PRIMARY: delta, "primary_lo95": lower, "primary_hi95": upper,
                   "lower_above_zero": bool(lower > 0)})
    return result, pd.DataFrame(metrics), pd.DataFrame(confusions), block


def historical(axes):
    past, logs = get_scores(ORIGINAL, 36, axes)
    saved = pd.read_csv(ORIGINAL / "presentations.csv.gz")
    assert saved[PRESENTATION].equals(past[PRESENTATION])
    for name in READERS:
        for column in ("_call", "_hit"):
            np.testing.assert_array_equal(saved[name+column], past[name+column])
        np.testing.assert_allclose(saved[name+"_score"], past[name+"_score"], atol=3e-12, rtol=3e-12)
    p54 = read(ORIGINAL / "protocol.json")
    summary, readers, counts, block = stats(past, 54, p54["bootstrap_seed"], p54["bootstrap_draws"])
    original = pd.read_csv(ORIGINAL / "test_rates.csv").query("input_odor=='all'").set_index("metric")
    for row in readers.itertuples():
        cols = {"ba": (row.balanced_accuracy, row.lo95, row.hi95),
                "recall_A": (row.recall_A, row.recall_A_lo95, row.recall_A_hi95),
                "recall_B": (row.recall_B, row.recall_B_lo95, row.recall_B_hi95)}
        for name, expected in cols.items():
            np.testing.assert_allclose(original.loc[row.reader+"_"+name, ["estimate", "lo", "hi"]].to_numpy(float),
                                       expected, rtol=0, atol=2e-12)
    np.testing.assert_allclose(original.loc[PRIMARY, ["estimate","lo","hi"]].to_numpy(float),
                               [summary[PRIMARY], summary["primary_lo95"], summary["primary_hi95"]], rtol=0, atol=2e-12)
    old_blocks = pd.read_csv(ORIGINAL / "block_metrics.csv.gz")
    assert old_blocks.block.equals(block.block)
    numeric = block.columns.difference(["pilot", "block"])
    np.testing.assert_allclose(block[numeric], old_blocks[numeric], atol=2e-14, rtol=0)
    return summary, readers, counts, logs


def figure(comparison, out):
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 10, "axes.labelsize": 10}):
        fig, (accuracy, difference) = plt.subplots(2, 1, figsize=(7.1, 5.8), layout="constrained",
                                                  gridspec_kw={"height_ratios": [1.65, 1]})
        colors = ("#526477", "#00736C")
        symbols = ("o", "D")
        for row, color, marker, offset in zip(comparison.itertuples(), colors, symbols, [-.09, .09], strict=True):
            val = np.array([getattr(row, r+"_ba") for r in READERS]) * 100
            low = np.array([getattr(row, r+"_lo95") for r in READERS]) * 100
            high = np.array([getattr(row, r+"_hi95") for r in READERS]) * 100
            accuracy.errorbar(np.arange(3)+offset, val, yerr=[val-low, high-val], fmt=marker, markersize=5,
                              label=f"Pilot {row.pilot}", color=color, capsize=3, lw=1.4)
            delta, lo, hi = (getattr(row, k)*100 for k in (PRIMARY, "primary_lo95", "primary_hi95"))
            y = 1 if row.pilot == 54 else 0
            difference.errorbar(delta, y, xerr=[[delta-lo], [hi-delta]], fmt=marker, markersize=5,
                                color=color, capsize=4, lw=1.4)
        accuracy.axhline(50, color="#777777", ls="--", lw=1, zorder=0)
        accuracy.set(xticks=[0,1,2], xticklabels=["Kaynak MBON\nvarışları", "Hedefe gelen\nkimyasal girdi", "Hedef\nateşlemeleri"],
                     xlim=(-.42,2.42), ylabel="Dengeli doğruluk (%)",
                     title="A     Tek sunumdan donör kokusunu okuma")
        accuracy.title.set_position((0, 1))
        accuracy.title.set_ha("left")
        accuracy.legend(ncols=2, loc="upper right", frameon=False)
        accuracy.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        difference.axvline(0, color="#777777", ls="--", lw=1, zorder=0)
        difference.set(yticks=[1,0], yticklabels=["Pilot 54","Pilot 89"], ylim=(-.55,1.55),
                       xlabel="Dengeli doğruluk farkı (yüzde puan)",
                       title="B     Kimyasal girdi eksi hedef ateşlemeleri")
        difference.title.set_position((0, 1))
        difference.title.set_ha("left")
        for ax, direction in ((accuracy,"y"), (difference,"x")):
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis=direction, color="#d0d5d4", alpha=.55, linewidth=.6)
        fig.supxlabel("Çubuklar tam bloklardan hesaplanan %95 güven aralıklarını gösterir.",
                      fontsize=9, color="#3e4b52")
        fig.savefig(out/"figure_2.png", dpi=250, facecolor="white")
        fig.savefig(out/"figure_2.pdf", facecolor="white", metadata={"CreationDate":None, "ModDate":None})
        plt.close(fig)


def main():
    protocol = read(OUT / "protocol.json")
    assert (protocol["bootstrap_seed"], protocol["bootstrap_draws"]) == (2027021903, 10000)
    assert protocol["primary_metric"] == PRIMARY and protocol["test_blocks"] == BLOCKS
    assert protocol["test_presentations"] == 12*BLOCKS and protocol["threshold_tolerance"] == TOL
    axes = model_axes()
    old, old_readers, old_counts, old_log = historical(axes)
    test, log = get_scores(OUT, 89, axes)
    result, readers, counts, block = stats(test, 89, protocol["bootstrap_seed"], protocol["bootstrap_draws"])
    comparison = pd.DataFrame([old, result])
    reader_stats = pd.concat([old_readers, readers], ignore_index=True)
    class_counts = pd.concat([old_counts, counts], ignore_index=True)
    primary = pd.DataFrame([dict(pilot=89, duration_ms="all", input_odor="all", metric=PRIMARY,
                                 eligible=len(test), estimate=result[PRIMARY], lo=result["primary_lo95"],
                                 hi=result["primary_hi95"], coverage=.95, valid_bootstrap_draws=protocol["bootstrap_draws"],
                                 lower_above_zero=result["lower_above_zero"])])
    for frame, name in ((comparison, "comparison.csv"), (reader_stats, "reader_results.csv"),
                        (primary, "primary_result.csv"), (class_counts, "class_counts.csv"), (block, "block_metrics.csv.gz"),
                        (test, "presentations.csv.gz")):
        frame.to_csv(OUT / name, index=False, lineterminator="\n", compression=GZIP if name.endswith("gz") else None)
    figure(comparison, OUT)
    audit = dict(test_reader_checks=log, historical_reader_checks=old_log, test_presentations=len(test),
                 historical_presentations=BLOCKS*12, historical_calls_matched=BLOCKS*12*3,
                 source_threshold_file_sha256=sha(CUTS), target_roster_sha256=sha(RESULTS/"pilot_36/targets.csv"),
                 source_roster_sha256=sha(RESULTS/"pilot_36/mbons.csv"),
                 historical_primary_recomputed=old[PRIMARY], prior_block_metrics_recomputed=BLOCKS)
    (OUT / "score_check.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf8")
    outputs = ["comparison.csv", "primary_result.csv", "reader_results.csv", "class_counts.csv", "presentations.csv.gz",
               "block_metrics.csv.gz", "score_check.json", "figure_2.png", "figure_2.pdf"]
    decision = dict(pilot=89, primary_metric=PRIMARY, estimate=result[PRIMARY], lo95=result["primary_lo95"],
                    hi95=result["primary_hi95"], lower_above_zero=result["lower_above_zero"],
                    blocks=BLOCKS, presentations=len(test), donors_per_class=len(test)//2, draws=protocol["bootstrap_draws"],
                    bootstrap_seed=protocol["bootstrap_seed"], protocol=sha(OUT/"protocol.json"), plan=sha(OUT/"PLAN.md"),
                    analysis_sha256=sha(Path(__file__)), extraction_sha256=sha(OUT/"extraction.json"),
                    files={name:sha(OUT/name) for name in outputs})
    (OUT / "decision.json").write_text(json.dumps(decision,indent=2)+"\n",encoding="utf8")
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
