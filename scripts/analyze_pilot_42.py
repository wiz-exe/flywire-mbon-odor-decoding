"""Freeze a target-spike decoder on historical data, then compare it with the paired input decoder."""
import argparse
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analyze_pilot_41 as paired
import run_pilot_41 as previous
from run_pilot_39 import CONDITIONS, WINDOWS


P41 = previous.OUT
OUT = P41.parent / "pilot_42"
N, BOOT, TOL = previous.N, previous.BOOT, previous.TOL
READERS = ("target_spikes", "chemical")
GZIP = {"method": "gzip", "mtime": 0}
LABELS = paired.LABELS
ENCODE = {"A": 1, "B": -1, "tie": 0}
sha = previous.f.sha
read_json = previous.f.old.read_json
freeze = previous.f.old.freeze
save_npz = previous.base.native.save_npz


def count_data(filename, rows):
    roster = pd.read_csv(P41 / "targets.csv")
    with np.load(OUT / filename) as z:
        counts, source = z["target_counts"], z["source_call"]
        assert np.array_equal(roster.model_index, z["target_indices"])
        assert np.array_equal(roster.root_id, z["target_root_ids"])
    assert counts.shape == (rows, 96) and source.shape == (rows,)
    assert np.issubdtype(counts.dtype, np.integer) and np.all(counts >= 0)
    assert np.isin(source, (-1, 1)).all()
    return counts, source, roster


def train():
    parent = read_json(P41 / "protocol.json")
    assert parent["materialization"] == 783 and parent["decision_tolerance"] == TOL
    assert parent["bootstrap_seed"] == BOOT and parent["bootstrap_draws"] == 10000
    assert parent["training_folds"] == sha(P41 / "training_folds.csv")
    assert parent["historical_features"] == sha(P41 / "training_features.npz")
    anchors = dict(plan=sha(OUT / "PLAN.md"), training_counts=sha(OUT / "training_counts.npz"),
                   training_folds=parent["training_folds"], chemical_reader=parent["learned_reader"],
                   parent_protocol=sha(P41 / "protocol.json"), parent_verification=sha(P41 / "verification.json"),
                   code=sha(Path(__file__)))
    protocol = OUT / "protocol.json"
    if protocol.exists():
        spec = read_json(protocol)
        assert all(spec[key] == value for key, value in anchors.items())
        for key, name in (("target_reader", "target_reader.npz"), ("training_cv", "training_cv.csv"),
                          ("training_scores", "training_scores.npz"), ("training_folds", "training_folds.csv")):
            assert spec[key] == sha(OUT / name)
        return
    x, y, roster = count_data("training_counts.npz", parent["training_windows"])
    copyfile(P41 / "training_folds.csv", OUT / "training_folds.csv")
    folds = pd.read_csv(OUT / "training_folds.csv")
    assert len(folds) == 768 and np.all(pd.crosstab(folds.pilot, folds.fold).to_numpy() == 64)
    fold = np.repeat(folds.fold.to_numpy(), 12)
    with np.load(P41 / "training_features.npz") as z:
        assert np.array_equal(z["fold"], fold) and np.array_equal(z["source_call"], y)
        assert np.array_equal(z["target_indices"], roster.model_index) and np.array_equal(z["penalties"], previous.GRID)
    scores = np.empty((len(y), len(previous.GRID)))
    calls = np.empty(scores.shape, dtype=np.int8)
    for group in range(6):
        held = fold == group
        for j, penalty in enumerate(previous.GRID):
            model = previous.fit_model(x[~held], y[~held], penalty)
            scores[held, j], calls[held, j] = previous.apply_model(x[held], model)
    retain_a = (calls[y == 1] == 1).mean(axis=0)
    retain_b = (calls[y == -1] == -1).mean(axis=0)
    balanced = (retain_a + retain_b) / 2
    # GRID descends in penalty strength, so argmax breaks ties toward stronger regularization.
    best = int(balanced.argmax())
    penalty = previous.GRID[best]
    cv = pd.DataFrame(dict(penalty=previous.GRID, retain_A=retain_a, retain_B=retain_b,
                           balanced=balanced, chosen=np.arange(len(balanced)) == best))
    cv.to_csv(OUT / "training_cv.csv", index=False)
    save_npz(OUT / "training_scores.npz", dict(fold=fold, cv_scores=scores, penalties=previous.GRID))
    center, scale, coef, intercept = previous.fit_model(x, y, penalty)
    save_npz(OUT / "target_reader.npz", dict(target_indices=roster.model_index.to_numpy(),
             target_root_ids=roster.root_id.to_numpy(), center=center, scale=scale, coef=coef,
             intercept=intercept, penalty=penalty, tolerance=TOL))
    roster[["root_id", "model_index", "cell_type", "side"]].assign(
        feature_mean=center, feature_sd=scale, scaled_coef=coef, raw_coef=coef/scale
    ).to_csv(OUT / "target_weights.csv", index=False)
    freeze(protocol, dict(**anchors, pilot=42, parent=41, materialization=783, blocks=N, training_blocks=len(folds),
           training_windows=len(y), target_reader=sha(OUT / "target_reader.npz"),
           training_cv=sha(OUT / "training_cv.csv"), training_scores=sha(OUT / "training_scores.npz"),
           penalty=float(penalty), oof_balanced=float(balanced[best]), fold_seed=parent["fold_seed"],
           bootstrap_seed=BOOT, bootstrap_draws=10000, decision_tolerance=TOL,
           windows_steps=parent["windows_steps"], source_delay_steps=parent["delay_steps"], target_delay_steps=0,
           primary="both target-spike balanced agreement 97.5 percent lower bounds exceed 0.5",
           tracking="both paired donor calls correct conditional on an A/B source switch"))
    print("Target reader frozen", "penalty", penalty, "balanced OOF", balanced[best], flush=True)


def model_calls(features, filename, roster):
    with np.load(filename) as model:
        assert np.array_equal(model["target_indices"], roster.model_index)
        return previous.apply_model(features, [model[k] for k in ("center", "scale", "coef", "intercept")])


def score():
    spec = read_json(OUT / "protocol.json")
    assert spec["code"] == sha(Path(__file__)) and spec["plan"] == sha(OUT / "PLAN.md")
    assert spec["target_reader"] == sha(OUT / "target_reader.npz")
    assert spec["chemical_reader"] == sha(P41 / "mixed_reader.npz")
    assert spec["parent_verification"] == sha(P41 / "verification.json")
    counts, source_calls, roster = count_data("test_counts.npz", N*36)
    prior = pd.read_csv(P41 / "trials.csv.gz")
    keys = ["block", "duration_ms", "input_odor", "condition", "test_window"]
    expected = pd.MultiIndex.from_product([range(1, N+1), (125, 250, 375), list("AB"), CONDITIONS, WINDOWS], names=keys)
    assert expected.equals(pd.MultiIndex.from_frame(prior[keys]))
    assert np.array_equal(source_calls, prior.source_call.map(ENCODE))
    assert sha(P41 / "signed_inputs.npz") == read_json(P41 / "raw_check.json")["inputs"]
    with np.load(P41 / "signed_inputs.npz") as z:
        assert np.array_equal(z["target_indices"], roster.model_index)
        chemical_score, chemical_call = model_calls(z["all_signed"], P41 / "mixed_reader.npz", roster)
    np.testing.assert_allclose(chemical_score, prior.learned_score, rtol=1e-12, atol=1e-12)
    assert np.array_equal(chemical_call, prior.learned_call.map(ENCODE))
    scores, calls = model_calls(counts, OUT / "target_reader.npz", roster)
    trials = prior[keys + ["state_odor", "source_call", "source_score"]].copy()
    trials["target_total"] = counts.sum(axis=1)
    trials["target_spikes_score"], trials["target_spikes_call"] = scores, LABELS[calls+1]
    trials["chemical_score"], trials["chemical_call"] = chemical_score, LABELS[chemical_call+1]
    trials.to_csv(OUT / "trials.csv.gz", index=False, compression=GZIP)
    shape = (N, 3, 2, 3, 2)
    readers = {"target_spikes": calls.reshape(shape), "chemical": chemical_call.reshape(shape)}
    return source_calls.reshape(shape), readers, counts.reshape(*shape, 96)


def agreement(source, readers):
    results, blocks, confusion = [], [], []
    for w, window in enumerate(WINDOWS):
        for c, condition in enumerate((*CONDITIONS, "all")):
            choose = slice(None) if condition == "all" else slice(c, c+1)
            s = source[:, :, :, choose, w].reshape(N, -1)
            counts = {"a": (s == 1).sum(axis=1), "b": (s == -1).sum(axis=1)}
            for name, predictions in readers.items():
                call = predictions[:, :, :, choose, w].reshape(N, -1)
                for ref in (-1, 1):
                    for dst in (-1, 0, 1):
                        key = name + "_" + LABELS[ref+1] + LABELS[dst+1]
                        counts[key] = ((s == ref) & (call == dst)).sum(axis=1)
                        confusion.append(dict(test_window=window, condition=condition, reader=name, source=LABELS[ref+1],
                                              read=LABELS[dst+1], n=counts[key].sum()))
            def rates(t, r):
                a, b = t[r+"_AA"]/t.a, t[r+"_BB"]/t.b
                return dict(balanced=(a+b)/2, retain_A=a, retain_B=b,
                            decision_rate=1-(t[r+"_Atie"]+t[r+"_Btie"])/(t.a+t.b))
            values, table = paired.summarize_counts(counts, rates, dict(condition=condition, test_window=window),
                              lambda metric: .975 if condition == "all" and metric == "balanced" else .95)
            results.extend(values)
            blocks.append(table)
    stats = pd.DataFrame(results)
    stats.to_csv(OUT / "agreement.csv", index=False)
    pd.concat(blocks, ignore_index=True).to_csv(OUT / "agreement_blocks.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(confusion).to_csv(OUT / "confusion.csv", index=False)
    primary = stats.query("reader == 'target_spikes' and condition == 'all' and metric == 'balanced'").copy()
    primary["lower_above_half"] = primary.lo > .5
    assert len(primary) == 2
    primary.to_csv(OUT / "primary_result.csv", index=False)
    return primary


def diagnostics(source, readers, counts):
    silence_rows, switch_rows = [], []
    calls = readers["target_spikes"]
    totals = counts.sum(axis=-1)
    for w, window in enumerate(WINDOWS):
        for c, condition in enumerate((*CONDITIONS, "all")):
            choose = slice(None) if condition == "all" else slice(c, c+1)
            total = totals[:, :, :, choose, w]
            call = calls[:, :, :, choose, w]
            silent = int((total == 0).sum())
            threshold_ties = int(((total > 0) & (call == 0)).sum())
            decided = int((call != 0).sum())
            assert silent + threshold_ties + decided == total.size
            silence_rows.append(dict(test_window=window, condition=condition, observations=total.size,
                                silent=silent, nonsilent=total.size-silent, nonsilent_tie=threshold_ties,
                                decisions=decided, silent_fraction=silent/total.size))
        same, opposite = source[:, :, :, 1, w], source[:, :, :, 2, w]
        identical = (counts[:, :, :, 1, w] == counts[:, :, :, 2, w]).all(axis=-1)
        hit = {name: (r[:, :, :, 1, w] == same) & (r[:, :, :, 2, w] == opposite) for name, r in readers.items()}
        for direction, side in (("all", same != 0), ("A_to_B", same == 1), ("B_to_A", same == -1)):
            mask = (same != opposite) & side
            eligible = int(mask.sum())
            equal = int((mask & identical).sum())
            assert not (mask & identical & hit["target_spikes"]).any()
            target, chemical = hit["target_spikes"], hit["chemical"]
            switch_rows.append(dict(test_window=window, direction=direction, eligible=eligible, identical=equal,
                               distinct=eligible-equal, identical_fraction=equal/eligible,
                               both_tracked=int((mask & target & chemical).sum()),
                               target_only=int((mask & target & ~chemical).sum()),
                               chemical_only=int((mask & ~target & chemical).sum()),
                               neither=int((mask & ~target & ~chemical).sum())))
    pd.DataFrame(silence_rows).to_csv(OUT / "target_silence.csv", index=False)
    pd.DataFrame(switch_rows).to_csv(OUT / "switch_diagnostics.csv", index=False)


def plot():
    agreement_stats = pd.read_csv(OUT / "agreement.csv").query("metric=='balanced' and condition=='all'")
    tracking = pd.read_csv(OUT / "donor_switch_rates.csv").query("metric=='tracked' and direction=='all'")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), layout="constrained", sharey=True)
    for ax, frame, title in zip(axes, (agreement_stats, tracking),
                ("Kaynak kararıyla dengeli uyum\n%97,5 güven aralığı", "Donör değiştiğinde iki doğru karar\n%95 güven aralığı")):
        for j, (reader, label, color) in enumerate(zip(READERS, ("Hedef ateşlemeleri", "Kimyasal girdiler"), ("#087879","#9C4B35"))):
            values = frame[frame.reader == reader].set_index("test_window").loc[list(WINDOWS)]
            y, lo, hi = 100*values[["estimate", "lo", "hi"]].to_numpy().T
            ax.errorbar(np.arange(2)+(j-.5)*.15, y, yerr=np.maximum(0, [y-lo, hi-y]), fmt=("o","s")[j],
                        capsize=4, color=color, label=label)
        ax.set(xticks=[0, 1], xticklabels=["375–500 ms", "500–625 ms"], xlim=(-.36, 1.36), ylim=(-3, 103), title=title)
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].axhline(50, ls="--", lw=1, color=".5")
    axes[0].set_ylabel("Yüzde")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(OUT / "comparison.png", dpi=180)
    plt.close(fig)


def verify_chemical_baseline():
    # Prior numbers provide an end-to-end check on trial matching and the paired resampling.
    for filename, keys in (("agreement.csv", ["test_window", "condition", "metric"]),
                           ("donor_switch_rates.csv", ["test_window", "direction", "metric"]),
                           ("donor_switch_counts.csv", ["test_window", "direction"])):
        baseline = pd.read_csv(P41 / filename).query("reader == 'learned'").drop(columns="reader")
        current = pd.read_csv(OUT / filename).query("reader == 'chemical'").drop(columns="reader")
        pd.testing.assert_frame_equal(baseline.set_index(keys).sort_index(), current.set_index(keys).sort_index(),
                                      check_like=True, rtol=0, atol=2e-13)


def test():
    source, readers, counts = score()
    # Use the same full-block draws, labels, switch categories and rate estimators as Pilot 41.
    paired.OUT, paired.N, paired.BOOT = OUT, N, BOOT
    paired.ARMS, paired.COMPARISONS = READERS, (READERS,)
    primary = agreement(source, readers)
    paired.switches(source, readers)
    verify_chemical_baseline()
    diagnostics(source, readers, counts)
    plot()
    freeze(OUT / "decision.json", dict(both_windows_above_half=bool(primary.lower_above_half.all()), blocks=N,
           seed=BOOT, draws=10000, component_coverage=.975, nominal_family_coverage=.95,
           analysis=sha(Path(__file__)), protocol=sha(OUT / "protocol.json"), test_counts=sha(OUT / "test_counts.npz"),
           source_trials=sha(P41 / "trials.csv.gz"), primary=sha(OUT / "primary_result.csv")))
    print(primary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "test"))
    args = parser.parse_args()
    (train if args.stage == "train" else test)()
