"""Test whether paired donor score shifts follow the source reversal in the Pilot 40 blocks."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analyze_pilot_37 as resample
from analyze_pilot_42 import GZIP, READERS, freeze, read_json, sha
from run_pilot_39 import CONDITIONS, WINDOWS


OUT = Path(__file__).resolve().parents[1] / "results" / "pilot_43"
N, BOOT, TOL = 1536, 2027010303, 1e-10
DIRECTIONS = ("A_to_B", "B_to_A")
SUBSETS = ("all", "target_stable", "target_changed")
DIFFERENCE = "target_spikes_minus_chemical"
CROSSINGS = ("tracked", "reversed", "stable_A", "stable_B", "any_tie")


def paired_trials():
    spec = read_json(OUT / "protocol.json")
    provenance = read_json(OUT / "score_check.json")
    assert spec["plan"] == provenance["plan"] == sha(OUT / "PLAN.md")
    assert provenance["protocol"] == sha(OUT / "protocol.json")
    assert spec["blocks"] == N and spec["bootstrap_draws"] == 10000 and spec["bootstrap_seed"] == BOOT
    assert spec["difference_tolerance"] == TOL and spec["component_coverage"] == .975 and spec["secondary_coverage"] == .95
    assert provenance["trials"] == sha(OUT / "trials.csv.gz") and provenance["decision_tolerance"] == TOL
    trials = pd.read_csv(OUT / "trials.csv.gz", float_precision="round_trip")
    row_keys = ["block", "duration_ms", "input_odor", "condition", "test_window"]
    order = pd.MultiIndex.from_product([range(1, N+1), (125, 250, 375), list("AB"), CONDITIONS, WINDOWS],
                                       names=row_keys)
    assert pd.MultiIndex.from_frame(trials[row_keys]).equals(order)
    pair_keys = ["block", "duration_ms", "input_odor", "test_window"]
    same = trials.loc[trials.condition == "donor_same"].reset_index(drop=True)
    opposite = trials.loc[trials.condition == "donor_opposite"].reset_index(drop=True)
    assert same[pair_keys].equals(opposite[pair_keys])
    pairs = same[pair_keys].copy()
    a = pairs["source_same"] = same.source_call
    b = pairs["source_opposite"] = opposite.source_call
    assert a.isin(["A", "B"]).all() and b.isin(["A", "B"]).all()
    eligible = pairs["eligible"] = a != b
    pairs["direction"] = np.select([eligible & (a == "A"), eligible & (a == "B")], DIRECTIONS, "ineligible")
    for reader in READERS:
        score_same = pairs[reader+"_score_same"] = same[reader+"_score"]
        score_opposite = pairs[reader+"_score_opposite"] = opposite[reader+"_score"]
        u = pairs[reader+"_call_same"] = same[reader+"_call"]
        v = pairs[reader+"_call_opposite"] = opposite[reader+"_call"]
        assert u.isin(["A", "B", "tie"]).all() and v.isin(["A", "B", "tie"]).all()
        assert np.isfinite(score_same).all() and np.isfinite(score_opposite).all()
        # Score in the source-A state minus score in the source-B state.
        delta = ((score_same - score_opposite) * np.where(a == "A", 1, -1)).where(eligible)
        pairs[reader+"_oriented_delta"] = delta
        pairs[reader+"_direction_hit"] = np.where(
            eligible, np.select([delta > TOL, delta < -TOL], [1., 0.], .5), np.nan)
        pairs[reader+"_crossing"] = np.select(
            [~eligible, (u == "tie") | (v == "tie"), (u == a) & (v == b),
             (u == b) & (v == a), (u == "A") & (v == "A"), (u == "B") & (v == "B")],
            ["ineligible", "any_tie", "tracked", "reversed", "stable_A", "stable_B"], "unclassified")
        assert not pairs[reader+"_crossing"].eq("unclassified").any()
    pairs["target_subset"] = pairs.target_spikes_crossing.map(
        {"tracked":"target_changed", "reversed":"target_changed", "stable_A":"target_stable",
         "stable_B":"target_stable", "any_tie":"target_tie", "ineligible":"ineligible"})
    assert pairs.target_subset.notna().all()
    pairs.to_csv(OUT / "donor_pairs.csv.gz", index=False, compression=GZIP)
    return pairs.loc[eligible].copy()


def count_blocks(pairs):
    groups = ["test_window", "subset", "direction", "block"]
    order = pd.MultiIndex.from_product([WINDOWS, SUBSETS, DIRECTIONS, range(1, N+1)], names=groups)
    # Both readers use identical target-defined subsets, including in the paired differences.
    tagged = pd.concat([pairs.assign(subset="all"), pairs.assign(subset=pairs.target_subset)], ignore_index=True)
    tagged = tagged.loc[tagged.subset.isin(SUBSETS)].copy()
    tagged["eligible_count"] = 1
    cols = ["eligible_count"]
    for reader in READERS:
        hit = tagged[reader+"_direction_hit"]
        for kind, value in (("positive", 1), ("negative", 0), ("tied", .5)):
            key = reader+"_"+kind
            tagged[key] = (hit == value).astype(np.int32)
            cols.append(key)
    counts = tagged.groupby(groups, sort=False)[cols].sum().reindex(order, fill_value=0)
    counts.to_csv(OUT / "block_counts.csv.gz", compression=GZIP)
    pooled = counts.groupby(level=groups[:-1], sort=False).sum()
    summaries = []
    for reader in READERS:
        frame = pooled.filter(like=reader+"_").rename(columns=lambda s:s.removeprefix(reader+"_"))
        frame.insert(0, "eligible", pooled.eligible_count)
        assert ((frame.positive + frame.negative + frame.tied) == frame.eligible).all()
        summaries.append(frame.assign(reader=reader))
    pd.concat(summaries).reset_index().to_csv(OUT / "direction_counts.csv", index=False)
    return counts


def summarize(counts):
    # Reinitializing the shared block bootstrap with the same seed at each stratum pairs all draws.
    resample.BOOT = BOOT
    rows = []
    for window in WINDOWS:
        for subset in SUBSETS:
            stratum = counts.xs((window, subset), level=("test_window", "subset"))
            matrix = np.column_stack([stratum.xs(d).to_numpy(dtype=float) for d in DIRECTIONS])
            columns = len(stratum.columns)
            observed = matrix.sum(axis=0).reshape(1, len(DIRECTIONS), columns)
            sampled = resample.bootstrap(matrix).reshape(10000, len(DIRECTIONS), columns)

            def rates(array):
                denominator = array[..., stratum.columns.get_loc("eligible_count")]
                ans = {}
                for reader in READERS:
                    positive = array[..., stratum.columns.get_loc(reader+"_positive")]
                    tie = array[..., stratum.columns.get_loc(reader+"_tied")]
                    by_dir = np.divide(positive+.5*tie, denominator,
                                       out=np.full_like(positive, np.nan), where=denominator > 0)
                    ans[reader] = np.column_stack((by_dir.mean(axis=1), by_dir))
                ans[DIFFERENCE] = ans[READERS[0]] - ans[READERS[1]]
                return ans

            point, draws = rates(observed), rates(sampled)
            for reader in (*READERS, DIFFERENCE):
                for i, direction in enumerate(("balanced", *DIRECTIONS)):
                    coverage = .975 if subset == "all" and direction == "balanced" else .95
                    q = (1-coverage)/2
                    samples = draws[reader][:, i]
                    # Undefined directional denominators invalidate that draw for this estimator.
                    valid_draws = int(np.isfinite(samples).sum())
                    lo, hi = np.quantile(samples, [q, 1-q]) if valid_draws == len(samples) else (np.nan, np.nan)
                    rows.append(dict(test_window=window, subset=subset, reader=reader, direction=direction,
                                     estimate=point[reader][0, i], lo=lo, hi=hi, coverage=coverage,
                                     valid_bootstrap_draws=valid_draws))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "orientation_rates.csv", index=False)
    primary = table.query("reader=='target_spikes' and subset=='all' and direction=='balanced'").copy()
    assert len(primary) == 2 and primary.valid_bootstrap_draws.eq(10000).all()
    primary["lower_above_half"] = primary.lo > .5
    primary.to_csv(OUT / "primary_result.csv", index=False)
    return table, primary


def crossing_counts(pairs):
    rows = []
    for (window, direction), group in pairs.groupby(["test_window", "direction"]):
        for reader in READERS:
            n = group[reader+"_crossing"].value_counts().reindex(CROSSINGS, fill_value=0)
            assert n.sum() == len(group)
            rows.append(dict(test_window=window, direction=direction, reader=reader, eligible=len(group), **n))
    frame = pd.DataFrame(rows)
    sums = frame.groupby(["test_window", "reader"], as_index=False)[["eligible", *CROSSINGS]].sum()
    pd.concat([frame, sums.assign(direction="all")]).to_csv(OUT / "crossing_counts.csv", index=False)


def plot(rates):
    frame = rates.query("direction=='balanced'").set_index(["subset","reader","test_window"]).sort_index()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.4), layout="constrained", sharey=True)
    names = ("Tüm kaynak dönüşleri", "Hedef kararı sabit", "Hedef kararı değişti")
    for ax, subset, name in zip(axes, SUBSETS, names):
        for j, (reader, label, color) in enumerate(zip(READERS, ("Hedef ateşlemeleri", "Kimyasal girdi"),
                                                        ("#007771", "#944020"))):
            values = frame.loc[(subset, reader), :].reindex(WINDOWS)
            y, lo, hi = 100*values[["estimate","lo","hi"]].to_numpy().T
            ax.errorbar(np.arange(2)+(j-.5)*.14, y, yerr=np.maximum(0, [y-lo, hi-y]),
                        fmt=("o","s")[j], capsize=4, color=color, label=label)
        ax.axhline(50, color=".45", lw=1, ls="--")
        ax.set(xticks=[0,1], xticklabels=["375–500 ms","500–625 ms"], xlim=(-.38,1.38), ylim=(0,101),
               title=name + ("\n%97,5 güven aralığı" if subset == "all" else "\n%95 güven aralığı"))
        ax.grid(axis="y", alpha=.17)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Kaynak yönüyle dengeli puan uyumu (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(OUT / "comparison.png", dpi=170)
    plt.close(fig)


def analyze():
    pairs = paired_trials()
    crossing_counts(pairs)
    counts = count_blocks(pairs)
    rates, primary = summarize(counts)
    plot(rates)
    freeze(OUT / "decision.json", dict(both_windows_above_half=bool(primary.lower_above_half.all()),
        blocks=N, bootstrap_seed=BOOT, draws=10000, component_coverage=.975, nominal_family_coverage=.95,
        direction_tolerance=TOL, analysis=sha(Path(__file__)), plan=sha(OUT / "PLAN.md"), protocol=sha(OUT/"protocol.json"),
        scores=sha(OUT / "score_check.json"), primary=sha(OUT / "primary_result.csv"),
        orientation_rates=sha(OUT / "orientation_rates.csv"), paired_calls=sha(OUT / "donor_pairs.csv.gz")))
    print(primary.to_string(index=False), flush=True)


if __name__ == "__main__":
    analyze()
