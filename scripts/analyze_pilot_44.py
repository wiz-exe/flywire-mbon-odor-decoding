"""Evaluate source-oriented score shifts among stable target calls and unconditional donor-odor scores."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analyze_pilot_43 as prior
from analyze_pilot_42 import GZIP, READERS, freeze, read_json, sha
from run_pilot_39 import CONDITIONS, WINDOWS


OUT = Path(__file__).resolve().parents[1] / "results" / "pilot_44"
N, BOOT, TOL = 6144, 2027010403, 1e-10
DURATIONS = (125, 250, 375)
PAIR_KEYS = ["block", "duration_ms", "input_odor", "test_window"]


def direction_hit(delta):
    return np.select([delta > TOL, delta < -TOL], [1., 0.], .5)


def paired_trials():
    spec, scores = (read_json(OUT / f) for f in ("protocol.json", "score_check.json"))
    assert spec["plan"] == scores["plan"] == sha(OUT / "PLAN.md")
    assert scores["protocol"] == sha(OUT / "protocol.json") and scores["trials"] == sha(OUT / "trials.csv.gz")
    assert spec["blocks"] == N and spec["bootstrap_seed"] == BOOT and spec["bootstrap_draws"] == 10000
    assert spec["primary_window"] == "late" and spec["primary_subset"] == "target_stable"
    assert spec["difference_tolerance"] == scores["decision_tolerance"] == TOL
    assert spec["primary_coverage"] == spec["secondary_coverage"] == .95
    trials = pd.read_csv(OUT / "trials.csv.gz")
    keys = ["block", "duration_ms", "input_odor", "condition", "test_window"]
    order = pd.MultiIndex.from_product([range(1, N+1), DURATIONS, list("AB"), CONDITIONS, WINDOWS], names=keys)
    assert pd.MultiIndex.from_frame(trials[keys]).equals(order)
    same = trials.loc[trials.condition == "donor_same"].reset_index(drop=True)
    opposite = trials.loc[trials.condition == "donor_opposite"].reset_index(drop=True)
    assert same[PAIR_KEYS].equals(opposite[PAIR_KEYS])
    pairs = same[PAIR_KEYS].copy()
    a = pairs["source_same"] = same.source_call
    b = pairs["source_opposite"] = opposite.source_call
    assert a.isin(["A", "B"]).all() and b.isin(["A", "B"]).all()
    selected = pairs["eligible"] = a != b
    pairs["direction"] = np.select([selected & (a=="A"), selected & (a=="B")], prior.DIRECTIONS, "ineligible")
    for reader in READERS:
        left = pairs[reader+"_score_same"] = same[reader+"_score"]
        right = pairs[reader+"_score_opposite"] = opposite[reader+"_score"]
        u = pairs[reader+"_call_same"] = same[reader+"_call"]
        v = pairs[reader+"_call_opposite"] = opposite[reader+"_call"]
        assert np.isfinite(left).all() and np.isfinite(right).all()
        assert u.isin(["A","B","tie"]).all() and v.isin(["A","B","tie"]).all()
        difference = left - right
        # Same-odor donors share the recipient odor, regardless of the source decoder's call.
        odor_delta = pairs[reader+"_donor_odor_delta"] = difference * np.where(same.input_odor=="A", 1, -1)
        pairs[reader+"_donor_odor_hit"] = direction_hit(odor_delta)
        delta = pairs[reader+"_oriented_delta"] = (difference * np.where(a=="A", 1, -1)).where(selected)
        pairs[reader+"_direction_hit"] = np.where(selected, direction_hit(delta), np.nan)
        pairs[reader+"_crossing"] = np.select(
            [~selected, (u=="tie") | (v=="tie"), (u==a) & (v==b), (u==b) & (v==a),
             (u=="A") & (v=="A"), (u=="B") & (v=="B")],
            ["ineligible","any_tie","tracked","reversed","stable_A","stable_B"], "unclassified")
        assert not pairs[reader+"_crossing"].eq("unclassified").any()
    pairs["target_subset"] = pairs.target_spikes_crossing.map(
        {"ineligible":"ineligible","stable_A":"target_stable","stable_B":"target_stable",
         "tracked":"target_changed","reversed":"target_changed","any_tie":"target_tie"})
    assert pairs.target_subset.notna().all() and pairs.groupby("test_window").size().eq(6*N).all()
    pairs.to_csv(OUT / "donor_pairs.csv.gz", index=False, compression=GZIP)
    selection = pairs.groupby(["test_window","duration_ms","input_odor","direction","target_subset"]).size()
    selection.rename("pairs").to_csv(OUT / "pair_selection.csv")
    full = pd.crosstab(pairs.test_window, pairs.target_subset).reindex(
        columns=["ineligible","target_stable","target_changed","target_tie"], fill_value=0)
    assert full.sum(axis=1).eq(6*N).all()
    full.rename(columns={"ineligible":"no_source_flip"}).assign(all_pairs=6*N).to_csv(OUT / "pair_flow.csv")
    return pairs


def interval(draws):
    assert len(draws) == 10000 and np.isfinite(draws).all()
    return dict(zip(("lo","hi"), np.quantile(draws, [.025,.975])), coverage=.95, valid_bootstrap_draws=len(draws))


def source_summary(pairs):
    prior.OUT, prior.N, prior.SUBSETS = OUT, N, ("target_stable",)
    eligible = pairs.loc[pairs.eligible]
    prior.crossing_counts(eligible)
    counts = prior.count_blocks(eligible)
    rows = []
    for window in WINDOWS:
        group = counts.xs((window, "target_stable"), level=("test_window","subset"))
        matrix = np.column_stack([group.xs(d).to_numpy(dtype=float) for d in prior.DIRECTIONS])
        cols = len(group.columns)
        observed = matrix.sum(axis=0).reshape(1, 2, cols)
        sampled = prior.resample.bootstrap(matrix).reshape(10000, 2, cols)
        den = group.columns.get_loc("eligible_count")
        assert np.all(sampled[..., den] > 0)
        def rates(data):
            estimates = {}
            for reader in READERS:
                pos, tied = (group.columns.get_loc(reader+"_"+kind) for kind in ("positive","tied"))
                directional = (data[...,pos] + .5*data[...,tied])/data[...,den]
                estimates[reader] = np.column_stack((directional.mean(axis=1), directional))
            estimates[prior.DIFFERENCE] = estimates[READERS[0]] - estimates[READERS[1]]
            return estimates
        observed_rates, sampled_rates = rates(observed), rates(sampled)
        for reader in (*READERS, prior.DIFFERENCE):
            for j, direction in enumerate(("balanced", *prior.DIRECTIONS)):
                rows.append(dict(test_window=window, subset="target_stable", direction=direction, reader=reader,
                                 estimate=observed_rates[reader][0,j], **interval(sampled_rates[reader][:,j])))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "orientation_rates.csv", index=False)
    primary = summary.query("test_window=='late' and reader=='target_spikes' and direction=='balanced'").copy()
    assert len(primary)==1
    primary["lower_above_half"] = primary.lo>.5
    primary.to_csv(OUT / "primary_result.csv", index=False)
    return summary, primary


def odor_summary(pairs):
    strata = [(d,o) for d in DURATIONS for o in "AB"]
    rows, block_tables = [], []
    for window in WINDOWS:
        group = pairs.loc[pairs.test_window==window]
        blocks = pd.DataFrame(index=pd.RangeIndex(1, N+1, name="block"))
        blocks["eligible"] = 6
        blocks["test_window"] = window
        for reader in READERS:
            hits = group.pivot(index="block", columns=["duration_ms","input_odor"], values=reader+"_donor_odor_hit")
            matrix = hits.loc[blocks.index, strata].to_numpy()
            assert matrix.shape == (N,6) and np.isin(matrix, (0.,.5,1.)).all()
            for kind,value in (("positive",1),("tied",.5),("negative",0)):
                blocks[reader+"_"+kind] = (matrix==value).sum(axis=1)
            draws = prior.resample.bootstrap(matrix)
            # Every block has exactly one matched pair for each of the six recipient strata.
            for j,(duration,odor) in enumerate([*strata, ("all","all")]):
                hit = matrix[:,j] if j<6 else matrix.ravel()
                sampled = draws[:,j] if j<6 else draws.mean(axis=1)
                rows.append(dict(test_window=window, reader=reader, duration_ms=duration, input_odor=odor,
                                 eligible=len(hit), positive=int((hit==1).sum()), negative=int((hit==0).sum()),
                                 tied=int((hit==.5).sum()), estimate=hit.mean(), **interval(sampled)))
        block_tables.append(blocks.reset_index())
    pd.concat(block_tables, ignore_index=True).to_csv(OUT / "donor_odor_blocks.csv.gz", index=False, compression=GZIP)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "donor_odor_rates.csv", index=False)
    return table


def plot(source, odor):
    panels = [source.query("direction=='balanced'"), odor.query("input_odor=='all'")]
    titles = ["Kaynak kararıyla puan yönü\nHedefin kararı sabit kalan dönüşler",
              "A kokulu donörde daha yüksek puan\nTüm alıcı çiftleri"]
    fig, axes = plt.subplots(1, 2, figsize=(10.1,4.2), layout="constrained")
    for ax,frame,title in zip(axes,panels,titles):
        for j,(reader,label,color) in enumerate(zip(READERS, ("Hedef ateşlemeleri","Kimyasal girdi"), ("#007771","#944020"))):
            data = frame.query("reader==@reader").set_index("test_window").loc[list(WINDOWS)]
            y,lo,hi = 100*data[["estimate","lo","hi"]].to_numpy().T
            ax.errorbar(np.arange(2)+(j-.5)*.13,y,yerr=np.maximum(0,[y-lo,hi-y]),fmt=("o","s")[j],
                        capsize=4,label=label,color=color)
        bound = frame[frame.reader.isin(READERS)][["lo","hi"]].to_numpy()*100
        low = min(50.,bound.min())-2
        high = max(50.,bound.max())+2
        ax.set(xticks=[0,1],xticklabels=["375–500 ms","500–625 ms"],xlim=(-.35,1.35),
               ylim=(max(0,np.floor(low)), min(100,np.ceil(high))),title=title,ylabel="Yüzde (%95 güven aralığı)")
        ax.axhline(50,color=".45",lw=1,ls="--")
        ax.grid(axis="y",alpha=.17)
        ax.spines[["top","right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(OUT / "comparison.png",dpi=175)
    plt.close(fig)


def analyze():
    prior.resample.BOOT = BOOT
    pairs = paired_trials()
    source, primary = source_summary(pairs)
    odor = odor_summary(pairs)
    plot(source,odor)
    freeze(OUT / "decision.json", dict(late_stable_above_half=bool(primary.lower_above_half.item()),
           blocks=N, bootstrap_seed=BOOT, draws=10000, coverage=.95, direction_tolerance=TOL,
           analysis=sha(Path(__file__)), plan=sha(OUT/"PLAN.md"), protocol=sha(OUT/"protocol.json"),
           score_check=sha(OUT/"score_check.json"), primary=sha(OUT/"primary_result.csv"),
           orientation_rates=sha(OUT/"orientation_rates.csv"), donor_odor_rates=sha(OUT/"donor_odor_rates.csv"),
           paired_calls=sha(OUT/"donor_pairs.csv.gz")))
    print(primary.to_string(index=False), flush=True)


if __name__=="__main__":
    analyze()
