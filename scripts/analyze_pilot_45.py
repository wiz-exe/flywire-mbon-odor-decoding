"""Test the prespecified late target-score reversal against actual donor odor."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analyze_pilot_37 as resample
from analyze_pilot_42 import GZIP, freeze, read_json, sha
from analyze_pilot_44 import DURATIONS, PAIR_KEYS, direction_hit, interval
from run_pilot_39 import CONDITIONS, WINDOWS


OUT = Path(__file__).resolve().parents[1] / "results" / "pilot_45"
N, BOOT, TOL = 6144, 2027010503, 1e-10
READERS = ("target_spikes", "source")
CONTRAST = "source_minus_target"
STRATA = [(d,o) for d in DURATIONS for o in "AB"]


def donor_pairs():
    spec, scores = (read_json(OUT / file) for file in ("protocol.json", "score_check.json"))
    assert spec["plan"] == scores["plan"] == sha(OUT / "PLAN.md")
    assert scores["protocol"] == sha(OUT / "protocol.json") and scores["trials"] == sha(OUT / "trials.csv.gz")
    assert spec["blocks"] == N and spec["bootstrap_seed"] == BOOT and spec["bootstrap_draws"] == 10000
    assert spec["primary_window"]=="late" and spec["primary_subset"]=="all"
    assert spec["primary_coverage"] == spec["secondary_coverage"] == .95
    assert spec["difference_tolerance"] == scores["decision_tolerance"] == TOL
    trials = pd.read_csv(OUT / "trials.csv.gz")
    keys = ["block","duration_ms","input_odor","condition","test_window"]
    order = pd.MultiIndex.from_product([range(1,N+1), DURATIONS, list("AB"), CONDITIONS, WINDOWS], names=keys)
    assert pd.MultiIndex.from_frame(trials[keys]).equals(order)

    donors = trials.loc[trials.condition.isin(("donor_same","donor_opposite"))]
    same = donors.condition == "donor_same"
    assert np.array_equal(donors.state_odor, np.where(same,donors.input_odor,donors.input_odor.map({"A":"B","B":"A"})))
    # Actual donor odor identifies the two states irrespective of source or target calls.
    states = {odor:donors.loc[donors.state_odor==odor].reset_index(drop=True) for odor in "AB"}
    pairs = states["A"][PAIR_KEYS].copy()
    assert pairs.equals(states["B"][PAIR_KEYS])
    assert not pairs.duplicated().any() and pairs.groupby("test_window").size().eq(6*N).all()
    for reader in READERS:
        for odor,state in states.items():
            score = pairs[reader+"_donor_"+odor+"_score"] = state[reader+"_score"]
            call = pairs[reader+"_donor_"+odor+"_call"] = state[reader+"_call"]
            assert np.isfinite(score).all() and call.isin(("A","B","tie")).all()
        delta = pairs[reader+"_donor_odor_delta"] = pairs[reader+"_donor_A_score"]-pairs[reader+"_donor_B_score"]
        pairs[reader+"_donor_odor_hit"] = direction_hit(delta)
    pairs[CONTRAST+"_hit"] = pairs.source_donor_odor_hit-pairs.target_spikes_donor_odor_hit
    pairs.to_csv(OUT/"donor_pairs.csv.gz",index=False,compression=GZIP)
    return pairs


def summarize(pairs):
    rows, block_tables = [], []
    resample.BOOT = BOOT
    for window in WINDOWS:
        group = pairs.loc[pairs.test_window==window]
        blocks = pd.DataFrame(index=pd.RangeIndex(1,N+1,name="block"))
        blocks["eligible"] = 6
        blocks["test_window"] = window
        matrices = {}
        draws = {}
        for reader in READERS:
            wide = group.pivot(index="block",columns=["duration_ms","input_odor"],values=reader+"_donor_odor_hit")
            matrix = wide.loc[blocks.index,STRATA].to_numpy()
            assert matrix.shape == (N,6) and np.isin(matrix,(0.,.5,1.)).all()
            matrices[reader] = matrix
            # bootstrap() restarts from BOOT, so index draws are identical across readers and windows.
            draws[reader] = resample.bootstrap(matrix)
            for kind,value in (("positive",1.), ("negative",0.), ("tied",.5)):
                blocks[reader+"_"+kind] = (matrix==value).sum(axis=1)
        matrices[CONTRAST] = matrices["source"]-matrices["target_spikes"]
        draws[CONTRAST] = draws["source"]-draws["target_spikes"]
        blocks[CONTRAST+"_hit_sum"] = matrices[CONTRAST].sum(axis=1)
        block_tables.append(blocks.reset_index())
        for reader, matrix in matrices.items():
            sample = draws[reader]
            for j,(duration,odor) in enumerate([*STRATA, ("all","all")]):
                # Each block contributes one pair per recipient-odor and duration stratum.
                hit = matrix[:,j] if j<len(STRATA) else matrix.ravel()
                sampled = sample[:,j] if j<len(STRATA) else sample.mean(axis=1)
                row = dict(test_window=window,reader=reader,duration_ms=duration,input_odor=odor,
                           eligible=len(hit),estimate=hit.mean(),**interval(sampled))
                if reader == CONTRAST:
                    row.update(source_higher_hit=int((hit>0).sum()),target_higher_hit=int((hit<0).sum()),
                               same_hit=int((hit==0).sum()))
                else:
                    row.update(positive=int((hit==1).sum()),negative=int((hit==0).sum()),tied=int((hit==.5).sum()))
                rows.append(row)
    pd.concat(block_tables,ignore_index=True).to_csv(OUT/"donor_odor_blocks.csv.gz",index=False,compression=GZIP)
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"donor_odor_rates.csv",index=False)
    primary = table.query("test_window=='late' and reader=='target_spikes' and input_odor=='all'").copy()
    assert len(primary)==1 and primary.eligible.item()==N*6 and primary.valid_bootstrap_draws.item()==10000
    primary["upper_below_half"] = primary.hi<.5
    primary.to_csv(OUT/"primary_result.csv",index=False)
    return table, primary


def plot(table):
    aggregate = table.query("input_odor=='all'").set_index(["reader","test_window"]).sort_index()
    fig,axes = plt.subplots(1,2,figsize=(10.4,4.25),layout="constrained")
    for j,(reader,label,color) in enumerate(zip(READERS,("Hedef ateşlemeleri","Kaynak MBON"),("#007771","#944020"))):
        y,lo,hi = 100*aggregate.loc[reader].reindex(WINDOWS)[["estimate","lo","hi"]].to_numpy().T
        axes[0].errorbar(np.arange(2)+(j-.5)*.14,y,yerr=np.maximum(0,[y-lo,hi-y]),fmt=("o","s")[j],
                         color=color,capsize=4,label=label)
    y,lo,hi = 100*aggregate.loc[CONTRAST].reindex(WINDOWS)[["estimate","lo","hi"]].to_numpy().T
    axes[1].errorbar(np.arange(2),y,yerr=np.maximum(0,[y-lo,hi-y]),fmt="D",color="#4e6173",capsize=4)
    axes[0].set_title("A kokulu donörde daha yüksek puan")
    axes[0].set_ylabel("Yüzde (%95 güven aralığı)")
    axes[1].set_title("Eşlenmiş fark · kaynak eksi hedef")
    axes[1].set_ylabel("Yüzde puan (%95 güven aralığı)")
    for ax,reference in zip(axes,(50,0)):
        ax.axhline(reference,color=".45",lw=1,ls="--")
        ax.set(xticks=[0,1],xticklabels=["375–500 ms","500–625 ms"],xlim=(-.36,1.36))
        ax.margins(y=.18)
        ax.grid(axis="y",alpha=.17)
        ax.spines[["top","right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(OUT/"comparison.png",dpi=175)
    plt.close(fig)


def analyze():
    pairs = donor_pairs()
    table,primary = summarize(pairs)
    plot(table)
    freeze(OUT/"decision.json",dict(upper_below_half=bool(primary.upper_below_half.item()),
           blocks=N,bootstrap_seed=BOOT,draws=10000,coverage=.95,difference_tolerance=TOL,pairs_per_window=N*6,
           analysis=sha(Path(__file__)),plan=sha(OUT/"PLAN.md"),protocol=sha(OUT/"protocol.json"),
           score_check=sha(OUT/"score_check.json"),primary=sha(OUT/"primary_result.csv"),
           donor_odor_rates=sha(OUT/"donor_odor_rates.csv"),paired_calls=sha(OUT/"donor_pairs.csv.gz")))
    print(primary[["test_window","estimate","lo","hi","upper_below_half"]].to_string(index=False),flush=True)


if __name__=="__main__":
    analyze()
