"""Estimate the whole-block paired Pilot 48 vs Pilot 46 ranking difference."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prepare_pilot_91 import METRICS, OUT, P89, P90, read, sha


def with_overall(condition_means):
    return np.concatenate((condition_means,condition_means.mean(axis=-2,keepdims=True)),axis=-2)


def resample(hits, spec):
    blocks, conditions, metrics = hits.shape
    rng = np.random.default_rng(spec["bootstrap_seed"])
    draws = spec["bootstrap_draws"]
    estimates = np.empty((draws,conditions+1,metrics))
    double_credit = (2*hits).astype(np.int64).reshape(blocks,-1)
    for start in range(0,draws,40):
        batch = min(40,draws-start)
        sampled = rng.integers(blocks,size=(batch,blocks))
        offsets = np.arange(batch)[:,None]*blocks
        weights = np.bincount((sampled+offsets).ravel(),minlength=batch*blocks).reshape(batch,blocks)
        by_condition = (weights.astype(float) @ double_credit / (2*blocks)).reshape(batch,conditions,metrics)
        estimates[start:start+batch] = with_overall(by_condition)
    return estimates


def plot(compare):
    fig,ax = plt.subplots(figsize=(7.1,2.85),layout="constrained")
    for row,y,color,marker in zip(compare.itertuples(index=False),[1,0],["#596b7e","#00756c"],["o","D"],strict=True):
        mean, lo, hi = np.array((row.estimate,row.lo95,row.hi95))*100
        ax.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],fmt=marker,color=color,capsize=5,ms=7,lw=1.5)
    ax.axvline(0,color="#777",ls="--",lw=1)
    ax.set(yticks=[1,0],yticklabels=["Pilot 48 · 40/41 arşivi","Pilot 91 · 89 arşivi"],
           ylim=(-.48,1.48),xlabel="Kimyasal girdi eksi hedef ateşlemesi (yüzde puan)")
    ax.set_title("Aynı alıcıda A donörünü doğru sıralama farkı",loc="left")
    ax.grid(axis="x",alpha=.22)
    ax.spines[["top","right"]].set_visible(False)
    fig.supxlabel("Çubuklar, iki okuyucuyu birlikte taşıyan tam bloklardan %95 güven aralıklarını gösterir.",fontsize=8.5)
    fig.savefig(OUT/"comparison.png",dpi=190)
    plt.close(fig)


def main():
    spec = read(OUT/"protocol.json")
    audit = read(OUT/"score_audit.json")
    old = read(OUT/"historical_audit.json")
    assert tuple(spec["metrics"])==METRICS and spec["plan"]==sha(OUT/"PLAN.md")
    assert sha(OUT/"historical_audit.json")==spec["historical_audit_sha256"]
    assert audit["protocol_sha256"]==sha(OUT/"protocol.json") and audit["pairs_sha256"]==sha(OUT/"donor_pairs.csv.gz")
    assert audit["chemical_decisions_matched_to_pilot90"]==spec["pairs"]==36864
    pairs = pd.read_csv(OUT/"donor_pairs.csv.gz")
    keys = ["block","duration_ms","input_odor"]
    levels = [range(1,spec["blocks"]+1),spec["durations_ms"],spec["input_odors"]]
    assert pd.MultiIndex.from_frame(pairs[keys]).equals(pd.MultiIndex.from_product(levels,names=keys))
    assert pairs.pilot.eq(89).all() and pairs.test_window.eq("late").all()
    labels = [(d,o) for d in levels[1] for o in levels[2]] + [("all","all")]
    hits = pairs[[k+"_hit" for k in METRICS]].to_numpy().reshape(spec["blocks"],6,3)
    assert np.isin(hits[:,:,:2],[0,.5,1]).all()
    np.testing.assert_array_equal(hits[:,:,2],hits[:,:,0]-hits[:,:,1])
    point = with_overall(hits.mean(axis=0))
    samples = resample(hits,spec)
    lo,hi = np.quantile(samples,spec["quantiles"],axis=0)
    summaries = []
    for c,(duration,odor) in enumerate(labels):
        selected = hits if c==6 else hits[:,c:c+1]
        for m,metric in enumerate(METRICS):
            rows = dict(duration_ms=duration,input_odor=odor,metric=metric,pairs=selected[:,:,m].size,
                        estimate=point[c,m],lo95=lo[c,m],hi95=hi[c,m])
            summaries.append(rows)
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT/"summary.csv",index=False)
    blocks = pd.DataFrame(hits.mean(axis=1),columns=METRICS)
    blocks.insert(0,"block",np.arange(1,spec["blocks"]+1))
    blocks.to_csv(OUT/"block_results.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    np.savez_compressed(OUT/"bootstrap.npz",estimates=samples,metrics=METRICS,seed=spec["bootstrap_seed"],
                        duration_ms=[str(d) for d,_ in labels],input_odor=[o for _,o in labels])
    categories = [0.,.5,1.]
    tally = pd.crosstab(pairs.chemical_hit,pairs.target_spikes_hit).reindex(index=categories,columns=categories,fill_value=0)
    tally = tally.rename_axis(index="chemical_credit",columns="target_spikes_credit").stack().rename("pairs").reset_index()
    tally.to_csv(OUT/"joint_outcomes.csv",index=False)
    assert tally.pairs.sum()==spec["pairs"]

    historic = dict(pilot=48,archive="40/41",blocks=2*old["within_pilot_blocks"],pairs=old["physical_pairs"],
                    estimate=old["estimate"],lo95=old["lo95"],hi95=old["hi95"])
    current = dict(pilot=91,archive="89",blocks=spec["blocks"],pairs=spec["pairs"],estimate=point[-1,2],
                   lo95=lo[-1,2],hi95=hi[-1,2])
    for m,key in enumerate(METRICS[:2]):
        prior=old["readers"][key]
        for field,historical_value,current_value in (
            ("wins",prior["wins"],int((hits[:,:,m]==1).sum())),
            ("ties",prior["ties"],int((hits[:,:,m]==.5).sum())),
            ("rate",prior["rate"],point[-1,m]),("lo95",prior["lo95"],lo[-1,m]),("hi95",prior["hi95"],hi[-1,m])):
            historic[key+"_"+field]=historical_value
            current[key+"_"+field]=current_value
    assert current["chemical_wins"]==22763 and current["chemical_ties"]==0
    compare = pd.DataFrame([historic,current])
    compare.to_csv(OUT/"comparison.csv",index=False)
    plot(compare)
    decision = dict(primary_metric=METRICS[-1],estimate=point[-1,2],lo95=lo[-1,2],hi95=hi[-1,2],
                    lower_above_zero=bool(lo[-1,2]>0),archive_pilot=89,same_cohort_pilots=[89,90,91],
                    chemical_result_previously_known=True,previously_known_chemical_wins=22763,
                    pairs=spec["pairs"],blocks=spec["blocks"],bootstrap_draws=spec["bootstrap_draws"],
                    bootstrap_seed=spec["bootstrap_seed"],protocol_sha256=sha(OUT/"protocol.json"),
                    code_sha256=sha(Path(__file__)),score_audit_sha256=sha(OUT/"score_audit.json"),
                    previous_decisions={str(n):sha(folder/"decision.json") for n,folder in ((89,P89),(90,P90))},
                    files={name:sha(OUT/name) for name in ("summary.csv","comparison.csv","joint_outcomes.csv",
                               "comparison.png","block_results.csv.gz","bootstrap.npz","donor_pairs.csv.gz")})
    (OUT/"decision.json").write_text(json.dumps(decision,indent=2)+"\n",encoding="utf8")
    print(compare.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
