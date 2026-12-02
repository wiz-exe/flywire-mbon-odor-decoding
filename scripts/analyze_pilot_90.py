"""Compare the two donor ranking schemes and single-presentation accuracy on fixed scores."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pilot_90_statistics as statistics
from prepare_pilot_90 import OUT, P89, READERS, METRICS, read, sha


def summarize(result, spec):
    summaries, rank_rows, blocks = [], [], []
    groups = list(zip(spec["duration_ms"], spec["input_odor"], strict=True))
    for r, reader in enumerate(READERS):
        for c, (duration, odor) in enumerate([*groups, ("all","all")]):
            identifiers = dict(reader=reader, duration_ms=duration, input_odor=odor)
            for m, metric in enumerate(METRICS):
                summaries.append(dict(**identifiers,metric=metric,estimate=result.point[r,c,m],
                                      lo95=result.lo95[r,c,m],hi95=result.hi95[r,c,m]))
            rank = result.rank_counts[r].sum(axis=0) if c == len(groups) else result.rank_counts[r,c]
            for metric, (wins,ties,total) in zip(METRICS[:2],rank,strict=True):
                rank_rows.append(dict(**identifiers,metric=metric,wins=wins,ties=ties,total=total,losses=total-wins-ties))
            if c == len(groups):
                continue
            anchors = result.cross_by_block[r,:,c,:,:]
            blocks.append(pd.DataFrame(dict(**identifiers,block=np.arange(1,spec["blocks"]+1),
                **dict(zip(METRICS,result.block_values[r,:,c].T,strict=True)),
                cross_A_anchor_wins=anchors[:,0,0],cross_A_anchor_ties=anchors[:,0,1],
                cross_B_anchor_wins=anchors[:,1,0],cross_B_anchor_ties=anchors[:,1,1],
                single_A_credit=(1+result.single_class[r,:,c,0])/2,single_B_credit=(1+result.single_class[r,:,c,1])/2)))
    return pd.DataFrame(summaries), pd.DataFrame(rank_rows), pd.concat(blocks,ignore_index=True)


def plot(result):
    fig, (rates, gain) = plt.subplots(2,1,figsize=(7.6,5.8),layout="constrained",
                                      gridspec_kw={"height_ratios":[1.55,1]})
    locations = np.arange(3)
    for r, (label, color, marker) in enumerate((("Pilot 51","#146780","o"),("Pilot 48","#a54f27","s"))):
        y,lo,hi=(a[r,-1]*100 for a in (result.point,result.lo95,result.hi95))
        offset=(-.07,.07)[r]
        rates.errorbar(locations+offset,y[:3],yerr=np.vstack([y[:3]-lo[:3],hi[:3]-y[:3]]),
                       fmt=marker,color=color,ms=6,capsize=4,label=label)
        gain.errorbar(y[3],1-r,xerr=[[y[3]-lo[3]],[hi[3]-y[3]]],fmt=marker,color=color,ms=6,capsize=4)
    rates.axhline(50,ls="--",color="#666666",lw=1)
    rates.set(xticks=locations,xticklabels=["Aynı blokta\nA/B sıralaması","Farklı bloklarda\nA/B sıralaması",
                                          "Sabit eşikte\ntek sunum"],xlim=(-.45,2.45),ylabel="Başarı (%)")
    rates.set_title("Aynı kimyasal girdi puanıyla üç ölçüm",loc="left")
    rates.legend(frameon=False)
    gain.axvline(0,ls="--",color="#666666",lw=1)
    gain.set(yticks=[0,1],yticklabels=["Pilot 48","Pilot 51"],ylim=(-.5,1.5),xlabel="Aynı blok eksi farklı blok (yüzde puan)")
    gain.set_title("Blok içinde eşlemenin sıralamaya katkısı",loc="left")
    for ax, axis in ((rates,"y"),(gain,"x")):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis=axis,alpha=.2)
    fig.supxlabel("Çubuklar 6.144 tam bloktan hesaplanan %95 güven aralıklarıdır.",fontsize=9)
    fig.savefig(OUT/"pairing.png",dpi=190)
    plt.close(fig)


def main():
    spec = read(OUT/"protocol.json")
    assert spec["plan"] == sha(OUT/"PLAN.md") and tuple(spec["metrics"]) == METRICS == statistics.METRICS
    assert spec["source_files"]["pilot_89/decision.json"] == sha(P89/"decision.json")
    audit = read(OUT/"score_audit.json")
    assert audit["scores_sha256"] == sha(OUT/"scores.npz") and audit["protocol_sha256"] == sha(OUT/"protocol.json")
    with np.load(OUT/"scores.npz",allow_pickle=False) as z:
        assert tuple(z["readers"]) == READERS == tuple(spec["readers"])
        assert z["donor_odor"].tolist() == list("AB") and z["block"].tolist() == list(range(1,spec["blocks"]+1))
        assert z["duration_ms"].tolist() == spec["duration_ms"] and z["input_odor"].tolist() == spec["input_odor"]
        assert z["thresholds"].tolist() == spec["thresholds"] and z["tolerance"].item() == spec["tolerance"]
        scores = np.stack([z[key] for key in READERS])
    assert scores.shape == (2,6144,6,2)
    result = statistics.analyze_scores(scores,spec["thresholds"],draws=spec["bootstrap_draws"],
                                       seed=spec["bootstrap_seed"],tolerance=spec["tolerance"])
    summary, counts, blocks = summarize(result,spec)
    assert len(summary)==56 and len(counts)==28 and len(blocks)==2*6144*6
    original = pd.read_csv(P89/"reader_results.csv").query("pilot==89 and reader=='chemical'").iloc[0]
    assert abs(result.point[0,-1,2]-original.balanced_accuracy)<1e-14
    summary.to_csv(OUT/"summary.csv",index=False,lineterminator="\n")
    counts.to_csv(OUT/"rank_counts.csv",index=False,lineterminator="\n")
    blocks.to_csv(OUT/"block_metrics.csv.gz",index=False,compression={"method":"gzip","mtime":0},lineterminator="\n")
    np.savez_compressed(OUT/"bootstrap.npz",estimates=result.bootstrap,metrics=METRICS,readers=READERS,
                        duration_ms=[*map(str,spec["duration_ms"]),"all"],input_odor=[*spec["input_odor"],"all"],
                        seed=spec["bootstrap_seed"])
    plot(result)
    gain,lo,hi = (float(a[0,-1,-1]) for a in (result.point,result.lo95,result.hi95))
    decision = dict(reader=READERS[0],primary=METRICS[3],estimate=gain,lo95=lo,hi95=hi,lower_above_zero=lo>0,
                    blocks=6144,total_physical_conditions=6,presentations=73728,bootstrap_draws=spec["bootstrap_draws"],
                    discarded_degenerate_draws=result.degenerate_draws,prior_decision_sha256=sha(P89/"decision.json"),
                    protocol_sha256=sha(OUT/"protocol.json"),score_audit_sha256=sha(OUT/"score_audit.json"),
                    code_sha256=sha(Path(__file__)),statistics_sha256=sha(Path(statistics.__file__)),
                    files={name:sha(OUT/name) for name in ("summary.csv","rank_counts.csv","block_metrics.csv.gz","bootstrap.npz","pairing.png")})
    (OUT/"decision.json").write_text(json.dumps(decision,indent=2)+"\n",encoding="utf8")
    print(summary.loc[summary.input_odor.eq("all")].to_string(index=False),flush=True)


if __name__ == "__main__":
    main()
