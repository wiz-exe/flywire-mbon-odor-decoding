"""Apply the frozen reader to three paired inputs and bootstrap complete recipient-donor blocks."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_pilot_24 import decisions
import analyze_pilot_37 as bootstrap_model
from check_pilot_34 import paired_values
from run_pilot_39 import WINDOWS,CONDITIONS
from run_pilot_40 import OUT,N,BOOT,f

ARMS=("mbon","all_inputs","centered")
LABELS=np.array(["B","tie","A"])
CONTRASTS=(("centered","all_inputs"),("centered","mbon"),("all_inputs","mbon"))


def draws(frame):
    bootstrap_model.BOOT=BOOT
    return bootstrap_model.bootstrap(frame.to_numpy(dtype=float))


def score():
    lock=f.old.read_json(OUT/"protocol.json")
    raw=f.old.read_json(OUT/"raw_check.json")
    for filename,sha in (("signed_inputs.npz",raw["inputs"]),("frozen_mean.npz",lock["mean_sha"]),
                         ("fixed_correction.npz",lock["correction"]),("recovery_reader.npz",lock["reader"])):
        assert f.sha(OUT/filename)==sha
    assert raw["protocol"]==f.sha(OUT/"protocol.json")
    with np.load(OUT/"signed_inputs.npz") as z,np.load(OUT/"frozen_mean.npz") as m,np.load(OUT/"recovery_reader.npz") as reader:
        mb,all_x,counts=z["mbon_signed"],z["all_signed"],z["aligned"]
        mean=m["mean_other"]
        assert np.array_equal(m["target_indices"],reader["target_indices"]) and np.array_equal(m["target_indices"],z["target_indices"])
        assert np.array_equal(z["source_indices"],reader["source_indices"]) and np.array_equal(mean,m["sum_other"]/m["windows"])
        a,d=reader["decision_weights"],reader["total_weights"]
        total=counts.sum(axis=1)
        source_score=counts@reader["source_directions"][:,0]/np.maximum(total,1)
    source=decisions(source_score,total==0,lock["decision_tolerance"])
    assert np.all(source!=0)
    index=pd.MultiIndex.from_product([range(1,N+1),(125,250,375),list("AB"),CONDITIONS,WINDOWS],
                                     names=["block","duration_ms","input_odor","condition","test_window"])
    trials=index.to_frame(index=False)
    trials["state_odor"]=np.where(trials.condition=="donor_opposite",trials.input_odor.map({"A":"B","B":"A"}),trials.input_odor)
    trials["source_call"],trials["source_score"]=LABELS[source+1],source_score
    with np.load(OUT/"fixed_correction.npz") as z:
        p,q=z["offsets"]
    predicted={}; positive={}; diagnostic=[]
    shape=(N,3,2,3,2)
    for name,x in zip(ARMS,(mb,all_x,all_x-mean)):
        num,den=x@a+p,x@d+q
        zero=~x.any(axis=1)
        valid=(den>0)&~zero
        value=np.divide(num,den,out=np.zeros_like(den),where=valid)
        call=decisions(value,~valid,lock["decision_tolerance"])
        predicted[name]=call.reshape(shape)
        positive[name]=(den>0).reshape(shape)
        trials[name+"_call"],trials[name+"_score"]=LABELS[call+1],value
        trials[name+"_numerator"],trials[name+"_total"]=num,den
        for wi,w in enumerate(WINDOWS):
            sl=slice(wi,None,2)
            diagnostic.append(dict(reader=name,test_window=w,observations=len(den[sl]),call_A=int((call[sl]==1).sum()),
                call_B=int((call[sl]==-1).sum()),ties=int((call[sl]==0).sum()),positive_total=int((den[sl]>0).sum()),
                zero_input=int(zero[sl].sum()),nonpositive_total=int((den[sl]<=0).sum()),
                near_zero_valid=int((valid&(abs(value)<=lock["decision_tolerance"]))[sl].sum()),
                min_total=den[sl].min(),median_total=np.median(den[sl]),max_total=den[sl].max()))
    trials.to_csv(OUT/"trials.csv.gz",index=False,compression={"method":"gzip","compresslevel":2,"mtime":0})
    pd.DataFrame(diagnostic).to_csv(OUT/"diagnostics.csv",index=False)
    return source.reshape(shape),predicted,positive


def rates(table,r):
    sa,sb=table["source_A"],table["source_B"]
    n=sa+sb
    aa,bb=table[r+"_AA"],table[r+"_BB"]
    ties=table[r+"_Atie"]+table[r+"_Btie"]
    decided=n-ties
    # A missing conditional rate denotes an empty set of decided observations.
    with np.errstate(divide="ignore",invalid="ignore"):
        conditional=(aa+bb)/decided
    return dict(balanced=.5*(aa/sa+bb/sb),decision_rate=decided/n,positive_total=table[r+"_positive"]/n,
                abstention=ties/n,retain_A=aa/sa,retain_B=bb/sb,error_AB=table[r+"_AB"]/sa,error_BA=table[r+"_BA"]/sb,
                abstain_A=table[r+"_Atie"]/sa,abstain_B=table[r+"_Btie"]/sb,agreement_given_decision=conditional)


def summarize(source,predictions,positive):
    summaries,confusion,blocks=[],[],[]
    for wi,w in enumerate(WINDOWS):
        for ci,cond in enumerate((*CONDITIONS,"all")):
            sl=slice(None) if cond=="all" else slice(ci,ci+1)
            s=source[:,:,:,sl,wi].reshape(N,-1)
            values={"source_A":(s==1).sum(axis=1),"source_B":(s==-1).sum(axis=1)}
            for r in ARMS:
                y=predictions[r][:,:,:,sl,wi].reshape(N,-1)
                values[r+"_positive"]=positive[r][:,:,:,sl,wi].reshape(N,-1).sum(axis=1)
                for src in (1,-1):
                    for dst in (-1,0,1):
                        counts=((s==src)&(y==dst)).sum(axis=1)
                        values[r+"_"+LABELS[src+1]+LABELS[dst+1]]=counts
                        confusion.append(dict(condition=cond,test_window=w,reader=r,source=LABELS[src+1],
                                              read=LABELS[dst+1],count=int(counts.sum())))
            frame=pd.DataFrame(values)
            blocks.append(frame.assign(block=np.arange(1,N+1),test_window=w,condition=cond))
            sums=frame.sum()
            sample=pd.DataFrame(draws(frame),columns=frame.columns)
            assert (sample[["source_A","source_B"]]>0).all().all()
            effects={r:(rates(sums,r),rates(sample,r)) for r in ARMS}
            for a,b in CONTRASTS:
                effects[a+"_minus_"+b]=tuple({k:left[k]-right[k] for k in left} for left,right in zip(effects[a],effects[b]))
            for r,(observed,distribution) in effects.items():
                for metric,estimate in observed.items():
                    coverage=.975 if cond=="all" and metric in ("balanced","decision_rate") else .95
                    bounds=[(1-coverage)/2,(1+coverage)/2]
                    vals=distribution[metric]
                    lo,hi=np.quantile(vals,bounds) if np.isfinite(vals).all() else (np.nan,np.nan)
                    summaries.append(dict(test_window=w,condition=cond,reader=r,metric=metric,observations=s.size,
                                source_A=sums.source_A,source_B=sums.source_B,estimate=estimate,lo=lo,hi=hi,coverage=coverage))
    stats=pd.DataFrame(summaries)
    stats.to_csv(OUT/"summary.csv",index=False)
    pd.concat(blocks,ignore_index=True).to_csv(OUT/"block_counts.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(confusion).to_csv(OUT/"confusion.csv",index=False)
    main=stats.query("condition=='all' and reader=='centered' and metric=='balanced'").copy()
    main["lower_above_half"]=main.lo>.5
    assert len(main)==2
    main.to_csv(OUT/"primary_result.csv",index=False)
    f.old.freeze(OUT/"decision.json",dict(both_windows_above_half=bool(main.lower_above_half.all()),seed=BOOT,draws=10000,
                  blocks=N,component_coverage=.975,nominal_family_coverage=.95,analysis=f.sha(Path(__file__))))
    print(stats.query("condition=='all' and reader=='centered' and metric in ['balanced','decision_rate']").to_string(index=False),flush=True)


def gains(predictions):
    pairs=pd.DataFrame(index=pd.MultiIndex.from_product([range(1,N+1),(125,250,375),WINDOWS],names=["block","duration_ms","test_window"]))
    for r,y in predictions.items():
        pairs[r]=paired_values(y[:,:,:,1:,:].transpose(0,1,4,2,3)).ravel()
    for a,b in CONTRASTS:
        pairs[a+"_minus_"+b]=pairs[a]-pairs[b]
    pairs.to_csv(OUT/"donor_pairs.csv.gz",compression={"method":"gzip","mtime":0})
    frame=pairs.groupby(["block","test_window"]).mean().unstack("test_window")
    sampled=draws(frame)
    rows=[]
    for i,(r,w) in enumerate(frame.columns):
        lo,hi=np.quantile(sampled[:,i],[.0125,.9875])
        rows.append(dict(reader=r,test_window=w,pairs=N*3,estimate=frame.iloc[:,i].mean(),lo=lo,hi=hi,coverage=.975))
    pd.DataFrame(rows).to_csv(OUT/"donor_gain.csv",index=False)


def plot():
    df=pd.read_csv(OUT/"summary.csv").query("condition=='all'")
    fig,axes=plt.subplots(1,2,figsize=(9.6,4.1),layout="constrained",sharey=True)
    for ax,metric,title in zip(axes,("decision_rate","balanced"),("Geçerli A/B kararı","Kaynak kararıyla dengeli uyum")):
        for k,(r,label,color) in enumerate(zip(ARMS,("Yalnız MBON","Tüm girdiler","Ortalama çıkarılmış"),("#196982","#8a8179","#af482a"))):
            s=df.query("reader==@r and metric==@metric").set_index("test_window").loc[list(WINDOWS)]
            y,lo,hi=100*s[["estimate","lo","hi"]].to_numpy().T
            ax.errorbar(np.arange(2)+(k-1)*.12,y,yerr=np.maximum(0,[y-lo,hi-y]),fmt="o",capsize=4,color=color,label=label)
        if metric=="balanced":
            ax.axhline(50,color=".45",ls="--",lw=1)
        ax.set(xticks=[0,1],xticklabels=["375–500 ms","500–625 ms"],xlim=(-.4,1.4),ylim=(-4,104),title=title)
        ax.grid(axis="y",alpha=.18)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Yüzde · %97,5 güven aralığı")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    fig.savefig(OUT/"comparison.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    reference,labels,positive=score()
    summarize(reference,labels,positive)
    gains(labels)
    plot()

