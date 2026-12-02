"""Evaluate frozen mixed-input decoding and within-recipient donor-switch tracking."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_pilot_24 import decisions
import analyze_pilot_37 as resample
import analyze_pilot_40 as prior
from run_pilot_39 import WINDOWS,CONDITIONS
from run_pilot_41 import OUT,N,BOOT,TOL,f,apply_model

ARMS=("learned","centered","mbon")
COMPARISONS=(("learned","centered"),("learned","mbon"),("centered","mbon"))
LABELS=np.array(["B","tie","A"])


def score():
    spec=f.old.read_json(OUT/"protocol.json")
    raw=f.old.read_json(OUT/"raw_check.json")
    for name,sha in (("signed_inputs.npz",raw["inputs"]),("frozen_mean.npz",spec["mean_sha"]),
                     ("recovery_reader.npz",spec["reader"]),("fixed_correction.npz",spec["correction"]),
                     ("mixed_reader.npz",spec["learned_reader"])):
        assert f.sha(OUT/name)==sha
    assert raw["protocol"]==f.sha(OUT/"protocol.json")
    with np.load(OUT/"signed_inputs.npz") as z,np.load(OUT/"recovery_reader.npz") as r:
        whole,mb,counts=z["all_signed"],z["mbon_signed"],z["aligned"]
        target=z["target_indices"]
        assert np.array_equal(target,r["target_indices"]) and np.array_equal(z["source_indices"],r["source_indices"])
        num,den=r["decision_weights"],r["total_weights"]
        source_total=counts.sum(axis=1)
        source_score=counts@r["source_directions"][:,0]/np.maximum(source_total,1)
        source=decisions(source_score,source_total==0,TOL)
    assert np.all(source!=0)
    with np.load(OUT/"mixed_reader.npz") as learned,np.load(OUT/"frozen_mean.npz") as mean,np.load(OUT/"fixed_correction.npz") as correction:
        assert np.array_equal(target,learned["target_indices"]) and np.array_equal(target,mean["target_indices"])
        mixed_score,mixed_call=apply_model(whole,[learned[k] for k in ("center","scale","coef","intercept")])
        other_mean=mean["mean_other"]
        p,q=correction["offsets"]
    index=pd.MultiIndex.from_product([range(1,N+1),(125,250,375),list("AB"),CONDITIONS,WINDOWS],
                     names=["block","duration_ms","input_odor","condition","test_window"])
    trials=index.to_frame(index=False)
    trials["state_odor"]=np.where(trials.condition.eq("donor_opposite"),trials.input_odor.map({"A":"B","B":"A"}),trials.input_odor)
    trials["source_score"],trials["source_call"]=source_score,LABELS[source+1]
    trials["learned_score"],trials["learned_call"]=mixed_score,LABELS[mixed_call+1]
    shape=(N,3,2,3,2)
    readers={"learned":mixed_call.reshape(shape)}
    for name,x in (("centered",whole-other_mean),("mbon",mb)):
        nr,dr=x@num+p,x@den+q
        valid=x.any(axis=1)&(dr>0)
        value=np.divide(nr,dr,out=np.zeros_like(dr),where=valid)
        call=decisions(value,~valid,TOL)
        readers[name]=call.reshape(shape)
        trials[name+"_call"],trials[name+"_score"],trials[name+"_total"]=LABELS[call+1],value,dr
    trials.to_csv(OUT/"trials.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    return source.reshape(shape),readers


def summarize_counts(counts,rates,keys,coverage):
    table=pd.DataFrame(counts)
    resample.BOOT=BOOT
    draws=pd.DataFrame(resample.bootstrap(table.to_numpy(dtype=float)),columns=table.columns)
    observed,sampled=table.sum(),draws
    estimates={r:(rates(observed,r),rates(sampled,r)) for r in ARMS}
    for a,b in COMPARISONS:
        estimates[a+"_minus_"+b]=tuple({k:x[k]-y[k] for k in x} for x,y in zip(estimates[a],estimates[b]))
    rows=[]
    for name,(point,samples) in estimates.items():
        for metric,values in samples.items():
            level=coverage(metric)
            lo,hi=np.quantile(values,[(1-level)/2,(1+level)/2])
            rows.append(dict(**keys,reader=name,metric=metric,estimate=point[metric],lo=lo,hi=hi,coverage=level))
    return rows,table.assign(block=np.arange(1,N+1),**keys)


def agreement(source,readers):
    rows,blocks,confusions=[],[],[]
    for w,win in enumerate(WINDOWS):
        for c,cond in enumerate((*CONDITIONS,"all")):
            sl=slice(None) if cond=="all" else slice(c,c+1)
            s=source[:,:,:,sl,w].reshape(N,-1)
            counts={"a":(s==1).sum(axis=1),"b":(s==-1).sum(axis=1)}
            for r,y in readers.items():
                call=y[:,:,:,sl,w].reshape(N,-1)
                for origin in (-1,1):
                    for dst in (-1,0,1):
                        n=((s==origin)&(call==dst)).sum(axis=1)
                        counts[r+"_"+LABELS[origin+1]+LABELS[dst+1]]=n
                        confusions.append(dict(test_window=win,condition=cond,reader=r,source=LABELS[origin+1],
                                               read=LABELS[dst+1],n=int(n.sum())))
            def rates(t,r):
                aa=t[r+"_AA"]/t.a
                bb=t[r+"_BB"]/t.b
                return dict(balanced=(aa+bb)/2,retain_A=aa,retain_B=bb,
                            decision_rate=1-(t[r+"_Atie"]+t[r+"_Btie"])/(t.a+t.b))
            vals,tab=summarize_counts(counts,rates,dict(test_window=win,condition=cond),
                                      lambda metric:.975 if cond=="all" and metric=="balanced" else .95)
            rows.extend(vals)
            blocks.append(tab)
    stats=pd.DataFrame(rows)
    stats.to_csv(OUT/"agreement.csv",index=False)
    pd.concat(blocks,ignore_index=True).to_csv(OUT/"agreement_blocks.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(confusions).to_csv(OUT/"confusion.csv",index=False)
    primary=stats.query("reader=='learned' and condition=='all' and metric=='balanced'").copy()
    primary["lower_above_half"]=primary.lo>.5
    assert len(primary)==2
    primary.to_csv(OUT/"primary_result.csv",index=False)
    f.old.freeze(OUT/"decision.json",dict(both_windows_above_half=bool(primary.lower_above_half.all()),
                     blocks=N,seed=BOOT,draws=10000,component_coverage=.975,nominal_family_coverage=.95,
                     analysis=f.sha(Path(__file__))))
    print(primary.to_string(index=False),flush=True)


def switches(source,readers):
    index=pd.MultiIndex.from_product([range(1,N+1),(125,250,375),list("AB"),WINDOWS],
                                    names=["block","duration_ms","input_odor","test_window"])
    pairs=index.to_frame(index=False)
    for r,y in dict(source=source,**readers).items():
        pairs[r+"_same"]=LABELS[y[:,:,:,1,:].ravel()+1]
        pairs[r+"_opposite"]=LABELS[y[:,:,:,2,:].ravel()+1]
    pairs["eligible"]=pairs.source_same!=pairs.source_opposite
    pairs.to_csv(OUT/"donor_switch_pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    rows,blocks,events=[],[],[]
    for w,win in enumerate(WINDOWS):
        a,b=source[:,:,:,1,w],source[:,:,:,2,w]
        for group,direction in (("all",np.ones_like(a,bool)),("A_to_B",a==1),("B_to_A",a==-1)):
            use=(a!=b)&direction
            counts={"eligible":use.sum(axis=(1,2))}
            for r,y in readers.items():
                u,v=y[:,:,:,1,w],y[:,:,:,2,w]
                types=dict(tracked=(u==a)&(v==b),reverse=(u==b)&(v==a),both_A=(u==1)&(v==1),
                           both_B=(u==-1)&(v==-1),any_tie=(u==0)|(v==0))
                for kind,mask in types.items():
                    counts[r+"_"+kind]=(use&mask).sum(axis=(1,2))
                assert np.array_equal(sum(counts[r+"_"+k] for k in types),counts["eligible"])
                events.append(dict(test_window=win,direction=group,reader=r,eligible=int(use.sum()),
                    **{k:int(counts[r+"_"+k].sum()) for k in types},
                    same_call_including_ties=int((use&(u==v)).sum()),all_recipients=a.size))
            def rates(t,r):
                return {k:t[r+"_"+k]/t.eligible for k in ("tracked","reverse","both_A","both_B","any_tie")}
            obs,tab=summarize_counts(counts,rates,dict(test_window=win,direction=group),lambda metric:.95)
            rows.extend(obs)
            blocks.append(tab)
    pd.DataFrame(rows).to_csv(OUT/"donor_switch_rates.csv",index=False)
    pd.DataFrame(events).to_csv(OUT/"donor_switch_counts.csv",index=False)
    pd.concat(blocks,ignore_index=True).to_csv(OUT/"donor_switch_blocks.csv.gz",index=False,compression={"method":"gzip","mtime":0})


def plot():
    agreement_table=pd.read_csv(OUT/"agreement.csv").query("metric=='balanced' and condition=='all'")
    track=pd.read_csv(OUT/"donor_switch_rates.csv").query("metric=='tracked' and direction=='all'")
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.2),layout="constrained",sharey=True)
    labels=("Tüm girdilerde eğitilmiş","Ortalama çıkarılmış sabit","Yalnız MBON")
    for i,(ax,frame,title) in enumerate(zip(axes,(agreement_table,track),
                    ("Dengeli kaynak uyumu · %97,5 GA","Dönen kaynak kararlarının ikisini izleme · %95 GA"))):
        for j,(r,label,color) in enumerate(zip(ARMS,labels,("#106482","#af502e","#77716b"))):
            values=frame[frame.reader==r].set_index("test_window").loc[list(WINDOWS)]
            y,lo,hi=100*values[["estimate","lo","hi"]].to_numpy().T
            ax.errorbar(np.arange(2)+(j-1)*.13,y,yerr=np.maximum(0,[y-lo,hi-y]),fmt="o",capsize=4,color=color,label=label)
        if i==0:
            ax.axhline(50,ls="--",lw=1,color=".5")
        ax.set(xticks=[0,1],xticklabels=["375–500 ms","500–625 ms"],xlim=(-.4,1.4),ylim=(-4,104),title=title)
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Yüzde")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    fig.savefig(OUT/"comparison.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    reference,labels=score()
    agreement(reference,labels)
    switches(reference,labels)
    prior.OUT,prior.N,prior.BOOT,prior.CONTRASTS=OUT,N,BOOT,COMPARISONS
    prior.gains(labels)
    plot()

