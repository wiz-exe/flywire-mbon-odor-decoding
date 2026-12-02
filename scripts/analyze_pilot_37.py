"""Score aligned MBON and target-only decisions, their agreement and paired donor gains."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_pilot_37 import OLD,OUT,N,BOOT,f
from analyze_pilot_24 import decisions

READERS=("aligned_mbon","recovered","pilot35")
CONDITIONS=("recipient_own","donor_same","donor_opposite")
WINDOWS=("early","late")
LABELS=np.array(["B","tie","A"])


def score():
    lock=f.old.read_json(OUT/"protocol.json")
    checks=f.old.read_json(OUT/"raw_check.json")
    assert checks["reader"]==lock["projection"]==f.sha(OUT/"recovery_reader.npz")
    assert checks["arrival_archive"]==f.sha(OUT/"arrival_counts.npz") and checks["source_responses"]==f.sha(OLD/"responses.npz")
    with np.load(OUT/"arrival_counts.npz") as z,np.load(OUT/"recovery_reader.npz") as reader,np.load(OLD/"responses.npz") as raw:
        counts,x=z["counts"],raw["signed_input"]
        assert np.array_equal(z["source_indices"],reader["source_indices"]) and np.array_equal(raw["target_indices"],reader["target_indices"])
        total=counts.sum(axis=1)
        centered=reader["source_coef"]-reader["source_offset"]
        source=counts@centered/np.maximum(total,1)
        inferred=x@reader["total_weights"]
        numerator=x@reader["decision_weights"]
        supported=(inferred>0)&np.any(x!=0,axis=1)
        recovered=np.divide(numerator,inferred,out=np.zeros_like(numerator),where=supported)
    assert f.sha(OLD/"input_reader.npz")==lock["inputs"]["input_reader.npz"]
    l1=np.abs(x).sum(axis=1)
    with np.load(OLD/"input_reader.npz") as z:
        baseline=x@z["coef"]/np.maximum(l1,1)-z["mean"]@z["coef"]
    trials=pd.read_csv(OLD/"trials.csv",usecols=["block","duration_ms","input_odor","state_odor","condition","test_window",
                                                "signed_input_score","signed_input_call"])
    order=pd.MultiIndex.from_product([range(1,N+1),(125,250,375),list("AB"),CONDITIONS,WINDOWS],
                                     names=["block","duration_ms","input_odor","condition","test_window"])
    assert pd.MultiIndex.from_frame(trials[order.names]).equals(order)
    assert np.allclose(baseline,trials.signed_input_score,atol=1e-13,rtol=0)
    tol=lock["tie_tolerance"]
    prediction=[]
    for name,s,silent in zip(READERS,(source,recovered,baseline),(total==0,~supported,l1==0)):
        pred=decisions(s,silent,tol)
        prediction.append(pred.reshape(N,3,2,3,2))
        trials[name+"_score"],trials[name+"_call"]=s,LABELS[pred+1]
    assert np.array_equal(trials.pilot35_call,trials.signed_input_call)
    trials["source_total"]=total
    trials["recovered_total"]=inferred
    trials["source_recovered_agree"]=trials.aligned_mbon_call==trials.recovered_call
    trials.drop(columns=["signed_input_score","signed_input_call"]).to_csv(OUT/"trials.csv.gz",index=False,
             compression={"method":"gzip","compresslevel":2})
    f.old.freeze(OUT/"score_check.json",dict(rows=len(trials),pilot35_calls_exact=len(trials),
        source_silent=int((total==0).sum()),target_zero_vectors=int((l1==0).sum()),nonpositive_recovered_totals=int((inferred<=0).sum()),
        min_recovered_total=float(inferred.min()),max_recovered_total_error=float(np.max(abs(inferred-total))),
        mean_absolute_recovered_total_error=float(np.mean(abs(inferred-total))),
        source_ties=int((prediction[0]==0).sum()),recovered_ties=int((prediction[1]==0).sum()),
        pilot35_ties=int((prediction[2]==0).sum())))
    return prediction


def bootstrap(values):
    """Use shared, paired whole-block draws for every window, reader and contrast."""
    rng=np.random.default_rng(BOOT)
    n,cols=values.shape
    estimates=np.empty((10000,cols))
    batch=100
    offsets=np.arange(batch,dtype=np.int64)[:,None]*n
    for start in range(0,len(estimates),batch):
        draw=rng.integers(n,size=(batch,n))
        freq=np.bincount((draw+offsets).ravel(),minlength=batch*n).reshape(batch,n)
        estimates[start:start+batch]=(freq@values)/n
    return estimates


def summarize(predictions):
    pair_index=pd.MultiIndex.from_product([range(1,N+1),(125,250,375),WINDOWS],names=["block","duration_ms","test_window"])
    paired=pd.DataFrame(index=pair_index)
    blocks={}
    def add(metric,reader,condition,w,values):
        assert values.shape==(N,)
        blocks[(metric,reader,condition,w)]=values
    confusion=[]
    agreement=[]
    aligned,recovered,_=predictions
    for wi,w in enumerate(WINDOWS):
        for ci,cond in enumerate((*CONDITIONS,"all")):
            cc=[ci] if ci<3 else [0,1,2]
            s=np.take(aligned[...,wi],cc,axis=3)
            t=np.take(recovered[...,wi],cc,axis=3)
            same=s==t
            add("agreement","recovered",cond,w,same.mean(axis=(1,2,3)))
            agreement.append(dict(condition=cond,test_window=w,matched=int(same.sum()),decisions=same.size))
            for src in (-1,0,1):
                for dst in (-1,0,1):
                    confusion.append(dict(condition=cond,test_window=w,source=LABELS[src+1],recovered=LABELS[dst+1],
                                          decisions=int(((s==src)&(t==dst)).sum())))
    for reader,dec in zip(READERS,predictions):
        a,b=dec[:,:,0,:,:],dec[:,:,1,:,:]
        adj=(((a==1)&(b==-1)).astype(int)-((a==-1)&(b==1)).astype(int))/2
        for ci,cond in enumerate(CONDITIONS):
            paired[reader+"_"+cond]=adj[:,:,ci,:].ravel()
            accuracy=((a[:,:,ci,:]==1).astype(int)+(b[:,:,ci,:]==-1).astype(int))/2
            for wi,w in enumerate(WINDOWS):
                add("odor_accuracy",reader,cond,w,accuracy[:,:,wi].mean(axis=1))
        gain=adj[:,:,1,:]-adj[:,:,2,:]
        paired[reader+"_gain"]=gain.ravel()
        for wi,w in enumerate(WINDOWS):
            add("donor_gain",reader,"same_minus_opposite",w,gain[:,:,wi].mean(axis=1))
    for comparator in ("pilot35","aligned_mbon"):
        name="recovered_minus_"+comparator
        paired[name]=paired.recovered_gain-paired[comparator+"_gain"]
        for w in WINDOWS:
            add("gain_difference",name,"same_minus_opposite",w,
                blocks[("donor_gain","recovered","same_minus_opposite",w)]-blocks[("donor_gain",comparator,"same_minus_opposite",w)])
    prior=pd.read_csv(OLD/"paired_differences.csv").query("reader=='signed_input'").set_index(pair_index.names).sort_index()
    assert paired.index.equals(prior.index) and np.array_equal(paired.pilot35_gain,prior.adjusted)
    paired.to_csv(OUT/"paired_results.csv")
    block_df=pd.DataFrame(blocks,index=pd.RangeIndex(1,N+1,name="block"))
    block_df.columns=pd.MultiIndex.from_tuples(block_df.columns,names=["metric","reader","condition","test_window"])
    gains=paired.filter(regex="_gain$|^recovered_minus_").groupby(["block","test_window"]).mean()
    gains.to_csv(OUT/"block_differences.csv")
    values=block_df.to_numpy()
    sampled=bootstrap(values)
    rows=[]
    for i,(metric,reader,cond,w) in enumerate(block_df.columns):
        coverage=.975 if metric in ("donor_gain","gain_difference") else .95
        tail=(1-coverage)/2
        lo,hi=np.quantile(sampled[:,i],[tail,1-tail])
        rows.append(dict(metric=metric,reader=reader,condition=cond,test_window=w,blocks=N,estimate=values[:,i].mean(),
                         lo=lo,hi=hi,coverage=coverage))
    stats=pd.DataFrame(rows)
    stats.to_csv(OUT/"summary.csv",index=False)
    agree=pd.DataFrame(agreement).merge(stats.query("metric=='agreement'"),on=["condition","test_window"],validate="one_to_one")
    agree.to_csv(OUT/"agreement.csv",index=False)
    pd.DataFrame(confusion).to_csv(OUT/"confusion.csv",index=False)
    primary=stats.query("metric=='gain_difference' and reader=='recovered_minus_pilot35'").copy()
    primary["lower_above_zero"]=primary.lo>0
    primary.to_csv(OUT/"primary_result.csv",index=False)
    f.old.freeze(OUT/"decision.json",dict(exploratory=True,both_lower_above_zero=bool(primary.lower_above_zero.all()),
        contrasts=len(primary),bootstrap_draws=len(sampled),bootstrap_seed=BOOT,component_coverage=.975,nominal_family_coverage=.95))
    baseline=stats.query("reader=='pilot35' and metric=='donor_gain'")[["estimate","lo","hi"]]
    assert np.allclose(baseline,pd.read_csv(OLD/"primary_result.csv")[["adjusted_gain","lo","hi"]],rtol=0,atol=1e-13)
    print(primary.to_string(index=False),flush=True)


def plot():
    stats=pd.read_csv(OUT/"summary.csv")
    fig,axes=plt.subplots(1,3,figsize=(13,4.4),layout="constrained",gridspec_kw={"width_ratios":[1,1.3,1]})
    def panel(ax,curves,title,ylabel,reference=None):
        for i,(series,label,color) in enumerate(curves):
            a=series.set_index("test_window").loc[list(WINDOWS),["estimate","lo","hi"]].to_numpy()*100
            mean,lo,hi=a.T
            ax.errorbar(np.arange(2)+(i-(len(curves)-1)/2)*.15,mean,yerr=[mean-lo,hi-mean],
                        fmt="o",capsize=4,label=label,color=color)
        if reference is not None:
            ax.axhline(reference,ls="--",color=".45",lw=1)
        ax.set(xlim=(-.45,1.45),xticks=[0,1],xticklabels=["375–500 ms","500–625 ms"],title=title,ylabel=ylabel)
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
        if len(curves)>1:
            ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.08),ncol=2,fontsize=8)
    cols=("#21718b","#ac4e25","#777777")
    panel(axes[0],[(stats.query("metric=='agreement' and condition=='all'"),"",cols[1])],
          "Kaynak kararıyla uyum · %95 GA","Uyuşan karar (%)")
    panel(axes[1],[(stats.query("metric=='donor_gain' and reader==@r"),l,c)
                  for r,l,c in zip(READERS,("Varışa hizalı MBON","Geri okunan","Pilot 35"),cols)],
          "Donör kazancı · %97,5 GA","Aynı eksi karşı donör (yüzde puan)",0)
    panel(axes[2],[(stats.query("reader=='recovered_minus_pilot35'"),"",cols[1])],
          "Geri okunan eksi Pilot 35 · %97,5 GA","Eşlenmiş kazanç farkı (yüzde puan)",0)
    fig.savefig(OUT/"recovery.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    summarize(score())
    plot()
