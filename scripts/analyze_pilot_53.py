"""Evaluate physical donor identity from single-presentation output spikes and matched chemical and source controls."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_pilot_42 import GZIP, freeze, read_json, save_npz, sha
from analyze_pilot_44 import interval
from analyze_pilot_45 import STRATA
from analyze_pilot_51 import calls
from extract_pilot_42 import DURATIONS, SIZE, locked, roster
from run_pilot_39 import CONDITIONS
from run_pilot_41 import TOL
from score_pilot_46 import KEYS, N, check_streams
from score_pilot_50 import PRESENTATION, RESULTS

OUT,P34,P35,P46,P49,P50,P51=[RESULTS/f"pilot_{n}" for n in (53,34,35,46,49,50,51)]
PILOTS,READERS=(34,35),("spike","chemical","source")
BOOT,DRAWS,PRIMARY=2027011303,10000,"spike_ba"


def get_test_data(source,target,troots,sroots):
    archived=read_json(P46/"score_check.json")
    assert archived["target_window_steps"]==[5000,6250] and archived["source_arrival_window_steps"]==[4982,6232]
    locked(P46/"test_counts.npz",archived["counts"])
    locked(P46/"trials.csv.gz",archived["trials"])
    p50check=read_json(P50/"score_check.json")
    locked(P50/"test_features.npz",p50check["features"])
    locked(P50/"presentations.csv.gz",p50check["presentations"])
    all_keys=["pilot",*KEYS,"state_odor"]
    trials=pd.read_csv(P46/"trials.csv.gz",usecols=all_keys+["target_total","source_total"])
    original_order=pd.MultiIndex.from_product([PILOTS,range(1,N+1),DURATIONS,list("AB"),CONDITIONS,["late"]],names=["pilot",*KEYS])
    assert original_order.equals(pd.MultiIndex.from_frame(trials[["pilot",*KEYS]]))
    state=np.where(trials.condition=="donor_opposite",trials.input_odor.map({"A":"B","B":"A"}),trials.input_odor)
    np.testing.assert_array_equal(state,trials.state_odor)
    with np.load(P46/"test_counts.npz") as z:
        np.testing.assert_array_equal(target,z["target_indices"])
        np.testing.assert_array_equal(troots,z["target_root_ids"])
        np.testing.assert_array_equal(source,z["source_indices"])
        all_targets,arrivals=z["target_counts"],z["source_counts"]
    assert all_targets.shape==arrivals.shape==(2*N*18,SIZE)
    for p,folder in zip(PILOTS,(P34,P35)):
        native=pd.read_csv(folder/"trials.csv",usecols=[*KEYS,"state_odor"])
        late=trials[trials.pilot==p]
        rows=pd.MultiIndex.from_frame(native[[*KEYS,"state_odor"]]).get_indexer(pd.MultiIndex.from_frame(late[[*KEYS,"state_odor"]]))
        assert np.unique(rows).size==N*18 and (rows>=0).all()
        with np.load(folder/"responses.npz") as z:
            np.testing.assert_array_equal(z["target_indices"],target)
            name="target_counts" if p==34 else "target"
            np.testing.assert_array_equal(z[name][rows],all_targets[late.index])
    np.testing.assert_array_equal(trials.target_total,all_targets.sum(axis=1))
    np.testing.assert_array_equal(trials.source_total,arrivals.sum(axis=1))
    table=trials[trials.condition!="recipient_own"].sort_values(PRESENTATION).copy()
    table["input_row"]=table.index
    table=table.reset_index(drop=True)
    canonical=pd.MultiIndex.from_product([PILOTS,range(1,N+1),DURATIONS,list("AB"),list("AB")],names=PRESENTATION)
    assert canonical.equals(pd.MultiIndex.from_frame(table[PRESENTATION]))
    states=pd.read_csv(P50/"presentations.csv.gz",usecols=all_keys+["pilot46_row","source_score","source_call","source_hit"])
    # Join by actual donor, recipient, replay condition and time window; retain both original row indices.
    state_lookup=pd.MultiIndex.from_frame(states[all_keys])
    assert state_lookup.is_unique
    i50=state_lookup.get_indexer(pd.MultiIndex.from_frame(table[all_keys]))
    assert len(np.unique(i50))==len(i50)==len(states) and (i50>=0).all()
    table["pilot50_row"]=i50
    i46=table.input_row.to_numpy()
    np.testing.assert_array_equal(i46,states.pilot46_row.to_numpy()[i50])
    with np.load(P50/"test_features.npz") as z:
        for key,reference in (("target_indices",target),("target_root_ids",troots),("source_indices",source),("source_root_ids",sroots)):
            np.testing.assert_array_equal(z[key],reference)
        for key in PRESENTATION:
            np.testing.assert_array_equal(z[key][i50],table[key])
        chemical,source_counts=z["all_signed"][i50],z["source_counts"][i50]
    spike=all_targets[i46]
    np.testing.assert_array_equal(arrivals[i46],source_counts)
    assert spike.shape==source_counts.shape==chemical.shape==(2*N*12,SIZE)
    assert (spike>=0).all() and (source_counts>=0).all() and all(np.issubdtype(a.dtype,np.integer) for a in (spike,source_counts,chemical))
    return table,spike,chemical,source_counts,states.iloc[i50]


def logistic_scores(path,features,target,troots):
    with np.load(path) as model:
        np.testing.assert_array_equal(model["target_indices"],target)
        np.testing.assert_array_equal(model["target_root_ids"],troots)
        assert model["tolerance"].item()==TOL and np.all(model["scale"]>0)
        logit=((features-model["center"])/model["scale"])@model["coef"]+model["intercept"].item()
        raw=features@model["raw_coef"]+model["raw_intercept"].item()
        np.testing.assert_allclose(raw,logit,rtol=1e-10,atol=2e-10)
        np.testing.assert_array_equal(calls(raw),calls(logit))
    return logit,float(np.max(abs(raw-logit)))


def score():
    spec,train=read_json(OUT/"protocol.json"),read_json(OUT/"training_lock.json")
    locked(OUT/"PLAN.md",spec["plan"])
    locked(OUT/"protocol.json",train["protocol"])
    assert train["plan"]==spec["plan"] and spec["test_pilots"]==list(PILOTS)
    assert spec["bootstrap_seed"]==BOOT and spec["bootstrap_draws"]==DRAWS and spec["primary_coverage"]==.95
    assert spec["blocks_per_pilot"]==N and spec["windows_steps"]==[[5000,6250]]
    assert spec["source_delay_steps"]==18 and spec["target_emission_shift_steps"]==0
    assert spec["threshold_tolerance"]==TOL and spec["probability_cutoff"]==.5 and spec["logit_cutoff"]==0
    for name,h in spec["source_files"].items():
        locked(RESULTS/name,h)
    for name,h in train["training_files"].items():
        locked(OUT/name,h)
    assert all(spec["source_files"].get(name)==h for name,h in train["source_files"].items())
    paths=dict(spike=OUT/"logistic_reader.npz",chemical=P51/"logistic_reader.npz",source=P49/"source_reader.npz",thresholds=P50/"thresholds.npz")
    for name,folder in (("spike",OUT),("chemical",P51),("source",P49)):
        locked(paths[name],read_json(folder/"training_lock.json")["reader"])
    p50lock=read_json(P50/"training_lock.json")
    locked(paths["source"],p50lock["source_reader"])
    locked(paths["thresholds"],p50lock["thresholds"])
    source,target,troots,_=roster()
    mbons=pd.read_csv(P34/"mbons.csv")
    np.testing.assert_array_equal(mbons.model_index,source)
    sroots=mbons.root_id.to_numpy()
    tables=[pd.read_csv(folder/"block_manifest.csv") for folder in (P34,P35)]
    streams=check_streams(tables)
    table,spike,x,arr,previous=get_test_data(source,target,troots,sroots)
    scores,errors={},{}
    for key,features in (("spike",spike),("chemical",x)):
        scores[key],errors[key]=logistic_scores(paths[key],features,target,troots)
    with np.load(paths["source"]) as z,np.load(paths["thresholds"]) as th:
        np.testing.assert_array_equal(z["source_indices"],source)
        np.testing.assert_array_equal(z["source_root_ids"],sroots)
        assert th["tolerance"].item()==z["tolerance"].item()==TOL and z["intercept"].item()==0
        scores["source"]=arr@z["raw_coef"]
        thresholds=dict(spike=0.,chemical=0.,source=th["source_threshold"].item())
    for key,value in scores.items():
        assert np.isfinite(value).all()
        pred=calls(value-thresholds[key])
        table[key+"_score"],table[key+"_call"]=value,pred
        table[key+"_hit"]=np.where(pred=="tie",.5,pred==table.state_odor)
    np.testing.assert_allclose(table.source_score,previous.source_score,rtol=1e-13,atol=1e-13)
    np.testing.assert_array_equal(table.source_call,previous.source_call)
    np.testing.assert_array_equal(table.source_hit,previous.source_hit)
    dest=OUT/"presentations.csv.gz"
    table.to_csv(dest,index=False,compression=GZIP)
    features=OUT/"test_features.npz"
    ids={k:table[k].to_numpy(dtype="U1" if k.endswith("odor") else int) for k in PRESENTATION}
    save_npz(features,dict(target_counts=spike,all_signed=x,source_counts=arr,target_indices=target,target_root_ids=troots,
             source_indices=source,source_root_ids=sroots,input_row=table.input_row.to_numpy(),pilot50_row=table.pilot50_row.to_numpy(),**ids))
    freeze(OUT/"score_check.json",dict(plan=spec["plan"],protocol=sha(OUT/"protocol.json"),training_lock=sha(OUT/"training_lock.json"),
           code=sha(Path(__file__)),readers={key:sha(path) for key,path in paths.items()},readers_thresholds=thresholds,
           tolerance=TOL,independence=streams,presentations=sha(dest),features=sha(features),blocks_per_pilot=N,test_states=len(table),
           original_emission_vectors_matched=2*N*18,source_calls_replicated=2*N*12,
           paired_donor_features_verified=2*N*12,max_raw_logit_errors=errors))
    return table


def bootstrap(raw):
    # Retain the class and recipient pairing of all 12 presentations within each sampled block.
    rng=np.random.default_rng(BOOT)
    batch=50
    tail=raw.shape[2:]
    samples=np.empty((DRAWS,2,*tail))
    offsets=np.arange(batch)[:,None]*N
    for start in range(0,DRAWS,batch):
        choices=rng.integers(N,size=(batch,2,N))
        for p in range(2):
            counts=np.bincount((choices[:,p]+offsets).ravel(),minlength=batch*N).reshape(batch,N)
            samples[start:start+batch,p]=(counts@raw[p].reshape(N,-1)/N).reshape(batch,*tail)
    return samples


def metrics(values):
    result={}
    for i,r in enumerate(READERS):
        for j,s in enumerate("AB"):
            result[r+"_recall_"+s]=values[...,j,i]
        result[r+"_ba"]=values[...,i].mean(axis=-1)
    for r in ("chemical","source"):
        result["spike_minus_"+r+"_ba"]=result["spike_ba"]-result[r+"_ba"]
    return result


def summarize(table):
    hits=table[[r+"_hit" for r in READERS]].to_numpy().reshape(2,N,6,2,3)
    assert np.isin(hits,[0,.5,1]).all()
    observed,draws=metrics(hits),metrics(bootstrap(hits))
    blocks=table[PRESENTATION[:2]].drop_duplicates().reset_index(drop=True)
    for key,val in observed.items():
        blocks[key]=val.mean(axis=2).ravel()
    blocks.to_csv(OUT/"block_metrics.csv.gz",index=False,compression=GZIP)
    rows,confusion=[],[]
    for cohort,idx in (("34",[0]),("35",[1]),("all",[0,1])):
        sub=table[table.pilot.isin([PILOTS[i] for i in idx])]
        for k,(duration,recipient) in enumerate([*STRATA,("all","all")]):
            eligible=sub[(sub.duration_ms==duration)&(sub.input_odor==recipient)] if k<6 else sub
            for key,val in observed.items():
                points=val[idx].reshape(-1,6)
                sim=draws[key][:,idx,:].mean(axis=1)
                n=len(eligible)//2 if "_recall_" in key else len(eligible)
                rows.append(dict(cohort=cohort,duration_ms=duration,input_odor=recipient,metric=key,eligible=n,
                                 estimate=(points[:,k] if k<6 else points.ravel()).mean(),
                                 **interval(sim[:,k] if k<6 else sim.mean(axis=1))))
            for r in READERS:
                tab=pd.crosstab(eligible.state_odor,eligible[r+"_call"]).reindex(index=list("AB"),columns=["A","B","tie"],fill_value=0)
                for actual in "AB":
                    c=tab.loc[actual]
                    confusion.append(dict(cohort=cohort,duration_ms=duration,input_odor=recipient,reader=r,state_odor=actual,
                        call_A=int(c.A),call_B=int(c.B),call_tie=int(c.tie),eligible=int(c.sum()),weighted_correct=c[actual]+.5*c.tie))
                    expected=observed[r+"_recall_"+actual][idx].reshape(-1,6)
                    assert np.isclose((c[actual]+.5*c.tie)/c.sum(),(expected[:,k] if k<6 else expected.ravel()).mean())
    rates=pd.DataFrame(rows)
    rates.to_csv(OUT/"test_rates.csv",index=False)
    pd.DataFrame(confusion).to_csv(OUT/"confusion.csv",index=False)
    primary=rates.query("cohort=='all' and input_odor=='all' and metric==@PRIMARY").copy()
    assert len(primary)==1 and primary.eligible.item()==36864
    primary["lower_above_chance"]=primary.lo>.5
    primary.to_csv(OUT/"primary_result.csv",index=False)
    return rates,primary


def plot(rates):
    data=rates.query("input_odor=='all'").set_index(["metric","cohort"])
    panels=[
      (("spike_ba","chemical_ba","source_ba"),("Hedef ateşlemeleri","Hedefe kimyasal girdi","MBON varışları"),
       50,"Donör kokusunu tek sunumda tanıma","Dengeli doğruluk (%)"),
      (("spike_minus_chemical_ba","spike_minus_source_ba"),("Kimyasal girdiye göre","MBON varışlarına göre"),
       0,"Hedef ateşlemelerinin başarı farkı","Yüzde puan")]
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.6),layout="constrained")
    for ax,(keys,labels,null,title,unit) in zip(axes,panels):
        for j,(key,label) in enumerate(zip(keys,labels)):
            y,lo,hi=100*data.loc[key].reindex(["34","35","all"])[["estimate","lo","hi"]].to_numpy().T
            ax.errorbar(np.arange(3)+(j-(len(keys)-1)/2)*.15,y,yerr=np.maximum(0,[y-lo,hi-y]),fmt=("o","s","D")[j],
                        color=("#00776e","#aa4d28","#586284")[j],label=label,capsize=4)
        ax.axhline(null,color=".5",ls="--",lw=1)
        ax.set(xlim=(-.38,2.38),xticks=range(3),xticklabels=["Pilot 34","Pilot 35","Birleşik"],
               title=title,ylabel=unit+" · %95 güven aralığı")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.15),frameon=False,fontsize=9)
    fig.savefig(OUT/"comparison.png",dpi=180)
    plt.close(fig)


def run():
    table=score()
    rates,primary=summarize(table)
    plot(rates)
    freeze(OUT/"decision.json",dict(primary_metric=PRIMARY,lower_above_chance=bool(primary.lower_above_chance.item()),
           threshold=.5,coverage=.95,test_pilots=list(PILOTS),blocks_per_pilot=N,presentations=len(table),
           bootstrap_seed=BOOT,draws=DRAWS,analysis=sha(Path(__file__)),plan=sha(OUT/"PLAN.md"),protocol=sha(OUT/"protocol.json"),
           training_lock=sha(OUT/"training_lock.json"),score_check=sha(OUT/"score_check.json"),primary=sha(OUT/"primary_result.csv"),
           rates=sha(OUT/"test_rates.csv"),confusion=sha(OUT/"confusion.csv"),blocks=sha(OUT/"block_metrics.csv.gz"),figure=sha(OUT/"comparison.png")))
    print(primary.to_string(index=False),flush=True)


if __name__=="__main__":
    run()
