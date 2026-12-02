"""Evaluate a frozen single-presentation logistic reader and two frozen threshold controls."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_pilot_42 import GZIP, freeze, read_json, save_npz, sha
from analyze_pilot_44 import interval
from analyze_pilot_45 import STRATA
from analyze_pilot_48 import PAIR_KEYS, independence
from extract_pilot_42 import DURATIONS, SIZE, locked
from run_pilot_39 import CONDITIONS, WINDOWS
from run_pilot_41 import TOL
from score_pilot_43 import KEYS
from score_pilot_50 import N, PRESENTATION, RESULTS, anatomy

OUT,P34,P48,P49,P50 = [RESULTS/f"pilot_{i}" for i in (51,34,48,49,50)]
PILOTS,READERS = (40,41),("logistic","chemical","source")
BOOT,DRAWS,PRIMARY = 2027011103,10000,"logistic_ba"


def calls(margins):
    return np.select([margins>TOL,margins< -TOL],["A","B"],default="tie")


def cohort(pilot,source,target,mb_matrix,physical):
    folder=RESULTS/f"pilot_{pilot}"
    raw=read_json(folder/"raw_check.json")
    spec=read_json(folder/"protocol.json")
    for file,key in (("signed_inputs.npz","inputs"),("protocol.json","protocol"),("block_manifest.csv","manifest")):
        locked(folder/file,raw[key])
    assert raw["all_native_sums_exact"] and raw["all_mbon_arrival_sums_exact"] and raw["windows"]==N*36
    assert spec["materialization"]==783 and spec["delay_steps"]==18 and spec["lif_params"]["dt"]==.1
    assert spec["windows_steps"]==[[3750,5000],[5000,6250]]
    gate=read_json(folder/"identity_gate.json")
    assert gate["protocol"]==raw["protocol"] and gate["all_exact"] and gate["blocks"]==N
    locked(folder/"identity_check.csv",gate["checks"])
    for name in ("targets.csv","mbons.csv","mbon_to_targets.csv","target_inputs.csv.gz"):
        locked(folder/name,read_json(P34/"anatomy_lock.json")["files"][name])
    keys=[*KEYS,"state_odor"]
    frame=pd.read_csv(folder/"trials.csv.gz",usecols=keys)
    original_order=pd.MultiIndex.from_product([range(1,N+1),DURATIONS,list("AB"),CONDITIONS,WINDOWS],names=KEYS)
    assert original_order.equals(pd.MultiIndex.from_frame(frame[KEYS]))
    donor=np.where(frame.condition=="donor_opposite",frame.input_odor.map({"B":"A","A":"B"}),frame.input_odor)
    np.testing.assert_array_equal(donor,frame.state_odor)
    frame=frame[(frame.test_window=="late")&(frame.condition!="recipient_own")].copy()
    frame.insert(0,"pilot",pilot)
    frame["input_row"]=frame.index
    frame=frame.sort_values(PRESENTATION).reset_index(drop=True)
    for s in "AB":
        sub=frame[frame.state_odor==s]
        archived=physical[physical.pilot==pilot]
        assert sub[PAIR_KEYS].reset_index(drop=True).equals(archived[PAIR_KEYS].reset_index(drop=True))
        np.testing.assert_array_equal(sub.input_row,archived["donor_"+s+"_row"])
    with np.load(folder/"signed_inputs.npz") as z:
        np.testing.assert_array_equal(z["source_indices"],source)
        np.testing.assert_array_equal(z["target_indices"],target)
        assert z["mV_per_unit"].item()==spec["lif_params"]["w_syn"]==.275
        all_s,isolated,aligned = z["all_signed"],z["mbon_signed"],z["aligned"]
    for feature in (all_s,isolated,aligned):
        assert feature.shape==(N*36,SIZE) and np.issubdtype(feature.dtype,np.integer)
    assert (aligned>=0).all()
    np.testing.assert_array_equal(aligned@mb_matrix,isolated)
    # Confirm the constant recipient background in own, same and opposite conditions before selecting individual states.
    backgrounds=(all_s.astype(np.int64)-isolated).reshape(N,3,2,3,2,SIZE)
    np.testing.assert_array_equal(backgrounds[:,:,:,0],backgrounds[:,:,:,1])
    np.testing.assert_array_equal(backgrounds[:,:,:,0],backgrounds[:,:,:,2])
    rows=frame.input_row.to_numpy()
    return frame,all_s[rows],isolated[rows],aligned[rows]


def score():
    spec,train=read_json(OUT/"protocol.json"),read_json(OUT/"training_lock.json")
    locked(OUT/"PLAN.md",spec["plan"])
    locked(OUT/"protocol.json",train["protocol"])
    assert train["plan"]==spec["plan"] and spec["test_pilots"]==list(PILOTS)
    assert spec["bootstrap_seed"]==BOOT and spec["bootstrap_draws"]==DRAWS and spec["primary_coverage"]==.95
    assert spec["blocks_per_pilot"]==N and spec["windows_steps"]==[[5000,6250]]
    for name,digest in spec["source_files"].items():
        locked(RESULTS/name,digest)
    for name,digest in train["training_files"].items():
        locked(OUT/name,digest)
    assert all(spec["source_files"].get(name)==h for name,h in train["source_files"].items())
    trained,chemical,source_model = OUT/"logistic_reader.npz",P48/"input_reader.npz",P49/"source_reader.npz"
    cutoffs=P50/"thresholds.npz"
    old=read_json(P50/"training_lock.json")
    for path,key in ((cutoffs,"thresholds"),(chemical,"chemical_reader"),(source_model,"source_reader")):
        locked(path,old[key])
    locked(trained,train["reader"])
    source,target,sroots,troots,weights=anatomy()
    matrix=weights[source].toarray()
    np.testing.assert_equal(np.count_nonzero(matrix),1929)
    prior_pairs=P48/"donor_pairs.csv.gz"
    locked(prior_pairs,read_json(P48/"score_check.json")["pairs"])
    physical=pd.read_csv(prior_pairs,usecols=[*PAIR_KEYS,"donor_A_row","donor_B_row","chemical_A","chemical_B"])
    streams=independence()
    stream_cols=["recipient_drive_sha","donor_drive_sha"]
    test_hash=set().union(*(set(pd.read_csv(RESULTS/f"pilot_{p}"/"block_manifest.csv",usecols=stream_cols).to_numpy().ravel()) for p in PILOTS))
    for p in (34,35):
        file=RESULTS/f"pilot_{p}"/"block_manifest.csv"
        locked(file,read_json(RESULTS/"pilot_36"/"history"/"sources.json")[f"pilot{p}"])
        previous=set(pd.read_csv(file,usecols=stream_cols).to_numpy().ravel())
        assert test_hash.isdisjoint(previous) and len(previous)==2*N
        streams[f"overlap_pilot{p}"]=0
    samples=[cohort(p,source,target,matrix,physical) for p in PILOTS]
    table=pd.concat([s[0] for s in samples],ignore_index=True)
    all_s,isolated,arr=[np.concatenate([s[i] for s in samples]) for i in range(1,4)]
    order=pd.MultiIndex.from_product([PILOTS,range(1,N+1),DURATIONS,list("AB"),list("AB")],names=PRESENTATION)
    assert order.equals(pd.MultiIndex.from_frame(table[PRESENTATION]))
    with np.load(trained) as z,np.load(chemical) as ch,np.load(source_model) as mb,np.load(cutoffs) as th:
        for model,axis,ix,ids in ((z,"target",target,troots),(ch,"target",target,troots),(mb,"source",source,sroots)):
            np.testing.assert_array_equal(model[axis+"_indices"],ix)
            np.testing.assert_array_equal(model[axis+"_root_ids"],ids)
            assert model["tolerance"].item()==TOL
        assert th["tolerance"].item()==TOL and ch["intercept"].item()==mb["intercept"].item()==0
        assert ch["mV_per_unit"].item()==.275 and np.all(z["scale"]>0)
        score=((all_s-z["center"])/z["scale"])@z["coef"]+z["intercept"].item()
        raw_score=all_s@z["raw_coef"]+z["raw_intercept"].item()
        np.testing.assert_allclose(score,raw_score,atol=2e-10,rtol=1e-10)
        np.testing.assert_array_equal(calls(score),calls(raw_score))
        scores=dict(logistic=score,chemical=all_s@ch["raw_coef"],source=arr@mb["raw_coef"])
        thresholds=dict(logistic=0.,chemical=th["chemical_threshold"].item(),source=th["source_threshold"].item())
    for r,value in scores.items():
        assert np.isfinite(value).all()
        pred=calls(value-thresholds[r])
        table[r+"_score"]=value
        table[r+"_call"]=pred
        table[r+"_hit"]=np.where(pred=="tie",.5,pred==table.state_odor)
    for i,s in enumerate("AB"):
        np.testing.assert_allclose(scores["chemical"][i::2],physical["chemical_"+s],rtol=1e-13,atol=2e-10)
    path=OUT/"presentations.csv.gz"
    table.to_csv(path,index=False,compression=GZIP)
    pp=OUT/"test_features.npz"
    identity={k:table[k].to_numpy(dtype="U1" if k.endswith("odor") else int) for k in PRESENTATION}
    save_npz(pp,dict(all_signed=all_s,mbon_signed=isolated,source_counts=arr,source_indices=source,target_indices=target,
                     source_root_ids=sroots,target_root_ids=troots,input_row=table.input_row.to_numpy(),**identity))
    freeze(OUT/"score_check.json",dict(plan=spec["plan"],protocol=sha(OUT/"protocol.json"),training_lock=sha(OUT/"training_lock.json"),
           code=sha(Path(__file__)),reader=sha(trained),chemical_reader=sha(chemical),source_reader=sha(source_model),
           thresholds=sha(cutoffs),readers_thresholds=thresholds,presentations=sha(path),features=sha(pp),
           test_states=len(table),blocks_per_pilot=N,independence=streams,historical_donor_rows=sha(prior_pairs),
           tolerance=TOL,all_own_and_transfer_backgrounds_matched=True,absolute_signed_mbon_vectors_verified=N*36*2,
           max_raw_logit_error=float(np.max(abs(score-raw_score))),signed_archives={str(p):sha(RESULTS/f"pilot_{p}"/"signed_inputs.npz") for p in PILOTS}))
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
        result["logistic_minus_"+r+"_ba"]=result["logistic_ba"]-result[r+"_ba"]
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
    for cohort,idx in (("40",[0]),("41",[1]),("all",[0,1])):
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
      (("logistic_ba","chemical_ba","source_ba"),("Tek-sunum kimyasal","Eşli eğitimli kimyasal","MBON varışları"),
       50,"Donör kokusunu tek sunumda tanıma","Dengeli doğruluk (%)"),
      (("logistic_minus_chemical_ba","logistic_minus_source_ba"),("Eşli eğitimli kimyasala göre","MBON varışlarına göre"),
       0,"Yeni okuyucunun başarı farkı","Yüzde puan")]
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.6),layout="constrained")
    for ax,(keys,labels,null,title,unit) in zip(axes,panels):
        for j,(key,label) in enumerate(zip(keys,labels)):
            y,lo,hi=100*data.loc[key].reindex(["40","41","all"])[["estimate","lo","hi"]].to_numpy().T
            ax.errorbar(np.arange(3)+(j-(len(keys)-1)/2)*.15,y,yerr=np.maximum(0,[y-lo,hi-y]),fmt=("o","s","D")[j],
                        color=("#00776e","#aa4d28","#586284")[j],label=label,capsize=4)
        ax.axhline(null,color=".5",ls="--",lw=1)
        ax.set(xlim=(-.38,2.38),xticks=range(3),xticklabels=["Pilot 40","Pilot 41","Birleşik"],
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
