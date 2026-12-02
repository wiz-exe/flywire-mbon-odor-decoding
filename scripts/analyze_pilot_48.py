"""Score three frozen readers on physical A/B donors and resample paired blocks within cohort."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_pilot_42 import GZIP, freeze, read_json, save_npz, sha
from analyze_pilot_44 import direction_hit, interval
from analyze_pilot_45 import STRATA
from extract_pilot_42 import DURATIONS, SIZE, locked, roster
from run_pilot_39 import CONDITIONS, WINDOWS
from run_pilot_41 import TOL
from score_pilot_43 import KEYS

RESULTS = Path(__file__).resolve().parents[1]/"results"
OUT, P46, P37 = [RESULTS/f"pilot_{i}" for i in (48,46,37)]
PILOTS, N, BOOT = (40,41),1536,2027010803
READERS = ("chemical","target_spikes","source")
CONTRASTS = {"chemical_minus_target_spikes":("chemical","target_spikes"),
             "chemical_minus_source":("chemical","source"),
             "source_minus_target_spikes":("source","target_spikes")}
PRIMARY = "chemical_minus_target_spikes"
PAIR_KEYS = ["pilot","block","duration_ms","input_odor"]


def independence():
    roles=["recipient_drive_sha","donor_drive_sha"]
    cohorts={}
    checks={}
    for pilot in (*PILOTS,38):
        base=RESULTS/f"pilot_{pilot}"
        file=base/"block_manifest.csv"
        locked(file,read_json(base/"raw_check.json")["manifest"])
        table=pd.read_csv(file)
        n=N if pilot in PILOTS else 6144
        np.testing.assert_array_equal(table.block,np.arange(1,n+1))
        stream=set(table[roles].to_numpy().ravel())
        assert len(stream)==n*2
        cohorts[pilot]=stream
        checks[f"pilot_{pilot}"]=dict(distinct=len(stream),manifest=sha(file))
    for first,second in ((40,41),(40,38),(41,38)):
        assert cohorts[first].isdisjoint(cohorts[second])
    checks["overlap_test_cohorts"]=0
    checks["overlap_with_pilot38_training"]=0
    return checks


def cohort(pilot, signed_coef, spike_coef, direction, matrix, mb, target, ids):
    folder=RESULTS/f"pilot_{pilot}"
    support=RESULTS/("pilot_43" if pilot==40 else "pilot_42")
    counts_path=support/("target_counts.npz" if pilot==40 else "test_counts.npz")
    counted=read_json(support/("score_check.json" if pilot==40 else "test_extraction.json"))
    raw=read_json(folder/"raw_check.json")
    locked(counts_path,counted["counts"])
    locked(folder/"signed_inputs.npz",raw["inputs"])
    locked(folder/"protocol.json",raw["protocol"])
    assert counted.get("input_vectors",counted.get("prior_source_inputs"))==raw["inputs"]
    assert raw["all_native_sums_exact"] and raw["all_mbon_arrival_sums_exact"] and raw["windows"]==N*36
    spec=read_json(folder/"protocol.json")
    assert spec["materialization"]==783 and spec["delay_steps"]==18
    assert spec["windows_steps"]==[[3750,5000],[5000,6250]]
    origin=pd.read_csv(folder/"trials.csv.gz",usecols=KEYS+["state_odor","source_call","source_score"])
    reference=pd.read_csv(support/"trials.csv.gz",usecols=KEYS+["state_odor","source_call","source_score","target_total"])
    order=pd.MultiIndex.from_product([range(1,N+1),DURATIONS,list("AB"),CONDITIONS,WINDOWS],names=KEYS)
    assert order.equals(pd.MultiIndex.from_frame(origin[KEYS]))
    assert origin[KEYS+["state_odor","source_call"]].equals(reference[KEYS+["state_odor","source_call"]])
    state=np.where(origin.condition=="donor_opposite",origin.input_odor.map({"A":"B","B":"A"}),origin.input_odor)
    np.testing.assert_array_equal(origin.state_odor,state)
    late=origin[(origin.test_window=="late") & (origin.condition!="recipient_own")]
    a,b=(late[late.state_odor==state] for state in "AB")
    keys=["block","duration_ms","input_odor","test_window"]
    frame=a[keys].reset_index(drop=True)
    assert frame.equals(b[keys].reset_index(drop=True)) and len(frame)==N*6
    frame.insert(0,"pilot",pilot)
    ix,iy=a.index.to_numpy(),b.index.to_numpy()
    frame["donor_A_row"],frame["donor_B_row"]=ix,iy

    with np.load(folder/"signed_inputs.npz") as syn, np.load(counts_path) as spikes:
        for obj in (syn,spikes):
            np.testing.assert_array_equal(obj["target_indices"],target)
        np.testing.assert_array_equal(spikes["target_root_ids"],ids)
        np.testing.assert_array_equal(syn["source_indices"],mb)
        assert syn["mV_per_unit"].item()==spec["lif_params"]["w_syn"]
        all_signed,isolated,aligned=syn["all_signed"],syn["mbon_signed"],syn["aligned"]
        emitted=spikes["target_counts"]
        assert all_signed.shape==isolated.shape==aligned.shape==emitted.shape==(N*36,SIZE)
        assert all(np.issubdtype(x.dtype,np.integer) for x in (all_signed,isolated,aligned,emitted))
        np.testing.assert_array_equal(emitted.sum(axis=1),reference.target_total)
        total=aligned.sum(axis=1)
        assert np.all(total>0)
        source_scores=(aligned@direction)/total
        for archived in (origin,reference):
            np.testing.assert_allclose(source_scores,archived.source_score,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(spikes["source_call"],origin.source_call.map({"A":1,"B":-1}))
        # Subtract signed integers before scoring; non-MBON input is shared by the donors.
        chemical_delta=all_signed[ix].astype(np.int64)-all_signed[iy]
        isolated_delta=isolated[ix].astype(np.int64)-isolated[iy]
        np.testing.assert_array_equal(chemical_delta,isolated_delta)
        np.testing.assert_array_equal((aligned[ix].astype(np.int64)-aligned[iy])@matrix,isolated_delta)
        target_delta=emitted[ix].astype(np.int32)-emitted[iy]
        for name,x,y,delta in (
                ("chemical",all_signed[ix]@signed_coef,all_signed[iy]@signed_coef,chemical_delta@signed_coef),
                ("target_spikes",emitted[ix]@spike_coef,emitted[iy]@spike_coef,target_delta@spike_coef),
                ("source",source_scores[ix],source_scores[iy],source_scores[ix]-source_scores[iy])):
            assert np.isfinite(x).all() and np.isfinite(y).all()
            np.testing.assert_allclose(delta,x-y,atol=2e-10,rtol=1e-11)
            np.testing.assert_array_equal(direction_hit(delta),direction_hit(x-y))
            frame[name+"_A"],frame[name+"_B"]=x,y
            frame[name+"_delta"],frame[name+"_hit"]=delta,direction_hit(delta)
    for comparison,(first,second) in CONTRASTS.items():
        frame[comparison+"_hit"]=frame[first+"_hit"]-frame[second+"_hit"]
    return frame,chemical_delta,target_delta


def score():
    spec,lock=read_json(OUT/"protocol.json"),read_json(OUT/"training_lock.json")
    locked(OUT/"protocol.json",lock["protocol"])
    locked(OUT/"PLAN.md",spec["plan"])
    assert lock["plan"]==spec["plan"] and spec["test_pilots"]==list(PILOTS)
    assert spec["blocks_per_pilot"]==N and spec["bootstrap_seed"]==BOOT and spec["bootstrap_draws"]==10000
    assert spec["difference_tolerance"]==TOL and spec["windows_steps"]==[[5000,6250]]
    assert spec["primary_coverage"]==spec["secondary_coverage"]==.95
    for name,checksum in spec["source_files"].items():
        locked(RESULTS/name,checksum)
    for name,checksum in lock["source_files"].items():
        assert spec["source_files"][name]==checksum
    for name,checksum in lock["training_files"].items():
        locked(OUT/name,checksum)
    new=OUT/"input_reader.npz"
    prior=P46/"donor_reader.npz"
    source=P37/"recovery_reader.npz"
    locked(new,lock["reader"])
    locked(prior,read_json(P46/"training_lock.json")["reader"])
    locked(source,read_json(P37/"protocol.json")["projection"])
    mb,target,ids,_=roster()
    with np.load(new) as a,np.load(prior) as b,np.load(source) as c:
        for z in (a,b):
            np.testing.assert_array_equal(z["target_indices"],target)
            np.testing.assert_array_equal(z["target_root_ids"],ids)
            assert z["intercept"].item()==0 and z["tolerance"].item()==TOL
        assert a["mV_per_unit"].item()==.275
        np.testing.assert_array_equal(c["target_indices"],target)
        np.testing.assert_array_equal(c["source_indices"],mb)
        assert np.issubdtype(c["signed_weights"].dtype,np.integer)
        inputs=(a["raw_coef"],b["raw_coef"],c["source_directions"][:,0],c["signed_weights"],mb,target,ids)
    streams=independence()
    scored=[cohort(pilot,*inputs) for pilot in PILOTS]
    pairs=pd.concat([x[0] for x in scored],ignore_index=True)
    order=pd.MultiIndex.from_product([PILOTS,range(1,N+1),DURATIONS,list("AB")],names=PAIR_KEYS)
    assert order.equals(pd.MultiIndex.from_frame(pairs[PAIR_KEYS]))
    features=dict(chemical_delta=np.concatenate([x[1] for x in scored]),target_delta=np.concatenate([x[2] for x in scored]),
                  target_indices=target,target_root_ids=ids,pilot=pairs.pilot.to_numpy(),block=pairs.block.to_numpy(),
                  duration_ms=pairs.duration_ms.to_numpy(),input_odor=pairs.input_odor.to_numpy(dtype="U1"))
    counts=OUT/"test_contrasts.npz"
    save_npz(counts,features)
    pairs.to_csv(OUT/"donor_pairs.csv.gz",index=False,compression=GZIP)
    freeze(OUT/"score_check.json",dict(plan=spec["plan"],protocol=sha(OUT/"protocol.json"),training_lock=sha(OUT/"training_lock.json"),
           code=sha(Path(__file__)),new_reader=sha(new),target_reader=sha(prior),source_reader=sha(source),
           pairs=sha(OUT/"donor_pairs.csv.gz"),features=sha(counts),pair_count=len(pairs),test_pilots=list(PILOTS),
           blocks_per_pilot=N,decision_tolerance=TOL,independence=streams,all_minus_isolated_delta_identical=True,
           source_counts_times_signed_connectivity_equals_delta=True,cell_pair_cancellations=len(pairs)*SIZE))
    return pairs


def bootstrap(hits):
    # Draw full blocks independently inside each cohort; reuse each draw for every reader and stratum.
    rng=np.random.default_rng(BOOT)
    n_draws,batch=10000,50
    samples=np.empty((n_draws,2,6,len(READERS)))
    offsets=np.arange(batch)[:,None]*N
    for start in range(0,n_draws,batch):
        choices=rng.integers(N,size=(batch,2,N))
        for i in range(2):
            weights=np.bincount((choices[:,i]+offsets).ravel(),minlength=batch*N).reshape(batch,N)
            samples[start:start+batch,i]=(weights@hits[i].reshape(N,-1)/N).reshape(batch,6,len(READERS))
    return samples


def summarize(pairs):
    hits=pairs[[key+"_hit" for key in READERS]].to_numpy().reshape(2,N,6,len(READERS))
    assert np.isin(hits,[0,.5,1]).all()
    sampled=bootstrap(hits)
    rows,counts=[],[]
    for i,pilot in enumerate(PILOTS):
        frame=pd.DataFrame(dict(pilot=pilot,block=np.arange(1,N+1),eligible=6))
        for j,key in enumerate(READERS):
            obs=hits[i,:,:,j]
            for tag,hit in (("positive",1),("tied",.5),("negative",0)):
                frame[key+"_"+tag]=(obs==hit).sum(axis=1)
        for key,(first,second) in CONTRASTS.items():
            frame[key+"_hit_sum"]=(hits[i,:,:,READERS.index(first)]-hits[i,:,:,READERS.index(second)]).sum(axis=1)
        counts.append(frame)
    pd.concat(counts,ignore_index=True).to_csv(OUT/"donor_odor_blocks.csv.gz",index=False,compression=GZIP)
    for cohort,indices in ((str(PILOTS[0]),[0]),(str(PILOTS[1]),[1]),("pooled",[0,1])):
        observed={r:hits[...,j][indices].reshape(-1,6) for j,r in enumerate(READERS)}
        draws={r:sampled[...,j][:,indices,:].mean(axis=1) for j,r in enumerate(READERS)}
        for key,(first,second) in CONTRASTS.items():
            observed[key]=observed[first]-observed[second]
            draws[key]=draws[first]-draws[second]
        for key,obs in observed.items():
            for k,(duration,odor) in enumerate([*STRATA,("all","all")]):
                v=obs[:,k] if k<6 else obs.ravel()
                sample=draws[key][:,k] if k<6 else draws[key].mean(axis=1)
                row=dict(cohort=cohort,test_window="late",reader=key,duration_ms=duration,input_odor=odor,
                         eligible=len(v),estimate=v.mean(),**interval(sample))
                if key in READERS:
                    row.update(positive=int((v==1).sum()),negative=int((v==0).sum()),tied=int((v==.5).sum()))
                else:
                    row.update(first_higher_hit=int((v>0).sum()),second_higher_hit=int((v<0).sum()),same_hit=int((v==0).sum()))
                rows.append(row)
    stats=pd.DataFrame(rows)
    stats.to_csv(OUT/"donor_odor_rates.csv",index=False)
    primary=stats.query("cohort=='pooled' and reader==@PRIMARY and input_odor=='all'").copy()
    assert len(primary)==1 and primary.eligible.item()==N*12
    primary["lower_above_zero"]=primary.lo>0
    primary.to_csv(OUT/"primary_result.csv",index=False)
    return stats,primary


def plot(table):
    data=table.query("input_odor=='all'").set_index(["reader","cohort"])
    cohorts=["40","41","pooled"]
    colors=["#086c73","#ac512b","#525f82"]
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.75),layout="constrained")
    panels=[(READERS,["Kimyasal girdi","Hedef ateşlemeleri","Kaynak MBON"],50,"A kokulu donörün daha yüksek puan alma oranı","Yüzde"),
            (list(CONTRASTS),["Girdi eksi ateşleme","Girdi eksi kaynak","Kaynak eksi ateşleme"],0,"Aynı çiftlerde başarı farkı","Yüzde puan")]
    for ax,(keys,labels,null,title,unit) in zip(axes,panels):
        for j,(key,label) in enumerate(zip(keys,labels)):
            y,lo,hi=100*data.loc[key].reindex(cohorts)[["estimate","lo","hi"]].to_numpy().T
            ax.errorbar(np.arange(3)+(j-1)*.13,y,yerr=np.maximum(0,[y-lo,hi-y]),fmt=["o","s","D"][j],
                        color=colors[j],capsize=3,label=label)
        ax.axhline(null,color=".5",lw=1,ls="--")
        ax.set(xlim=(-.36,2.36),xticks=range(3),xticklabels=["Pilot 40","Pilot 41","Birleşik"],
               title=title,ylabel=unit+" (%95 güven aralığı)")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),frameon=False,fontsize=9)
    fig.savefig(OUT/"comparison.png",dpi=180)
    plt.close(fig)


def run():
    pairs=score()
    stats,primary=summarize(pairs)
    plot(stats)
    freeze(OUT/"decision.json",dict(lower_above_zero=bool(primary.lower_above_zero.item()),blocks_per_pilot=N,
           pairs=len(pairs),bootstrap_seed=BOOT,draws=10000,coverage=.95,analysis=sha(Path(__file__)),
           protocol=sha(OUT/"protocol.json"),training_lock=sha(OUT/"training_lock.json"),score_check=sha(OUT/"score_check.json"),
           primary=sha(OUT/"primary_result.csv"),rates=sha(OUT/"donor_odor_rates.csv"),paired=sha(OUT/"donor_pairs.csv.gz"),
           block_counts=sha(OUT/"donor_odor_blocks.csv.gz")))
    print(primary[["reader","estimate","lo","hi","lower_above_zero"]].to_string(index=False),flush=True)


if __name__=="__main__":
    run()
