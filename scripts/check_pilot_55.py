"""Audit grouped temporal odor classification, verified emission bins and all order controls."""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from check_pilot_42 import digest_vectors,read,sha
from check_pilot_51 import classcode
from check_pilot_53 import select_physical


RESULTS=Path(__file__).resolve().parents[1]/"results"
P38,P40,P41,P42,P43,P44,P47,P53,OUT=(RESULTS/f"pilot_{i}" for i in (38,40,41,42,43,44,47,53,55))
N,M,BOOT,TOL=1536,6144,2027011503,1e-10
PILOTS=(40,41)
READERS=("temporal","total","permuted")
KEY=["block","duration_ms","input_odor","condition","test_window"]
PHYS=["pilot","block","duration_ms","input_odor","state_odor"]
STRATA=[("all","all")]+[(str(d),s) for d in (125,250,375) for s in "AB"]
ORDERS=np.array(list(permutations(range(5))))


def save(name,record):
    path=OUT/name
    if path.exists():
        assert read(path)==record,name
        return
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


def rebinned(pilot,row):
    path=RESULTS/f"pilot_{pilot}/transfer/block_{row.block:03}.npz"
    assert sha(path)==row.transfer_sha
    recounted=[]
    with np.load(path) as r:
        assert str(r["recipient_sha"])==row.recipient_sha and str(r["donor_sha"])==row.donor_sha
        for d in (125,250,375):
            for receiver in "AB":
                for donor in "AB":
                    packed=r[f"target_{d}_{receiver}_{donor}"].astype(np.int64)
                    tick,cell=np.divmod(packed,96)
                    assert (tick>=0).all() and (tick<2500).all()
                    # Use explicit half-open absolute emission-time masks. No
                    # projection delay applies to spikes emitted by these targets.
                    absolute=tick+3750
                    absolute_edges=np.arange(5000,6251,250)
                    recounted.append([np.bincount(cell[(absolute>=a)&(absolute<b)],minlength=96)
                                      for a,b in zip(absolute_edges,absolute_edges[1:])])
    return np.array(recounted)


def features(stage):
    path=OUT/f"{stage}_bins.npz"
    index=pd.read_csv(OUT/f"{stage}_index.csv.gz")
    with np.load(path) as z:
        x=z["counts"]
        assert x.shape==(len(index),5,96) and np.issubdtype(x.dtype,np.integer) and (x>=0).all()
        assert np.array_equal(z["bin_edges_steps"],np.arange(5000,6251,250))
        assert np.array_equal(z["bin_edges_ms"],np.arange(500,626,25))
        roster=pd.read_csv(P38/"targets.csv")
        assert np.array_equal(z["target_indices"],roster.model_index) and np.array_equal(z["target_root_ids"],roster.root_id)
        for key in PHYS:
            assert np.array_equal(z[key],index[key])
    return x,index


def raw(stage):
    spec=read(OUT/"protocol.json")
    assert spec["plan"]==sha(OUT/"PLAN.md") and spec["bootstrap_seed"]==BOOT
    if stage=="test":
        assert (OUT/"training_lock.json").is_file()
    pilots=(38,) if stage=="training" else PILOTS
    n=M if stage=="training" else N
    stride=96 if stage=="training" else 48
    x,index=features(stage)
    assert len(x)==n*12*len(pilots)
    drives=set()
    if stage=="test":
        for previous in (38,34,35,36):
            tab=pd.read_csv(RESULTS/f"pilot_{previous}/block_manifest.csv")
            combined=set(tab.recipient_drive_sha)|set(tab.donor_drive_sha)
            assert len(combined)==2*len(tab) and combined.isdisjoint(drives)
            drives.update(combined)
    totals={}
    for ip,pilot in enumerate(pilots):
        folder=RESULTS/f"pilot_{pilot}"
        manifest=pd.read_csv(folder/"block_manifest.csv")
        assert manifest.block.tolist()==list(range(1,n+1))
        new=set(manifest.recipient_drive_sha)|set(manifest.donor_drive_sha)
        assert len(new)==2*n and new.isdisjoint(drives)
        drives.update(new)
        full=pd.read_csv(folder/"trials.csv.gz",usecols=KEY+["state_odor"])
        physical=select_physical(full,n,False)
        local=index.iloc[ip*12*n:(ip+1)*12*n]
        assert local.pilot.eq(pilot).all() and np.array_equal(local.archive_row,physical.index)
        assert local[physical.columns].reset_index(drop=True).equals(physical.reset_index(drop=True))
        prior,original,report={38:(44,P44/"target_counts.npz",P44/"raw_audit.json"),
                40:(43,P43/"target_counts.npz",P43/"raw_audit.json"),
                41:(42,P42/"test_counts.npz",P42/"test_raw_audit.json")}[pilot]
        assert local.prior_pilot.eq(prior).all()
        with np.load(original) as a:
            counts=a["target_counts"]
            assert digest_vectors(counts)==read(report)["target_counts_sha"]
            for col,key in (("root_id","target_root_ids"),("model_index","target_indices")):
                assert np.array_equal(a[key],pd.read_csv(P38/"targets.csv")[col])
                assert np.array_equal(a[key],pd.read_csv(folder/"targets.csv")[col])
        bins=x[ip*12*n:(ip+1)*12*n]
        whole=bins.sum(axis=1,dtype=np.int32)
        assert np.array_equal(whole,counts[physical.index])
        totals[str(pilot)]=digest_vectors(whole)
        for row in manifest.iloc[::stride].itertuples(index=False):
            sl=slice((row.block-1)*12,row.block*12)
            assert np.array_equal(bins[sl],rebinned(pilot,row))
    if stage=="training":
        diff=x[::2]-x[1::2]
        with np.load(P47/"training_bins.npz") as prior:
            historical=prior["differences"]
            assert np.array_equal(diff.reshape(historical.shape),historical)
            assert digest_vectors(historical)==read(P47/"training_raw_audit.json")["differences_sha"]
    receipt=read(OUT/f"{stage}_extraction.json")
    assert sha(OUT/f"{stage}_bins.npz")==receipt["bins"] and sha(OUT/f"{stage}_index.csv.gz")==receipt["index"]
    save(f"{stage}_raw_audit.json",dict(pilots=list(pilots),absolute_donor_states=len(index),
         all_cellwise_125ms_sums_exact=len(index)*96,full_125ms_digests=totals,raw_spot_blocks=64,
         direct_recounted_absolute_states=64*12,zero_delay_25ms_histograms=True,physical_map_exact=True,
         prior_all_36864_five_bin_differences_checked=stage=="training",bins=sha(OUT/f"{stage}_bins.npz"),
         index=sha(OUT/f"{stage}_index.csv.gz"),five_bin_digest=digest_vectors(x)))


def verify_solution(raw,labels,reg,weights,center,scale):
    # Exact class balance in every fold. Compute gradient and logistic loss in
    # bounded-size batches from raw integer feature rows. All penalties are
    # checked in parallel; the intercept derivative has no regularization term.
    n,d=raw.shape
    assert labels.sum()*2==n
    mu=raw.sum(axis=0,dtype=np.int64)/n
    sumsquares=np.zeros(d,dtype=np.int64)
    width=2048
    for start in range(0,n,width):
        part=raw[start:start+width].astype(np.int32)
        sumsquares+=(part*part).sum(axis=0,dtype=np.int64)
    std=np.sqrt(np.maximum(0,sumsquares/n-mu**2))
    std[std==0]=1.
    np.testing.assert_allclose(mu,center,rtol=1e-13,atol=5e-14)
    np.testing.assert_allclose(std,scale,rtol=2e-11,atol=2e-13)
    beta,offset=weights[:,:-1].T,weights[:,-1]
    gradient=np.zeros_like(beta)
    intercept_grad=np.zeros(len(offset))
    losses=np.zeros(len(offset))
    for start in range(0,n,width):
        z=(raw[start:start+width]-mu)/std
        y=labels[start:start+width,None]
        logit=z@beta+offset
        residual=expit(logit)-y
        gradient+=z.T@residual
        intercept_grad+=residual.sum(axis=0)
        losses+=(np.logaddexp(0.,logit)-y*logit).sum(axis=0)
    objective=losses/n+.5*reg*(beta**2).sum(axis=0)
    grad=np.maximum(np.max(abs(gradient/n+beta*reg),axis=0),abs(intercept_grad/n))
    assert np.all(grad<1e-10),grad
    return objective,grad


def fit():
    bins,index=features("training")
    assert sha(OUT/"training_bins.npz")==read(OUT/"training_raw_audit.json")["bins"]
    x=bins.reshape(len(index),480)
    y=(index.state_odor=="A").to_numpy(dtype=int)
    splits=pd.read_csv(P53/"training_folds.csv")
    assert sha(P53/"training_folds.csv")==sha(OUT/"training_folds.csv")
    assert splits.block.tolist()==list(range(1,M+1)) and np.bincount(splits.fold).tolist()==[1024]*6
    folds=splits.fold.to_numpy()[index.block.to_numpy()-1]
    penalties=np.array([10.,1.,.1,.01,.001,.0001,.00001])
    with np.load(OUT/"training_scores.npz") as z:
        assert np.array_equal(z["penalties"],penalties) and np.array_equal(z["fold"],folds)
        gold=z["oof_logits"]
        centers,scales,priors=z["fold_centers"],z["fold_scales"],z["fold_coef_and_intercept"]
    computed=np.empty_like(gold)
    max_grad=0.
    opt=pd.read_csv(OUT/"optimization.csv").set_index(["fit","penalty"])
    for k in range(6):
        held=folds==k
        assert held.sum()==12288
        obj,grad=verify_solution(x[~held],y[~held],penalties,priors[k],centers[k],scales[k])
        np.testing.assert_allclose(obj,opt.loc[f"fold_{k}"].loc[penalties].objective,atol=3e-12,rtol=1e-12)
        max_grad=max(max_grad,float(grad.max()))
        for j,w in enumerate(priors[k]):
            in_raw_units=w[:-1]/scales[k]
            computed[held,j]=x[held]@in_raw_units+(w[-1]-centers[k]@in_raw_units)
    np.testing.assert_allclose(gold,computed,atol=2e-10,rtol=3e-10)
    pred=classcode(computed)
    assert np.array_equal(pred,classcode(gold))
    credit=1+pred*(2*y[:,None]-1)
    correct=credit.sum(axis=0)
    best=penalties[correct==correct.max()].max()
    table=pd.read_csv(OUT/"training_cv.csv").set_index("penalty").loc[penalties]
    np.testing.assert_allclose(correct/(2*len(y)),table.balanced,atol=1e-15,rtol=0)
    for code,label in (("A",1),("B",0)):
        c=credit[y==label]
        assert np.array_equal((c==2).sum(axis=0),table["correct_"+code])
        assert np.array_equal((c==1).sum(axis=0),table["tied_"+code])
    assert table.index[table.chosen].tolist()==[best]
    lock=read(OUT/"training_lock.json")
    reader=OUT/"logistic_reader.npz"
    assert sha(reader)==lock["reader"] and sha(OUT/"protocol.json")==lock["protocol"]
    assert all(sha(OUT/k)==v for k,v in lock["training_files"].items())
    with np.load(reader) as z:
        assert z["penalty"]==best and z["tolerance"]==TOL
        assert np.array_equal(z["target_indices"],pd.read_csv(P38/"targets.csv").model_index)
        assert np.array_equal(z["target_root_ids"],pd.read_csv(P38/"targets.csv").root_id)
        assert np.array_equal(z["raw_coef"].ravel(),z["coef"].ravel()/z["scale"].ravel())
        assert np.isclose(float(z["raw_intercept"]),z["intercept"]-z["center"].ravel()@z["raw_coef"].ravel(),atol=1e-13)
        w=np.r_[z["coef"].ravel(),z["intercept"]][None,:]
        obj,grad=verify_solution(x,y,np.array([best]),w,z["center"].ravel(),z["scale"].ravel())
        np.testing.assert_allclose(obj,opt.loc[("full",best)].objective,atol=3e-12,rtol=1e-12)
    save("fit_audit.json",dict(raw=sha(OUT/"training_raw_audit.json"),reader=sha(reader),lock=sha(OUT/"training_lock.json"),
         checked_stationary_points=43,all_groupwise_penalized_losses_reproduced=True,max_abs_gradient=max(max_grad,float(grad[0])),
         out_of_fold_logit_count=gold.size,max_abs_heldout_logit_discrepancy=float(abs(computed-gold).max()),
         all_oof_calls_equal=True,penalty=float(best),out_of_fold_balanced=float(correct.max()/(2*len(y)))))


def predictions():
    data,index=features("test")
    assert read(OUT/"test_raw_audit.json")["bins"]==sha(OUT/"test_bins.npz")
    trial=pd.read_csv(OUT/"presentations.csv.gz")
    for key in PHYS+["condition","test_window"]:
        assert np.array_equal(index[key],trial[key])
    n=len(data)
    sign=np.where(index.state_odor=="A",1,-1)
    roster=pd.read_csv(P38/"targets.csv")
    with np.load(OUT/"logistic_reader.npz") as tm,np.load(P53/"logistic_reader.npz") as total:
        for folder,model in ((OUT,tm),(P53,total)):
            assert sha(folder/"logistic_reader.npz")==read(folder/"fit_audit.json")["reader"]
            assert np.array_equal(model["target_indices"],roster.model_index) and np.array_equal(model["target_root_ids"],roster.root_id)
            assert model["tolerance"]==TOL
        tw=tm["coef"].reshape(5,96)/tm["scale"].reshape(5,96)
        offset=float(tm["intercept"])-tm["center"].ravel()@tw.ravel()
        flat=data.reshape(n,480)
        # Reindex the coefficient slots, leaving each observed presentation
        # untouched. The inverse permutation assigns each original bin to its
        # frozen coefficient slot for all 96 cells.
        w=np.stack([tw[np.argsort(order)].ravel() for order in ORDERS])
        all_logit=flat@w.T+offset
        whole=data.sum(axis=1,dtype=np.int32)
        total_score=(whole-total["center"])/total["scale"]@total["coef"]+total["intercept"]
    reader_votes=classcode(all_logit)
    assert reader_votes.shape==(n,120)
    codes={"A":1,"B":-1,"tie":0}
    for name,values,pred in (("temporal",all_logit[:,0],reader_votes[:,0]),("total",total_score,classcode(total_score))):
        np.testing.assert_allclose(trial[name+"_score"],values,atol=1e-10,rtol=5e-11)
        assert np.array_equal(pred,trial[name+"_call"].map(codes))
        assert np.array_equal(1+pred*sign,2*trial[name+"_hit"])
    with np.load(OUT/"permutation_calls.npz") as stored:
        assert np.array_equal(ORDERS[1:],stored["orders"])
        assert np.array_equal(reader_votes[:,1:],stored["calls"])
        np.testing.assert_allclose(all_logit[:,1:],stored["logits"],atol=1e-10,rtol=5e-11)
    other=reader_votes[:,1:]
    labels=np.array([-1,0,1])
    summary=np.column_stack([(other==code).sum(axis=1) for code in labels])
    for i,code in enumerate(("B","tie","A")):
        assert np.array_equal(summary[:,i],trial["permuted_call_"+code])
    perm_credit=(119+sign*other.sum(axis=1))/238
    np.testing.assert_allclose(perm_credit,trial.permuted_hit,rtol=0,atol=2e-15)
    permutation_table=pd.read_csv(OUT/"permutations.csv",dtype={"cohort":str,"permutation":str})
    assert len(permutation_table)==119*3
    for cohort,sl in (("all",slice(None)),("40",slice(0,N*12)),("41",slice(N*12,None))):
        segment=other[sl]
        donor=sign[sl]
        report=permutation_table[permutation_table.cohort==cohort].sort_values("order_id")
        assert report.order_id.tolist()==list(range(1,120))
        assert report.permutation.tolist()==["".join(str(i) for i in o) for o in ORDERS[1:]]
        for label,code in (("A",1),("B",-1)):
            group=segment[donor==code]
            assert np.array_equal((group==code).sum(axis=0),report["correct_"+label])
            assert np.array_equal((group==0).sum(axis=0),report["tie_"+label])
            assert report["eligible_"+label].eq(len(group)).all()
            np.testing.assert_allclose((1+code*group).mean(axis=0)/2,report["recall_"+label],rtol=0,atol=2e-15)
        hits=(1+segment*donor[:,None]).mean(axis=0)/2
        np.testing.assert_allclose(hits,report.estimate,atol=2e-15,rtol=0)
    ordinary=[reader_votes[:,0],classcode(total_score)]
    # Keep per-state counts of votes B/tie/A out of 119 in all arms. For
    # the two ordinary readers this is 119 copies of their single decision.
    groups=[119*(p[:,None]==labels[None,:]) for p in ordinary]+[summary]
    table=np.stack(groups,axis=-1).reshape(2,N,6,2,3,3)
    return table


def metrics(calls):
    # Shape: cohort, block, recipient stratum, true donor, voted class, reader.
    half_units=np.stack((2*calls[:,:,:,0,2]+calls[:,:,:,0,1],
                         2*calls[:,:,:,1,0]+calls[:,:,:,1,1]),axis=-2)
    def measures(data):
        credit=data/238
        ba=credit.mean(axis=-2)
        values={name+"_recall_"+donor:credit[...,i,j] for j,name in enumerate(READERS) for i,donor in enumerate("AB")}
        values.update({name+"_ba":ba[...,i] for i,name in enumerate(READERS)})
        for name in READERS[1:]:
            values["temporal_minus_"+name+"_ba"]=values["temporal_ba"]-values[name+"_ba"]
        return values

    def strata(data):
        per_cohort=np.concatenate((data,data.mean(axis=-3,keepdims=True)),axis=-3)
        return np.concatenate((per_cohort.mean(axis=-2,keepdims=True),per_cohort),axis=-2)

    values=measures(half_units.mean(axis=1))
    names=list(values)
    observed=strata(np.stack(list(values.values()),axis=-1))
    blocks=pd.read_csv(OUT/"block_metrics.csv.gz").set_index(["pilot","block"])
    assert blocks.index.equals(pd.MultiIndex.from_product([PILOTS,range(1,N+1)],names=blocks.index.names))
    perblock=measures(half_units)
    for name in names:
        np.testing.assert_allclose(perblock[name].mean(axis=2).ravel(),blocks[name],rtol=0,atol=2e-15)
    rng=np.random.default_rng(BOOT)
    draws=[]
    for _ in range(500):
        ix=rng.integers(N,size=(20,2,N))
        sample=np.stack([half_units[p][ix[:,p]].sum(axis=1,dtype=np.int32) for p in (0,1)],axis=1)/N
        paired=measures(sample)
        draws.append(strata(np.stack(list(paired.values()),axis=-1)))
    qs=np.quantile(np.concatenate(draws),[.025,.975],axis=0)
    rates=pd.read_csv(OUT/"test_rates.csv",dtype={"cohort":str,"duration_ms":str}).set_index(["cohort","duration_ms","input_odor","metric"])
    confusion=pd.read_csv(OUT/"confusion.csv",dtype={"cohort":str,"duration_ms":str}).set_index(["cohort","duration_ms","input_odor","reader","state_odor"])
    for p,cohort in enumerate(("40","41","all")):
        subset=calls[slice(p,p+1) if p<2 else slice(None)]
        for j,(d,odor) in enumerate(STRATA):
            size=(1 if p<2 else 2)*N*(6 if j==0 else 1)
            for k,name in enumerate(names):
                row=rates.loc[cohort,d,odor,name]
                assert row.eligible==size*(2 if name.endswith("_ba") else 1) and row.coverage==.95 and row.valid_bootstrap_draws==10000
                np.testing.assert_allclose([row.estimate,row.lo,row.hi],[observed[p,j,k],*qs[:,p,j,k]],rtol=0,atol=4e-13)
            byclass=subset.sum(axis=(0,1,2)) if j==0 else subset[:,:,j-1].sum(axis=(0,1))
            for a,r in enumerate(READERS):
                for o,true in enumerate("AB"):
                    row=confusion.loc[cohort,d,odor,r,true]
                    b,tie,a_yes=byclass[o,:,a]/119
                    np.testing.assert_allclose([row.call_A,row.call_B,row.call_tie,row.eligible,row.weighted_correct],
                         [a_yes,b,tie,size,(a_yes if o==0 else b)+tie/2],rtol=0,atol=1e-9)
                    repeats=119 if r=="permuted" else 1
                    raw=byclass[o,:,a]//(119//repeats)
                    assert [row.raw_calls_B,row.raw_calls_tie,row.raw_calls_A]==raw.tolist() and row.order_count==repeats
    assert len(rates)==231 and len(confusion)==126
    primary=pd.read_csv(OUT/"primary_result.csv")
    name="temporal_minus_total_ba"
    assert len(primary)==1 and primary.metric.item()==name and primary.cohort.item()=="all"
    main=rates.loc["all","all","all",name]
    for col in ("estimate","lo","hi"):
        assert primary[col].item()==main[col]
    passed=bool(main.lo>0)
    decision=read(OUT/"decision.json")
    assert bool(primary.lower_above_zero.item())==passed==decision["lower_above_zero"]
    assert bool(rates.loc["all","all","all","temporal_ba"].lo>.5)==decision["temporal_lower_above_chance"]
    return passed


def verify():
    spec=read(OUT/"protocol.json")
    assert spec["bootstrap_seed"]==BOOT and spec["bootstrap_draws"]==10000
    assert all(sha(RESULTS/name)==checksum for name,checksum in spec["source_files"].items())
    success=metrics(predictions())
    save("verification.json",dict(heldout_presentations=24*N,all_order_predictions_verified=24*N*120,
         total_reader_predictions_verified=24*N,order_cohort_summary_rows=119*3,
         permuted_credit_averaged_after_individual_decisions=True,replicated_intervals=231,confusion_rows=126,
         temporal_minus_total_lower_above_zero=success,fit=sha(OUT/"fit_audit.json"),
         training_bins=sha(OUT/"training_raw_audit.json"),test_bins=sha(OUT/"test_raw_audit.json"),
         frozen_total_reader=sha(P53/"fit_audit.json"),decision=sha(OUT/"decision.json"),auditor=sha(Path(__file__))))
    print("All temporal permutations, both readers, and paired confidence intervals verified.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("training-raw","fit","test-raw","results"))
    chosen=parser.parse_args().stage
    if chosen in ("training-raw","test-raw"):
        raw(chosen.split("-")[0])
    elif chosen=="fit":
        fit()
    else:
        verify()
