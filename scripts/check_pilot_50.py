"""Verify single-state donor judgments against native background and frozen training thresholds."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import check_pilot_43 as release
from check_pilot_42 import digest_vectors,read,sha
from check_pilot_46 import count
from check_pilot_48 import physical_indices

RESULTS=Path(__file__).resolve().parents[1]/"results"
P38,P39,P44,P48,P49,OUT=(RESULTS/f"pilot_{i}" for i in (38,39,44,48,49,50))
PILOTS=(34,35)
N,M,TOL=1536,6144,1e-10
ARMS=("chemical","source")
GROUPS=[("all","all")]+[(str(d),o) for d in (125,250,375) for o in "AB"]


def save(name,record):
    dst=OUT/name
    if dst.exists():
        assert read(dst)==record
        return
    tmp=dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    tmp.replace(dst)


def coefs():
    weights=[]
    for base,file,key,which in ((P48,"input_reader.npz","target","targets"),(P49,"source_reader.npz","source","mbons")):
        assert sha(base/file)==read(base/"training_lock.json")["reader"]
        roster=pd.read_csv(P38/(which+".csv"))
        with np.load(base/file) as z:
            assert np.array_equal(z[key+"_indices"],roster.model_index) and np.array_equal(z[key+"_root_ids"],roster.root_id)
            assert z["intercept"]==0 and z["tolerance"]==TOL
            normalized=z["coef"]/z["scale"]
            np.testing.assert_allclose(normalized,z["raw_coef"],atol=1e-14,rtol=0)
            weights.append(z["raw_coef"])
    return weights


def physical_votes(scores,threshold):
    distance=scores-threshold
    return np.where(distance>TOL,1,np.where(distance< -TOL,-1,0))


def passed(scores,thresholds,edge):
    # For each observation find the first cutoff where its call becomes a tie
    # or B. Accumulating transition events sweeps through all candidate cutoffs.
    lo=np.zeros(len(scores),dtype=np.intp)
    hi=np.full(len(scores),len(thresholds),dtype=np.intp)
    while (lo<hi).any():
        active=lo<hi
        mid=(lo+hi)//2
        gap=scores-thresholds[np.minimum(mid,len(thresholds)-1)]
        reached=(gap<=TOL) if edge=="not_A" else (gap< -TOL)
        hi=np.where(active&reached,mid,hi)
        lo=np.where(active&~reached,mid+1,lo)
    return np.bincount(lo,minlength=len(thresholds)+1).cumsum()[:-1]


def training():
    # P44 independently reconstructed every Pilot 38 vector from original events
    # and the release. Pilot 48 also checked both physical donors separately.
    evidence=read(P44/"raw_audit.json")
    with np.load(P39/"signed_inputs.npz") as z,np.load(P38/"arrival_counts.npz") as a:
        x=z["all_signed"];s=a["counts"]
        assert digest_vectors(x)==evidence["all_chemical_sha"] and digest_vectors(s)==evidence["source_arrivals_sha"]
    coef,source_coef=coefs()
    # Preserve the frozen coefficient representation and native absolute score
    # scale. Thresholds selected on signed donor differences would omit background.
    keys=["block","duration_ms","input_odor","condition","test_window"]
    rows=pd.read_csv(P38/"trials.csv.gz",usecols=keys+["state_odor"])
    idx=pd.MultiIndex.from_product([range(1,M+1),(125,250,375),("A","B"),
             ("recipient_own","donor_same","donor_opposite"),("early","late")],names=keys)
    assert idx.equals(pd.MultiIndex.from_frame(rows[keys]))
    ia,ib=physical_indices(M)
    assert rows.state_odor.iloc[ia].eq("A").all() and rows.state_odor.iloc[ib].eq("B").all()
    selected=np.sort(np.r_[ia,ib])
    assert len(selected)==M*12
    scores=(x[selected]@coef,s[selected]@source_coef)
    labels=rows.state_odor.iloc[selected].to_numpy()
    states=pd.read_csv(OUT/"training_states.csv.gz",float_precision="round_trip")
    assert np.array_equal(states.archive_row,selected)
    assert states[keys+["state_odor"]].equals(rows.iloc[selected][keys+["state_odor"]].reset_index(drop=True))
    report={};thresholds=[]
    all_candidates=pd.read_csv(OUT/"threshold_candidates.csv.gz",float_precision="round_trip")
    for name,sc in zip(ARMS,scores):
        np.testing.assert_allclose(sc,states[name+"_score"],atol=1e-10,rtol=1e-13)
        # Reconstruct every cutoff from the frozen unrounded archive scores.
        uniq=np.unique(sc)
        t=(uniq[:-1]+uniq[1:])/2
        archived=all_candidates[all_candidates.reader==name].sort_values("threshold")
        np.testing.assert_allclose(t,archived.threshold,atol=1e-14,rtol=3e-16)
        a,b=sc[labels=="A"],sc[labels=="B"]
        assert len(a)==len(b)==M*6
        not_a=passed(a,t,"not_A");a_as_b=passed(a,t,"B")
        b_not_a=passed(b,t,"not_A");b_as_b=passed(b,t,"B")
        correct_a=len(a)-not_a;correct_b=b_as_b
        ta,tb=not_a-a_as_b,b_not_a-b_as_b
        numerator=2*correct_a+2*correct_b+ta+tb
        median=float(np.median(sc))
        best=np.lexsort((t,abs(t-median),-numerator))[0]
        for col,value in (("correct_A",correct_a),("correct_B",correct_b),("tied_A",ta),("tied_B",tb)):
            assert np.array_equal(archived[col],value),col
        np.testing.assert_allclose(archived.balanced,numerator/(4*len(a)),rtol=0,atol=3e-15)
        np.testing.assert_allclose(archived.median_distance,abs(t-median),rtol=1e-13,atol=1e-13)
        assert np.array_equal(archived.selected,np.arange(len(t))==best)
        thresh=float(t[best])
        with np.load(OUT/"thresholds.npz") as z:
            assert float(z[name+"_threshold"])==thresh and z["tolerance"]==TOL
        pred=physical_votes(sc,thresh)
        hit=np.where(pred==0,.5,((pred==1)==(labels=="A")).astype(float))
        code=np.array(["B","tie","A"])
        assert np.array_equal(code[pred+1],states[name+"_call"])
        col=name+"_hit" if name+"_hit" in states else name+"_credit"
        assert np.array_equal(hit,states[col])
        assert np.isclose(hit.mean(),numerator[best]/(4*len(a)),rtol=0,atol=3e-15)
        thresholds.append(thresh)
        report[name]=dict(distinct_scores=len(uniq),candidate_midpoints_checked=len(t),
                         ambiguous_credits_checked=True,threshold=thresh,training_balanced=float(hit.mean()))
    save("threshold_audit.json",dict(physical_donor_states=len(selected),training_blocks=M,candidates=report,
            exact_fixed_coefficients_and_labels=True,thresholds=sha(OUT/"thresholds.npz"),
            raw_training_source=sha(P44/"raw_audit.json"),threshold_lock=sha(OUT/"training_lock.json")))
    print("Independent candidate cutoffs, every class count and both selected thresholds verified",flush=True)


def setup(params):
    global MB,TARGET,OTHER,NON_MB,MBW
    MB,TARGET,OTHER,NON_MB,MBW=params


def native_block(row):
    pilot,i,rc_sha,tr_sha,d_sha=row
    base=RESULTS/f"pilot_{pilot}"
    r=base/"recipient"/f"block_{i:03}.npz"
    t=base/"transfer"/r.name
    assert sha(r)==rc_sha and sha(t)==tr_sha
    whole=[];aligned=[];mbonly=[]
    with np.load(r) as raw,np.load(t) as offer:
        assert np.array_equal(raw["targets"],np.r_[MB,TARGET]) and raw["seed"][1]==i
        assert str(offer["recipient_sha"])==rc_sha and str(offer["donor_sha"])==d_sha
        for duration in (125,250,375):
            for odor in "AB":
                key=f"{duration}_{odor}"
                # All three offsets precede the late emission window, so its
                # natural background is wholly inside this blank recording.
                nt=raw["blank_"+key+"_t"].astype(np.int32)+10*duration
                take=(nt>=4982)&(nt<6232)
                pre=raw["blank_"+key+"_n"][take]
                native_counts=np.bincount(pre,minlength=int(OTHER.max())+1)
                other=NON_MB@native_counts[OTHER]
                for donor in "AB":
                    s=count(offer,"mbon_"+key+"_"+donor,18)
                    m=s@MBW
                    whole.append(other+m);aligned.append(s);mbonly.append(m)
    return np.asarray(whole),np.asarray(aligned),np.asarray(mbonly)


def raw(workers):
    assert (OUT/"training_lock.json").is_file()
    release.P40=P38
    # Build both paths from the signed FlyWire v783 release. The compressed
    # non-MBON projection has no entries for any of the 96 replaced sources.
    matrix=release.anatomy()
    mb,target,others,_,weights=matrix
    assert not np.intersect1d(mb,others).size
    assert np.count_nonzero(weights)==1929
    train=pd.read_csv(P38/"block_manifest.csv")
    recorded=set(train.recipient_drive_sha)|set(train.donor_drive_sha)
    assert len(recorded)==2*M
    digests={k:hashlib.sha256() for k in ("chemical","source","mbon_signed")}
    verified=0
    with ProcessPoolExecutor(workers,initializer=setup,initargs=(matrix,)) as pool:
        for pilot in PILOTS:
            folder=RESULTS/f"pilot_{pilot}"
            for ids,file in ((mb,"mbons.csv"),(target,"targets.csv")):
                roster=pd.read_csv(folder/file)
                assert np.array_equal(ids,roster.model_index)
                assert np.array_equal(roster.root_id,pd.read_csv(P38/file).root_id)
            # Both acquisition scripts recorded all presynaptic IDs in target_inputs.
            e=pd.read_csv(folder/"target_inputs.csv.gz")
            assert len(e)==69223 and e.pre.nunique()==17975
            assert np.array_equal(np.setdiff1d(e.pre.unique(),mb),others)
            table=pd.read_csv(folder/"block_manifest.csv").assign(pilot=pilot)
            assert table.block.tolist()==list(range(1,N+1))
            stream=set(table.recipient_drive_sha)|set(table.donor_drive_sha)
            assert len(stream)==2*N and stream.isdisjoint(recorded)
            recorded.update(stream)
            cols=["pilot","block","recipient_sha","transfer_sha","donor_sha"]
            for raw_arrays in pool.map(native_block,table[cols].itertuples(index=False,name=None),chunksize=4):
                x,s,m=raw_arrays
                assert np.array_equal(x[::2]-x[1::2],m[::2]-m[1::2])
                for key,arr in zip(digests,raw_arrays):
                    digests[key].update(np.ascontiguousarray(arr,dtype="<i4"))
                verified+=1
                if verified%N==0:print("Verified raw test blocks",verified,flush=True)
    save("test_raw_audit.json",dict(pilots=list(PILOTS),blocks=verified,physical_states=12*verified,
            signed_chemical_vectors_from_full_release=True,presynaptic_cells=17975,edges=69223,mbon_edges=1929,
            raw_recipient_and_transfer_archives_hashed=2*verified,drive_overlap=0,unique_training_and_test_drives=len(recorded),
            threshold_lock=sha(OUT/"training_lock.json"),**{k+"_sha":v.hexdigest() for k,v in digests.items()}))
    print("Full per-state chemical inputs including native background independently reconstructed",flush=True)


def test_states():
    report=read(OUT/"test_raw_audit.json")
    calibration=read(OUT/"threshold_audit.json")
    assert report["threshold_lock"]==calibration["threshold_lock"]==sha(OUT/"training_lock.json")
    states=pd.read_csv(OUT/"presentations.csv.gz")
    pair=pd.read_csv(OUT/"donor_pairs.csv.gz")
    cols=["pilot","block","duration_ms","input_odor","state_odor"]
    order=pd.MultiIndex.from_product([PILOTS,range(1,N+1),(125,250,375),("A","B"),("A","B")],names=cols)
    assert order.equals(pd.MultiIndex.from_frame(states[cols]))
    assert states.test_window.eq("late").all() and np.array_equal(states.condition,
        np.where(states.input_odor==states.state_odor,"donor_same","donor_opposite"))
    archived=pd.read_csv(RESULTS/"pilot_46/trials.csv.gz",usecols=cols+["condition","test_window"])
    assert archived.iloc[states.pilot46_row][cols+["condition","test_window"]].reset_index(drop=True).equals(states[cols+["condition","test_window"]])
    assert pd.MultiIndex.from_frame(states.iloc[::2][cols[:-1]]).equals(pd.MultiIndex.from_frame(pair[cols[:-1]]))
    roster=pd.read_csv(P38/"targets.csv");mb=pd.read_csv(P38/"mbons.csv")
    with np.load(OUT/"test_features.npz") as z:
        assert order.equals(pd.MultiIndex.from_arrays([z[k] for k in cols],names=cols))
        x,s,m=z["all_signed"],z["source_counts"],z["mbon_signed"]
        for matrix,tag in ((x,"chemical"),(s,"source"),(m,"mbon_signed")):
            assert matrix.shape==(24*N,96) and digest_vectors(matrix)==report[tag+"_sha"]
        assert np.array_equal(z["source_indices"],mb.model_index) and np.array_equal(z["source_root_ids"],mb.root_id)
        assert np.array_equal(z["target_indices"],roster.model_index) and np.array_equal(z["target_root_ids"],roster.root_id)
    assert np.all((x[::2]-m[::2])==(x[1::2]-m[1::2]))
    votes=[];calls={}
    names=["B","tie","A"]
    for name,features,w in zip(ARMS,(x,s),coefs()):
        t=calibration["candidates"][name]["threshold"]
        values=features@w
        np.testing.assert_allclose(values,states[name+"_score"],rtol=1e-12,atol=1e-11)
        c=physical_votes(values,t)
        assert np.array_equal(np.asarray(names)[c+1],states[name+"_call"])
        # Double point credits are exact integer scores for each individual class.
        actual=np.where(states.state_odor=="A",1,-1)
        credit=1+c*actual
        assert np.array_equal(credit,states[name+"_hit"]*2)
        score_a,score_b=values[::2],values[1::2]
        delta=score_a-score_b
        rank=1+physical_votes(delta,0.)
        assert np.array_equal(rank,2*pair[name+"_hit"]) and np.array_equal(rank,2*pair[name+"_rank"])
        for col,val in (("_A",score_a),("_B",score_b),("_delta",delta)):
            np.testing.assert_allclose(val,pair[name+col],rtol=1e-12,atol=1e-11)
        assert np.array_equal(credit[::2],2*pair[name+"_recall_A"]) and np.array_equal(credit[1::2],2*pair[name+"_recall_B"])
        votes.extend((credit[::2],credit[1::2],rank))
        calls[name]=c.reshape(2,N,6,2)
    assert np.array_equal(votes[2]-votes[5],2*pair.chemical_minus_source_rank)
    return np.column_stack(votes).reshape(2,N,6,6),calls


def intervals(votes,calls):
    names=("chemical_recall_A","chemical_recall_B","chemical_rank","source_recall_A","source_recall_B","source_rank",
           "chemical_ba","source_ba","chemical_minus_source_ba","chemical_minus_source_rank")
    # Each input credit is doubled. Store 4x all ten per-pair statistics as integers
    # to preserve paired A/B averaging and avoid precision loss in resampling.
    a,b,ra,c,d,rb=np.moveaxis(votes,-1,0)
    metrics=np.stack((2*a,2*b,2*ra,2*c,2*d,2*rb,a+b,c+d,a+b-c-d,2*(ra-rb)),axis=-1)
    rates=pd.read_csv(OUT/"test_rates.csv",dtype={"cohort":str,"duration_ms":str}).set_index(["cohort","duration_ms","input_odor","metric"])
    confusion=pd.read_csv(OUT/"confusion.csv",dtype={"cohort":str,"duration_ms":str}).set_index(
             ["cohort","duration_ms","input_odor","reader","state_odor"])
    block=pd.read_csv(OUT/"block_metrics.csv.gz").set_index(["pilot","block"]).sort_index()
    for i,pilot in enumerate(PILOTS):
        g=block.loc[pilot]
        assert g.index.tolist()==list(range(1,N+1))
        np.testing.assert_allclose(g[list(names)],metrics[i].mean(axis=1)/4,rtol=0,atol=1e-15)

    def estimate(summed):
        bypilot=summed/(4*N)
        cohorts=np.concatenate((bypilot,bypilot.mean(axis=-3,keepdims=True)),axis=-3)
        return np.concatenate((cohorts.mean(axis=-2,keepdims=True),cohorts),axis=-2)

    point=estimate(metrics.sum(axis=1))
    rng=np.random.default_rng(2027011003);samples=[]
    for _ in range(500):
        ix=rng.integers(N,size=(20,2,N))
        summed=np.stack([metrics[k][ix[:,k]].sum(axis=1) for k in range(2)],axis=1)
        samples.append(estimate(summed))
    samples=np.concatenate(samples)
    n=0;confchecked=0
    for i,cohort in enumerate(("34","35","all")):
        which=slice(i,i+1) if i<2 else slice(None)
        for j,(dur,odor) in enumerate(GROUPS):
            eligible=(6 if not j else 1)*(N if i<2 else 2*N)
            for k,name in enumerate(names):
                row=rates.loc[cohort,dur,odor,name]
                assert row.eligible==eligible*(2 if name.endswith("_ba") else 1)
                assert row.coverage==.95 and row.valid_bootstrap_draws==10000
                np.testing.assert_allclose([point[i,j,k],*np.quantile(samples[:,i,j,k],[.025,.975])],
                                           [row.estimate,row.lo,row.hi],rtol=0,atol=3e-13)
                n+=1
            for arm in ARMS:
                c=calls[arm][which]
                for oi,actual in enumerate(("A","B")):
                    p=c[:,:,:,oi] if j==0 else c[:,:,j-1,oi]
                    cm=confusion.loc[cohort,dur,odor,arm,actual]
                    ca,cb,ct=(int((p==code).sum()) for code in (1,-1,0))
                    assert [cm.call_A,cm.call_B,cm.call_tie,cm.eligible]==[ca,cb,ct,p.size]
                    assert cm.weighted_correct==(ca if oi==0 else cb)+ct/2
                    confchecked+=1
    assert len(rates)==n and len(confusion)==confchecked
    prim=pd.read_csv(OUT/"primary_result.csv")
    row=rates.loc["all","all","all","chemical_ba"]
    assert len(prim)==1 and prim.metric.item()=="chemical_ba" and prim.cohort.item()=="all"
    for col in ("estimate","lo","hi"):
        assert prim[col].item()==row[col]
    outcome=bool(row.lo>.5)
    assert outcome==read(OUT/"decision.json")["lower_above_chance"]
    return n,confchecked,outcome


def verify():
    spec=read(OUT/"protocol.json");lock=read(OUT/"training_lock.json")
    assert spec["plan"]==sha(OUT/"PLAN.md") and spec["bootstrap_seed"]==2027011003
    assert lock["thresholds"]==sha(OUT/"thresholds.npz") and lock["protocol"]==sha(OUT/"protocol.json")
    assert all(sha(OUT/name)==digest for name,digest in lock["training_files"].items())
    assert all(sha(RESULTS/name)==digest for name,digest in spec["source_files"].items())
    votes,calls=test_states()
    n,confusions,outcome=intervals(votes,calls)
    changes={}
    for arm,values in calls.items():
        ca,cb=values[...,0],values[...,1]
        changes[arm]=dict(
            same_call=int((ca==cb).sum()),
            correct_switch=int(((ca==1)&(cb== -1)).sum()),
            reversed_switch=int(((ca== -1)&(cb==1)).sum()),
            any_tie=int(((ca==0)|(cb==0)).sum()))
    save("verification.json",dict(threshold_calibration=sha(OUT/"threshold_audit.json"),test_raw=sha(OUT/"test_raw_audit.json"),
         single_states=24*N,donor_pairs=12*N,readers=2,all_class_calls_and_half_credits_exact=True,
         class_confusion_rows_checked=confusions,paired_block_percentile_intervals=n,
         call_switches_within_recipient=changes,
         all_block_metric_values_exact=True,chemical_balanced_lower_above_half=outcome,
         decision_sha=sha(OUT/"decision.json"),auditor=sha(Path(__file__))))
    print("Each donor state, class call, matched ranking and block interval was independently reproduced",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("training","test-raw","verify"))
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    if args.stage=="training":training()
    elif args.stage=="test-raw":raw(args.workers)
    else:verify()
