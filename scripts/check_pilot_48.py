"""Independent validation of matched donor effects in chemical inputs and emitted spikes."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from check_pilot_42 import digest_vectors,read,sha
from check_pilot_46 import count,independent_ridge
from flygwt import config

RESULTS=Path(__file__).resolve().parents[1]/"results"
P38,P39,P40,P41,P42,P43,P44,P46,OUT=(RESULTS/f"pilot_{n}" for n in (38,39,40,41,42,43,44,46,48))
M,N=6144,1536
TOL=1e-10
TEST=(40,41)
ARMS=("chemical","target_spikes","source")
CONTRASTS=("chemical_minus_target_spikes","chemical_minus_source","source_minus_target_spikes")
GROUPS=[("all","all")]+[(str(d),o) for d in (125,250,375) for o in "AB"]


def save(name,data):
    file=OUT/name
    if file.exists():
        assert read(file)==data
        return
    tmp=file.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    tmp.replace(file)


def release_matrix():
    target=pd.read_csv(P38/"targets.csv").model_index.to_numpy()
    mbon=pd.read_csv(P38/"mbons.csv").model_index.to_numpy()
    cols=["Presynaptic_Index","Postsynaptic_Index","Excitatory x Connectivity"]
    release=config.data_dir()/"shiu/Connectivity_783.parquet"
    rows=pd.read_parquet(release,columns=cols,filters=[(cols[0],"in",mbon.tolist()),(cols[1],"in",target.tolist())])
    rows.columns=["pre","post","weight"]
    edges=rows.groupby(["pre","post"]).weight.sum()
    e=edges[edges!=0].reset_index()
    w=np.zeros((96,96),dtype=np.int64)
    w[np.searchsorted(mbon,e.pre),np.searchsorted(target,e.post)]=e.weight
    assert np.count_nonzero(w)==1929
    return w


def physical_indices(n):
    # Keyed late rows of the original complete, 36-observation-per-block archive.
    order=np.arange(n*36).reshape(n,3,2,3,2)[:,:,:,:,1]
    a=np.stack((order[:,:,0,1],order[:,:,1,2]),axis=2).ravel()
    b=np.stack((order[:,:,0,2],order[:,:,1,1]),axis=2).ravel()
    return a,b


def data(pilot):
    archive=RESULTS/f"pilot_{pilot}"
    mixed=P39 if pilot==38 else archive
    targets={38:P44/"target_counts.npz",40:P43/"target_counts.npz",41:P42/"test_counts.npz"}
    target=pd.read_csv(P38/"targets.csv");mbon=pd.read_csv(P38/"mbons.csv")
    assert target[["root_id","model_index"]].equals(pd.read_csv(archive/"targets.csv")[["root_id","model_index"]])
    assert mbon[["root_id","model_index"]].equals(pd.read_csv(archive/"mbons.csv")[["root_id","model_index"]])
    with np.load(mixed/"signed_inputs.npz") as z,np.load(targets[pilot]) as t:
        xc,only,xs=z["all_signed"],z["mbon_signed"],t["target_counts"]
        assert np.array_equal(z["target_indices"],target.model_index)
        assert np.array_equal(t["target_indices"],target.model_index) and np.array_equal(t["target_root_ids"],target.root_id)
        if pilot==38:
            with np.load(archive/"arrival_counts.npz") as r:
                s=r["counts"]
                assert np.array_equal(r["source_indices"],mbon.model_index)
        else:
            s=z["aligned"]
            assert np.array_equal(z["source_indices"],mbon.model_index)
    return xc,only,xs,s


def events(row):
    pilot,b,expected,recipient,donor=row
    path=RESULTS/f"pilot_{pilot}/transfer/block_{b:03}.npz"
    assert sha(path)==expected
    sources=[];spikes=[]
    with np.load(path) as z:
        assert str(z["donor_sha"])==donor and str(z["recipient_sha"])==recipient
        for duration in (125,250,375):
            for odor in "AB":
                key=f"{duration}_{odor}_"
                sources.append([count(z,"mbon_"+key+d,18) for d in "AB"])
                spikes.append([count(z,"target_"+key+d) for d in "AB"])
    return np.asarray(sources),np.asarray(spikes)


def raw(training,workers):
    if not training:
        assert (OUT/"training_lock.json").is_file()
    w=release_matrix()
    report={}
    pilots=(38,) if training else TEST
    for pilot in pilots:
        base=RESULTS/f"pilot_{pilot}"
        m=pd.read_csv(base/"block_manifest.csv").assign(pilot=pilot)
        n=len(m)
        assert n==(M if training else N) and m.block.tolist()==list(range(1,n+1))
        xc,only,xs,s=data(pilot)
        # Earlier raw checks cover all 69,223 inputs, including the non-MBON component.
        if pilot==38:
            old=read(P44/"raw_audit.json")
            assert digest_vectors(xc)==old["all_chemical_sha"] and digest_vectors(xs)==old["target_counts_sha"]
            assert digest_vectors(s)==old["source_arrivals_sha"] and old["pilot38_manifest"]==sha(base/"block_manifest.csv")
        elif pilot==40:
            old=read(P43/"raw_audit.json")
            assert digest_vectors(xc)==old["all_input_sha"] and digest_vectors(xs)==old["target_counts_sha"]
            assert digest_vectors(s)==old["source_arrivals_sha"] and old["manifest"]==sha(base/"block_manifest.csv")
        else:
            old=read(P42/"test_raw_audit.json")
            assert digest_vectors(xs)==old["target_counts_sha"] and digest_vectors(s)==old["source_counts_sha"]
            checked=read(P41/"raw_check.json")
            assert checked["inputs"]==sha(P41/"signed_inputs.npz") and checked["manifest"]==sha(base/"block_manifest.csv")
            assert read(P41/"verification.json")["signed_arrival_vectors_checked"]==n*36
        keys=["block","duration_ms","input_odor","condition","test_window"]
        idx=pd.MultiIndex.from_product([range(1,n+1),(125,250,375),("A","B"),
                 ("recipient_own","donor_same","donor_opposite"),("early","late")],names=keys)
        labels=pd.read_csv(base/"trials.csv.gz",usecols=keys+["state_odor"])
        assert idx.equals(pd.MultiIndex.from_frame(labels[keys]))
        a,b=physical_indices(n)
        assert labels.state_odor.iloc[a].eq("A").all() and labels.state_odor.iloc[b].eq("B").all()
        assert np.array_equal(xc[a].astype(np.int64)-xc[b],only[a].astype(np.int64)-only[b])
        residual=(xc.astype(np.int64)-only).reshape(n,3,2,3,2,96)
        assert np.all(residual==residual[:,:,:,:1,:,:])
        del residual
        keys=["pilot","block","transfer_sha","recipient_sha","donor_sha"]
        with ProcessPoolExecutor(workers) as pool:
            for i,(mb,spk) in enumerate(pool.map(events,m[keys].itertuples(index=False,name=None),chunksize=8)):
                sl=slice(i*6,(i+1)*6)
                ix=np.column_stack((a[sl],b[sl]))
                assert np.array_equal(mb,s[ix]) and np.array_equal(spk,xs[ix])
                assert np.array_equal(mb@w,only[ix])
        report[str(pilot)]=dict(blocks=n,pairs=6*n,verified_target_cells=96*6*n,
                all_late_pairs_exact_in_integer_units=True,other_input_identical_across_all_three_states=True,
                checksum_verified_transfer_files=n,anatomical_mbon_edges=1929,
                chemical_delta=digest_vectors(xc[a].astype(np.int64)-xc[b]),target_delta=digest_vectors(xs[a].astype(int)-xs[b]),
                source_A=digest_vectors(s[a]),source_B=digest_vectors(s[b]))
    if not training:
        sets={}
        for i in (34,35,36,38,40,41):
            m=pd.read_csv(RESULTS/f"pilot_{i}/block_manifest.csv")
            sets[i]=set(m.recipient_drive_sha)|set(m.donor_drive_sha)
            assert len(sets[i])==2*len(m)
        for i in TEST:
            assert all(sets[i].isdisjoint(v) for p,v in sets.items() if i!=p)
        report["test_drives"]=sum(len(sets[p]) for p in TEST)
        report["training_drives"]=len(sets[38])
        report["cross_pilot_drive_overlap"]=0
    part="training" if training else "test"
    save(part+"_raw_audit.json",report)
    print("Release weights, original donor event counts, chemistry and shared background verified:",part,flush=True)


def fit():
    lock=read(OUT/"training_lock.json")
    assert lock["reader"]==sha(OUT/"input_reader.npz") and lock["protocol"]==sha(OUT/"protocol.json")
    assert all(sha(OUT/key)==value for key,value in lock["training_files"].items())
    prior=read(OUT/"training_raw_audit.json")["38"]
    roster=pd.read_csv(P38/"targets.csv")
    ix,iy=physical_indices(M)
    with np.load(OUT/"training_contrasts.npz") as z:
        x=z["delta"]
        assert x.shape==(6*M,96) and digest_vectors(x)==prior["chemical_delta"]
        ind=pd.MultiIndex.from_arrays([z["block"],z["duration_ms"],z["input_odor"]])
        assert ind.equals(pd.MultiIndex.from_product([range(1,M+1),(125,250,375),list("AB")]))
        assert np.array_equal(z["donor_A_trial_row"],ix) and np.array_equal(z["donor_B_trial_row"],iy)
        assert np.array_equal(z["target_indices"],roster.model_index) and np.array_equal(z["target_root_ids"],roster.root_id)
        assert z["mV_per_unit"]==.275
    assert sha(OUT/"training_folds.csv")==sha(P46/"training_folds.csv")
    folds=np.repeat(pd.read_csv(OUT/"training_folds.csv").fold,6)
    folds=np.asarray(folds)
    with np.load(OUT/"training_scores.npz") as z:
        assert np.array_equal(z["fold"],folds)
        grid=z["penalties"];saved=z["oof_scores"]
    np.testing.assert_allclose(grid,10.**np.arange(1,-6,-1),rtol=2e-15,atol=0)
    cross=np.empty_like(saved)
    for g in range(6):
        held=folds==g
        assert held.sum()==M
        slope,_=independent_ridge(x[~held],grid)
        cross[held]=x[held]@slope
    np.testing.assert_allclose(cross,saved,rtol=4e-10,atol=1e-11)
    votes=np.where(cross>TOL,2,np.where(cross< -TOL,0,1))
    assert np.all(votes[~x.any(axis=1)]==1)
    rates=votes.mean(axis=0)/2
    cv=pd.read_csv(OUT/"training_cv.csv")
    np.testing.assert_allclose(cv.rate,rates,atol=2e-15,rtol=0)
    for col,code in (("positive",2),("negative",0),("tied",1)):
        assert np.array_equal(cv[col],(votes==code).sum(axis=0))
    selected=int(np.argmax(rates))
    assert np.array_equal(cv.chosen,np.arange(len(grid))==selected)
    raw_coef,scale=independent_ridge(x,grid[selected:selected+1])
    w=raw_coef[:,0]
    with np.load(OUT/"input_reader.npz") as z:
        assert np.array_equal(z["target_indices"],roster.model_index) and np.array_equal(z["target_root_ids"],roster.root_id)
        assert z["mV_per_unit"]==.275 and z["intercept"]==0 and z["tolerance"]==TOL
        assert np.isclose(z["penalty"],grid[selected],atol=0,rtol=2e-15)
        np.testing.assert_allclose(scale,z["scale"],atol=1e-11,rtol=3e-12)
        np.testing.assert_allclose(z["raw_coef"],z["coef"]/z["scale"],atol=1e-14,rtol=0)
        # Weak regularization leaves some coefficients poorly conditioned although
        # their chemical input contrasts are well determined. Positive ridge bounds
        # the scaled slope error by the sum of the two gradient norms divided by λ.
        design=x/scale
        scaled=[w*scale,z["coef"]]
        gradients=[np.linalg.norm(design.T@(design@v-1)/len(x)+grid[selected]*v) for v in scaled]
        assert max(gradients)<1e-11
        coefficient_bound=float(sum(gradients)/grid[selected])
        scaled_error=float(np.linalg.norm(scaled[0]-scaled[1]))
        assert scaled_error<=coefficient_bound
    save("fit_audit.json",dict(training_raw=sha(OUT/"training_raw_audit.json"),reader=lock["reader"],
             training_lock=sha(OUT/"training_lock.json"),all_heldout_training_fits_and_ties_reproduced=True,
             out_of_fold_scores=cross.size,largest_oof_discrepancy=float(abs(cross-saved).max()),
             canonical_donor_pairs=len(x),symmetric_rows=2*len(x),raw_slope=w.tolist(),
             gradient_norms=[float(v) for v in gradients],scaled_slope_distance=scaled_error,
             gradient_derived_distance_bound=coefficient_bound,
             chosen_penalty=float(grid[selected]),selected_oof_rate=float(rates[selected])))
    print("Release-based signed input grouped and frozen fits independently reproduced",flush=True)


def test_pairs():
    report=read(OUT/"test_raw_audit.json")
    w=np.array(read(OUT/"fit_audit.json")["raw_slope"])
    spike=np.array(read(P46/"fit_audit.json")["raw_slope"])
    with np.load(P38/"mbon_reader.npz") as z:
        beta,mu=z["MBON_coef"],z["MBON_mean"]
    pairs=pd.read_csv(OUT/"donor_pairs.csv.gz")
    keys=["pilot","block","duration_ms","input_odor"]
    order=pd.MultiIndex.from_product([TEST,range(1,N+1),(125,250,375),("A","B")],names=keys)
    assert order.equals(pd.MultiIndex.from_frame(pairs[keys]))
    assert pairs.test_window.eq("late").all()
    labels=read(OUT/"score_check.json")
    assert labels["features"]==sha(OUT/"test_contrasts.npz") and labels["pairs"]==sha(OUT/"donor_pairs.csv.gz")
    with np.load(OUT/"test_contrasts.npz") as z:
        assert order.equals(pd.MultiIndex.from_arrays([z[k] for k in keys],names=keys))
        cd,sd=z["chemical_delta"],z["target_delta"]
        roster=pd.read_csv(P38/"targets.csv")
        assert np.array_equal(z["target_indices"],roster.model_index) and np.array_equal(z["target_root_ids"],roster.root_id)
    vals=[];errors={};back_error=0.
    matrix=release_matrix()
    with np.load(OUT/"input_reader.npz") as z:
        frozen=z["raw_coef"]
    for i,p in enumerate(TEST):
        xc,only,xs,s=data(p)
        a,b=physical_indices(N)
        row=slice(i*N*6,(i+1)*N*6)
        sub=pairs.iloc[row]
        assert sub.pilot.eq(p).all() and np.array_equal(sub.donor_A_row,a) and np.array_equal(sub.donor_B_row,b)
        assert digest_vectors(cd[row])==report[str(p)]["chemical_delta"] and digest_vectors(sd[row])==report[str(p)]["target_delta"]
        assert np.array_equal(cd[row],only[a].astype(np.int64)-only[b]) and np.array_equal(sd[row],xs[a].astype(int)-xs[b])
        assert digest_vectors(s[a])==report[str(p)]["source_A"] and digest_vectors(s[b])==report[str(p)]["source_B"]
        # Independent source calculation normalizes the original 96 MBON counts,
        # then subtracts the release's frozen natural activity mean.
        src=(s/np.maximum(1,s.sum(axis=1,keepdims=True))-mu)@beta
        origin=pd.read_csv((P40 if p==40 else P41)/"trials.csv.gz",usecols=["source_score"])
        np.testing.assert_allclose(src,origin.source_score,atol=1e-11,rtol=1e-11)
        projected=(s[a].astype(float)-s[b])@(matrix@frozen)
        chemical=cd[row]@frozen
        back_error=max(back_error,float(abs(projected-chemical).max()))
        np.testing.assert_allclose(projected,chemical,atol=3e-12,rtol=1e-12)
        def vote(t):return np.where(t>TOL,2,np.where(t< -TOL,0,1))
        assert np.array_equal(vote(projected),2*sub.chemical_hit)
        fixed_scores=xc@frozen
        votes=[]
        for name,scores in ((ARMS[0],xc@w),(ARMS[1],xs@spike),(ARMS[2],src)):
            diff=scores[a]-scores[b]
            v=np.where(diff>TOL,2,np.where(diff< -TOL,0,1)).astype(np.int8)
            for col,quantity in (("_A",scores[a]),("_B",scores[b]),("_delta",diff)):
                archived=sub[name+col].to_numpy()
                err=float(abs(quantity-archived).max())
                errors[name]=max(errors.get(name,0.),err)
                if name=="chemical" and col!="_delta":
                    # Unpaired scores include large shared background. Verify the
                    # archived value directly at frozen weights, then bound the
                    # SVD-vs-frozen change from their coefficient differences.
                    indices=a if col=="_A" else b
                    xx=xc[indices].astype(float)
                    np.testing.assert_allclose(fixed_scores[indices],archived,rtol=2e-12,atol=2e-11)
                    rounding=128*np.finfo(float).eps*(abs(xx)@(abs(w)+abs(frozen))+1)
                    assert np.all(abs(quantity-fixed_scores[indices])<=abs(xx)@abs(w-frozen)+rounding)
                else:
                    np.testing.assert_allclose(quantity,archived,rtol=2e-10,atol=5e-11)
            assert np.array_equal(v,2*sub[name+"_hit"])
            votes.append(v)
        differences=(votes[0]-votes[1],votes[0]-votes[2],votes[2]-votes[1])
        for name,v in zip(CONTRASTS,differences):
            assert np.array_equal(v,2*sub[name+"_hit"])
        vals.append(np.stack(votes,axis=1).reshape(N,6,3))
    return np.stack(vals),errors,back_error


def verify_intervals(votes):
    stats=pd.read_csv(OUT/"donor_odor_rates.csv",dtype={"cohort":str,"duration_ms":str}).set_index(
             ["cohort","reader","duration_ms","input_odor"])
    blocks=pd.read_csv(OUT/"donor_odor_blocks.csv.gz").set_index(["pilot","block"]).sort_index()
    names=(*ARMS,*CONTRASTS)
    # Shape: pilot, block, matched receiver condition, reader. Double wins keep
    # half credits exact. Differences are formed per physical pair before resampling.
    vals=np.concatenate((votes,votes[...,:1]-votes[...,1:2],votes[...,:1]-votes[...,2:3],
                         votes[...,2:3]-votes[...,1:2]),axis=-1)
    for i,pilot in enumerate(TEST):
        group=blocks.loc[pilot]
        assert group.index.tolist()==list(range(1,N+1)) and np.all(group.eligible==6)
        for j,name in enumerate(names):
            b=vals[i,:,:,j]
            if j<3:
                for key,k in (("positive",2),("negative",0),("tied",1)):
                    assert np.array_equal(group[name+"_"+key],(b==k).sum(axis=1))
            else:
                assert np.array_equal(group[name+"_hit_sum"],b.sum(axis=1)/2)

    def estimators(totals):
        by_pilot=totals/(2*N)
        pooled=np.concatenate((by_pilot,by_pilot.mean(axis=-3,keepdims=True)),axis=-3)
        return np.concatenate((pooled.mean(axis=-2,keepdims=True),pooled),axis=-2)

    point=estimators(vals.sum(axis=1))
    rng=np.random.default_rng(2027010803)
    samples=[]
    for _ in range(400):
        idx=rng.integers(N,size=(25,2,N))
        sums=np.stack([vals[j][idx[:,j]].sum(axis=1) for j in range(2)],axis=1)
        samples.append(estimators(sums))
    sample=np.concatenate(samples)
    n=0
    for i,cohort in enumerate(("40","41","pooled")):
        bucket=vals if i==2 else vals[i:i+1]
        for j,(duration,od) in enumerate(GROUPS):
            for k,name in enumerate(names):
                row=stats.loc[cohort,name,duration,od]
                v=bucket[...,k] if j==0 else bucket[:,:,j-1,k]
                assert row.eligible==v.size and row.coverage==.95 and row.valid_bootstrap_draws==10000
                if k<3:
                    assert [row.positive,row.negative,row.tied]==[(v==w).sum() for w in (2,0,1)]
                else:
                    assert [row.first_higher_hit,row.second_higher_hit,row.same_hit]==[(v>0).sum(),(v<0).sum(),(v==0).sum()]
                low,high=np.quantile(sample[:,i,j,k],[.025,.975])
                np.testing.assert_allclose([point[i,j,k],low,high],[row.estimate,row.lo,row.hi],atol=4e-13,rtol=0)
                n+=1
    assert n==len(stats)
    prim=pd.read_csv(OUT/"primary_result.csv")
    row=stats.loc["pooled","chemical_minus_target_spikes","all","all"]
    assert len(prim)==1 and prim.reader.item()=="chemical_minus_target_spikes" and prim.cohort.item()=="pooled"
    for key in ("estimate","lo","hi"):
        assert prim[key].item()==row[key]
    decision=bool(row.lo>0)
    assert read(OUT/"decision.json")["lower_above_zero"]==decision
    return n,decision


def verify():
    spec=read(OUT/"protocol.json")
    assert spec["plan"]==sha(OUT/"PLAN.md") and spec["bootstrap_seed"]==2027010803
    for name,digest in spec["source_files"].items():
        assert sha(RESULTS/name)==digest
    votes,errors,back_error=test_pairs()
    n,decision=verify_intervals(votes)
    save("verification.json",dict(training_fit=sha(OUT/"fit_audit.json"),test_raw=sha(OUT/"test_raw_audit.json"),
             tested_pilots=list(TEST),late_donor_pairs=N*12,frozen_reader_donor_scores_reproduced=N*12*3*2,
             all_signs_ties_and_pair_differences_exact=True,largest_independent_score_differences=errors,
             source_backprojection_all_pair_hits_exact=True,max_source_backprojection_score_error=back_error,
             checked_stratified_block_intervals=n,primary_lower_above_zero=decision,all_block_counts_exact=True,
             decision=sha(OUT/"decision.json"),auditor=sha(Path(__file__))))
    print("All matched scores, cross-reader contrasts and within-cohort paired intervals reproduced",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("training-raw","test-raw","fit","verify"))
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    if args.stage in ("training-raw","test-raw"):
        raw(args.stage=="training-raw",args.workers)
    elif args.stage=="fit":
        fit()
    else:
        verify()
