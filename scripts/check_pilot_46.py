"""Independently verify odor-pair training contrasts, frozen fits and stratified test estimates."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import svd

from check_pilot_42 import digest_vectors, read, sha


RESULTS=Path(__file__).resolve().parents[1]/"results"
P38,P42,P44,OUT=(RESULTS/f"pilot_{n}" for n in (38,42,44,46))
M,N=6144,1536
TOL=1e-10
PILOTS=(34,35)
ARMS=("donor_trained","target_spikes","source")
CONTRASTS=("donor_trained_minus_target_spikes","source_minus_donor_trained")


def save(name,data):
    dst=OUT/name
    if dst.exists():
        assert read(dst)==data
        return
    tmp=dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    tmp.replace(dst)


def count(archive,key,delay=0):
    encoded=archive[key].astype(np.int64)
    assert np.all(np.diff(encoded)>0) and np.all((encoded>=0)&(encoded<2500*96))
    relative,cell=np.divmod(encoded,96)
    # Replay origin is 375 ms. Late [500,625) ms starts 1,250 ticks after it.
    time=relative+delay
    return np.bincount(cell[(time>=1250)&(time<2500)],minlength=96)


def raw_training(row):
    block,expected,rec,don=row
    path=P38/"transfer"/f"block_{block:03}.npz"
    assert sha(path)==expected
    delta=[]
    with np.load(path) as z:
        assert str(z["recipient_sha"])==rec and str(z["donor_sha"])==don
        for duration in (125,250,375):
            for recipient in "AB":
                key=f"target_{duration}_{recipient}_"
                # Select by the donor odor in the archive key, not the same/opposite position.
                delta.append(count(z,key+"A")-count(z,key+"B"))
    return np.asarray(delta)


def training_raw(workers):
    manifest=pd.read_csv(P38/"block_manifest.csv")
    prior=read(P44/"raw_audit.json")
    assert prior["pilot38_manifest"]==sha(P38/"block_manifest.csv") and manifest.block.tolist()==list(range(1,M+1))
    with np.load(P44/"target_counts.npz") as z:
        x=z["target_counts"]
        assert digest_vectors(x)==prior["target_counts_sha"]
        assert np.array_equal(z["target_indices"],pd.read_csv(P38/"targets.csv").model_index)
    physical=x.reshape(M,3,2,3,2,96)[:,:,:,:,-1,:].astype(np.int32)
    a=np.stack((physical[:,:,0,1],physical[:,:,1,2]),axis=2)
    b=np.stack((physical[:,:,0,2],physical[:,:,1,1]),axis=2)
    delta=(a-b).reshape(M,6,96)
    keys=["block","transfer_sha","recipient_sha","donor_sha"]
    with ProcessPoolExecutor(workers) as pool:
        for i,candidate in enumerate(pool.map(raw_training,manifest[keys].itertuples(index=False,name=None),chunksize=8)):
            assert np.array_equal(candidate,delta[i])
    save("training_raw_audit.json",dict(raw_transfer_archives=M,training_physical_pairs=6*M,
             target_vector_width=96,archive_ranks_match_pilot44=True,delta_sha=digest_vectors(delta),
             zero_contrasts=int((~delta.any(axis=-1)).sum()),pilot38_manifest=sha(P38/"block_manifest.csv"),
             prior_full_raw_population_check=sha(P44/"raw_audit.json")))
    print("Independently counted all raw training A-minus-B contrasts",flush=True)


def raw_test(row):
    pilot,block,ownsha,xsha,rec,don=row
    p=RESULTS/f"pilot_{pilot}"
    own=p/"own"/f"block_{block:03}.npz"
    transfer=p/"transfer"/own.name
    assert sha(own)==ownsha and sha(transfer)==xsha
    x=[];arr=[];mb=[]
    with np.load(own) as o,np.load(transfer) as t:
        assert str(o["recipient_sha"])==str(t["recipient_sha"])==rec and str(t["donor_sha"])==don
        assert str(o["protocol"])==str(t["protocol"])
        for duration in (125,250,375):
            for recipient,opposite in zip("AB","BA"):
                key=f"{duration}_{recipient}"
                for z,suffix in ((o,key),(t,key+"_"+recipient),(t,key+"_"+opposite)):
                    x.append(count(z,"target_"+suffix))
                    # All emissions arriving in the late window occurred after the transfer.
                    arr.append(count(z,"mbon_"+suffix,18))
                    mb.append(count(z,"mbon_"+suffix))
    return np.asarray(x),np.asarray(arr),np.asarray(mb)


def test_raw(workers):
    assert (OUT/"training_lock.json").is_file(),"The target reader must be frozen first"
    sets={}
    for pilot in (34,35,36,38,40,41):
        m=pd.read_csv(RESULTS/f"pilot_{pilot}"/"block_manifest.csv")
        sets[pilot]=set(m.recipient_drive_sha)|set(m.donor_drive_sha)
        assert len(sets[pilot])==2*len(m)
    historical=pd.read_csv(RESULTS/"pilot_36/history/historical_drives.csv")
    train=pd.read_csv(RESULTS/"pilot_33/training_manifest.csv").merge(historical,on=["pilot","seed","block"],validate="one_to_one")
    assert len(train)==768
    sets["natural_training"]=set(train.drive_sha)
    for pilot in PILOTS:
        assert all(not (sets[pilot]&values) for key,values in sets.items() if key!=pilot)
    roster=pd.read_csv(P38/"targets.csv")[["model_index","root_id"]]
    source=pd.read_csv(P38/"mbons.csv")[["model_index","root_id"]]
    xt=hashlib.sha256();ss=hashlib.sha256()
    with ProcessPoolExecutor(workers) as pool:
        for pilot in PILOTS:
            base=RESULTS/f"pilot_{pilot}"
            assert roster.equals(pd.read_csv(base/"targets.csv")[roster.columns])
            assert source.equals(pd.read_csv(base/"mbons.csv")[source.columns])
            manifest=pd.read_csv(base/"block_manifest.csv").assign(pilot=pilot)
            assert manifest.block.tolist()==list(range(1,N+1))
            cols=["block","duration_ms","input_odor","condition","test_window"]
            trial=pd.read_csv(base/"trials.csv",usecols=cols)
            requested=pd.MultiIndex.from_product([range(1,N+1),(125,250,375),("A","B"),
                      ("recipient_own","donor_same","donor_opposite"),("late",)],names=cols)
            indices=pd.MultiIndex.from_frame(trial[cols]).get_indexer(requested)
            assert np.all(indices>=0) and len(set(indices))==18*N
            with np.load(base/"responses.npz") as z:
                prior_x=z["target_counts" if pilot==34 else "target"][indices]
                prior_m=z["mbon_counts" if pilot==34 else "mbon"][indices]
                assert np.array_equal(z["target_indices"],roster.model_index) and np.array_equal(z["mbon_indices"],source.model_index)
            keys=["pilot","block","own_sha","transfer_sha","recipient_sha","donor_sha"]
            for i,(x,aligned,emitted) in enumerate(pool.map(raw_test,manifest[keys].itertuples(index=False,name=None),chunksize=8)):
                sl=slice(18*i,18*(i+1))
                assert np.array_equal(x,prior_x[sl]) and np.array_equal(emitted,prior_m[sl])
                xt.update(np.ascontiguousarray(x,dtype="<i4"))
                ss.update(np.ascontiguousarray(aligned,dtype="<i4"))
    save("test_raw_audit.json",dict(pilots=list(PILOTS),blocks_per_pilot=N,archive_files_recounted=4*N,
              target_and_aligned_mbon_vectors=36*N,all_native_and_donor_target_counts_exact=True,
              archive_emission_source_counts_match=True,test_streams=4*N,training_streams=len(sets[38]),
              all_test_drives_disjoint_from_other_pilot_and_historical_training=True,protected_prior_pilots=[36,38,40,41],
              zero_training_or_audit_overlap=True,target_counts_sha=xt.hexdigest(),source_counts_sha=ss.hexdigest(),
              training_lock=sha(OUT/"training_lock.json")))
    print("Both test cohorts reconstructed from their respective natural and transferred events",flush=True)


def independent_ridge(x,grid):
    """SVD of just the canonical orientation. Its mirror duplicates both loss terms."""
    n=len(x)
    d=x.astype(np.float64)
    scale=np.linalg.norm(d,axis=0)/np.sqrt(n)
    scale[scale==0]=1.
    d/=scale*np.sqrt(n)
    u,s,vt=svd(d,full_matrices=False,check_finite=False,lapack_driver="gesdd")
    response=u.sum(axis=0)/np.sqrt(n)
    coefficients=vt.T@((s*response)[:,None]/(s[:,None]**2+grid[None,:]))
    return coefficients/scale[:,None],scale


def fit():
    spec=read(OUT/"protocol.json");locked=read(OUT/"training_lock.json")
    assert locked["protocol"]==sha(OUT/"protocol.json") and locked["reader"]==sha(OUT/"donor_reader.npz")
    assert all(sha(OUT/k)==v for k,v in locked["training_files"].items())
    roster=pd.read_csv(P38/"targets.csv")
    with np.load(OUT/"training_contrasts.npz") as z:
        x=z["delta"]
        idx=pd.MultiIndex.from_arrays([z["block"],z["duration_ms"],z["input_odor"]])
        assert idx.equals(pd.MultiIndex.from_product([range(1,M+1),(125,250,375),("A","B")]))
        assert digest_vectors(x)==read(OUT/"training_raw_audit.json")["delta_sha"]
        assert np.array_equal(z["target_indices"],roster.model_index)
    grid=np.array(spec["penalties"])
    assert np.all(np.diff(grid)<0) and len(grid)==7 and spec["fold_seed"]==2027010604
    folds=np.empty(M,int)
    folds[np.random.default_rng(spec["fold_seed"]).permutation(M)]=np.arange(M)%6
    names=pd.read_csv(OUT/"training_folds.csv")
    assert np.array_equal(names.fold,folds)
    cols=["block","recipient_drive_sha","donor_drive_sha"]
    assert names[cols].equals(pd.read_csv(P38/"block_manifest.csv")[cols])
    rowfold=np.repeat(folds,6)
    cross=np.empty((M*6,len(grid)),float)
    for group in range(6):
        held=rowfold==group
        coef,_=independent_ridge(x[~held],grid)
        cross[held]=x[held]@coef
    with np.load(OUT/"training_scores.npz") as z:
        assert np.array_equal(rowfold,z["fold"])
        np.testing.assert_allclose(grid,z["penalties"],rtol=2e-15,atol=0.)
        saved=z["oof_scores"]
        np.testing.assert_allclose(cross,saved,rtol=5e-10,atol=5e-12)
    votes=np.where(cross>TOL,2,np.where(cross< -TOL,0,1))
    empty=~x.any(axis=1)
    assert np.all(votes[empty]==1)
    cv=pd.read_csv(OUT/"training_cv.csv")
    rates=votes.mean(axis=0)/2
    np.testing.assert_allclose(cv.rate,rates,atol=2e-15,rtol=0)
    for key,k in (("positive",2),("negative",0),("tied",1)):
        assert np.array_equal(cv[key],(votes==k).sum(axis=0))
    best=np.argmax(rates)
    assert np.array_equal(cv.chosen,np.arange(len(grid))==best)
    coef,scale=independent_ridge(x,np.array([grid[best]]))
    w=coef[:,0]
    with np.load(OUT/"donor_reader.npz") as z:
        assert np.isclose(z["penalty"],grid[best],atol=0,rtol=2e-15) and z["tolerance"]==TOL and z["intercept"]==0
        assert np.array_equal(z["target_indices"],roster.model_index) and np.array_equal(z["target_root_ids"],roster.root_id)
        np.testing.assert_allclose(z["scale"],scale,atol=1e-12,rtol=2e-12)
        np.testing.assert_allclose(z["raw_coef"],w,atol=3e-11,rtol=3e-10)
        np.testing.assert_allclose(z["coef"],w*scale,atol=3e-11,rtol=3e-10)
    save("fit_audit.json",dict(training_rows=len(x),signed_mirror_examples=2*len(x),blocks=M,folds=6,
              out_of_fold_scores_recomputed=cross.size,max_out_of_fold_error=float(abs(cross-saved).max()),
              selected_penalty=float(grid[best]),selected_rate=float(rates[best]),zero_vector_pairs=int(empty.sum()),
              all_out_of_fold_tie_counts_exact=True,raw_slope=w.tolist(),reader=locked["reader"],
              training_lock=sha(OUT/"training_lock.json"),independent_raw_audit=sha(OUT/"training_raw_audit.json")))
    print("All training fits and out-of-fold scores reproduced from mirrored ridge loss by SVD",flush=True)


def test_scores():
    raw=read(OUT/"test_raw_audit.json")
    report=read(OUT/"fit_audit.json")
    assert raw["training_lock"]==report["training_lock"]==sha(OUT/"training_lock.json")
    table=pd.read_csv(OUT/"trials.csv.gz")
    keys=["pilot","block","duration_ms","input_odor","condition","test_window"]
    axis=pd.MultiIndex.from_product([PILOTS,range(1,N+1),(125,250,375),("A","B"),
              ("recipient_own","donor_same","donor_opposite"),("late",)],names=keys)
    assert axis.equals(pd.MultiIndex.from_frame(table[keys]))
    assert np.array_equal(table.state_odor,np.where(table.condition=="donor_opposite",
                          table.input_odor.map({"A":"B","B":"A"}),table.input_odor))
    tr=pd.read_csv(P38/"targets.csv")
    mb=pd.read_csv(P38/"mbons.csv")
    with np.load(OUT/"test_counts.npz") as z:
        x,s=z["target_counts"],z["source_counts"]
        assert np.array_equal(z["target_indices"],tr.model_index) and np.array_equal(z["target_root_ids"],tr.root_id)
        assert np.array_equal(z["source_indices"],mb.model_index)
        assert digest_vectors(x)==raw["target_counts_sha"] and digest_vectors(s)==raw["source_counts_sha"]
    assert x.shape==s.shape==(36*N,96)
    with np.load(P42/"target_reader.npz") as z:
        assert np.array_equal(z["target_indices"],tr.model_index)
        slope=z["coef"]/z["scale"]
        fixed=x@slope+float(z["intercept"]-z["center"]@slope)
    with np.load(P38/"mbon_reader.npz") as z:
        assert np.array_equal(z["target_indices"],mb.model_index)
        beta=z["MBON_coef"];mid=z["MBON_mean"]
        src=s@beta/np.maximum(1,s.sum(axis=1))-mid@beta
    trained=x@np.array(report["raw_slope"])
    scores=[];errors={}
    labels=np.array(["B","tie","A"])
    for name,value,features in zip(ARMS,(trained,fixed,src),(x,x,s)):
        stored=table[name+"_score"].to_numpy()
        errors[name]=float(abs(value-stored).max())
        np.testing.assert_allclose(value,stored,atol=1e-10,rtol=1e-10)
        call=np.where(features.any(axis=1)&(abs(value)>TOL),np.sign(value),0).astype(np.int8)
        assert np.array_equal(labels[call+1],table[name+"_call"])
        scores.append(value.reshape(2,N,3,2,3))
    return scores,errors


def pair_votes(scores):
    table=pd.read_csv(OUT/"donor_pairs.csv.gz")
    keys=["pilot","block","duration_ms","input_odor","test_window"]
    idx=pd.MultiIndex.from_product([PILOTS,range(1,N+1),(125,250,375),("A","B"),("late",)],names=keys)
    assert idx.equals(pd.MultiIndex.from_frame(table[keys]))
    result=[]
    for name,score in zip(ARMS,scores):
        a=np.stack((score[:,:,:,0,1],score[:,:,:,1,2]),axis=3)
        b=np.stack((score[:,:,:,0,2],score[:,:,:,1,1]),axis=3)
        d=a-b
        win=np.where(d>TOL,2,np.where(d< -TOL,0,1)).astype(np.int8)
        for outcome,value in (("_donor_A_score",a),("_donor_B_score",b),("_donor_odor_delta",d)):
            np.testing.assert_allclose(value.ravel(),table[name+outcome],atol=2e-10,rtol=1e-10)
        assert np.array_equal(win.ravel(),2*table[name+"_donor_odor_hit"])
        result.append(win)
    for name,value in zip(CONTRASTS,(result[0]-result[1],result[2]-result[0])):
        assert np.array_equal(value.ravel(),2*table[name+"_hit"])
    return np.stack(result,axis=2).reshape(2,N,3,6)


def check_intervals(votes):
    stats=pd.read_csv(OUT/"donor_odor_rates.csv",dtype={"cohort":str,"duration_ms":str}).set_index(
        ["cohort","reader","duration_ms","input_odor"])
    names=(*ARMS,*CONTRASTS)
    def measure(summed):
        # One physical pair per block for each of six strata. Average per pilot
        # first; the pooled estimator then weighs the two pilot estimates equally.
        bypilot=summed/(2*N)
        cohorts=np.concatenate((bypilot,bypilot.mean(axis=-3,keepdims=True)),axis=-3)
        allstrata=np.concatenate((cohorts.mean(axis=-1,keepdims=True),cohorts),axis=-1)
        first=allstrata[...,:1,:]-allstrata[...,1:2,:]
        second=allstrata[...,2:3,:]-allstrata[...,:1,:]
        return np.concatenate((allstrata,first,second),axis=-2)
    point=measure(votes.sum(axis=1))
    rng=np.random.default_rng(2027010603)
    sample=[]
    for _ in range(400):
        idx=rng.integers(N,size=(25,2,N))
        groups=np.stack([votes[i][idx[:,i]].sum(axis=1) for i in range(2)],axis=1)
        sample.append(measure(groups))
    sample=np.concatenate(sample)
    sub=[("all","all")]+[(str(d),o) for d in (125,250,375) for o in "AB"]
    nchecked=0
    for ci,cohort in enumerate(("34","35","pooled")):
        selected=votes if ci==2 else votes[ci:ci+1]
        for ri,name in enumerate(names):
            for col,(duration,odor) in enumerate(sub):
                row=stats.loc[cohort,name,duration,odor]
                assert row.valid_bootstrap_draws==10000 and row.coverage==.95
                assert row.eligible==N*selected.shape[0]*(6 if col==0 else 1)
                if ri<3:
                    data=selected[:,:,ri,:] if col==0 else selected[:,:,ri,col-1]
                    assert [row.positive,row.negative,row.tied]==[(data==i).sum() for i in (2,0,1)]
                vals=[point[ci,ri,col],*np.quantile(sample[:,ci,ri,col],[.025,.975])]
                np.testing.assert_allclose(vals,[row.estimate,row.lo,row.hi],rtol=0,atol=3e-13)
                nchecked+=1
    assert len(stats)==nchecked
    primary=pd.read_csv(OUT/"primary_result.csv")
    assert len(primary)==1 and primary.iloc[0].reader=="donor_trained" and primary.iloc[0].cohort=="pooled"
    row=stats.loc["pooled","donor_trained","all","all"]
    fields=["estimate","lo","hi"]
    assert np.array_equal(primary.iloc[0][fields].astype(float),row[fields].astype(float))
    decision=bool(row.lo>.5)
    assert decision==read(OUT/"decision.json")["lower_above_half"]
    return nchecked,decision


def verify():
    spec=read(OUT/"protocol.json")
    assert spec["plan"]==sha(OUT/"PLAN.md") and spec["bootstrap_seed"]==2027010603
    for name,digest in spec["source_files"].items():
        assert sha(RESULTS/name)==digest
    scores,errors=test_scores()
    votes=pair_votes(scores)
    n,decision=check_intervals(votes)
    save("verification.json",dict(training_audit=sha(OUT/"fit_audit.json"),raw_counts=sha(OUT/"test_raw_audit.json"),
             test_cohorts=list(PILOTS),blocks=2*N,test_physical_donor_pairs=12*N,test_scores_and_calls_checked=36*N*3,
             all_pair_outcomes_reproduced=True,shared_within_pilot_bootstrap_intervals_reproduced=n,
             primary_lower_above_half=decision,max_score_errors=errors,decision=sha(OUT/"decision.json"),auditor=sha(Path(__file__))))
    print("All frozen test scores, physical donor pairs, contrasts and stratified intervals verified",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("training-raw","fit","test-raw","verify"))
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    if args.stage=="training-raw":
        training_raw(args.workers)
    elif args.stage=="fit":
        fit()
    elif args.stage=="test-raw":
        test_raw(args.workers)
    else:
        verify()
