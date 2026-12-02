"""Audit the Pilot 43 event timing, frozen scores, donor orientations and paired intervals."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from check_pilot_42 import cells, digest_vectors, emissions, histogram, read, sha, unpack
from flygwt import config


RESULTS=Path(__file__).resolve().parents[1]/"results"
P40,P41,P42,OUT=(RESULTS/f"pilot_{i}" for i in (40,41,42,43))
N=1536
TOL=1e-10
BOOT=2027010303
WINDOWS=("early","late")
ARMS=("target_spikes","chemical")


def save(name,data):
    dst=OUT/name
    if dst.exists():
        assert read(dst)==data
    else:
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
        tmp.replace(dst)


def anatomy():
    source,target=(pd.read_csv(P40/name).model_index.to_numpy() for name in ("mbons.csv","targets.csv"))
    assert len(source)==len(target)==96 and len(np.intersect1d(source,target))==0
    release=config.data_dir()/"shiu/Connectivity_783.parquet"
    columns=["Presynaptic_Index","Postsynaptic_Index","Excitatory x Connectivity"]
    e=pd.read_parquet(release,columns=columns,filters=[(columns[1],"in",target.tolist())])
    e.columns=["pre","post","signed_synapses"]
    signed=e.groupby(["pre","post"]).signed_synapses.sum()
    signed=signed[signed!=0]
    stored=pd.read_csv(P40/"target_inputs.csv.gz").set_index(["pre","post"]).signed_synapses.sort_index()
    assert signed.index.equals(stored.index) and np.array_equal(signed,stored)
    assert len(signed)==69223 and len(signed.index.get_level_values("pre").unique())==17975
    edges=signed.reset_index()
    graph=csr_matrix((edges.signed_synapses.astype(np.int64),(edges.pre,np.searchsorted(target,edges.post))),
                     shape=(max(140000,int(edges.pre.max())+1),96))
    sources=np.setdiff1d(edges.pre.unique(),source)
    return source,target,sources,graph[sources].T.tocsr(),graph[source].toarray()


def init(params):
    global MB,TGT,OTHER,INCOMING,MBWEIGHT
    MB,TGT,OTHER,INCOMING,MBWEIGHT=params


def drive_hash(record):
    h=hashlib.sha256()
    for o in "AB":
        for key in ("t","n"):
            h.update(np.ascontiguousarray(record[f"drive_{o}_{key}"]))
    return h.hexdigest()


def recount(row):
    b,recipient_seed,donor_seed,*signatures=row
    paths=[P40/role/f"block_{b:03}.npz" for role in ("recipient","donor","own","transfer")]
    assert [sha(path) for path in paths]==signatures[:4]
    target,source,chemical=[],[],[]
    with np.load(paths[0]) as raw,np.load(paths[1]) as donor,np.load(paths[2]) as own,np.load(paths[3]) as other:
        assert raw["seed"].tolist()==[recipient_seed,b] and donor["seed"].tolist()==[donor_seed,b]
        assert [drive_hash(rec) for rec in (raw,donor)]==signatures[4:]
        assert np.array_equal(raw["targets"],np.r_[MB,TGT])
        assert np.array_equal(raw["targets"],donor["targets"])
        assert str(other["recipient_sha"])==str(own["recipient_sha"])==signatures[0]
        assert str(other["donor_sha"])==signatures[1]
        for duration in (125,250,375):
            for odor,opposite in zip("AB","BA"):
                t,n=emissions(raw,duration,odor)
                tp,idx=cells(t,n,TGT)
                keep=tp>=3750
                suffix=f"{duration}_{odor}"
                assert np.array_equal(own["target_"+suffix],np.sort((tp[keep]-3750)*96+idx[keep]))
                sm,ids=cells(t,n,MB)
                pending=sm<3750
                # Send the natural non-MBON afferents through the release matrix, after 1.8 ms.
                tpre,ipre=cells(t,n,OTHER)
                nonsource=[]
                for start in (3750,5000):
                    selected=ipre[(tpre+18>=start)&(tpre+18<start+1250)]
                    nonsource.append(INCOMING@np.bincount(selected,minlength=len(OTHER)))
                for archive,key in ((own,suffix),(other,suffix+"_"+odor),(other,suffix+"_"+opposite)):
                    target.extend(histogram(*unpack(archive,"target_"+key)))
                    tmb,imb=unpack(archive,"mbon_"+key)
                    aligned=histogram(np.r_[sm[pending],tmb]+18,np.r_[ids[pending],imb])
                    source.extend(aligned)
                    chemical.extend(np.asarray(aligned)@MBWEIGHT+nonsource)
    return np.asarray(target),np.asarray(source),np.asarray(chemical)


def raw(workers):
    params=anatomy()
    df=pd.read_csv(P40/"block_manifest.csv")
    assert df.block.tolist()==list(range(1,N+1))
    drives=df[["recipient_drive_sha","donor_drive_sha"]].to_numpy().ravel()
    assert len(set(drives))==2*N
    previous=pd.read_csv(P41/"block_manifest.csv")
    prior=set(previous.recipient_drive_sha)|set(previous.donor_drive_sha)
    historical=pd.read_csv(RESULTS/"pilot_36/history/historical_drives.csv")
    training_manifest=pd.read_csv(RESULTS/"pilot_33/training_manifest.csv")
    training=training_manifest.merge(historical,on=["pilot","seed","block"],validate="one_to_one").drive_sha
    assert len(training)==768 and set(drives).isdisjoint(prior) and set(drives).isdisjoint(training)
    keys=["block","recipient_seed","donor_seed","recipient_sha","donor_sha","own_sha","transfer_sha",
          "recipient_drive_sha","donor_drive_sha"]
    with ProcessPoolExecutor(workers,initializer=init,initargs=(params,)) as pool:
        blocks=list(pool.map(recount,df[keys].itertuples(index=False,name=None),chunksize=5))
    xt,s,xc=(np.concatenate([b[j] for b in blocks]) for j in range(3))
    assert xt.shape==xc.shape==s.shape==(55296,96)
    with np.load(P40/"signed_inputs.npz") as z:
        assert np.array_equal(z["aligned"],s) and np.array_equal(z["all_signed"],xc)
        assert np.array_equal(z["target_indices"],params[1]) and np.array_equal(z["source_indices"],params[0])
    save("raw_audit.json",dict(blocks=N,unique_drives=len(set(drives)),historical_training_drives=len(training),
              prior42_test_drives=len(prior),overlap=0,cells_per_group=96,verified_source_arrival_windows=len(s),
              verified_target_emission_windows=len(xt),verified_all_input_windows=len(xc),all_native_target_spike_times_exact=True,
              target_counts_sha=digest_vectors(xt),source_arrivals_sha=digest_vectors(s),
              all_input_sha=digest_vectors(xc),raw_archives_hashes_checked=N*4,
              separate_training_and_previous_test_sets=True,manifest=sha(P40/"block_manifest.csv")))
    print("Raw archives, source arrivals, target emissions and chemical inputs verified",flush=True)


def classify(score,features):
    return np.where((abs(score)>TOL)&features.any(axis=1),np.sign(score),0).astype(np.int8)


def scores(raw_report):
    trs=pd.read_csv(OUT/"trials.csv.gz",float_precision="round_trip")
    prior=pd.read_csv(P40/"trials.csv.gz")
    keys=["block","duration_ms","input_odor","condition","test_window"]
    assert trs[keys].equals(prior[keys])
    order=pd.MultiIndex.from_product([range(1,N+1),(125,250,375),list("AB"),
              ("recipient_own","donor_same","donor_opposite"),WINDOWS],names=keys)
    assert order.equals(pd.MultiIndex.from_frame(trs[keys]))
    assert np.array_equal(trs.state_odor,np.where(trs.condition=="donor_opposite",
                          trs.input_odor.map({"A":"B","B":"A"}),trs.input_odor))
    roster=pd.read_csv(P40/"targets.csv")
    source_roster=pd.read_csv(P40/"mbons.csv")
    with np.load(P40/"signed_inputs.npz") as z,np.load(OUT/"target_counts.npz") as target:
        src,chemical,spikes=z["aligned"],z["all_signed"],target["target_counts"]
        known=target["source_call"].reshape(-1)
        assert np.array_equal(target["target_indices"],roster.model_index) and np.array_equal(target["target_root_ids"],roster.root_id)
        assert np.array_equal(z["target_indices"],roster.model_index)
        assert np.array_equal(z["source_indices"],source_roster.model_index)
        for matrix,field in ((src,"source_arrivals_sha"),(chemical,"all_input_sha"),(spikes,"target_counts_sha")):
            assert digest_vectors(matrix)==raw_report[field]
    assert np.array_equal(spikes.sum(axis=1),trs.target_total)
    with np.load(P40/"mbon_reader.npz") as r:
        assert np.array_equal(r["target_indices"],source_roster.model_index)
        ref_score=(src/np.maximum(1,src.sum(axis=1,keepdims=True))-r["MBON_mean"])@r["MBON_coef"]
    source=classify(ref_score,src)
    codes={"A":1,"tie":0,"B":-1}
    assert np.array_equal(source,known) and np.array_equal(source,trs.source_call.map(codes))
    assert np.array_equal(source,prior.source_call.map(codes)) and np.all(source!=0)
    np.testing.assert_allclose(ref_score,trs.source_score,atol=1e-11,rtol=1e-11)
    pred={}; calls={}; error={}
    for name,path,features in ((ARMS[0],P42/"target_reader.npz",spikes),(ARMS[1],P41/"mixed_reader.npz",chemical)):
        with np.load(path) as r:
            assert np.array_equal(r["target_indices"],roster.model_index)
            raw_slope=r["coef"]/r["scale"]
            value=features@raw_slope+(r["intercept"]-r["center"]@raw_slope)
        saved=trs[name+"_score"].to_numpy()
        error[name]=float(np.max(abs(value-saved)))
        np.testing.assert_allclose(value,saved,atol=1e-10,rtol=1e-10)
        call=classify(value,features)
        assert np.array_equal(call,trs[name+"_call"].map(codes))
        pred[name]=value.reshape(N,3,2,3,2)
        calls[name]=call.reshape(N,3,2,3,2)
    return source.reshape(N,3,2,3,2),pred,calls,error


def intervals(source,scores_by_arm,calls):
    pairs=pd.read_csv(OUT/"donor_pairs.csv.gz",float_precision="round_trip")
    count=pd.read_csv(OUT/"direction_counts.csv").set_index(["test_window","subset","direction","reader"])
    cross=pd.read_csv(OUT/"crossing_counts.csv").set_index(["test_window","direction","reader"])
    blocks=pd.read_csv(OUT/"block_counts.csv.gz").set_index(["test_window","subset","direction","block"])
    rates=pd.read_csv(OUT/"orientation_rates.csv").set_index(["test_window","subset","reader","direction"])
    # Per block and window count eligible events and the doubled wins (a tie contributes one).
    numerator=np.zeros((N,2,3,2,3),np.int16)
    refsame=source[:,:,:,1,:]; refother=source[:,:,:,2,:]
    use=refsame!=refother
    shape=(N,3,2,2)
    assert np.array_equal(pairs.eligible.to_numpy().reshape(shape),use)
    for col,val in (("source_same",refsame),("source_opposite",refother)):
        assert np.array_equal(np.where(val==1,"A","B").ravel(),pairs[col])
    assert np.array_equal(pairs.direction,np.where(~use,"ineligible",np.where(refsame==1,"A_to_B","B_to_A")).ravel())
    target_same,target_other=calls[ARMS[0]][:,:,:,1,:],calls[ARMS[0]][:,:,:,2,:]
    stable=(target_same==target_other)&(target_same!=0)
    change=target_same*target_other==-1
    subset=np.where(~use,"ineligible",np.where(stable,"target_stable",np.where(change,"target_changed","target_tie")))
    assert np.array_equal(pairs.target_subset,subset.ravel())
    for ri,name in enumerate(ARMS):
        a,b=calls[name][:,:,:,1,:],calls[name][:,:,:,2,:]
        call_labels=np.array(["B","tie","A"])
        assert np.array_equal(call_labels[a+1].ravel(),pairs[name+"_call_same"])
        assert np.array_equal(call_labels[b+1].ravel(),pairs[name+"_call_opposite"])
        sc_same,sc_other=scores_by_arm[name][:,:,:,1,:],scores_by_arm[name][:,:,:,2,:]
        for values,field in ((sc_same,"_score_same"),(sc_other,"_score_opposite")):
            np.testing.assert_allclose(values.ravel(),pairs[name+field],rtol=1e-10,atol=1e-10)
        score_A=np.where(refsame==1,sc_same,sc_other)
        score_B=np.where(refsame==-1,sc_same,sc_other)
        delta=score_A-score_B
        np.testing.assert_allclose(np.where(use,delta,np.nan).ravel(),pairs[name+"_oriented_delta"],atol=2e-10,rtol=2e-10)
        win=delta>TOL
        loss=delta < -TOL
        tie=~(win|loss)
        hit=win+.5*tie
        np.testing.assert_array_equal(np.where(use,hit,np.nan).ravel(),pairs[name+"_direction_hit"])
        crossing=np.select([~use,(a==0)|(b==0),(a==refsame)&(b==refother),(b==refsame)&(a==refother),(a==1)&(b==1)],
                           ["ineligible","any_tie","tracked","reversed","stable_A"],default="stable_B")
        assert np.array_equal(crossing.ravel(),pairs[name+"_crossing"])
        for j,window in enumerate(WINDOWS):
            for group,dir_mask in (("all",use),("A_to_B",use&(refsame==1)),("B_to_A",use&(refsame==-1))):
                mask=dir_mask[...,j]
                c=cross.loc[window,group,name]
                assert c.eligible==mask.sum()
                for k in ("tracked","reversed","any_tie","stable_A","stable_B"):
                    assert c[k]==(mask&(crossing[...,j]==k)).sum()
            for si,(sub,so) in enumerate((("all",use),("target_stable",use&stable),("target_changed",use&change))):
                for di,(group,ori) in enumerate((("A_to_B",1),("B_to_A",-1))):
                    mask=so[...,j]&(refsame[...,j]==ori)
                    elig=mask.sum(axis=(1,2))
                    target_values=[(mask&t[...,j]).sum(axis=(1,2)) for t in (win,loss,tie)]
                    numerator[:,j,si,di,0]=elig
                    numerator[:,j,si,di,ri+1]=2*target_values[0]+target_values[2]
                    c=count.loc[window,sub,group,name]
                    assert c.eligible==elig.sum() and all(c[k]==vals.sum() for k,vals in zip(("positive","negative","tied"),target_values))
                    bg=blocks.xs((window,sub,group))
                    assert np.array_equal(bg.index,range(1,N+1)) and np.array_equal(bg.eligible_count,elig)
                    for k,vals in zip(("positive","negative","tied"),target_values):
                        assert np.array_equal(vals,bg[name+"_"+k])

    def transform(sums):
        assert np.all(sums[...,0]>0)
        ans=sums[...,1:]/(2*sums[...,:1])
        ans=np.concatenate((np.mean(ans,axis=-2,keepdims=True),ans),axis=-2)
        return np.concatenate((ans,ans[...,:1]-ans[...,1:2]),axis=-1)

    obs=transform(numerator.sum(axis=0))
    rng=np.random.default_rng(BOOT)
    # Indexing blocks directly differs from the production frequency-matrix bootstrap.
    sample=np.concatenate([transform(numerator[rng.integers(N,size=(20,N))].sum(axis=1)) for _ in range(500)])
    nchecked=0
    for j,window in enumerate(WINDOWS):
        for si,sub in enumerate(("all","target_stable","target_changed")):
            for di,direction in enumerate(("balanced","A_to_B","B_to_A")):
                coverage=.975 if sub=="all" and direction=="balanced" else .95
                q=(1-coverage)*.5
                for ri,name in enumerate((*ARMS,"target_spikes_minus_chemical")):
                    row=rates.loc[window,sub,name,direction]
                    val=obs[j,si,di,ri]; dist=sample[:,j,si,di,ri]
                    assert row.coverage==coverage and row.valid_bootstrap_draws==len(dist)
                    np.testing.assert_allclose([val,*np.quantile(dist,[q,1-q])],[row.estimate,row.lo,row.hi],atol=3e-13,rtol=0)
                    nchecked+=1
    primary=pd.read_csv(OUT/"primary_result.csv").set_index("test_window")
    for window in WINDOWS:
        assert np.array_equal(primary.loc[window,["estimate","lo","hi"]],rates.loc[(window,"all",ARMS[0],"balanced"),["estimate","lo","hi"]])
    assert bool((primary.lo>.5).all())==read(OUT/"decision.json")["both_windows_above_half"]
    return nchecked,int(use.sum()),int((use&~stable&~change).sum())


def verify():
    spec=read(OUT/"protocol.json")
    assert spec["plan"]==sha(OUT/"PLAN.md") and spec["difference_tolerance"]==TOL and spec["bootstrap_seed"]==BOOT
    for key,h in spec["source_files"].items():
        assert sha(RESULTS/key)==h
    raw_report=read(OUT/"raw_audit.json")
    source,pred,calls,errors=scores(raw_report)
    n,eligible,target_ties=intervals(source,pred,calls)
    save("verification.json",dict(native_target_presentations=9216,source_and_two_reader_observations_checked=165888,
              matched_rows=18432,eligible_source_reversals=eligible,eligible_with_target_abstention=target_ties,
              all_directions_stability_and_threshold_crossings_exact=True,all_user_defined_ties_checked=True,
              block_counts_exact=True,block_bootstrap_intervals_checked=n,max_frozen_score_difference=errors,
              raw_audit=sha(OUT/"raw_audit.json"),protocol=sha(OUT/"protocol.json"),decision=sha(OUT/"decision.json"),
              auditor=sha(Path(__file__))))
    print("Frozen decisions, all pairs, threshold crosses and all bootstrap intervals reproduced",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("raw","verify"))
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    if args.stage=="raw":
        raw(args.workers)
    else:
        verify()
