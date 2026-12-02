"""Audit the temporal donor reader with independent raw histograms, QR fits and randomization controls."""
import argparse
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import qr, svd

from check_pilot_42 import digest_vectors, read, sha


RESULTS=Path(__file__).resolve().parents[1]/"results"
P36,P38,P44,P45,P46,OUT=(RESULTS/f"pilot_{n}" for n in (36,38,44,45,46,47))
N=6144
TOL=1e-10
ORDERS=list(itertools.permutations(range(5)))
GROUPS=[("all","all")]+[(str(d),o) for d in (125,250,375) for o in "AB"]


def save(name,data):
    dst=OUT/name
    if dst.exists():
        assert read(dst)==data
        return
    tmp=dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    tmp.replace(dst)


def histogram(packed):
    assert np.all(np.diff(packed)>0) and np.all((packed>=0)&(packed<2500*96))
    # Packed emission coordinates increase first in 0.1-ms ticks, then cell index.
    # Bins are cut at their left edges in packed space; 375 ms is the file origin.
    edges=np.searchsorted(packed,np.arange(1250,2501,250)*96)
    return np.stack([np.bincount(packed[a:b]%96,minlength=96) for a,b in zip(edges,edges[1:])])


def block(row):
    pilot,i,expected,rec,don=row
    path=RESULTS/f"pilot_{pilot}/transfer/block_{i:03}.npz"
    assert sha(path)==expected
    totals=[];deltas=[]
    with np.load(path) as z:
        assert str(z["recipient_sha"])==rec and str(z["donor_sha"])==don
        for duration in (125,250,375):
            for odor in "AB":
                key=f"target_{duration}_{odor}_"
                a,b=[histogram(z[key+donor]) for donor in "AB"]
                totals.append([a.sum(axis=0),b.sum(axis=0)])
                deltas.append(a-b)
    return np.array(totals),np.array(deltas)


def raw(training,workers):
    part="training" if training else "test"
    pilot=38 if training else 36
    base=RESULTS/f"pilot_{pilot}"
    if not training:
        assert (OUT/"training_lock.json").is_file()
    historical=P44 if training else P45
    old=read(historical/"raw_audit.json")
    manifest=pd.read_csv(base/"block_manifest.csv").assign(pilot=pilot)
    assert manifest.block.tolist()==list(range(1,N+1))
    with np.load(historical/"target_counts.npz") as z:
        c=z["target_counts"]
        assert digest_vectors(c)==old["target_counts_sha"]
        roster=pd.read_csv(base/"targets.csv")
        assert np.array_equal(z["target_indices"],roster.model_index) and np.array_equal(z["target_root_ids"],roster.root_id)
    counts=c.reshape(N,3,2,3,2,96)[:,:,:,:,1,:]
    a=np.stack((counts[:,:,0,1,:],counts[:,:,1,2,:]),axis=2)
    b=np.stack((counts[:,:,0,2,:],counts[:,:,1,1,:]),axis=2)
    totals=np.stack((a,b),axis=3).reshape(N,6,2,96)
    digest=hashlib.sha256()
    keys=["pilot","block","transfer_sha","recipient_sha","donor_sha"]
    if training:
        with np.load(P46/"training_contrasts.npz") as z:
            assert np.array_equal((a.astype(int)-b).reshape(N*6,96),z["delta"])
    with ProcessPoolExecutor(workers) as pool:
        for i,(phys,diff) in enumerate(pool.map(block,manifest[keys].itertuples(index=False,name=None),chunksize=8)):
            assert np.array_equal(totals[i],phys)
            digest.update(np.ascontiguousarray(diff,dtype="<i4"))
    if not training:
        streams=set(manifest.recipient_drive_sha)|set(manifest.donor_drive_sha)
        checks=[]
        for other in (34,35,38):
            m=pd.read_csv(RESULTS/f"pilot_{other}"/"block_manifest.csv")
            values=set(m.recipient_drive_sha)|set(m.donor_drive_sha)
            assert streams.isdisjoint(values)
            checks.append(len(values))
        assert len(streams)==2*N and checks==[3072,3072,12288]
    save(part+"_raw_audit.json",dict(pilot=pilot,blocks=N,raw_transfer_files=N,
             actual_donor_histograms=12*N,per_donor_125ms_cell_counts_checked=12*N*96,
             chronological_cells_and_contrasts_exact=True,differences_sha=digest.hexdigest(),
             historical_count_audit=sha(historical/"raw_audit.json"),historical_count_matrix_sha=old["target_counts_sha"],
             source_manifest=sha(base/"block_manifest.csv"),disjoint_streams_checked=not training))
    print("Verified every physical donor's five bins against its trace and 125 ms total:",part,flush=True)


def checked_data(training):
    part="training" if training else "test"
    folder=P38 if training else P36
    report=read(OUT/(part+"_raw_audit.json"))
    with np.load(OUT/(part+"_bins.npz")) as z:
        delta=z["differences"]
        assert delta.shape==(N,3,2,5,96) and digest_vectors(delta)==report["differences_sha"]
        assert np.array_equal(z["target_indices"],pd.read_csv(folder/"targets.csv").model_index)
        assert np.array_equal(z["target_root_ids"],pd.read_csv(folder/"targets.csv").root_id)
        assert np.array_equal(z["bin_edges_ms"],np.arange(500,626,25))
    return delta.reshape(-1,5,96)


def qr_ridge(x,penalties):
    # Symmetric +/- examples have exactly twice the canonical loss and zero center.
    # QR of [X,1] reduces the least-squares problem to a small triangular system;
    # SVD of R evaluates all positive penalties without forming the normal equations.
    n,k=x.shape
    mat=np.empty((n,k+1),float,order="F")
    mat[:,:k]=x
    scale=np.linalg.norm(mat[:,:k],axis=0)/np.sqrt(n)
    scale[scale==0]=1.
    mat[:,:k]/=scale*np.sqrt(n)
    mat[:,k]=1/np.sqrt(n)
    tri=qr(mat,mode="r",overwrite_a=True,check_finite=False)[0][:k,:]
    u,s,vt=svd(tri[:,:k],full_matrices=False,check_finite=False)
    rhs=u.T@tri[:,k]
    coef=vt.T@((s*rhs)[:,None]/(s[:,None]**2+penalties))
    return coef/scale[:,None],scale


def fit():
    spec=read(OUT/"protocol.json");lock=read(OUT/"training_lock.json")
    data=checked_data(True).reshape(-1,480)
    fold=pd.read_csv(P46/"training_folds.csv").fold.to_numpy()
    assert sha(P46/"training_folds.csv")==sha(OUT/"training_folds.csv")
    folds=np.repeat(fold,6)
    with np.load(OUT/"training_scores.npz") as z:
        assert np.array_equal(z["fold"],folds)
        grid=z["penalties"]
        saved=z["oof_scores"]
    np.testing.assert_allclose(grid,[10.,1.,.1,.01,.001,.0001,.00001],atol=0,rtol=2e-15)
    cross=np.empty_like(saved)
    for group in range(6):
        held=folds==group
        assert held.sum()==N
        w,_=qr_ridge(data[~held],grid)
        cross[held]=data[held]@w
    np.testing.assert_allclose(cross,saved,rtol=5e-10,atol=7e-12)
    hit=np.where(cross>TOL,2,np.where(cross< -TOL,0,1))
    frac=hit.mean(axis=0)/2
    best=int(np.argmax(frac))
    summary=pd.read_csv(OUT/"training_cv.csv")
    np.testing.assert_allclose(summary.rate,frac,rtol=0,atol=2e-15)
    for name,n in (("positive",2),("negative",0),("tied",1)):
        assert np.array_equal(summary[name],(hit==n).sum(axis=0))
    assert np.array_equal(summary.chosen,np.arange(len(grid))==best)
    raw,scale=qr_ridge(data,grid[best:best+1])
    w=raw[:,0]
    with np.load(OUT/"temporal_reader.npz") as z:
        assert np.array_equal(z["bin_edges_ms"],np.arange(500,626,25))
        assert np.array_equal(z["target_indices"],pd.read_csv(P38/"targets.csv").model_index)
        assert np.array_equal(z["target_root_ids"],pd.read_csv(P38/"targets.csv").root_id)
        assert z["intercept"]==0 and z["tolerance"]==TOL and np.isclose(z["penalty"],grid[best],rtol=2e-15,atol=0)
        np.testing.assert_allclose(scale,z["scale"],atol=1e-12,rtol=3e-12)
        np.testing.assert_allclose(w,z["raw_coef"],atol=2e-11,rtol=3e-10)
        np.testing.assert_allclose(w*scale,z["coef"],atol=2e-11,rtol=3e-10)
    save("fit_audit.json",dict(training_raw_audit=sha(OUT/"training_raw_audit.json"),grouped_blocks=N,
             physical_pairs=len(data),mirrored_rows=2*len(data),fit_features=480,
             out_of_fold_scores=cross.size,max_oof_error=float(abs(cross-saved).max()),chosen_penalty=float(grid[best]),
             selected_oof_hit_rate=float(frac[best]),all_fold_outcomes_exact=True,raw_coef=w.tolist(),
             reader=sha(OUT/"temporal_reader.npz"),training_lock=sha(OUT/"training_lock.json")))
    print("All temporal reader fits and grouped OOF outcomes reproduced independently",flush=True)


def all_scores():
    x=checked_data(False)
    weights=np.array(read(OUT/"fit_audit.json")["raw_coef"]).reshape(5,96)
    # Keep the data in true chronological order and move the coefficient rows
    # instead. One row of weights applies to all cells and to both donor states.
    originals=np.empty((480,len(ORDERS)))
    for j,order in enumerate(ORDERS):
        moved=np.empty_like(weights)
        moved[list(order),:]=weights
        originals[:,j]=moved.ravel()
    value=x.reshape(N*6,480)@originals
    tally=np.where(value>TOL,2,np.where(value< -TOL,0,1)).astype(np.int8)
    with np.load(OUT/"permutation_scores.npz") as z:
        assert np.array_equal(z["orders"],ORDERS)
        assert np.array_equal(tally,z["half_hits"])
        archive=z["deltas"]
        worst=float(abs(value-archive).max())
        np.testing.assert_allclose(value,archive,rtol=3e-10,atol=4e-11)
    # Reuse the separately audited Pilot 46 coefficient at its native count scale.
    cert=read(P46/"fit_audit.json")
    assert cert["reader"]==sha(P46/"donor_reader.npz")
    with np.load(P46/"donor_reader.npz") as r:
        assert r["intercept"]==0 and np.array_equal(r["target_indices"],pd.read_csv(P36/"targets.csv").model_index)
        total=x.sum(axis=1)@np.array(cert["raw_slope"])
    total_hit=np.where(total>TOL,2,np.where(total< -TOL,0,1)).astype(np.int8)
    ranks=tally[:,1:].sum(axis=1,dtype=np.int16)/(119*2)
    chron=tally[:,0]/2
    base=total_hit/2
    pairs=pd.read_csv(OUT/"donor_pairs.csv.gz")
    keys=["block","duration_ms","input_odor"]
    assert pd.MultiIndex.from_product([range(1,N+1),(125,250,375),("A","B")],names=keys).equals(pd.MultiIndex.from_frame(pairs[keys]))
    for name,level in (("positive",2),("negative",0),("tied",1)):
        assert np.array_equal(pairs["permuted_"+name],(tally[:,1:]==level).sum(axis=1))
    for col,v in (("chrono_delta",value[:,0]),("total_delta",total),("chrono_hit",chron),("total_hit",base),
                  ("permuted_mean_hit",ranks),("chrono_minus_total",chron-base),("chrono_minus_permuted_mean",chron-ranks)):
        np.testing.assert_allclose(v,pairs[col].to_numpy(),rtol=3e-10,atol=4e-11)
    return tally.reshape(N,6,120),np.stack((chron,base,ranks,chron-base,chron-ranks),axis=-1).reshape(N,6,5),worst


def check_intervals(votes,metrics):
    table=pd.read_csv(OUT/"rates.csv",dtype={"duration_ms":str})
    which="measure" if "measure" in table else "reader"
    table=table.set_index([which,"duration_ms","input_odor"])
    ptable=pd.read_csv(OUT/"permutation_rates.csv").sort_values("order_id")
    assert ptable.order_id.tolist()==list(range(120))
    assert [tuple(map(int,order.split())) for order in ptable.order]==ORDERS
    assert np.all(ptable.eligible==N*6) and np.all(ptable.valid_bootstrap_draws==10000) and np.all(ptable.coverage==.95)
    for name,val in (("positive",2),("negative",0),("tied",1)):
        assert np.array_equal(ptable[name],(votes==val).sum(axis=(0,1)))
    pblock=votes.sum(axis=1).astype(float)/12
    with np.load(OUT/"permutation_blocks.npz") as z:
        assert np.array_equal(z["orders"],ORDERS)
        assert np.array_equal(z["half_hit_sum"],votes.sum(axis=1))
    counts=pd.read_csv(OUT/"block_counts.csv.gz")
    assert counts.block.tolist()==list(range(1,N+1)) and np.all(counts.eligible==6)
    point_perm=pblock.mean(axis=0)
    point=np.vstack((metrics.mean(axis=(0,1)),metrics.mean(axis=0)))
    rng=np.random.default_rng(2027010703)
    psamples=[];samples=[]
    for _ in range(500):
        ids=rng.integers(N,size=(20,N))
        # Independent whole-block sums for each stratum; both readers and all 119
        # controls are resampled at the same indices.
        means=metrics[ids].sum(axis=1)/N
        samples.append(np.concatenate((means.mean(axis=1,keepdims=True),means),axis=1))
        weights=np.stack([np.bincount(row,minlength=N) for row in ids])
        psamples.append(weights.astype(float)@pblock/N)
    samples=np.concatenate(samples);psamples=np.concatenate(psamples)
    np.testing.assert_allclose(np.vstack((point_perm,np.quantile(psamples,[.025,.975],axis=0))).T,
              ptable[["estimate","lo","hi"]].to_numpy(),atol=4e-13,rtol=0)
    names=("chrono","total","permuted_mean","chrono_minus_total","chrono_minus_permuted_mean")
    for j,name in enumerate(names):
        np.testing.assert_allclose(counts[name+"_sum"],metrics[:,:,j].sum(axis=1),atol=3e-13,rtol=0)
        if j<2:
            for kind,val in (("positive",1.),("negative",0.),("tied",.5)):
                assert np.array_equal(counts[name+"_"+kind],(metrics[:,:,j]==val).sum(axis=1))
    checked=0
    for g,(dur,odor) in enumerate(GROUPS):
        for j,name in enumerate(names):
            row=table.loc[name,dur,odor]
            assert row.coverage==.95 and row.valid_bootstrap_draws==10000 and row.eligible==(N if g else N*6)
            if j<2:
                v=metrics[:,g-1,j] if g else metrics[:,:,j]
                assert [row.positive,row.negative,row.tied]==[(v==k).sum() for k in (1.,0.,.5)]
            lower,upper=np.quantile(samples[:,g,j],[.025,.975])
            np.testing.assert_allclose([point[g,j],lower,upper],[row.estimate,row.lo,row.hi],atol=4e-13,rtol=0)
            checked+=1
    assert len(table)==checked
    primary=pd.read_csv(OUT/"primary_result.csv")
    row=table.loc["chrono_minus_total","all","all"]
    assert len(primary)==1 and primary[which].item()=="chrono_minus_total"
    fields=["estimate","lo","hi"]
    np.testing.assert_allclose(primary.iloc[0][fields].astype(float),row[fields].astype(float),atol=1e-14,rtol=0)
    above=bool(row.lo>0)
    assert read(OUT/"decision.json")["lower_above_zero"]==above
    assert read(OUT/"decision.json")["chrono_lower_above_half"]==bool(table.loc["chrono","all","all"].lo>.5)
    return checked,above


def verify():
    spec=read(OUT/"protocol.json");lock=read(OUT/"training_lock.json")
    assert spec["plan"]==sha(OUT/"PLAN.md") and spec["bootstrap_seed"]==2027010703
    for name,digest in spec["source_files"].items():
        assert sha(RESULTS/name)==digest
    assert lock["reader"]==sha(OUT/"temporal_reader.npz") and lock["total_reader"]==sha(P46/"donor_reader.npz")
    assert lock["protocol"]==sha(OUT/"protocol.json") and all(sha(OUT/k)==h for k,h in lock["training_files"].items())
    votes,metrics,err=all_scores()
    checked,above=check_intervals(votes,metrics)
    save("verification.json",dict(training_fit=sha(OUT/"fit_audit.json"),test_raw=sha(OUT/"test_raw_audit.json"),
             chronological_and_permuted_pair_scores=6*N*120,max_independent_permutation_score_error=err,
             all_joint_feature_orders_and_half_ties_exact=True,physical_pairs=6*N,
             permutation_rate_intervals_reproduced=120,summary_and_paired_intervals_reproduced=checked,
             frozen_total_pairs_reproduced=6*N,primary_lower_above_zero=above,
             decision=sha(OUT/"decision.json"),auditor=sha(Path(__file__))))
    print("All 120 orders, paired total-reader contrasts and bootstrap intervals independently reproduced",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("training-raw","test-raw","fit","verify"))
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    if args.stage in ("training-raw","test-raw"):
        raw(args.stage=="training-raw",args.workers)
    elif args.stage=="fit":
        fit()
    else:
        verify()
