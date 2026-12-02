"""Pilot 93 archived cell-pair counts and propagation diagnostics."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "pilot_93"
P89 = R / "pilot_89"
P92 = R / "pilot_92"
STAGE = P92/"stage_4"
CONDS = [(d,o) for d in (125,250,375) for o in "AB"]
SOURCE = pd.read_csv(R/"pilot_38/mbons.csv")
TARGET = pd.read_csv(R/"pilot_38/targets.csv")
SEED = 2027039303


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(name, data):
    pd.DataFrame(data).to_csv(OUT/name,index=False)


def bounds(block_values, seed=SEED, statistic=None):
    """Common resampling indices for every column. Input rows are independent blocks."""
    x=np.asarray(block_values,dtype=float)
    if x.ndim==1:
        x=x[:,None]
    n=len(x)
    gen=np.random.default_rng(seed)
    boot=[]
    for _ in range(100):
        ix=gen.integers(0,n,(100,n))
        counts=np.bincount((ix+np.arange(100)[:,None]*n).ravel(),minlength=100*n).reshape(100,n)
        avg=counts@x/n
        boot.append(avg if statistic is None else statistic(avg))
    est=x.mean(0)[None]
    lo,hi=np.quantile(np.vstack(boot),[.025,.975],axis=0)
    return (est if statistic is None else statistic(est))[0],lo,hi


def summary(labels, x, seed=SEED, statistic=None):
    est,lo,hi=bounds(x,seed,statistic)
    return pd.DataFrame(dict(metric=labels,estimate=est,lo95=lo,hi95=hi,blocks=len(x)))


def features():
    path=P89/"test_features.npz"
    assert sha(path)==json.loads((P89/"extraction.json").read_bytes())["features"]
    with np.load(path) as f:
        for key,values in zip(("block","duration_ms","input_odor","state_odor"),
                zip(*[(b,d,o,s) for b in range(1,6145) for d,o in CONDS for s in "AB"])):
            np.testing.assert_array_equal(f[key],values)
        for side,roster in (("target",TARGET),("source",SOURCE)):
            np.testing.assert_array_equal(f[side+"_root_ids"],roster.root_id)
            np.testing.assert_array_equal(f[side+"_indices"],roster.model_index)
        return [f[k].reshape(6144,6,2,96) for k in ("target_counts","source_counts","all_signed")]


def quiet():
    tab=pd.read_csv(P92/"stage_3/cell_rates.csv").query("population=='target'").set_index("root_id")
    return tab.loc[TARGET.root_id,"spikes"].to_numpy()==0


def count_archive(t,s,inp):
    delta=t[:,:,0]-t[:,:,1]
    ds=s[:,:,0]-s[:,:,1]
    di=inp[:,:,0]-inp[:,:,1]
    diff=delta!=0
    n=diff.sum(2)
    q=quiet()
    np.testing.assert_array_equal(q,t.max(axis=(0,1,2))==0)
    assert q.sum()==29
    save("primary.csv",summary(["unequal_cell_counts","number_changed_per_donor_pair"],
         np.column_stack([diff.mean(axis=(1,2)),n.mean(1)] )).assign(numerator=int(diff.sum()),
         denominator=[diff.size,n.size],cell_pairs=diff.size))
    ix=pd.MultiIndex.from_product([range(1,6145),(125,250,375),list("AB")],names=["block","duration_ms","recipient"]).to_frame(index=False)
    save("pairs.csv.gz",ix.assign(n_changed=n.ravel(),n_increased=(delta>0).sum(2).ravel(),n_decreased=(delta<0).sum(2).ravel()))
    save("pair_histogram.csv",dict(n_changed=np.arange(97),pairs=np.bincount(n.ravel(),minlength=97)))
    np.savez_compressed(OUT/"cell_differences.npz",count_A_minus_B=delta.astype(np.int16),
         input_A_minus_B=di,arrival_A_minus_B=ds.astype(np.int16),target_root_ids=TARGET.root_id,source_root_ids=SOURCE.root_id,
         block=np.arange(1,6145),duration_ms=[d for d,o in CONDS],recipient=[o for d,o in CONDS])
    cell=TARGET.copy()
    cell["always_silent"]=q
    cell["pairs"]=6144*6
    for field,arr in (("mean_delta",delta),("fraction_changed",diff)):
        est,lo,hi=bounds(arr.mean(1))
        for key,value in zip((field,field+"_lo95",field+"_hi95"),(est,lo,hi)):
            cell[key]=value
    cell["both_signs_in_same_block"] = ((delta.min(1)<0)&(delta.max(1)>0)).mean(0)
    cell["positive_conditions"]=(delta.mean(0)>0).sum(0)
    cell["negative_conditions"]=(delta.mean(0)<0).sum(0)
    cell["zero_conditions"]=(delta.mean(0)==0).sum(0)
    save("target_counts.csv",cell)
    by=[]
    for i,(d,o) in enumerate(CONDS):
        x=delta[:,i]
        m,lo,hi=bounds(x)
        by.append(pd.DataFrame(dict(root_id=TARGET.root_id,duration_ms=d,recipient=o,pairs=len(x),
               mean_delta=m,lo95=lo,hi95=hi,n_positive=(x>0).sum(0),n_zero=(x==0).sum(0),n_negative=(x<0).sum(0))))
    save("target_direction_by_condition.csv",pd.concat(by))
    # Tabulate input and output signs in exactly the same target and pair.
    tables=[]
    for group,mask in (("all",np.ones(96,bool)),("silent29",q),("other67",~q)):
        x,y=di[:,:,mask],delta[:,:,mask]
        for a in (-1,0,1):
            for b in (-1,0,1):
                tables.append(dict(group=group,input_sign=a,count_sign=b,cell_pairs=int(((np.sign(x)==a)&(np.sign(y)==b)).sum()),denominator=x.size))
    save("input_output_signs.csv",tables)
    return delta,ds,di


def packed_flags(z,key):
    codes=z[key].astype(np.int32)
    assert np.all(np.diff(codes)>0) and np.all((codes>=0)&(codes<2500*96))
    return np.bincount(codes,minlength=2500*96).reshape(2500,96).astype(bool)


def millis(mask):
    return np.where(mask.any(0),375+mask.argmax(0)*.1,np.nan)


def dense(delta,ds):
    blocks=np.arange(1,6145,384)
    archive=pd.read_csv(P92/"stage_3/dynamics_cell_pairs.csv.gz").set_index(["population","block","duration_ms","recipient","slot"]).sort_index()
    manifest=pd.read_csv(P89/"block_manifest.csv").set_index("block")
    with np.load(R/"pilot_49/source_reader.npz") as w:
        beta=w["raw_coef"]
    class_rows=[]; source_rows=[]; block_classes=[]
    for b in blocks:
        file=P89/"raw"/f"block_{b:04d}.npz"
        assert sha(file)==manifest.loc[b,"raw_sha256"]
        with np.load(file) as z:
            per_block=[]
            for i,(d,o) in enumerate(CONDS):
                get=lambda pop,s: packed_flags(z,f"{pop}_{d}_{o}_{s}")
                a,bsp=(get("target",s)[1250:] for s in "AB")
                na,nb=a.sum(0),bsp.sum(0)
                np.testing.assert_array_equal(na-nb,delta[b-1,i])
                changed=(a!=bsp).any(0)
                old=archive.loc[("target",b,d,o)].sort_index()
                np.testing.assert_array_equal(old.different_late_spike_times,changed)
                cats=np.select([(na==0)&(nb==0),(na==nb)&~changed,(na==nb)&changed],[0,1,2],default=3)
                np.testing.assert_array_equal(cats==3,na!=nb)
                per_block.append(np.bincount(cats,minlength=4)/96)
                class_rows.append(pd.DataFrame(dict(block=b,duration_ms=d,recipient=o,root_id=TARGET.root_id,
                                           count_A=na,count_B=nb,class_id=cats)))
                a,bsp=(get("source",s) for s in "AB")
                mismatch=a!=bsp
                gap=(a[1232:2482].sum(0)-bsp[1232:2482].sum(0))
                np.testing.assert_array_equal(gap,ds[b-1,i])
                c=archive.loc[("source",b,d,o)].sort_index().copy()
                np.testing.assert_allclose(millis(mismatch),c.first_unmatched_spike_ms,equal_nan=True)
                for lab,sp in (("A",a),("B",bsp)):
                    after=np.arange(2500)[:,None]>np.where(mismatch.any(0),mismatch.argmax(0),2500)
                    np.testing.assert_allclose(millis(after&sp),c[f"first_reset_{lab}_after_divergence_ms"],equal_nan=True)
                c["block"],c["duration_ms"],c["recipient"]=b,d,o
                c["root_id"]=SOURCE.root_id.to_numpy()
                c["different_arrival_times_late"]=mismatch[1232:2482].any(0)
                c["arrival_delta_late"]=gap
                c["source_score_contribution"]=gap*beta
                c["different_state_at_500ms"]=(~c.identical_initial_state)&(c.first_equal_state_ms.isna()|(c.first_equal_state_ms>500))
                source_rows.append(c.reset_index())
        block_classes.append(np.mean(per_block,axis=0))
    frame=pd.concat(class_rows)
    save("dense_target_pairs.csv.gz",frame)
    numbers=np.bincount(frame.class_id,minlength=4)
    assert numbers[2]==2977 and numbers[3]==9216-numbers[:3].sum() and numbers[0]>=2784 and numbers[3]<=3455
    save("dense_classes.csv",summary(["both_zero","positive_identical","equal_count_different_time","unequal_count"],block_classes).assign(n=numbers,cell_pairs=9216))
    save("source_reset_and_scores.csv.gz",pd.concat(source_rows))


if __name__=="__main__":
    delta,ds,di=count_archive(*features())
    dense(delta,ds)
