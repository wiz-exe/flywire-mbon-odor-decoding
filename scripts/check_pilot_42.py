"""Recount target emissions and source arrivals from archives, then verify paired results."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


RESULTS=Path(__file__).resolve().parents[1]/"results"
P40=RESULTS/"pilot_40"
P41=RESULTS/"pilot_41"
OUT=RESULTS/"pilot_42"
LEFT,MID,RIGHT,DELAY,WIDTH=3750,5000,6250,18,96
ARMS=("target_spikes","chemical")
WINDOWS=("early","late")
N=1536


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def digest_vectors(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype="<i4")).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(name,record):
    path=OUT/name
    if path.exists():
        assert read(path)==record, f"Conflicting audit {name}"
    else:
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
        tmp.replace(path)


def setup():
    global SOURCE,TARGET
    SOURCE,TARGET=(pd.read_csv(P41/name).model_index.to_numpy() for name in ("mbons.csv","targets.csv"))
    assert len(SOURCE)==len(TARGET)==WIDTH
    assert np.all(np.diff(SOURCE)>0) and np.all(np.diff(TARGET)>0)


def emissions(record,duration,odor):
    # The blank restarts its local clock. Only 375-ms stimuli also need pre-offset
    # reference spikes to recover arrivals already in flight at the transfer.
    offset=10*duration
    key=f"blank_{duration}_{odor}_"
    t=record[key+"t"].astype(np.int32)+offset
    n=record[key+"n"]
    use=(t>=LEFT-DELAY)&(t<RIGHT)
    t,n=t[use],n[use]
    if offset==LEFT:
        reference=record[f"ref_{odor}_t"]
        use=(reference>=LEFT-DELAY)&(reference<LEFT)
        t=np.r_[reference[use],t]
        n=np.r_[record[f"ref_{odor}_n"][use],n]
    return t,n


def cells(t,n,roster):
    take=np.isin(n,roster)
    return t[take],np.searchsorted(roster,n[take])


def histogram(t,idx):
    vectors=[]
    for lo,hi in ((LEFT,MID),(MID,RIGHT)):
        selected=idx[(t>=lo)&(t<hi)]
        vectors.append(np.bincount(selected,minlength=WIDTH))
    return vectors


def unpack(record,key):
    packed=record[key].astype(np.int64)
    assert np.all(np.diff(packed)>0) and np.all((packed>=0)&(packed<(RIGHT-LEFT)*WIDTH))
    t,idx=np.divmod(packed,WIDTH)
    return t+LEFT,idx


def hist_block(row):
    pilot,b,seed,expected=row
    path=P40/f"training_{pilot}"/f"block_{b:03}.npz"
    assert sha(path)==expected
    spikes=[]; source=[]
    with np.load(path) as record:
        assert record["seed"].tolist()==[seed,b]
        assert np.array_equal(record["targets"],np.r_[SOURCE,TARGET])
        drive=hashlib.sha256()
        for odor in "AB":
            for field in ("t","n"):
                drive.update(np.ascontiguousarray(record[f"drive_{odor}_{field}"]))
        for duration in (125,250,375):
            for odor in "AB":
                t,n=emissions(record,duration,odor)
                spikes.extend(histogram(*cells(t,n,TARGET)))
                st,idx=cells(t,n,SOURCE)
                source.extend(histogram(st+DELAY,idx))
    return spikes,source,drive.hexdigest()


def test_block(row):
    b,seed,raw_sha,own_sha,transfer_sha,donor_sha=row
    paths=[P41/role/f"block_{b:03}.npz" for role in ("recipient","own","transfer")]
    assert [sha(p) for p in paths]==[raw_sha,own_sha,transfer_sha]
    spikes=[]; source=[]
    with np.load(paths[0]) as raw,np.load(paths[1]) as own,np.load(paths[2]) as transfer:
        assert raw["seed"].tolist()==[seed,b] and np.array_equal(raw["targets"],np.r_[SOURCE,TARGET])
        assert str(own["recipient_sha"])==str(transfer["recipient_sha"])==raw_sha
        assert str(transfer["donor_sha"])==donor_sha
        for duration in (125,250,375):
            for oi,odor in enumerate("AB"):
                t,n=emissions(raw,duration,odor)
                native_target,units=cells(t,n,TARGET)
                keep=native_target>=LEFT
                codes=np.sort((native_target[keep]-LEFT)*WIDTH+units[keep])
                key=f"{duration}_{odor}"
                assert np.array_equal(own["target_"+key],codes)
                st,idx=cells(t,n,SOURCE)
                pre=st<LEFT
                for rec,cond in ((own,key),(transfer,key+"_"+odor),(transfer,key+"_"+"BA"[oi])):
                    spikes.extend(histogram(*unpack(rec,"target_"+cond)))
                    et,ei=unpack(rec,"mbon_"+cond)
                    source.extend(histogram(np.r_[st[pre],et]+DELAY,np.r_[idx[pre],ei]))
    return spikes,source


def raw(stage,workers):
    setup()
    training=stage=="training"
    if training:
        df=pd.read_csv(P40/"training_identity.csv")
        original=pd.read_csv(RESULTS/"pilot_33/training_manifest.csv")
        assert np.array_equal(original[["pilot","block","seed"]],df[["pilot","block","seed"]])
        assert np.array_equal(original.sha256,df.original_sha)
        columns=["pilot","block","seed","expanded_sha"]
    else:
        df=pd.read_csv(P41/"block_manifest.csv")
        assert df.block.tolist()==list(range(1,N+1))
        columns=["block","recipient_seed","recipient_sha","own_sha","transfer_sha","donor_sha"]
    rows=df[columns].itertuples(index=False,name=None)
    with ProcessPoolExecutor(workers,initializer=setup) as pool:
        data=list(pool.map(hist_block if training else test_block,rows,chunksize=6))
    x=np.concatenate([r[0] for r in data])
    s=np.concatenate([r[1] for r in data])
    with np.load(P41/"mbon_reader.npz") as reader:
        assert np.array_equal(SOURCE,reader["target_indices"])
        v=(s/np.maximum(1,s.sum(axis=1,keepdims=True))-reader["MBON_mean"])@reader["MBON_coef"]
    y=np.where((abs(v)>1e-10)&s.any(axis=1),np.sign(v),0)
    assert x.shape==s.shape==(9216 if training else 55296,WIDTH) and np.all(y!=0)
    report=dict(blocks=len(df),windows=len(x),target_counts_sha=digest_vectors(x),source_counts_sha=digest_vectors(s),
                source_calls_sha=digest_vectors(y),target_indices_sha=digest_vectors(TARGET))
    if training:
        known={r[2] for r in data}
        test=pd.read_csv(P41/"block_manifest.csv")
        assert len(known)==len(df) and known.isdisjoint(set(test.recipient_drive_sha)|set(test.donor_drive_sha))
        report.update(training_drives_disjoint_from_test=True)
    else:
        with np.load(P41/"signed_inputs.npz") as z:
            assert np.array_equal(s,z["aligned"])
        report.update(all_native_target_times_identical=True,aligned_source_vectors_exact=True)
    save(stage+"_raw_audit.json",report)
    print(f"Independently counted {stage} targets and sources in {len(x)} windows",flush=True)


def fit_check():
    from scipy.linalg import lstsq

    with np.load(OUT/"training_counts.npz") as counts:
        x=counts["target_counts"].astype(np.float64)
        y=counts["source_call"].reshape(-1)
    folds=pd.read_csv(OUT/"training_folds.csv")
    previous_folds=pd.read_csv(P41/"training_folds.csv")
    assert folds[["pilot","block","seed","fold"]].equals(previous_folds[["pilot","block","seed","fold"]])
    assert np.all(pd.crosstab(folds.pilot,folds.fold).to_numpy()==64)
    fold=np.repeat(folds.fold,12)
    grid=10.**np.arange(1,-6,-1)
    scores=np.empty((len(y),len(grid)))

    def solve(rows,penalty):
        selected=x[rows]
        labels=y[rows]
        avg=selected.mean(axis=0)
        scale=selected.std(axis=0)
        scale[scale==0]=1.
        design=np.column_stack(((selected-avg)/scale,np.ones(len(labels))))
        weight=np.where(labels==1,.5/(labels==1).sum(),.5/(labels==-1).sum())**.5
        augmented=np.vstack((design*weight[:,None],np.column_stack((np.eye(WIDTH)*np.sqrt(penalty),np.zeros(WIDTH)))))
        solution=lstsq(augmented,np.r_[labels*weight,np.zeros(WIDTH)],lapack_driver="gelsy")[0]
        slope=solution[:-1]/scale
        return slope,float(solution[-1]-avg@slope)

    for group in range(6):
        held=fold==group
        for col,penalty in enumerate(grid):
            slope,bias=solve(~held,penalty)
            scores[held,col]=x[held]@slope+bias
    with np.load(OUT/"training_scores.npz") as cv:
        assert np.array_equal(fold,cv["fold"]) and np.array_equal(grid,cv["penalties"])
        saved=cv["cv_scores"]
        np.testing.assert_allclose(scores,saved,rtol=2e-10,atol=2e-10)
    calls=np.where((abs(scores)>1e-10)&x.any(axis=1,keepdims=True),np.sign(scores),0)
    balanced=np.mean([(calls[y==label]==label).mean(axis=0) for label in (-1,1)],axis=0)
    best=int(np.argmax(balanced))
    table=pd.read_csv(OUT/"training_cv.csv")
    np.testing.assert_allclose(balanced,table.balanced,atol=1e-13,rtol=0)
    assert table.chosen.tolist()==(np.arange(len(grid))==best).tolist()
    slope,bias=solve(np.ones(len(x),bool),grid[best])
    with np.load(OUT/"target_reader.npz") as r:
        assert np.array_equal(r["target_indices"],TARGET)
        assert np.isclose(r["penalty"],grid[best],atol=0,rtol=1e-14)
        np.testing.assert_allclose(slope,r["coef"]/r["scale"],atol=2e-10,rtol=1e-10)
        np.testing.assert_allclose(bias,r["intercept"]-r["center"]@(r["coef"]/r["scale"]),atol=2e-10,rtol=0)
    return slope,bias,dict(held_out_scores=scores.size,max_held_out_score_error=float(abs(scores-saved).max()),
                            selected_penalty=float(grid[best]))


def bootstrap_check(source,readers):
    """Recompute grouped numerators and denominators using direct block index draws."""
    estimates=pd.read_csv(OUT/"agreement.csv").query("condition=='all' and metric=='balanced'").set_index(["reader","test_window"])
    switches=pd.read_csv(OUT/"donor_switch_rates.csv").query("metric=='tracked'").set_index(["reader","direction","test_window"])
    entries=pd.read_csv(OUT/"donor_switch_counts.csv").set_index(["reader","direction","test_window"])
    counts=np.empty((N,2,2,10),dtype=np.int16)
    for ri,(name,y) in enumerate(zip(ARMS,readers)):
        for wi,window in enumerate(WINDOWS):
            ref,pred=source[...,wi],y[...,wi]
            a,b=ref[:,:,:,1],ref[:,:,:,2]
            u,v=pred[:,:,:,1],pred[:,:,:,2]
            for j,mask in enumerate((ref==1,ref==-1,(ref==1)&(pred==1),(ref==-1)&(pred==-1))):
                counts[:,ri,wi,j]=mask.sum(axis=(1,2,3))
            for j,(group,use) in enumerate((("all",a!=b),("A_to_B",(a==1)&(b==-1)),("B_to_A",(a==-1)&(b==1)))):
                tracked=use&(u==a)&(v==b)
                counts[:,ri,wi,4+2*j]=use.sum(axis=(1,2))
                counts[:,ri,wi,5+2*j]=tracked.sum(axis=(1,2))
                row=entries.loc[name,group,window]
                assert (int(use.sum()),int(tracked.sum()))==(row.eligible,row.tracked)
                for key,mask in (("reverse",(u==b)&(v==a)),("both_A",(u==1)&(v==1)),
                                 ("both_B",(u==-1)&(v==-1)),("any_tie",(u==0)|(v==0))):
                    assert int((use&mask).sum())==row[key]

    def rates(values):
        v=values
        return np.stack((.5*(v[...,2]/v[...,0]+v[...,3]/v[...,1]),v[...,5]/v[...,4],
                         v[...,7]/v[...,6],v[...,9]/v[...,8]),axis=-1)

    rng=np.random.default_rng(2027010203)
    point=rates(counts.sum(axis=0))
    draws=np.concatenate([rates(counts[rng.integers(N,size=(25,N))].sum(axis=1)) for _ in range(400)])
    checked=0
    for i,name in enumerate((*ARMS,"target_spikes_minus_chemical")):
        evidence=point[i] if i<2 else point[0]-point[1]
        sample=draws[:,i] if i<2 else draws[:,0]-draws[:,1]
        for j,measure in enumerate(("balanced","all","A_to_B","B_to_A")):
            stats=estimates.loc[name] if j==0 else switches.xs((name,measure),level=(0,1))
            q=[.0125,.9875] if j==0 else [.025,.975]
            result=np.column_stack((evidence[:,j],np.quantile(sample[:,:,j],q,axis=0).T))
            np.testing.assert_allclose(result,stats.loc[list(WINDOWS),["estimate","lo","hi"]],rtol=0,atol=3e-13)
            checked+=len(WINDOWS)
    return checked


def verify():
    setup()
    roster=pd.read_csv(P41/"targets.csv")
    for part in ("training","test"):
        report=read(OUT/(part+"_raw_audit.json"))
        with np.load(OUT/(part+"_counts.npz")) as z:
            assert np.array_equal(z["target_indices"],roster.model_index)
            assert np.array_equal(z["target_root_ids"],roster.root_id)
            assert digest_vectors(z["target_counts"])==report["target_counts_sha"]
            assert digest_vectors(z["source_call"].reshape(-1))==report["source_calls_sha"]
    slope,bias,fit=fit_check()
    trials=pd.read_csv(OUT/"trials.csv.gz")
    prior=pd.read_csv(P41/"trials.csv.gz")
    keys=["block","duration_ms","input_odor","condition","test_window"]
    assert trials[keys].equals(prior[keys]) and len(trials)==N*36
    dims=(N,3,2,3,2)
    labels={"A":1,"B":-1,"tie":0}
    with np.load(OUT/"test_counts.npz") as z:
        x=z["target_counts"]
        y=z["source_call"].reshape(-1)
        score=x@slope+bias
        target=np.where((abs(score)>1e-10)&x.any(axis=1),np.sign(score),0)
        np.testing.assert_allclose(score,trials.target_spikes_score,atol=2e-10,rtol=2e-10)
    assert np.array_equal(y,prior.source_call.map(labels))
    assert np.array_equal(y,trials.source_call.map(labels))
    assert np.array_equal(target,trials.target_spikes_call.map(labels))
    p=read(P41/"protocol.json")
    assert sha(P41/"mixed_reader.npz")==p["learned_reader"]
    with np.load(P41/"mixed_reader.npz") as r,np.load(P41/"signed_inputs.npz") as z:
        features=z["all_signed"]
        coef=r["coef"]/r["scale"]
        scores=features@coef+(r["intercept"]-r["center"]@coef)
        chem=np.where((abs(scores)>1e-10)&features.any(axis=1),np.sign(scores),0)
    assert np.array_equal(chem,prior.learned_call.map(labels))
    assert np.array_equal(chem,trials.chemical_call.map(labels))
    np.testing.assert_allclose(scores,trials.chemical_score,atol=2e-10,rtol=2e-10)
    pairs=pd.read_csv(OUT/"donor_switch_pairs.csv.gz")
    orig=pd.read_csv(P41/"donor_switch_pairs.csv.gz")
    same=["block","duration_ms","input_odor","test_window","source_same","source_opposite","eligible"]
    assert pairs[same].equals(orig[same])
    y=y.reshape(dims)
    for name,v in (("source",y),("target_spikes",target.reshape(dims)),("chemical",chem.reshape(dims))):
        assert np.array_equal(pairs[name+"_same"].map(labels),v[:,:,:,1,:].reshape(-1))
        assert np.array_equal(pairs[name+"_opposite"].map(labels),v[:,:,:,2,:].reshape(-1))
    checked=bootstrap_check(y,[target.reshape(dims),chem.reshape(dims)])
    table=pd.read_csv(OUT/"primary_result.csv").set_index("test_window")
    decision=read(OUT/"decision.json")
    assert bool((table.loc[list(WINDOWS),"lo"]>.5).all())==decision["both_windows_above_half"]
    diagnostics=pd.read_csv(OUT/"switch_diagnostics.csv").set_index(["test_window","direction"])
    silence=pd.read_csv(OUT/"target_silence.csv").set_index(["test_window","condition"])
    pop=x.reshape(dims+(WIDTH,))
    calls=target.reshape(dims)
    chemical=chem.reshape(dims)
    for j,window in enumerate(WINDOWS):
        a,b=y[:,:,:,1,j],y[:,:,:,2,j]
        equal=np.all(pop[:,:,:,1,j]==pop[:,:,:,2,j],axis=-1)
        matched=(calls[:,:,:,1,j]==a)&(calls[:,:,:,2,j]==b)
        control=(chemical[:,:,:,1,j]==a)&(chemical[:,:,:,2,j]==b)
        for name,mask in (("all",a!=b),("A_to_B",(a==1)&(b==-1)),("B_to_A",(a==-1)&(b==1))):
            row=diagnostics.loc[window,name]
            assert (mask&equal).sum()==row.identical and not (mask&equal&matched).any()
            for label,category in (("both_tracked",matched&control),("target_only",matched&~control),
                                   ("chemical_only",~matched&control),("neither",~matched&~control)):
                assert (mask&category).sum()==row[label]
        for i,name in enumerate(("recipient_own","donor_same","donor_opposite","all")):
            use=slice(None) if i==3 else slice(i,i+1)
            silent=~pop[:,:,:,use,j,:].any(axis=-1)
            has_call=calls[:,:,:,use,j]!=0
            row=silence.loc[window,name]
            assert not np.any(silent&has_call)
            assert (silent.sum(),(~silent&~has_call).sum(),has_call.sum())==(row.silent,row.nonsilent_tie,row.decisions)
    save("verification.json",dict(training_raw=sha(OUT/"training_raw_audit.json"),test_raw=sha(OUT/"test_raw_audit.json"),
            code=sha(Path(__file__)),training_windows=9216,test_windows=55296,identical_native_target_presentations=N*6,
            source_and_two_reader_calls_checked=N*36*3,paired_source_switch_rows_reproduced=N*12,
            primary_tracking_and_difference_intervals_reproduced=checked,all_directional_counts_exact=True,
            silence_and_joint_tracking_counts_exact=True,all_fold_and_fit_checks=True,decision=sha(OUT/"decision.json"),**fit))
    print("Raw features, all grouped fits, calls, paired directions and intervals independently reproduced",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("training","test","verify"))
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.stage=="verify":
        verify()
    else:
        raw(args.stage,args.workers)
