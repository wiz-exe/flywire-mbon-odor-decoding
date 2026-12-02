"""Independent checks of release anatomy, the preceding pilot and two-stage replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy import sparse
from flygwt import config, lif
from check_pilot_26 import independent_trace, presentations
from check_pilot_31 import reader_params,classify
from fit_pilot_34 import codes
from run_pilot_34 import OUT,N,BOOT,RECIPIENT,DONOR,TRAIN,LEFT,MID,RIGHT,f,path,previous


def paired_values(calls):
    # The final two axes hold recipient odor A/B and donor condition same/opposite.
    a,b=calls[...,0,:],calls[...,1,:]
    adj=(((a==1)&(b==-1)).astype(int)-((a==-1)&(b==1)).astype(int))/2
    return adj[...,0]-adj[...,1]


def simultaneous(effects,seed):
    block=effects.mean(axis=1)
    rng=np.random.default_rng(seed)
    samples=[]
    for _ in range(100):
        draw=rng.integers(len(block),size=(100,len(block)))
        samples.append(block[draw].mean(axis=1))
    lo,hi=np.percentile(np.vstack(samples),[1.25,98.75],axis=0)
    return np.column_stack([block.mean(axis=0),lo,hi])


def prior_result():
    base=previous.OUT
    co,offset=reader_params(base,["pooled_weights.npz"])
    mb=pd.read_csv(base/"targets.csv").model_index.to_numpy()
    calls=np.empty((previous.N,3,2,2,2),np.int8)
    spikes=np.zeros(2,dtype=np.int64)
    for b in range(1,previous.N+1):
        with np.load(previous.path(b)) as raw,np.load(previous.path(b,"own")) as own,np.load(previous.path(b,"transfer")) as trans:
            for di,d in enumerate(f.DURATIONS):
                for oi,odor in enumerate("AB"):
                    key=f"{d}_{odor}"
                    expected=codes(raw["blank_"+key+"_t"]+d*10,raw["blank_"+key+"_n"],mb)
                    assert np.array_equal(expected,own["events_"+key])
                    cut=np.searchsorted(expected,1250*96)
                    spikes+=[cut,len(expected)-cut]
                    for c,source in enumerate((odor,"BA"[oi])):
                        ev=trans["events_"+key+"_"+source]
                        for w,part in enumerate(np.split(ev,np.searchsorted(ev,[1250*96]))):
                            calls[b-1,di,w,oi,c]=classify(np.bincount(part%96,minlength=96),co,offset)[1].item()
    summary=simultaneous(paired_values(calls),previous.BOOT)
    recorded=pd.read_csv(base/"primary_result.csv").set_index("test_window").loc[["early","late"]]
    assert np.allclose(recorded[["adjusted_gain","adjusted_lo97_5","adjusted_hi97_5"]],summary,atol=1e-13,rtol=0)
    f.old.freeze(OUT/"pilot33_raw_check.json",dict(blocks=previous.N,native_spikes=spikes.tolist(),
                 windows=["early","late"],columns=["gain","lo97_5","hi97_5"],values=summary.tolist()))
    print("Pilot 33 raw results matched",flush=True)


def release():
    raw=pd.read_parquet(config.data_dir()/"shiu/Connectivity_783.parquet",columns=[
        "Presynaptic_Index","Postsynaptic_Index","Excitatory x Connectivity"])
    raw.columns=["pre","post","signed"]
    mb,target=[pd.read_csv(OUT/name).model_index.to_numpy() for name in ("mbons.csv","targets.csv")]
    eligible=raw[raw.pre.isin(mb)&~raw.post.isin(mb)].groupby(["pre","post"]).signed.sum()
    rank=eligible[eligible!=0].abs().groupby("post").sum()
    saved=pd.read_csv(OUT/"candidate_ranking.csv")
    assert rank.index.equals(pd.Index(saved.model_index.sort_values(),name="post")) and np.array_equal(rank.loc[saved.model_index],saved.absolute_synapses)
    assert np.array_equal(saved.sort_values(["absolute_synapses","root_id"],ascending=[False,True]).root_id,saved.root_id)
    assert np.array_equal(np.sort(saved.iloc[:96].model_index),target)
    frames=[(mb,previous.p29.anatomy/"edges.csv"),(target,OUT/"target_inputs.csv.gz")]
    for roster,file in frames:
        syn=raw[raw.post.isin(roster)].groupby(["pre","post"]).signed.sum()
        syn=syn[syn!=0]
        old=pd.read_csv(file).set_index(["pre","post"]).sort_index()
        assert syn.index.equals(old.index) and np.array_equal(syn,old.signed_synapses)
    f.old.freeze(OUT/"release_check.json",dict(candidates=len(saved),all_ranks_exact=True,mbon_input_edges=79588,
                  target_input_edges=len(old),source="Connectivity_783.parquet",file_sha256=f.sha(config.data_dir()/"shiu/Connectivity_783.parquet")))


def training():
    target=pd.read_csv(OUT/"targets.csv").model_index.to_numpy()
    sources=pd.read_csv(previous.p29.anatomy/"sources.csv").model_index
    readouts=pd.read_csv(previous.p29.anatomy/"readout_cells.csv").model_index
    groups=f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    motors=[groups[r].item() for r in f.p16.MOTORS]
    shared=np.intersect1d(target,np.r_[sources,readouts,motors])
    with np.load(OUT/"training_counts.npz") as z:
        archived=z["counts"]
    histograms=[]
    labels=[]
    historical_spikes=0
    for row in TRAIN.itertuples():
        with np.load(path(row.block,f"training_{row.pilot}")) as rec,np.load(OUT.parent/row.source) as old:
            for d in f.DURATIONS:
                for o in "AB":
                    key=f"blank_{d}_{o}_"
                    t,n=rec[key+"t"]+d*10,rec[key+"n"]
                    a=codes(t,n,shared)
                    b=codes(old[key+"t"]+d*10,old[key+"n"],shared)
                    assert np.array_equal(a,b)
                    historical_spikes+=len(a)
                    take=(t>=LEFT)&(t<RIGHT)&np.isin(n,target)
                    h=np.zeros((2,96),np.int64)
                    np.add.at(h,((t[take]>=MID).astype(int),np.searchsorted(target,n[take])),1)
                    histograms.append(h)
                    labels.append(1 if o=="A" else -1)
    x=np.asarray(histograms)
    assert np.array_equal(x,archived)
    x=x/np.maximum(1,x.sum(axis=2,keepdims=True))
    design=x.reshape(-1,96)
    mean=design.mean(axis=0)
    design=design-mean
    # Augmented least squares gives an independent solution to the weighted ridge equations.
    coef=np.linalg.lstsq(np.vstack([design/np.sqrt(2),np.eye(96)]),
                         np.r_[np.repeat(labels,2)/np.sqrt(2),np.zeros(96)],rcond=None)[0]
    with np.load(OUT/"target_reader.npz") as z:
        err=float(np.max(abs(coef-z["coef"])))
        assert err<1e-11 and np.allclose(mean,z["mean"],rtol=0,atol=1e-12)
    f.old.freeze(OUT/"training_check.json",dict(overlapping_archived_targets=len(shared),archived_target_spikes_matched=historical_spikes,
                 presentations=len(labels),windows_per_presentation=2,all_training_counts_match=True,max_coefficient_error=err))


def drive_history():
    rows=[]
    for pilot in range(26,34):
        base=OUT.parent/f"pilot_{pilot}"
        for role in ("raw","recipient","donor"):
            for file in sorted((base/role).glob("block_*.npz")):
                h=sha256()
                with np.load(file) as z:
                    for o in "AB":
                        for k in ("t","n"):
                            h.update(np.ascontiguousarray(z[f"drive_{o}_{k}"]))
                    seed,b=z["seed"]
                rows.append(dict(pilot=pilot,role=role,seed=seed,block=b,drive_sha=h.hexdigest()))
    history=pd.DataFrame(rows)
    assert set(history.pilot)==set(range(26,34))
    history.to_csv(OUT/"historical_drives.csv",index=False)


def init_check():
    global MB,TARGET,NET_MB,NET_TARGET,READER,GROUPS
    GROUPS=f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    MB,TARGET=[pd.read_csv(OUT/name).model_index.to_numpy() for name in ("mbons.csv","targets.csv")]
    size=f.old.read_json(previous.p29.anatomy/"anatomy.json")["network_cells"]
    def matrix(file,targets):
        e=pd.read_csv(file)
        return sparse.csr_matrix((e.signed_synapses.astype(np.int32),(e.pre,np.searchsorted(targets,e.post))),shape=(size,96))
    NET_MB=matrix(previous.p29.anatomy/"edges.csv",MB)
    NET_TARGET=matrix(OUT/"target_inputs.csv.gz",TARGET)
    with np.load(OUT/"target_reader.npz") as z:
        READER=(z["coef"][:,None],np.array([z["coef"]@z["mean"]]))


def arrivals(t,n,adj,start=LEFT):
    a=t+18
    use=(a>=start)&(a<RIGHT)
    train=sparse.coo_matrix((np.ones(use.sum(),np.int32),(a[use]-start,n[use])),shape=(RIGHT-start,adj.shape[0])).tocsr()
    return (train@adj).toarray()


def validate_block(b):
    with np.load(path(b,"recipient")) as z:
        raw=dict(z)
    with np.load(path(b,"donor")) as z:
        donor=dict(z)
    calls=np.empty((3,2,2,2),np.int8)
    err=np.zeros(2)
    for seed,record in ((RECIPIENT,raw),(DONOR,donor)):
        rng=np.random.default_rng(np.random.SeedSequence([seed,b,1]))
        times,ranks=np.nonzero(rng.random((5000,33))[1250:]<.005)
        for odor in "AB":
            tn,nn=record["drive_"+odor+"_t"],record["drive_"+odor+"_n"]
            assert len(tn)==len(times)*2
            for side in f.p6.SIDES:
                ids=GROUPS[odor+"_"+side]
                use=np.isin(nn,ids)
                assert np.array_equal(np.sort(tn[use].astype(np.int64)*200000+nn[use]),np.sort(times*200000+ids[ranks]))
    initial=(np.full(96,-52.),np.zeros(96),np.zeros(96,np.int64))
    coef=lif._coefficients(f.PARAM)
    for d,odor,t,n in presentations(donor):
        key=f"{d}_{odor}"
        _,v,g,r=independent_trace(arrivals(t,n,NET_MB,0)[:LEFT]*f.PARAM.w_syn,*initial,*coef)
        err=np.maximum(err,[abs(v-donor["v_"+key][:96]).max(),abs(g-donor["g_"+key][:96]).max()])
        assert np.array_equal(r,donor["r_"+key][:96]) and np.max(err)<1e-9
    with np.load(path(b,"own")) as own,np.load(path(b,"transfer")) as trans:
        for d,odor,t,n in presentations(raw):
            key=f"{d}_{odor}"
            di,oi=list(f.DURATIONS).index(d),"AB".index(odor)
            rec=[raw[k+"_"+key] for k in "vgr"]
            from_mb=np.isin(n,MB)
            fixed=(t<LEFT)|~from_mb
            base=arrivals(t[fixed],n[fixed],NET_TARGET)
            natural=arrivals(t,n,NET_MB,0)*f.PARAM.w_syn
            for j,offered in enumerate((natural[:LEFT],arrivals(t,n,NET_TARGET,0)[:LEFT]*f.PARAM.w_syn)):
                _,v,g,r=independent_trace(offered,*initial,*coef)
                s=slice(j*96,(j+1)*96)
                err=np.maximum(err,[abs(v-rec[0][s]).max(),abs(g-rec[1][s]).max()])
                assert np.array_equal(r,rec[2][s]) and np.max(err)<1e-9
            for c,source in enumerate((None,odor,"BA"[oi])):
                state=rec if source is None else [donor[k+f"_{d}_{source}"] for k in "vgr"]
                label=key if source is None else key+"_"+source
                archive=own if source is None else trans
                spikes=independent_trace(natural[LEFT:],*(x[:96] for x in state),*coef)[0]
                emitted=np.flatnonzero(spikes)
                assert np.array_equal(emitted,archive["mbon_"+label])
                inp=base+arrivals(LEFT+emitted//96,MB[emitted%96],NET_TARGET)
                fired=independent_trace(inp*f.PARAM.w_syn,*(x[96:] for x in rec),*coef)[0]
                assert np.array_equal(np.flatnonzero(fired),archive["target_"+label])
                if source is not None:
                    for w,part in enumerate(np.split(fired,[MID-LEFT])):
                        calls[di,w,oi,c-1]=classify(part.sum(axis=0),*READER)[1].item()
    return calls,err


def verify(workers):
    manifest=pd.read_csv(OUT/"block_manifest.csv")
    current=manifest[["recipient_drive_sha","donor_drive_sha"]].to_numpy().ravel()
    old=pd.read_csv(OUT/"historical_drives.csv")
    assert len(set(current))==2*N and not set(current).intersection(old.drive_sha)
    calls,errors=[],[]
    with ProcessPoolExecutor(workers,initializer=init_check) as pool:
        for b,(pred,err) in enumerate(pool.map(validate_block,range(1,N+1)),1):
            calls.append(pred)
            errors.append(err)
            if b%256==0:
                print("Independent verification",b,N,flush=True)
    delta=paired_values(np.array(calls))
    obs=simultaneous(delta,BOOT)
    saved=pd.read_csv(OUT/"primary_result.csv")
    assert np.allclose(saved[["adjusted_gain","adjusted_lo97_5","adjusted_hi97_5"]],obs,rtol=0,atol=1e-13)
    pairs=pd.read_csv(OUT/"paired_differences.csv").query("reader=='pooled'").sort_values(["block","duration_ms","test_window"])
    assert np.array_equal(pairs.adjusted,delta.ravel())
    decision=f.old.read_json(OUT/"primary_decision.json")
    assert decision["both_windows_supported"]==bool((obs[:,1]>0).all())
    f.old.freeze(OUT/"verification.json",dict(blocks=N,recipient_states_checked=N*6*2,donor_mbon_states_checked=N*6,
                 drive_streams_reconstructed=2*N,historical_drives_checked=len(old),reused_historical_drives=0,
                 independent_population_replays=N*6*3*2,simultaneous_intervals_reproduced=True,
                 all_target_pair_differences_reproduced=True,max_state_errors_mV=np.max(errors,axis=0).tolist()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prior","release","training","drives","verify"])
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    if args.stage=="prior":
        prior_result()
    elif args.stage=="release":
        release()
    elif args.stage=="training":
        training()
    elif args.stage=="drives":
        drive_history()
    else:
        verify(args.workers)
