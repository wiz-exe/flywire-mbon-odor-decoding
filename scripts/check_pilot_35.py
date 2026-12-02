"""Independent edge-event sums, model replay and paired statistics for Pilot 35."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from numba import njit
from scipy import sparse
from flygwt import config
import check_pilot_34 as audit
from check_pilot_25 import presentations
from run_pilot_35 import OUT,N,BOOT,RECIPIENT,DONOR,LEFT,MID,RIGHT,DELAY,f,path,parent


@njit(cache=True)
def edge_sums(times,slots,ptr,post,weights):
    result=np.zeros((2,96),np.int64)
    for t,src in zip(times,slots):
        arrival=t+18
        if 3750<=arrival<6250:
            w=int(arrival>=5000)
            for e in range(ptr[src],ptr[src+1]):
                result[w,post[e]]+=weights[e]
    return result


def release_matrix():
    mb,target=[pd.read_csv(OUT/n).model_index.to_numpy() for n in ("mbons.csv","targets.csv")]
    raw=pd.read_parquet(config.data_dir()/"shiu/Connectivity_783.parquet",columns=[
        "Presynaptic_Index","Postsynaptic_Index","Excitatory x Connectivity"])
    raw.columns=["pre","post","signed"]
    e=raw[raw.pre.isin(mb)&raw.post.isin(target)].groupby(["pre","post"]).signed.sum()
    e=e[e!=0]
    saved=pd.read_csv(OUT/"mbon_to_targets.csv").set_index(["pre","post"]).sort_index()
    assert len(e)==1929 and e.index.equals(saved.index) and np.array_equal(e,saved.signed_synapses)
    net=sparse.csr_matrix((e.to_numpy(np.int64),(np.searchsorted(mb,e.index.get_level_values("pre")),
                          np.searchsorted(target,e.index.get_level_values("post")))),shape=(96,96))
    return mb,target,(net.indptr,net.indices,net.data)


def calls(x,params):
    center,coef=params
    norm=np.abs(x).sum(axis=-1)
    scores=x@coef/np.maximum(norm,1)-center@coef
    return np.where((norm==0)|(abs(scores)<=1e-10),0,np.sign(scores)).astype(np.int8)


def archive_reader(name,base=OUT):
    with np.load(base/name) as z:
        prefix="MBON_" if "MBON_coef" in z.files else ""
        return z[prefix+"mean"],z[prefix+"coef"]


def training():
    mb,target,edges=release_matrix()
    ident=pd.read_csv(parent.OUT/"training_identity.csv").set_index(["pilot","block"])
    rec=[]
    for row in parent.TRAIN.itertuples():
        source=parent.path(row.block,f"training_{row.pilot}")
        assert f.sha(source)==ident.loc[(row.pilot,row.block),"training_sha"]
        with np.load(source) as z:
            assert z["seed"].tolist()==[row.seed,row.block] and np.array_equal(z["targets"][:96],mb)
            for d,o,t,n in presentations(z):
                use=np.isin(n,mb)
                rec.append(edge_sums(t[use],np.searchsorted(mb,n[use]),*edges))
    x=np.asarray(rec)
    with np.load(OUT/"training_inputs.npz") as z:
        assert np.array_equal(x,z["signed_synapse_units"]) and np.array_equal(z["target_indices"],target)
    labels=pd.read_csv(OUT/"training_trials.csv").input_odor
    assert np.array_equal(labels,np.tile(["A","B"],2304))
    x=x.reshape(-1,96)
    x=x/np.maximum(1,abs(x).sum(axis=1,keepdims=True))
    center=x.mean(axis=0)
    A=np.vstack([(x-center)/np.sqrt(2),np.eye(96)])
    y=np.r_[np.repeat(np.where(labels=="A",1.,-1.),2)/np.sqrt(2),np.zeros(96)]
    coef=np.linalg.lstsq(A,y,rcond=None)[0]
    c,v=archive_reader("input_reader.npz")
    error=float(np.max(abs(coef-v)))
    assert np.allclose(center,c,atol=1e-13,rtol=0) and error<1e-11
    f.old.freeze(OUT/"training_check.json",dict(release_edges=len(edges[2]),training_presentations=len(rec),
                 signed_vectors=2*len(rec),all_units_exact=True,independent_ridge_error=error,
                 alternate_recordings="Pilot 34 full-network reproductions of Pilot 27/28"))


def prior():
    params=archive_reader("target_reader.npz",parent.OUT)
    est=np.zeros((parent.N,3,2,2,2),np.int8)
    for b in range(1,parent.N+1):
        with np.load(parent.path(b,"transfer")) as z:
            for j,d in enumerate(f.DURATIONS):
                for i,o in enumerate("AB"):
                    for k,s in enumerate((o,"BA"[i])):
                        ev=z[f"target_{d}_{o}_{s}"]
                        cut=np.searchsorted(ev,1250*96)
                        h=np.stack([np.bincount(a%96,minlength=96) for a in (ev[:cut],ev[cut:])])
                        est[b-1,j,:,i,k]=calls(h,params)
    obs=audit.simultaneous(audit.paired_values(est),parent.BOOT)
    prev=pd.read_csv(parent.OUT/"primary_result.csv")
    assert np.allclose(obs,prev[["adjusted_gain","adjusted_lo97_5","adjusted_hi97_5"]],rtol=0,atol=1e-13)
    f.old.freeze(OUT/"pilot34_raw_check.json",dict(blocks=parent.N,windows=["early","late"],
                 columns=["gain","lo97_5","hi97_5"],values=obs.tolist()))


def init_verify(edges):
    global EDGES,MB,PARAMETERS
    EDGES=edges
    audit.OUT,audit.path,audit.RECIPIENT,audit.DONOR=OUT,path,RECIPIENT,DONOR
    audit.init_check()
    MB=audit.MB
    PARAMETERS=[archive_reader(n) for n in ("input_reader.npz","mbon_reader.npz","target_reader.npz")]


def verify_block(b):
    target_calls,err=audit.validate_block(b)
    features,pred=[],[]
    with np.load(path(b,"recipient")) as raw,np.load(path(b,"own")) as own,np.load(path(b,"transfer")) as tr:
        for di,(d,o,t,n) in enumerate(presentations(raw)):
            pending=(t>=LEFT-DELAY)&(t<LEFT)&np.isin(n,MB)
            native=(t>=LEFT-DELAY)&(t<RIGHT)&np.isin(n,MB)
            natural=edge_sums(t[native],np.searchsorted(MB,n[native]),*EDGES)
            carry=edge_sums(t[pending],np.searchsorted(MB,n[pending]),*EDGES)
            for ci,s in enumerate((None,o,"B" if o=="A" else "A")):
                key=f"{d}_{o}" if s is None else f"{d}_{o}_{s}"
                arc=own if s is None else tr
                m,tg=arc["mbon_"+key],arc["target_"+key]
                signed=carry+edge_sums(LEFT+m//96,m%96,*EDGES)
                if s is None:
                    assert np.array_equal(natural,signed)
                controls=[]
                for sequence in (m,tg):
                    a,c=np.split(sequence,[np.searchsorted(sequence,1250*96)])
                    controls.append(np.stack([np.bincount(v%96,minlength=96) for v in (a,c)]))
                outputs=np.stack([calls(x,p) for x,p in zip((signed,*controls),PARAMETERS)],axis=1)
                if ci:
                    assert np.array_equal(outputs[:,2],target_calls[di//2,:,di%2,ci-1])
                pred.extend(outputs)
                features.extend(signed)
    return np.asarray(features),np.asarray(pred),err


def verify(workers):
    _,_,edges=release_matrix()
    with np.load(OUT/"responses.npz") as z:
        signed=z["signed_input"]
    trials=pd.read_csv(OUT/"trials.csv")
    names=["signed_input","mbon","target"]
    order=pd.MultiIndex.from_product([range(1,N+1),[125,250,375],list("AB"),
          ["recipient_own","donor_same","donor_opposite"],["early","late"]])
    keys=["block","duration_ms","input_odor","condition","test_window"]
    assert list(trials[keys].itertuples(index=False,name=None))==order.tolist()
    decoded=np.column_stack([trials[r+"_call"].map({"A":1,"B":-1,"tie":0}) for r in names])
    errors=np.zeros(2)
    with ProcessPoolExecutor(workers,initializer=init_verify,initargs=(edges,)) as pool:
        for i,(units,preds,err) in enumerate(pool.map(verify_block,range(1,N+1))):
            segment=slice(i*36,(i+1)*36)
            assert np.array_equal(units,signed[segment]) and np.array_equal(preds,decoded[segment])
            errors=np.maximum(errors,err)
            if (i+1)%256==0:
                print("Verified",i+1,N,flush=True)
    arr=decoded.reshape(N,3,2,3,2,3)
    pairs=pd.read_csv(OUT/"paired_differences.csv")
    for ri,r in enumerate(names):
        labels=arr[:,:,:,1:,:,ri].transpose(0,1,4,2,3)
        delta=audit.paired_values(labels)
        recorded=pairs[pairs.reader==r].sort_values(["block","duration_ms","test_window"])
        assert np.array_equal(delta.ravel(),recorded.adjusted)
        if ri==0:
            obs=audit.simultaneous(delta,BOOT)
            published=pd.read_csv(OUT/"primary_result.csv")
            assert np.allclose(published[["adjusted_gain","lo","hi"]],obs,rtol=0,atol=1e-13)
            assert bool((obs[:,1]>0).all())==f.old.read_json(OUT/"primary_decision.json")["both_windows_supported"]
    f.old.freeze(OUT/"verification.json",dict(blocks=N,edge_events_recounted=True,exact_feature_vectors=len(signed),
                 all_reader_calls_checked=len(signed)*3,paired_differences_checked=N*3*2*3,primary_intervals_reproduced=True,
                 independent_population_replays=N*6*3*2,odor_drives_reconstructed=N*2,max_state_errors_mV=errors.tolist()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["prior","training","verify"])
    cli.add_argument("--workers",type=int,default=8)
    args=cli.parse_args()
    if args.stage=="prior":
        prior()
    elif args.stage=="training":
        training()
    else:
        verify(args.workers)
