"""Freeze a temporal decoder and measure the same MBON afferents at two resolutions."""
from itertools import permutations
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
import run_pilot_23 as parent
import analyze_pilot_23 as prior_analysis

f,OUT = parent.f,parent.OUT.parent/"pilot_24"
N,SEED,BOOT,SHUFFLE = 192,2026121801,2026121802,2026121803
ORDERS = np.array(list(permutations(range(5)))[1:],dtype=np.int32)
READERS = ("total","ordered","shuffled","MBON")


def raw_path(b):
    return OUT/"raw"/f"block_{b:03}.npz"


@njit(cache=True)
def measure(t,n,target,ptr,post,category,weight,left,right,delay):
    bins = np.zeros((5,5,96),np.int64)
    spikes = np.zeros(96,np.int32)
    for i in range(np.searchsorted(t,left-delay),np.searchsorted(t,right-delay)):
        k = (t[i]+delay-left)//250
        src = n[i]
        for e in range(ptr[src],ptr[src+1]):
            bins[k,category[e],post[e]] += weight[e]
    for i in range(np.searchsorted(t,left),np.searchsorted(t,right)):
        cell = target[n[i]]
        if cell>=0:
            spikes[cell] += 1
    return bins,spikes


def collect(training):
    mp = prior_analysis.maps()
    rows,manifest,inputs,spikes = [],[],[],[]
    spec = parent.OUT/"training_protocol.json" if training else OUT/"protocol.json"
    stamp = f.sha(spec)
    if training:
        original = pd.read_csv(parent.OUT/"training_raw_manifest.csv").set_index(["pilot","block"])
    for pilot in (f.old.OLD if training else [24]):
        for b in range(1,(96 if training else N)+1):
            path = parent.raw_path(pilot,b) if training else raw_path(b)
            digest = f.sha(path)
            if training:
                assert original.at[(pilot,b),"sha256"]==digest
            with np.load(path) as z:
                raw = dict(z)
            assert str(raw["stamp"])==stamp and raw["seed"].tolist()==[f.old.OLD[pilot] if training else SEED,b]
            manifest.append(dict(pilot=pilot,block=b,bytes=path.stat().st_size,sha256=digest))
            for d,ref,t,n in parent.trials(raw,training):
                assert np.all(t[1:]>=t[:-1])
                x,s = measure(t,n,*mp,f.START,f.STOP,f.DELAY)
                inputs.append(x)
                spikes.append(s)
                rows.append(dict(pilot=pilot,block=b,duration_ms=d,reference=ref,probe="blank"))
    prefix = "training_" if training else ""
    x,s = np.stack(inputs),np.stack(spikes)
    np.savez_compressed(OUT/(prefix+"features.npz"),signed_counts=x,MBON=s)
    pd.DataFrame(manifest).to_csv(OUT/(prefix+"raw_manifest.csv"),index=False)
    return pd.DataFrame(rows),x,s


def normalized_bins(bins):
    """Return samples × slots × 288, with each group normalized over all slots."""
    physical = bins*f.PARAM.w_syn
    kc = physical[:,:,0]
    extra = (physical[:,:,1:3]+physical[:,:,3:5]).reshape(*kc.shape[:2],192)
    parts = []
    for x in (kc,extra):
        denominator = np.abs(x).sum(axis=(1,2),keepdims=True)
        parts.append(x/np.where(denominator>0,denominator,1.))
    return np.concatenate(parts,axis=2)


def fit():
    saved = OUT/"frozen_readers.json"
    if saved.exists():
        lock = f.old.read_json(saved)
        assert lock["feature_code_sha256"]==f.sha(Path(__file__)) and lock["plan_sha256"]==f.sha(OUT/"PLAN.md")
        for name,digest in lock["files"].items():
            assert f.sha(OUT/name)==digest
        return
    prior = f.old.read_json(parent.OUT/"frozen_readers.json")
    assert f.sha(parent.OUT/"weights.npz")==prior["weights_sha256"]
    for name,digest in prior["files"].items():
        assert f.sha(parent.OUT/name)==digest
    assert f.sha(Path(prior_analysis.__file__))==prior["analysis_code_sha256"]
    assert f.sha(parent.OUT/"training_protocol.json")==prior["training_protocol_sha256"]
    rows,x,s = collect(True)
    assert rows.equals(pd.read_csv(parent.OUT/"training_trials.csv")) and len(rows)==384
    with np.load(parent.OUT/"training_features.npz") as z:
        assert np.array_equal(x.sum(axis=1)*f.PARAM.w_syn,z["offered"]) and np.array_equal(s,z["MBON"])
    X = normalized_bins(x).reshape(len(rows),-1)
    y = np.where(rows.reference=="A",1.,-1.)
    mean = X.mean(axis=0)
    X -= mean
    coef = X.T@np.linalg.solve(X@X.T+np.eye(len(X)),y)
    assert np.max(np.abs(X.T@(X@coef-y)+coef))<1e-9
    weights = dict(ordered_mean=mean,ordered_coef=coef)
    with np.load(parent.OUT/"weights.npz") as z:
        for new,old in (("total","offered_all"),("MBON","MBON")):
            for suffix in ("_coef","_mean"):
                weights[new+suffix] = z[old+suffix]
    np.savez_compressed(OUT/"weights.npz",**weights)
    rows.to_csv(OUT/"training_trials.csv",index=False)
    choices = [np.random.default_rng(np.random.SeedSequence([SHUFFLE,b])).integers(len(ORDERS)) for b in range(1,N+1)]
    table = pd.DataFrame(ORDERS[choices]+1,columns=[f"slot_{i}" for i in range(1,6)])
    table.insert(0,"block",np.arange(1,N+1))
    table.to_csv(OUT/"shuffle_orders.csv",index=False)
    names = ["weights.npz","shuffle_orders.csv","training_trials.csv","training_features.npz","training_raw_manifest.csv"]
    f.old.freeze(saved,dict(files={name:f.sha(OUT/name) for name in names},plan_sha256=f.sha(OUT/"PLAN.md"),
        feature_code_sha256=f.sha(Path(__file__)),parent_frozen_sha256=f.sha(parent.OUT/"frozen_readers.json"),
        parent_protocol_sha256=f.sha(parent.OUT/"protocol.json"),historical_protocol_sha256=prior["training_protocol_sha256"],
        parent_weight_sha256=prior["weights_sha256"],seed=SEED,shuffle_seed=SHUFFLE,bootstrap_seed=BOOT,blocks=N,
        bootstrap_draws=10000,training_presentations=len(rows),ridge_alpha=1,threshold=0,tie_tolerance=1e-10,
        slots_ms=[375,400,425,450,475,500],channel_order=["KC","non_KC_positive","non_KC_negative"]))
    print("Frozen on",len(rows),"historical trials; matched 125 ms totals and MBON counts.",flush=True)


if __name__=="__main__":
    fit()
