"""Build per-target input channels and fit or apply the frozen nested odor readers."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from numba import njit
import run_pilot_23 as run

f,OUT = run.f,run.OUT
READERS = ("offered_kc","offered_all","accepted_kc","accepted_all","offered_without_targets","MBON")


def maps():
    edges = pd.read_csv(OUT/"edges.csv")
    roster = pd.read_csv(OUT/"readout_cells.csv")
    mb = roster.loc[roster.pool=="MBON","model_index"].to_numpy()
    n = f.old.read_json(OUT/"anatomy.json")["network_cells"]
    target = np.full(n,-1,np.int32)
    target[mb] = np.arange(len(mb))
    assert edges.pre.is_monotonic_increasing and len(mb)==96
    ptr = np.r_[0,np.bincount(edges.pre,minlength=n).cumsum()]
    return target,ptr,target[edges.post],edges.category.to_numpy(),edges.signed_synapses.to_numpy()


@njit(cache=True)
def observations(t,n,target,ptr,post,category,weight,left,right,delay,refractory):
    spikes = np.zeros(96,np.int32)
    blocked = np.zeros((right-left,96),np.bool_)
    offered = np.zeros((5,96),np.int64)
    accepted = np.zeros_like(offered)
    for i in range(np.searchsorted(t,left-refractory+1),np.searchsorted(t,right)):
        cell = target[n[i]]
        if cell>=0:
            step = t[i]
            blocked[max(0,step-left):min(right,step+refractory)-left,cell] = True
            if step>=left:
                spikes[cell] += 1
    for i in range(np.searchsorted(t,left-delay),np.searchsorted(t,right-delay)):
        arrival = t[i]+delay-left
        source = n[i]
        for edge in range(ptr[source],ptr[source+1]):
            c,j = category[edge],post[edge]
            offered[c,j] += weight[edge]
            if not blocked[arrival,j]:
                accepted[c,j] += weight[edge]
    return offered,accepted,spikes


def collect(training):
    setup = maps()
    spec = OUT/("training_protocol.json" if training else "protocol.json")
    stamp = f.sha(spec)
    rows,man,features = [],[],[]
    for pilot in (f.old.OLD if training else [23]):
        seed = f.old.OLD[pilot] if training else run.SEED
        for b in range(1,(96 if training else run.N)+1):
            path = run.raw_path(pilot,b)
            with np.load(path) as z:
                raw = dict(z)
            assert str(raw["stamp"])==stamp and raw["seed"].tolist()==[seed,b]
            item = dict(pilot=pilot,block=b,sha256=f.sha(path),bytes=path.stat().st_size)
            if training:
                item.update(matched_MBON_events=int(raw["matched_MBON_events"]),old_sha256=str(raw["old_sha256"]))
            man.append(item)
            for d,ref,t,n in run.trials(raw,historical=training):
                assert np.all(t[1:]>=t[:-1])
                o,a,s = observations(t,n,*setup,f.START,f.STOP,f.DELAY,f.REFRACTORY)
                features.append((o*f.PARAM.w_syn,a*f.PARAM.w_syn,s))
                rows.append(dict(pilot=pilot,block=b,duration_ms=d,reference=ref,probe="blank"))
    arrays = {name:np.stack(col) for name,col in zip(("offered","accepted","MBON"),zip(*features))}
    prefix = "training_" if training else ""
    np.savez_compressed(OUT/(prefix+"features.npz"),**arrays)
    pd.DataFrame(man).to_csv(OUT/(prefix+"raw_manifest.csv"),index=False)
    return pd.DataFrame(rows),arrays


def design(arrays):
    matrices = {"MBON":f.normalize(arrays["MBON"])}
    for kind in ("offered","accepted"):
        data = arrays[kind]
        kc = f.normalize(data[:,0])
        extra = (data[:,1:3]+data[:,3:5]).reshape(len(data),-1)
        matrices[kind+"_kc"] = kc
        matrices[kind+"_all"] = np.column_stack((kc,f.normalize(extra)))
        if kind=="offered":
            extra = data[:,1:3].reshape(len(data),-1)
            matrices["offered_without_targets"] = np.column_stack((kc,f.normalize(extra)))
    return matrices


def fit():
    lock = OUT/"frozen_readers.json"
    if lock.exists():
        spec = f.old.read_json(lock)
        assert spec["weights_sha256"]==f.sha(OUT/"weights.npz") and spec["analysis_code_sha256"]==f.sha(Path(__file__))
        return
    rows,arrays = collect(True)
    historical = pd.read_csv(f.OUT/"training_trials.csv")
    assert rows[list(historical)].equals(historical)
    with np.load(f.OUT/"training_features.npz") as original:
        for key,arr in (("attempted",arrays["offered"][:,0]),("input",arrays["accepted"][:,0]),("MBON",arrays["MBON"])):
            assert np.array_equal(original[key],arr)
    y = np.where(rows.reference=="A",1.,-1.)
    locked = {}
    inherited = dict(offered_kc="offered",accepted_kc="input",MBON="MBON")
    with np.load(run.prev.OUT/"weights.npz") as original:
        for name,x in design(arrays).items():
            mean = x.mean(axis=0)
            centered = x-mean
            coef = centered.T@np.linalg.solve(centered@centered.T+np.eye(len(x)),y)
            if name in inherited:
                key = inherited[name]
                assert np.allclose(mean,original[key+"_mean"],atol=1e-14,rtol=0)
                assert np.allclose(coef,original[key+"_coef"],atol=1e-12,rtol=0)
                mean,coef = original[key+"_mean"],original[key+"_coef"]
            locked[name+"_mean"],locked[name+"_coef"] = mean,coef
    rows.to_csv(OUT/"training_trials.csv",index=False)
    np.savez_compressed(OUT/"weights.npz",**locked)
    f.old.freeze(lock,dict(training_protocol_sha256=f.sha(OUT/"training_protocol.json"),
        plan_sha256=f.sha(OUT/"PLAN.md"),weights_sha256=f.sha(OUT/"weights.npz"),
        analysis_code_sha256=f.sha(Path(__file__)),parent_weight_sha256=f.sha(run.prev.OUT/"weights.npz"),
        files={name:f.sha(OUT/name) for name in ("training_features.npz","training_trials.csv","training_raw_manifest.csv")},
        readers=list(READERS),alpha=1,threshold=0,tie_tolerance=1e-10,training_presentations=len(rows),
        test_seed=run.SEED,bootstrap_seed=run.BOOT_SEED,bootstrap_draws=10000))
    print("Frozen on",len(rows),"historical presentations",flush=True)


def summarize(rows):
    all_pairs,performance,by_block,effects = [],[],[],[]
    keys = ["block","duration_ms"]
    for name in READERS:
        calls = rows.pivot(index=keys,columns="reference",values=name+"_call")
        scores = rows.pivot(index=keys,columns="reference",values=name+"_score")
        correct = (calls.A=="A")&(calls.B=="B")
        reverse = (calls.A=="B")&(calls.B=="A")
        tie = (calls.A=="tie")|(calls.B=="tie")
        same = (calls.A==calls.B)&~tie
        pairs = pd.DataFrame(dict(reader=name,correct=correct,reverse=reverse,same=same,ties=tie,
                             excess=(correct.astype(int)-reverse.astype(int))/2,score_diff=scores.A-scores.B))
        assert pairs[["correct","reverse","same","ties"]].sum(axis=1).eq(1).all()
        all_pairs.append(pairs.reset_index())
    pairs = pd.concat(all_pairs,ignore_index=True)
    pairs.to_csv(OUT/"pairs.csv",index=False)
    draws = np.random.default_rng(run.BOOT_SEED).integers(run.N,size=(10000,run.N))
    def ci(x):
        return np.quantile(np.asarray(x)[draws].mean(axis=1),[.025,.975])
    for scope,ds in [("all",f.DURATIONS),*[(str(d),[d]) for d in f.DURATIONS]]:
        sub = pairs[pairs.duration_ms.isin(ds)]
        blocks = sub.groupby(["block","reader"])[["correct","reverse","same","ties","excess"]].mean()
        by_block.append(blocks.assign(scope=scope).reset_index())
        for name in READERS:
            mat = blocks.xs(name,level="reader")
            assert len(mat)==run.N
            raw = sub[sub.reader==name]
            lo,hi = ci(mat.excess)
            performance.append(dict(scope=scope,reader=name,pairs=len(raw),blocks=len(mat),
                **raw[["correct","reverse","same","ties"]].sum().to_dict(),observed=mat.correct.mean(),
                null=(mat.correct+mat.reverse).mean()/2,excess=mat.excess.mean(),lo95=lo,hi95=hi))
        for name,base in (("offered_all","offered_kc"),("accepted_all","accepted_kc"),("offered_without_targets","offered_kc")):
            delta = blocks.xs(name,level="reader")-blocks.xs(base,level="reader")
            lo,hi = ci(delta.excess)
            raw_lo,raw_hi = ci(delta.correct)
            effects.append(dict(scope=scope,reader=name,baseline=base,blocks=len(delta),gain=delta.excess.mean(),lo95=lo,
                hi95=hi,raw_correct_gain=delta.correct.mean(),raw_lo95=raw_lo,raw_hi95=raw_hi))
    pd.DataFrame(performance).to_csv(OUT/"performance.csv",index=False)
    pd.concat(by_block,ignore_index=True).to_csv(OUT/"block_statistics.csv",index=False)
    effects = pd.DataFrame(effects)
    effects.to_csv(OUT/"paired_effects.csv",index=False)
    primary = effects.query("scope=='all' and reader=='offered_all'").copy()
    primary["increment_supported"] = primary.lo95>0
    primary.to_csv(OUT/"primary_result.csv",index=False)
    print(primary.to_string(index=False),flush=True)


def analyze():
    lock = f.old.read_json(OUT/"frozen_readers.json")
    assert lock["analysis_code_sha256"]==f.sha(Path(__file__)) and lock["weights_sha256"]==f.sha(OUT/"weights.npz")
    rows,arrays = collect(False)
    with np.load(OUT/"weights.npz") as w:
        for name,x in design(arrays).items():
            score = (x-w[name+"_mean"])@w[name+"_coef"]
            rows[name+"_score"] = score
            tie = (abs(score)<=lock["tie_tolerance"])|(~x.any(axis=1))
            rows[name+"_call"] = np.where(tie,"tie",np.where(score>0,"A","B"))
    rows["MBON_spikes"] = arrays["MBON"].sum(axis=1)
    for name in ("offered","accepted"):
        for i,category in enumerate(run.TYPES):
            rows[name+"_"+category+"_mV"] = arrays[name][:,i,:].sum(axis=1)
    rows.to_csv(OUT/"trials.csv",index=False)
    summarize(rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("fit","analyze"))
    if parser.parse_args().mode=="fit":
        fit()
    else:
        analyze()
