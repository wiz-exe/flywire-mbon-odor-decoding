"""Compare physical-bin order, permuted order and the same input totals in paired trials."""
import numpy as np
import pandas as pd
import pilot_24_features as p

OUT = p.OUT
CONTRASTS = (("ordered","total"),("ordered","shuffled"),("ordered","shuffle_mean"),("shuffled","total"))


def decisions(scores,silent,tolerance):
    return np.where(silent|(abs(scores)<=tolerance),0,np.sign(scores)).astype(np.int8)


def categories(a,b):
    return dict(correct=(a==1)&(b==-1),reverse=(a==-1)&(b==1),same=(a==b)&(a!=0),ties=(a==0)|(b==0))


def score():
    f = p.f
    lock = f.old.read_json(OUT/"frozen_readers.json")
    assert f.sha(OUT/"weights.npz")==lock["files"]["weights.npz"] and f.sha(OUT/"shuffle_orders.csv")==lock["files"]["shuffle_orders.csv"]
    rows,bins,spikes = p.collect(False)
    assert len(rows)==p.N*6
    with np.load(OUT/"weights.npz") as z:
        weights = dict(z)
    order = pd.read_csv(OUT/"shuffle_orders.csv").set_index("block").loc[rows.block].to_numpy()-1
    ordered = p.normalized_bins(bins)
    shuffled = ordered[np.arange(len(rows))[:,None],order]
    total = p.normalized_bins(bins.sum(axis=1,keepdims=True)).reshape(len(rows),-1)
    values = dict(total=total,ordered=ordered.reshape(len(rows),-1),shuffled=shuffled.reshape(len(rows),-1),
                  MBON=f.normalize(spikes))
    labels = np.array(["B","tie","A"])
    for name,x in values.items():
        model = "ordered" if name=="shuffled" else name
        scores = (x-weights[model+"_mean"])@weights[model+"_coef"]
        calls = decisions(scores,~x.any(axis=1),lock["tie_tolerance"])
        rows[name+"_score"] = scores
        rows[name+"_call"] = labels[calls+1]
    rows["MBON_spikes"] = spikes.sum(axis=1)
    rows.to_csv(OUT/"trials.csv",index=False)
    # Each stored trial/permutation score applies the single frozen temporal reader.
    coef = weights["ordered_coef"].reshape(5,-1)
    terms = np.einsum("nic,jc->nij",ordered,coef)
    intercept = weights["ordered_mean"]@weights["ordered_coef"]
    all_scores = np.stack([terms[:,perm,np.arange(5)].sum(axis=1)-intercept for perm in p.ORDERS],axis=1)
    all_calls = decisions(all_scores,~values["ordered"].any(axis=1)[:,None],lock["tie_tolerance"])
    ix = {tuple(perm):i for i,perm in enumerate(p.ORDERS)}
    selected = np.array([ix[tuple(perm)] for perm in order])
    assert np.allclose(all_scores[np.arange(len(rows)),selected],rows.shuffled_score,rtol=0,atol=1e-14)
    assert np.array_equal(labels[all_calls[np.arange(len(rows)),selected]+1],rows.shuffled_call)
    np.savez_compressed(OUT/"permutation_scores.npz",orders=p.ORDERS+1,scores=all_scores,calls=all_calls)
    return rows,all_calls


def paired(rows,all_calls):
    out = []
    keys = ["block","duration_ms"]
    codes = {"A":1,"B":-1,"tie":0}
    for reader in p.READERS:
        pair = rows.pivot(index=keys,columns="reference",values=reader+"_call")
        flags = categories(pair.A.map(codes),pair.B.map(codes))
        out.append(pd.DataFrame(flags).assign(reader=reader).reset_index())
    a = rows[rows.reference=="A"].set_index(keys)
    b = rows[rows.reference=="B"].set_index(keys)
    assert a.index.equals(b.index)
    flags = categories(all_calls[rows.reference=="A"],all_calls[rows.reference=="B"])
    means = pd.DataFrame({k:v.mean(axis=1) for k,v in flags.items()},index=a.index)
    out.append(means.assign(reader="shuffle_mean").reset_index())
    data = pd.concat(out,ignore_index=True)
    assert np.allclose(data[["correct","reverse","same","ties"]].sum(axis=1),1)
    data["excess"] = (data.correct-data.reverse)/2
    data.to_csv(OUT/"pairs.csv",index=False)
    return data


def summarize(pairs):
    draws = np.random.default_rng(p.BOOT).integers(p.N,size=(10000,p.N))
    def interval(x):
        return np.quantile(np.asarray(x)[draws].mean(axis=1),[.025,.975])
    blocks,rates,effects = [],[],[]
    for scope,ds in [("all",p.f.DURATIONS),*[(str(d),[d]) for d in p.f.DURATIONS]]:
        use = pairs[pairs.duration_ms.isin(ds)]
        table = use.groupby(["block","reader"])[["correct","reverse","same","ties","excess"]].mean()
        blocks.append(table.assign(scope=scope).reset_index())
        for reader in (*p.READERS,"shuffle_mean"):
            x = table.xs(reader,level="reader")
            assert np.array_equal(x.index,np.arange(1,p.N+1))
            counts = use[use.reader==reader][["correct","reverse","same","ties"]].sum()
            lo,hi = interval(x.excess)
            rates.append(dict(scope=scope,reader=reader,blocks=p.N,pairs=p.N*len(ds),**counts.to_dict(),
                observed=x.correct.mean(),null=(x.correct+x.reverse).mean()/2,excess=x.excess.mean(),lo95=lo,hi95=hi))
        for reader,base in CONTRASTS:
            delta = table.xs(reader,level="reader")-table.xs(base,level="reader")
            lo,hi = interval(delta.excess)
            raw_lo,raw_hi = interval(delta.correct)
            effects.append(dict(scope=scope,reader=reader,baseline=base,blocks=p.N,gain=delta.excess.mean(),
                lo95=lo,hi95=hi,raw_correct_gain=delta.correct.mean(),raw_lo95=raw_lo,raw_hi95=raw_hi))
    pd.concat(blocks,ignore_index=True).to_csv(OUT/"block_statistics.csv",index=False)
    pd.DataFrame(rates).to_csv(OUT/"performance.csv",index=False)
    results = pd.DataFrame(effects)
    results.to_csv(OUT/"paired_effects.csv",index=False)
    main = results.query("scope=='all' and reader=='ordered' and baseline=='total'").copy()
    main["gain_supported"] = main.lo95>0
    main.to_csv(OUT/"primary_result.csv",index=False)
    print(main.to_string(index=False),flush=True)


if __name__=="__main__":
    summarize(paired(*score()))
