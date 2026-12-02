"""Independent raw-spike, decoder, permutation, and paired-statistics audits for Pilot 24."""
import argparse
from itertools import permutations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from flygwt import lif
import check_pilot_23 as oldcheck
import pilot_24_features as p

f,OUT = p.f,p.OUT


def replay():
    spec = f.old.read_json(OUT/"protocol.json")
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    zero = np.concatenate([groups[r] for r in spec["refractory_zero"]])
    _,net = f.p16.p9.read_model()
    keep = np.zeros(net.n,bool)
    keep[np.r_[pd.read_csv(p.parent.OUT/"sources.csv").model_index,
               pd.read_csv(p.parent.OUT/"readout_cells.csv").model_index,[groups[r].item() for r in f.p16.MOTORS]]] = True
    assert keep.sum()==spec["recorded_cells"]
    with np.load(p.raw_path(1)) as z:
        raw = dict(z)
    records = []
    for d,ref,t,n in p.parent.trials(raw):
        a,x = f.prior.get(raw,"drive_"+ref)
        sel = a<10*d
        trial = lif.simulate_with_input_spikes(net,f.PARAM,750+d,x[sel],a[sel]+2500,
            f.PARAM.w_syn*f.PARAM.f_poi,zero_refractory=zero)
        hit = keep[trial.neuron]
        assert np.array_equal(trial.step[hit]-2500,t) and np.array_equal(trial.neuron[hit],n)
        records.append(dict(duration_ms=d,reference=ref,exact=True,full_events=len(trial.step),retained_events=len(n)))
    pd.DataFrame(records).to_csv(OUT/"native_replay.csv",index=False)
    print("Six native replays matched",sum(r["retained_events"] for r in records),"events.",flush=True)


def measure(t,n,target,matrix):
    arrived = t+18
    valid = (arrived>=3750)&(arrived<5000)
    bin_id = np.searchsorted([4000,4250,4500,4750],arrived[valid],side="right")
    counts = sparse.csr_matrix((np.ones(valid.sum(),np.int32),(bin_id,n[valid])),shape=(5,matrix.shape[0]))
    received = (counts@matrix).toarray().reshape(5,5,96)
    cells = target[n[(t>=3750)&(t<5000)]]
    return received,np.bincount(cells[cells>=0],minlength=96)


def design(bins):
    kc = bins[:,0].astype(float)
    other = np.concatenate((bins[:,1]+bins[:,3],bins[:,2]+bins[:,4]),axis=1).astype(float)
    def unit(a):
        mass = np.abs(a).sum()
        return a/mass if mass else a
    return np.column_stack((unit(kc),unit(other)))


def check_drive(raw,b,groups):
    rand = np.random.default_rng(np.random.SeedSequence([p.SEED,b,1])).random((5000,33))
    steps,cols = np.where(rand[1250:]<.005)
    expected = np.column_stack((steps,cols))
    for ref in f.ODORS:
        t,n = f.prior.get(raw,"drive_"+ref)
        assert len(t)==2*len(steps)
        for side in f.p6.SIDES:
            cells = groups[ref+"_"+side]
            selected = np.isin(n,cells)
            order = cells.argsort()
            rank = order[np.searchsorted(cells[order],n[selected])]
            got = np.column_stack((t[selected],rank))
            assert np.array_equal(got[np.lexsort((got[:,1],got[:,0]))],expected)


def previous_result(target,matrix):
    parent = p.parent
    manifest = pd.read_csv(parent.OUT/"raw_manifest.csv").set_index("block")
    with np.load(parent.OUT/"weights.npz") as z:
        weights = dict(z)
    rows = []
    for block,entry in manifest.iterrows():
        path = parent.raw_path(23,block)
        assert f.sha(path)==entry.sha256
        with np.load(path) as z:
            raw = dict(z)
        for d,ref,t,n in parent.trials(raw):
            bins,_ = measure(t,n,target,matrix)
            full = design(bins.sum(axis=0,keepdims=True)).ravel()
            row = dict(block=block,duration_ms=d,ref=ref)
            for name,vec in (("offered_all",full),("offered_kc",full[:96])):
                score = (vec-weights[name+"_mean"])@weights[name+"_coef"]
                row[name] = 0 if not vec.any() or abs(score)<=1e-10 else int(np.sign(score))
            rows.append(row)
    values = {}
    table = pd.DataFrame(rows)
    for name in ("offered_all","offered_kc"):
        pairs = table.pivot(index=["block","duration_ms"],columns="ref",values=name)
        good = ((pairs.A==1)&(pairs.B==-1)).astype(int)
        rev = ((pairs.A==-1)&(pairs.B==1)).astype(int)
        values[name] = (good-rev).groupby(level="block").mean().to_numpy()/2
    delta = values["offered_all"]-values["offered_kc"]
    draws = np.random.default_rng(parent.BOOT_SEED).integers(parent.N,size=(10000,parent.N))
    ci = np.quantile(delta[draws].mean(axis=1),[.025,.975])
    result = pd.read_csv(parent.OUT/"primary_result.csv").iloc[0]
    assert np.allclose([delta.mean(),*ci],[result.gain,result.lo95,result.hi95],rtol=0,atol=1e-14)
    return float(delta.mean())


def verify():
    lock = f.old.read_json(OUT/"frozen_readers.json")
    spec = f.old.read_json(OUT/"protocol.json")
    assert spec["frozen_sha256"]==f.sha(OUT/"frozen_readers.json") and spec["plan_sha256"]==f.sha(OUT/"PLAN.md")
    assert lock["feature_code_sha256"]==f.sha(Path(p.__file__))
    for name,digest in lock["files"].items():
        assert f.sha(OUT/name)==digest
    for name,digest in spec["anatomy_files"].items():
        assert f.sha(p.parent.OUT/name)==digest
    target,matrix = oldcheck.matrix_from_release()
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    perms = np.array([a for a in permutations(range(5)) if a!=tuple(range(5))])
    with np.load(OUT/"permutation_scores.npz") as z:
        assert np.array_equal(z["orders"],perms+1)
        perm_scores,perm_calls = z["scores"],z["calls"]
    orders = pd.read_csv(OUT/"shuffle_orders.csv").set_index("block")
    for b in range(1,193):
        j = np.random.default_rng(np.random.SeedSequence([2026121803,b])).integers(119)
        assert np.array_equal(orders.loc[b].to_numpy(),perms[j]+1)
    with np.load(OUT/"weights.npz") as z, np.load(p.parent.OUT/"weights.npz") as parent_weights:
        w = dict(z)
        for name,old in (("total","offered_all"),("MBON","MBON")):
            assert all(np.array_equal(w[name+s],parent_weights[old+s]) for s in ("_coef","_mean"))
    training,records = [],[]
    err = 0.
    for hist in (True,False):
        prefix = "training_" if hist else ""
        manifest = pd.read_csv(OUT/(prefix+"raw_manifest.csv")).set_index(["pilot","block"])
        table = pd.read_csv(OUT/(prefix+"trials.csv"))
        with np.load(OUT/(prefix+"features.npz")) as z:
            archive,mbon = z["signed_counts"],z["MBON"]
        i = 0
        for (pilot,b),entry in manifest.iterrows():
            path = p.parent.raw_path(pilot,b) if hist else p.raw_path(b)
            assert path.stat().st_size==entry.bytes and f.sha(path)==entry.sha256
            with np.load(path) as z:
                raw = dict(z)
            if not hist:
                check_drive(raw,b,groups)
            for d,ref,t,n in p.parent.trials(raw,hist):
                bins,spikes = measure(t,n,target,matrix)
                assert np.array_equal(bins,archive[i]) and np.array_equal(spikes,mbon[i])
                row = table.iloc[i]
                assert (row.pilot,row.block,row.duration_ms,row.reference)==(pilot,b,d,ref)
                ordered = design(bins)
                if hist:
                    training.append(ordered.ravel())
                else:
                    order = orders.loc[b].to_numpy()-1
                    x = dict(total=design(bins.sum(axis=0,keepdims=True)).ravel(),ordered=ordered.ravel(),
                             shuffled=ordered[order].ravel(),MBON=spikes/max(1,spikes.sum()))
                    rec = dict(block=b,duration_ms=d,ref=ref)
                    for name,vec in x.items():
                        model = "ordered" if name=="shuffled" else name
                        coef = w[model+"_coef"]
                        score = vec@coef-w[model+"_mean"]@coef
                        err = max(err,float(abs(score-row[name+"_score"])))
                        call = 0 if not vec.any() or abs(score)<=1e-10 else int(np.sign(score))
                        assert ("B","tie","A")[call+1]==row[name+"_call"]
                        rec[name] = call
                    all_s = ordered[perms].reshape(119,-1)@w["ordered_coef"]-w["ordered_mean"]@w["ordered_coef"]
                    err = max(err,float(np.max(abs(all_s-perm_scores[i]))))
                    all_c = np.where((abs(all_s)<=1e-10) | (not ordered.any()),0,np.sign(all_s)).astype(np.int8)
                    assert np.array_equal(all_c,perm_calls[i])
                    rec["shuffle_mean"] = all_c
                    records.append(rec)
                i += 1
        assert i==len(table)==(384 if hist else 1152)
    X = np.stack(training)
    y = np.where(pd.read_csv(OUT/"training_trials.csv").reference=="A",1.,-1.)
    assert np.allclose(X.mean(axis=0),w["ordered_mean"],atol=1e-14,rtol=0)
    X -= X.mean(axis=0)
    # The normal-equation residual verifies the unique ridge solution without forming a 1440-square inverse.
    residual = float(np.abs(X.T@(X@w["ordered_coef"]-y)+w["ordered_coef"]).max())
    assert residual<1e-11 and err<1e-12
    effects = pd.read_csv(OUT/"paired_effects.csv")
    performance = pd.read_csv(OUT/"performance.csv").set_index(["scope","reader"])
    draws = np.random.default_rng(2026121802).integers(192,size=(10000,192))
    df = pd.DataFrame(records).set_index(["block","duration_ms","ref"]).sort_index()
    for scope,ds in [("all",f.DURATIONS),*[(str(d),[d]) for d in f.DURATIONS]]:
        views = {}
        for name in (*p.READERS,"shuffle_mean"):
            def gather(ref):
                return np.stack([np.stack(df.xs((d,ref),level=("duration_ms","ref"))[name].to_numpy()) for d in ds],axis=1).reshape(192,len(ds),-1)
            a,b = gather("A"),gather("B")
            good = ((a==1)&(b==-1)).mean(axis=2)
            rev = ((a==-1)&(b==1)).mean(axis=2)
            result = performance.loc[(scope,name)]
            assert np.allclose([good.sum(),rev.sum()],[result.correct,result.reverse],rtol=0,atol=1e-10)
            views[name] = np.stack(((good-rev).mean(axis=1)/2,good.mean(axis=1)))
        for row in effects[effects.scope==scope].itertuples():
            delta = views[row.reader]-views[row.baseline]
            lo,hi = np.quantile(delta[:,draws].mean(axis=2),[.025,.975],axis=1)
            assert np.allclose(np.stack([delta.mean(axis=1),lo,hi]),
                [[row.gain,row.raw_correct_gain],[row.lo95,row.raw_lo95],[row.hi95,row.raw_hi95]],rtol=0,atol=1e-13)
    native = pd.read_csv(OUT/"native_replay.csv")
    assert len(native)==6 and native.exact.all()
    primary = pd.read_csv(OUT/"primary_result.csv").iloc[0]
    assert bool(primary.gain_supported)==(primary.lo95>0)
    old_gain = previous_result(target,matrix)
    report = dict(edges_verified=matrix.nnz,training_presentations=384,new_presentations=len(records),
        independently_recounted_time_bins=5*(len(records)+384),parent_total_and_MBON_weights_exact=True,
        new_single_reader_scores=len(records)*4,all_permutation_scores=perm_scores.size,max_abs_score_error=err,
        ridge_normal_equation_residual=residual,all_raw_and_adjusted_paired_intervals_reproduced=True,
        all_192_orders_and_input_drives_verified=True,native_replays=len(native),native_events=int(native.retained_events.sum()),
        pilot23_raw_gain=old_gain,pilot23_interval_reproduced=True)
    (OUT/"verification.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("replay","verify"))
    if parser.parse_args().mode=="replay":
        replay()
    else:
        verify()
