"""Independent audit of all incoming edges, cell-time inputs, scores, and within-block inference."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from flygwt import config,lif
import run_pilot_23 as run
import analyze_pilot_23 as analysis

f,OUT = run.f,run.OUT


def replay():
    spec = f.old.read_json(OUT/"protocol.json")
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    zero = np.concatenate([groups[r] for r in spec["refractory_zero"]])
    _,network = f.p16.p9.read_model()
    roster = pd.read_csv(OUT/"readout_cells.csv")
    keep = np.zeros(network.n,bool)
    keep[np.r_[pd.read_csv(OUT/"sources.csv").model_index,roster.model_index,
               [groups[r].item() for r in f.p16.MOTORS]]] = True
    assert keep.sum()==spec["recorded_cells"]
    with np.load(run.raw_path(23,1)) as z:
        raw = dict(z)
    records = []
    for d,ref,t,n in run.trials(raw):
        a,x = f.prior.get(raw,"drive_"+ref)
        use = a<d*10
        result = lif.simulate_with_input_spikes(network,f.PARAM,750+d,x[use],a[use]+2500,
            f.PARAM.w_syn*f.PARAM.f_poi,zero_refractory=zero)
        use = keep[result.neuron]
        assert np.array_equal(result.step[use]-2500,t) and np.array_equal(result.neuron[use],n)
        records.append(dict(duration_ms=d,reference=ref,exact=True,full_events=len(result.step),retained_events=len(n)))
    pd.DataFrame(records).to_csv(OUT/"native_replay.csv",index=False)
    print("Exact native replays",len(records),sum(x["retained_events"] for x in records),flush=True)


def matrix_from_release():
    roster = pd.read_csv(OUT/"readout_cells.csv")
    mb = roster[roster.pool=="MBON"].model_index.to_numpy()
    kc = roster[roster.pool=="KC"].model_index.to_numpy()
    n = f.old.read_json(OUT/"anatomy.json")["network_cells"]
    target = np.full(n,-1,np.int32)
    target[mb] = np.arange(96)
    cols = ["Presynaptic_Index","Postsynaptic_Index","Excitatory x Connectivity"]
    original = pd.read_parquet(config.data_dir()/"shiu"/"Connectivity_783.parquet",columns=cols)
    pre,post,val = [original[col].to_numpy(dtype=np.int64) for col in cols]
    use = target[post]>=0
    data = pd.DataFrame(dict(pre=pre[use],post=post[use],syn=val[use])).groupby(["pre","post"]).syn.sum()
    data = data[data!=0]
    saved = pd.read_csv(OUT/"edges.csv").set_index(["pre","post"]).sort_index()
    assert data.index.equals(saved.index) and np.array_equal(data,saved.signed_synapses)
    pre,post = [data.index.get_level_values(k).to_numpy() for k in ("pre","post")]
    cat = np.where(np.isin(pre,kc),0,np.where(np.isin(pre,mb),3,1)+(data.to_numpy()<0))
    assert np.array_equal(cat,saved.category)
    return target,sparse.csr_matrix((data.to_numpy(),(pre,cat*96+target[post])),shape=(n,480))


def independent(t,n,target,matrix):
    left,right = 3750,5000
    src = (t>=left-18)&(t<right-18)
    train = sparse.csr_matrix((np.ones(src.sum(),np.int32),(t[src]+18-left,n[src])),shape=(right-left,matrix.shape[0]))
    delivered = (train@matrix).toarray().reshape(right-left,5,96)
    offered = delivered.sum(axis=0)*.275
    dest = target[n]
    active = (dest>=0)&(t>=left)&(t<right)
    spikes = np.bincount(dest[active],minlength=96)
    gated = (dest>=0)&(t>left-22)&(t<right)
    for step,cell in zip(t[gated],dest[gated]):
        delivered[max(0,step-left):min(right,step+22)-left,:,cell] = 0
    return offered,delivered.sum(axis=0)*.275,spikes


def scaled(vec):
    mass = np.abs(vec).sum()
    return vec/mass if mass else vec.astype(float)


def designs(one):
    offered,accepted,mbon = one
    result = dict(MBON=scaled(mbon))
    for name,mat in (("offered",offered),("accepted",accepted)):
        kc = scaled(mat[0])
        other = scaled(np.r_[mat[1]+mat[3],mat[2]+mat[4]])
        result[name+"_kc"] = kc
        result[name+"_all"] = np.r_[kc,other]
        if name=="offered":
            result["offered_without_targets"] = np.r_[kc,scaled(np.r_[mat[1],mat[2]])]
    return result


def check_new_drive(raw,block,groups):
    ranks = np.random.default_rng(np.random.SeedSequence([run.SEED,block,1])).random((5000,33))[1250:]<.005
    expected = np.column_stack(np.where(ranks))
    for ref in f.ODORS:
        t,n = f.prior.get(raw,"drive_"+ref)
        assert len(t)==2*len(expected)
        for side in f.p6.SIDES:
            cells = groups[ref+"_"+side]
            hit = np.isin(n,cells)
            sorted_ids = np.argsort(cells)
            ix = sorted_ids[np.searchsorted(cells[sorted_ids],n[hit])]
            got = np.column_stack((t[hit],ix))
            assert np.array_equal(got[np.lexsort((got[:,1],got[:,0]))],expected)


def parent_recount(target):
    manifest = pd.read_csv(run.prev.OUT/"raw_manifest.csv").set_index("block")
    with np.load(run.prev.OUT/"weights.npz") as z:
        mean,coef = z["MBON_mean"],z["MBON_coef"]
    decisions = []
    for b in manifest.index:
        path = run.prev.raw_path(b)
        assert f.sha(path)==manifest.at[b,"sha256"]
        with np.load(path) as z:
            for d in f.DURATIONS:
                pair = []
                for ref in f.ODORS:
                    t,n = f.prior.get(z,f"blank_{d}_{ref}")
                    cells = target[n[(t>=3750-d*10)&(t<5000-d*10)]]
                    counts = np.bincount(cells[cells>=0],minlength=96)
                    score = (scaled(counts)-mean)@coef
                    pair.append(0 if not counts.any() or abs(score)<=1e-10 else int(np.sign(score)))
                decisions.append(int(pair==[1,-1])-int(pair==[-1,1]))
    previous = pd.read_csv(run.prev.OUT/"primary_result.csv").iloc[0]
    assert decisions.count(1)==previous.correct and decisions.count(-1)==previous.reverse
    return decisions.count(1),decisions.count(-1)


def verify():
    spec = f.old.read_json(OUT/"protocol.json")
    lock = f.old.read_json(OUT/"frozen_readers.json")
    assert spec["frozen_sha256"]==f.sha(OUT/"frozen_readers.json") and lock["weights_sha256"]==f.sha(OUT/"weights.npz")
    assert lock["plan_sha256"]==f.sha(OUT/"PLAN.md") and lock["analysis_code_sha256"]==f.sha(Path(analysis.__file__))
    for file,digest in {**spec["files"],**lock["files"]}.items():
        assert f.sha(OUT/file)==digest
    target,matrix = matrix_from_release()
    with np.load(OUT/"weights.npz") as z:
        weights = dict(z)
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    rows,training = [],{name:[] for name in analysis.READERS}
    max_err = 0.
    old = pd.read_csv(f.OUT/"training_manifest.csv").set_index(["pilot","block"])
    hist_spikes = 0
    for historical in (True,False):
        prefix = "training_" if historical else ""
        with np.load(OUT/(prefix+"features.npz")) as z:
            archive = dict(z)
        table = pd.read_csv(OUT/(prefix+"trials.csv"))
        manifest = pd.read_csv(OUT/(prefix+"raw_manifest.csv")).set_index(["pilot","block"])
        i = 0
        for (pilot,block),record in manifest.iterrows():
            path = run.raw_path(pilot,block)
            assert path.stat().st_size==record.bytes and f.sha(path)==record.sha256
            with np.load(path) as z:
                raw = dict(z)
            if historical:
                assert str(raw["old_sha256"])==old.at[(pilot,block),"sha256"] and int(raw["matched_MBON_events"])==record.matched_MBON_events
                hist_spikes += int(record.matched_MBON_events)
            else:
                check_new_drive(raw,block,groups)
            for d,ref,t,n in run.trials(raw,historical):
                data = independent(t,n,target,matrix)
                assert all(np.array_equal(vec,archive[name][i]) for vec,name in zip(data,("offered","accepted","MBON")))
                row = table.iloc[i]
                assert (row.pilot,row.block,row.duration_ms,row.reference)==(pilot,block,d,ref)
                calls = dict(block=block,duration_ms=d,ref=ref)
                for name,x in designs(data).items():
                    if historical:
                        training[name].append(x)
                        continue
                    coef,mean = weights[name+"_coef"],weights[name+"_mean"]
                    score = x@coef-mean@coef
                    max_err = max(max_err,float(abs(score-row[name+"_score"])))
                    call = "tie" if not x.any() or abs(score)<=1e-10 else "A" if score>0 else "B"
                    assert call==row[name+"_call"]
                    calls[name] = call
                if not historical:
                    rows.append(calls)
                i += 1
        assert i==len(table)==(384 if historical else 1152)
    labels = np.where(pd.read_csv(OUT/"training_trials.csv").reference=="A",1.,-1.)
    fit_err = 0.
    for name,values in training.items():
        X = np.array(values)
        mean = X.mean(axis=0)
        X -= mean
        beta = np.linalg.solve(X.T@X+np.eye(X.shape[1]),X.T@labels)
        fit_err = max(fit_err,np.max(abs(beta-weights[name+"_coef"])))
        assert np.allclose(mean,weights[name+"_mean"],rtol=0,atol=1e-14)
    assert fit_err<1e-11 and max_err<1e-12
    calls = pd.DataFrame(rows)
    draws = np.random.default_rng(run.BOOT_SEED).integers(run.N,size=(10000,run.N))
    perf = pd.read_csv(OUT/"performance.csv").set_index(["scope","reader"])
    by,raw_by = {},{}
    for name in analysis.READERS:
        wide = calls.pivot(index=["block","duration_ms"],columns="ref",values=name)
        good = ((wide.A=="A")&(wide.B=="B")).astype(int)
        rev = ((wide.A=="B")&(wide.B=="A")).astype(int)
        for scope,ds in [("all",f.DURATIONS),*[(str(d),[d]) for d in f.DURATIONS]]:
            use = good.index.get_level_values("duration_ms").isin(ds)
            result = perf.loc[(scope,name)]
            assert (good[use].sum(),rev[use].sum())==(result.correct,result.reverse)
            by[scope,name] = (good[use]-rev[use]).groupby(level=0).mean().to_numpy()/2
            raw_by[scope,name] = good[use].groupby(level=0).mean().to_numpy()
    gains = pd.read_csv(OUT/"paired_effects.csv")
    for row in gains.itertuples():
        for lookup,est in ((by,[row.gain,row.lo95,row.hi95]),(raw_by,[row.raw_correct_gain,row.raw_lo95,row.raw_hi95])):
            delta = lookup[row.scope,row.reader]-lookup[row.scope,row.baseline]
            lo,hi = np.quantile(delta[draws].mean(axis=1),[.025,.975])
            assert np.allclose([delta.mean(),lo,hi],est,rtol=0,atol=1e-14)
    primary = pd.read_csv(OUT/"primary_result.csv").iloc[0]
    assert bool(primary.increment_supported)==(primary.lo95>0)
    native = pd.read_csv(OUT/"native_replay.csv")
    assert len(native)==6 and native.exact.all()
    parent_good,parent_rev = parent_recount(target)
    audit = dict(v783_edges=matrix.nnz,historical_presentations=len(labels),historical_MBON_events_matched=hist_spikes,
        validation_presentations=len(rows),independent_vectors_per_presentation=3,independent_reader_scores=len(rows)*len(analysis.READERS),
        max_abs_score_error=max_err,max_abs_primal_fit_error=float(fit_err),all_duration_paired_intervals_reproduced=True,
        native_continuous_replays=len(native),native_events=int(native.retained_events.sum()),all_new_block_drives_verified=True,
        parent_MBON_correct=parent_good,parent_MBON_reverse=parent_rev)
    (OUT/"verification.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    print(audit,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("replay","verify"))
    if parser.parse_args().mode=="replay":
        replay()
    else:
        verify()
