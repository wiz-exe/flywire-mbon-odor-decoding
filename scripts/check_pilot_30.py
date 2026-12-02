"""Independent training, historical, native, replay and block-statistic audits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from flygwt import lif
import check_pilot_29 as prior
from analyze_pilot_30 import READERS
from run_pilot_30 import OUT,N,BOOT,ROLES,CONDITIONS,path,f,p29

audit = prior.audit


def save(name,values):
    (OUT/name).write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")


def training():
    lock = f.old.read_json(OUT/"frozen_reader.json")
    for name,digest in lock["files"].items():
        assert f.sha(OUT/name)==digest
    spec = f.old.read_json(OUT/"protocol.json")
    assert f.sha(OUT/"frozen_reader.json")==spec["frozen_reader_sha256"]
    assert f.sha(OUT/"early_weights.npz")==f.sha(p29.OUT/"weights.npz")==spec["early_weights_sha256"]
    manifest = pd.read_csv(OUT/"training_manifest.csv")
    rows = pd.read_csv(OUT/"training_trials.csv")
    with np.load(OUT/"training_counts.npz") as z:
        counts,target = z["counts"],z["target_indices"]
    assert np.array_equal(target,pd.read_csv(OUT/"targets.csv").model_index)
    assert set(rows.pilot)=={27,28} and len(manifest)==768 and len(rows)==len(counts)==4608
    assert manifest.groupby("pilot").block.agg(list).tolist()==[list(range(1,385))]*2
    i = 0
    for entry in manifest.itertuples():
        role = "raw" if entry.pilot==27 else "recipient"
        base = OUT.parent/f"pilot_{entry.pilot}"
        src = base/role/f"block_{entry.block:03}.npz"
        assert f.sha(src)==entry.sha256 and src==OUT.parent/entry.source
        assert entry.protocol==f.sha(base/"protocol.json") and entry.seed not in ROLES.values()
        with np.load(src) as z:
            assert z["seed"].tolist()==[entry.seed,entry.block] and str(z["stamp"])==entry.protocol
            for d in (125,250,375):
                for odor in "AB":
                    row = rows.iloc[i]
                    assert (row.pilot,row.block,row.duration_ms,row.input_odor)==(entry.pilot,entry.block,d,odor)
                    # For every duration the primary window lies wholly in the native post-odor segment.
                    key = f"blank_{d}_{odor}_"
                    lo,hi = np.searchsorted(z[key+"t"],[5000-d*10,6250-d*10])
                    cells = z[key+"n"][lo:hi]
                    ids,nsp = np.unique(cells,return_counts=True)
                    hist = np.zeros(96,np.int64)
                    _,ti,si = np.intersect1d(target,ids,return_indices=True)
                    hist[ti] = nsp[si]
                    assert np.array_equal(counts[i],hist) and row.spikes==sum(hist)
                    i += 1
    assert i==4608
    x = counts/np.maximum(counts.sum(axis=1,keepdims=True),1)
    mean = x.mean(axis=0)
    y = np.where(rows.input_odor=="A",1.,-1.)
    # Independent augmented least-squares solution (does not use the normal equations).
    coef = np.linalg.lstsq(np.vstack((x-mean,np.eye(96))),np.r_[y,np.zeros(96)],rcond=None)[0]
    with np.load(OUT/"weights.npz") as z:
        err = float(np.max(abs(coef-z["MBON_coef"])))
        assert np.array_equal(target,z["target_indices"]) and np.array_equal(z["MBON_mean"],mean) and err<1e-12
    save("training_check.json",dict(blocks=len(manifest),natural_presentations=i,native_training_spikes=int(counts.sum()),
                                    exact_training_count_vectors=True,max_independent_coefficient_error=err,weights_sha256=spec["weights_sha256"]))


def historical():
    base = p29.OUT
    with np.load(base/"weights.npz") as z:
        mean,coef = z["MBON_mean"],z["MBON_coef"]
    target = pd.read_csv(base/"targets.csv").model_index.to_numpy()
    gains,matched = [],0
    for b in range(1,p29.N+1):
        calls = np.empty((3,2,2),np.int8)
        with np.load(p29.path(b)) as raw,np.load(p29.path(b,"own")) as own,np.load(p29.path(b,"transfer")) as donor:
            for di,d in enumerate((125,250,375)):
                for oi,odor in enumerate("AB"):
                    key = f"{d}_{odor}"
                    lt = raw["blank_"+key+"_t"]+10*d
                    ln = raw["blank_"+key+"_n"]
                    take = (lt>=5000)&(lt<6250)&np.isin(ln,target)
                    events = (lt[take]-3750)*96+np.searchsorted(target,ln[take])
                    saved = own["events_"+key]
                    assert np.array_equal(events,saved[(saved>=1250*96)&(saved<2500*96)])
                    matched += len(events)
                    for j,state in enumerate((odor,"BA"[oi])):
                        ev = donor["events_"+key+"_"+state]
                        ev = ev[(ev>=1250*96)&(ev<2500*96)]
                        s = np.bincount(ev%96,minlength=96)@coef/max(1,len(ev))-mean@coef
                        calls[di,oi,j] = 0 if not len(ev) or abs(s)<=1e-10 else np.sign(s)
        a,bb = calls[:,0],calls[:,1]
        adjust = (((a==1)&(bb==-1)).astype(int)-((a==-1)&(bb==1)))/2
        gains.append((adjust[:,0]-adjust[:,1]).mean())
    draws = np.random.default_rng(p29.BOOT).integers(p29.N,size=(10000,p29.N))
    obs = prior.old.interval(np.array(gains),draws)
    report = pd.read_csv(base/"primary_result.csv").iloc[0]
    assert np.allclose(obs,[report.adjusted_gain,report.adjusted_lo95,report.adjusted_hi95],atol=1e-13,rtol=0)
    save("pilot29_raw_check.json",dict(blocks=p29.N,native_late_spikes=matched,gain=obs[0],lo95=obs[1],hi95=obs[2]))


def continuous():
    prior.old.OUT,prior.old.path = OUT,path
    prior.old.continuous()


def setup_audit():
    global TARGET,ADJ,COEFFS,GROUPS,STAMP,GATE
    TARGET,released = audit.matrix_from_release()
    m = released.tocoo()
    ADJ = sparse.csr_matrix((m.data,(m.row,m.col%96)),shape=(m.shape[0],96))
    assert ADJ.nnz==released.nnz==79588
    assert np.array_equal(np.flatnonzero(TARGET>=0),pd.read_csv(OUT/"targets.csv").model_index)
    COEFFS = lif._coefficients(f.PARAM)
    GROUPS = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    STAMP,GATE = f.sha(OUT/"protocol.json"),f.sha(OUT/"identity_gate.json")


def block_values(entry):
    b = entry["block"]
    for k in (*ROLES,"own","transfer"):
        assert f.sha(path(b,k))==entry[k+"_sha"]
    states,inputs,natural,drives,checks = {},{},{},[],[]
    for role,seed in ROLES.items():
        with np.load(path(b,role)) as z:
            raw = dict(z)
        assert raw["seed"].tolist()==[seed,b] and str(raw["stamp"])==STAMP and entry[role+"_seed"]==seed
        audit.SEED = seed
        audit.verify_drives(raw,b,GROUPS)
        digest = sha256(raw["drive_A_t"])
        digest.update(raw["drive_A_n"])
        drives.append(digest.hexdigest())
        for d,odor,t,n in audit.presentations(raw):
            key = f"{d}_{odor}"
            if role=="donor":
                assert np.all(t<3750)
            arrivals = prior.dense_input(t,n,ADJ,6250 if role=="recipient" else 3750)
            _,v,g,r = audit.independent_trace(arrivals[:3750],np.full(96,-52.),np.zeros(96),np.zeros(96,np.int64),*COEFFS)
            dv,dg = float(np.max(abs(raw["v_"+key]-v))),float(np.max(abs(raw["g_"+key]-g)))
            assert max(dv,dg)<1e-9 and np.array_equal(raw["r_"+key],r)
            states[role,d,odor] = (v,g,r)
            checks.append(dict(block=b,role=role,duration_ms=d,input_odor=odor,max_voltage_error=dv,max_synaptic_error=dg))
            if role=="recipient":
                inputs[d,odor] = arrivals[3750:].copy()
                take = (t>=3750)&(t<6250)&(TARGET[n]>=0)
                natural[d,odor] = (t[take]-3750)*96+TARGET[n[take]]
    hists = []
    with np.load(path(b,"own")) as own,np.load(path(b,"transfer")) as cross:
        assert str(cross["gate"])==GATE and str(own["protocol"])==str(cross["protocol"])==STAMP
        for (d,odor),arrivals in inputs.items():
            key = f"{d}_{odor}"
            assert str(own["input_sha_"+key])==str(cross["input_sha_"+key])
            for j,cond in enumerate(CONDITIONS):
                state_odor = ("B" if odor=="A" else "A") if j==2 else odor
                from_role = "recipient" if j==0 else "donor"
                fired,*_ = audit.independent_trace(arrivals,*states[from_role,d,state_odor],*COEFFS)
                events = np.flatnonzero(fired)
                expected = own["events_"+key] if j==0 else cross["events_"+key+"_"+state_odor]
                assert np.array_equal(events,expected)
                if j==0:
                    assert np.array_equal(natural[d,odor],events)
                hists.append((b,d,odor,cond,state_odor,fired[1250:].sum(axis=0)))
    return drives,checks,hists


def verify(workers):
    manifest = pd.read_csv(OUT/"block_manifest.csv")
    assert manifest.block.tolist()==list(range(1,N+1))
    gate = f.old.read_json(OUT/"identity_gate.json")
    spec = f.old.read_json(OUT/"protocol.json")
    code = Path(__file__).parent
    for file,key in ((OUT/"PLAN.md","plan_sha256"),(OUT/"targets.csv","targets_sha256"),
                     (OUT/"frozen_reader.json","frozen_reader_sha256"),(OUT/"weights.npz","weights_sha256"),
                     (OUT/"early_weights.npz","early_weights_sha256"),(p29.OUT/"protocol.json","parent_protocol_sha256"),
                     (code/"run_pilot_30.py","runner_sha256"),(code/"run_pilot_29.py","parent_runner_sha256")):
        assert f.sha(file)==spec[key]
    assert gate["protocol"]==f.sha(OUT/"protocol.json") and gate["identity_sha"]==f.sha(OUT/"identity_check.csv")
    assert gate["replay_code"]==f.sha(code/"replay_pilot_29.py") and gate["kernel"]==f.sha(code/"replay_pilot_26.py")
    assert spec["transfer_steps"]==[3750] and spec["readout_windows_ms"]=={"late":[500,625]}
    for name in ("training_check.json","pilot29_raw_check.json","continuous_native_check.csv"):
        assert (OUT/name).exists()
    rows = pd.read_csv(OUT/"trials.csv").set_index(["block","duration_ms","input_odor","condition"])
    assert rows.index.is_unique and len(rows)==18*N
    with np.load(OUT/"responses.npz") as z:
        saved = dict(z)
    row_id = {key:i for i,key in enumerate(rows.index)}
    params = {}
    for name,filename in READERS.items():
        with np.load(OUT/filename) as z:
            params[name] = (z["MBON_coef"],z["MBON_mean"]@z["MBON_coef"])
    assert np.array_equal(saved["target_indices"],pd.read_csv(OUT/"targets.csv").model_index)
    drives,checks = set(),[]
    pred = np.zeros((N,3,2,3,2),np.int8)
    total,err = 0,0.
    with ProcessPoolExecutor(workers,initializer=setup_audit) as pool:
        for streams,audited,records in pool.map(block_values,manifest.to_dict("records"),chunksize=2):
            assert len(set(streams))==2 and drives.isdisjoint(streams)
            drives.update(streams)
            checks.extend(audited)
            for b,d,odor,cond,state,hist in records:
                k = b,d,odor,cond
                i = row_id[k]
                n = int(hist.sum())
                assert rows.at[k,"spikes"]==n and rows.at[k,"state_odor"]==state and np.array_equal(saved["counts"][i],hist)
                if cond=="recipient_own":
                    total += n
                for mi,(name,(coef,offset)) in enumerate(params.items()):
                    margin = hist@coef/max(n,1)-offset
                    err = max(err,abs(margin-rows.at[k,name+"_score"]),abs(margin-saved[name+"_scores"][i]))
                    call = 0 if not n or abs(margin)<=1e-10 else int(np.sign(margin))
                    assert call==saved[name+"_calls"][i] and rows.at[k,name+"_call"]==("B","tie","A")[call+1]
                    pred[b-1,(125,250,375).index(d),"AB".index(odor),CONDITIONS.index(cond),mi] = call
    assert total==gate["matched_spikes"]["late"] and err<1e-12 and len(drives)==2*N and len(checks)==12*N
    verify_statistics(pred)
    table = pd.DataFrame(checks)
    table.to_csv(OUT/"state_checks.csv",index=False)
    log = pd.read_csv(OUT/"continuous_native_check.csv")
    assert len(log)==12
    save("verification.json",dict(blocks=N,distinct_drives=len(drives),direct_edges=79588,independent_boundary_states=len(checks),
         max_voltage_error_mV=float(table.max_voltage_error.max()),max_synaptic_error_mV=float(table.max_synaptic_error.max()),
         exact_refractory_states=True,matched_native_spikes=gate["matched_spikes"],uninterrupted_250ms_spike_sequences=18*N,
         verified_late_scores=2*len(rows),max_score_error=float(err),paired_intervals_verified=True,continuous_native_events=int(log.matching_events.sum()),
         analysis_files={p.name:f.sha(p) for p in sorted(code.glob("*_pilot_30.py"))},
         result_files={name:f.sha(OUT/name) for name in ("primary_result.csv","paired_effects.csv","performance.csv","responses.npz","trials.csv")}))


def verify_statistics(pred):
    a,b = pred[:,:,0],pred[:,:,1]
    correct,reverse = (a==1)&(b==-1),(a==-1)&(b==1)
    values = dict(adjusted=(correct.astype(int)-reverse)/2,correct=correct.astype(int),correct_A=(a==1).astype(int),correct_B=(b==-1).astype(int))
    draws = np.random.default_rng(BOOT).integers(N,size=(10000,N))
    paired = pd.read_csv(OUT/"paired_differences.csv").set_index(["reader","block","duration_ms"]).sort_index()
    effects = pd.read_csv(OUT/"paired_effects.csv",dtype={"scope":str}).set_index(["reader","scope"])
    perf = pd.read_csv(OUT/"performance.csv",dtype={"scope":str}).set_index(["reader","scope","condition"])
    for k,v in values.items():
        gain = v[:,:,1]-v[:,:,2]
        for reader,delta in zip((*READERS,"late_minus_early_reader"),(gain[:,:,0],gain[:,:,1],gain[:,:,0]-gain[:,:,1])):
            assert np.array_equal(delta.ravel(),paired.loc[reader,k])
            for scope,cols in (("all",[0,1,2]),("125",[0]),("250",[1]),("375",[2])):
                row = effects.loc[reader,scope]
                obs = prior.old.interval(delta[:,cols].mean(axis=1),draws)
                assert np.allclose(obs,[row[k+"_"+s] for s in ("gain","lo95","hi95")],rtol=0,atol=1e-13)
    for i,reader in enumerate(READERS):
        for j,condition in enumerate(CONDITIONS):
            for scope,cols in (("all",[0,1,2]),("125",[0]),("250",[1]),("375",[2])):
                row = perf.loc[reader,scope,condition]
                assert row.correct==correct[:,cols,j,i].sum() and row.reverse==reverse[:,cols,j,i].sum()
                obs = prior.old.interval(values["adjusted"][:,cols,j,i].mean(axis=1),draws)
                assert np.allclose(obs,[row.adjusted,row.lo95,row.hi95],rtol=0,atol=1e-13)
    primary = pd.read_csv(OUT/"primary_result.csv").iloc[0]
    assert primary.reader=="late_trained" and primary.scope=="all" and bool(primary.gain_supported)==(primary.adjusted_lo95>0)
    for k in ("adjusted_gain","adjusted_lo95","adjusted_hi95"):
        assert np.isclose(primary[k],effects.at[("late_trained","all"),k],atol=1e-13,rtol=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("training","previous","continuous","verify"))
    cli.add_argument("--workers",type=int,default=5)
    args = cli.parse_args()
    if args.mode=="verify":
        verify(args.workers)
    else:
        {"training":training,"previous":historical,"continuous":continuous}[args.mode]()
