"""Audit both readout windows against a continuous independent integration from rest."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from flygwt import lif
import check_pilot_28 as old
from run_pilot_29 import (OUT,N,BOOT,ROLES,WINDOWS,CONDITIONS,LEFT,MID,RIGHT,
                          f,native,path,previous)

audit = old.audit


def previous_result():
    base = previous.OUT
    with np.load(base/"weights.npz") as z:
        center,coef = z["MBON_mean"],z["MBON_coef"]
    targets = pd.read_csv(base/"targets.csv").model_index.to_numpy()
    gain,matched = [],0
    for b in range(1,previous.N+1):
        with np.load(previous.path(b)) as z:
            raw = dict(z)
        calls = []
        with np.load(previous.path(b,"own")) as own,np.load(previous.path(b,"transfer")) as transferred:
            for d,odor,t,n in audit.presentations(raw):
                key = f"{d}_{odor}"
                take = (t>=3750)&(t<5000)&np.isin(n,targets)
                actual = (t[take]-3750)*96+np.searchsorted(targets,n[take])
                assert np.array_equal(actual,own["events_"+key])
                matched += len(actual)
                by_donor = []
                for donor in (odor, "B" if odor=="A" else "A"):
                    events = transferred["events_"+key+"_"+donor]
                    total = len(events)
                    score = np.bincount(events%96,minlength=96)@coef/max(1,total)-center@coef
                    by_donor.append(0 if not total or abs(score)<=1e-10 else int(np.sign(score)))
                calls.append(by_donor)
        a,bb = np.array(calls).reshape(3,2,2).transpose(1,0,2)
        adj = (((a==1)&(bb==-1)).astype(int)-((a==-1)&(bb==1)))/2
        gain.append((adj[:,0]-adj[:,1]).mean())
    draws = np.random.default_rng(previous.BOOT).integers(previous.N,size=(10000,previous.N))
    obs = old.interval(np.array(gain),draws)
    published = pd.read_csv(base/"primary_result.csv").iloc[0]
    assert np.allclose(obs,[published.adjusted_gain,published.adjusted_lo95,published.adjusted_hi95],rtol=0,atol=1e-13)
    result = dict(blocks=len(gain),native_spikes=matched,gain=obs[0],lo95=obs[1],hi95=obs[2])
    (OUT/"pilot28_raw_check.json").write_text(json.dumps(result,indent=2),encoding="utf8")


def continuous():
    # The acquisition design through each role's recording endpoint is identical to Pilot 28.
    old.OUT,old.path = OUT,path
    old.continuous()


def dense_input(t,n,adjacency,stop):
    arrival = t+18
    use = (arrival>=0)&(arrival<stop)
    train = sparse.coo_matrix((np.ones(use.sum(),np.int32),(arrival[use],n[use])),
                              shape=(stop,adjacency.shape[0])).tocsr()
    return (train@adjacency).toarray()*.275


def verify_statistics(pred):
    # Independent axes: block, reference duration, window, recipient identity, starting state.
    a,bb = pred[:,:,:,0],pred[:,:,:,1]
    correct = (a==1)&(bb==-1)
    reverse = (a==-1)&(bb==1)
    measures = dict(adjusted=(correct.astype(int)-reverse)/2,correct=correct.astype(int),
                    correct_A=(a==1).astype(int),correct_B=(bb==-1).astype(int))
    draws = np.random.default_rng(BOOT).integers(N,size=(10000,N))
    effects = pd.read_csv(OUT/"paired_effects.csv",dtype={"scope":str}).set_index(["scope","window"])
    perf = pd.read_csv(OUT/"performance.csv",dtype={"scope":str}).set_index(["scope","window","condition"])
    pairs = pd.read_csv(OUT/"paired_differences.csv").set_index(["block","duration_ms","window"]).sort_index()
    for mode,vals in measures.items():
        delta = vals[:,:,:,1]-vals[:,:,:,2]
        for window,local in (("early",delta[:,:,0]),("late",delta[:,:,1]),("late_minus_early",delta[:,:,1]-delta[:,:,0])):
            assert np.array_equal(local.ravel(),pairs.xs(window,level="window")[mode])
            for scope,ds in (("all",[0,1,2]),("125",[0]),("250",[1]),("375",[2])):
                expected = effects.loc[(scope,window),[mode+"_"+s for s in ("gain","lo95","hi95")]]
                assert np.allclose(old.interval(local[:,ds].mean(axis=1),draws),expected,rtol=0,atol=1e-13)
    for wi,w in enumerate(("early","late")):
        for j,cond in enumerate(CONDITIONS):
            for scope,ds in (("all",[0,1,2]),("125",[0]),("250",[1]),("375",[2])):
                row = perf.loc[scope,w,cond]
                vals = measures["adjusted"][:,ds,wi,j]
                assert np.allclose(old.interval(vals.mean(axis=1),draws),row[["adjusted","lo95","hi95"]],rtol=0,atol=1e-13)
                assert measures["correct"][:,ds,wi,j].sum()==row.correct and reverse[:,ds,wi,j].sum()==row.reverse
    main = pd.read_csv(OUT/"primary_result.csv").iloc[0]
    assert (main.scope,main.window)==("all","late") and bool(main.gain_supported)==(main.adjusted_lo95>0)
    fields=["adjusted_gain","adjusted_lo95","adjusted_hi95"]
    assert np.allclose(main[fields].to_numpy(float),effects.loc[("all","late"),fields])


def verify():
    spec = f.old.read_json(OUT/"protocol.json")
    gate = f.old.read_json(OUT/"identity_gate.json")
    assert gate["protocol"]==f.sha(OUT/"protocol.json") and gate["identity_sha"]==f.sha(OUT/"identity_check.csv")
    assert spec["transfer_steps"]==[3750] and spec["readout_windows_ms"]=={"early":[375,500],"late":[500,625]}
    for file,key in ((OUT/"PLAN.md","plan_sha256"),(OUT/"targets.csv","targets_sha256"),(OUT/"weights.npz","weights_sha256"),
                     (Path(native.__file__),"native_runner_sha256"),(Path(previous.__file__),"parent_runner_sha256")):
        assert f.sha(file)==spec[key]
    assert f.sha(previous.OUT/"weights.npz")==spec["weights_sha256"]
    target,released = audit.matrix_from_release()
    m = released.tocoo()
    adjacency = sparse.csr_matrix((m.data,(m.row,m.col%96)),shape=(m.shape[0],96))
    assert adjacency.nnz==released.nnz==79588
    coeffs = lif._coefficients(f.PARAM)
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    manifest = pd.read_csv(OUT/"block_manifest.csv").set_index("block")
    assert np.array_equal(manifest.index,np.arange(1,N+1))
    for role,seed in ROLES.items():
        assert manifest[role+"_seed"].eq(seed).all() and np.array_equal(manifest[role+"_block"],manifest.index)
    with np.load(OUT/"weights.npz") as z:
        center,coef = z["MBON_mean"],z["MBON_coef"]
    with np.load(OUT/"responses.npz") as z:
        counts,scores,calls = z["counts"],z["scores"],z["calls"]
        assert np.array_equal(z["target_indices"],np.flatnonzero(target>=0))
    table = pd.read_csv(OUT/"trials.csv").set_index(["block","duration_ms","input_odor","window","condition"])
    assert table.index.is_unique and len(table)==N*36
    row_ids = pd.Series(np.arange(len(table)),index=table.index)
    distinct,state_checks = set(),[]
    predictions = np.zeros((N,3,2,2,3),np.int8)
    totals = np.zeros((2,3),np.int64)
    score_error = 0.
    for b,entry in manifest.iterrows():
        for kind in ("recipient","donor","own","transfer"):
            assert f.sha(path(b,kind))==entry[kind+"_sha"]
        states,stimuli,natural = {},{},{}
        for role,seed in ROLES.items():
            with np.load(path(b,role)) as z:
                raw = dict(z)
            assert raw["seed"].tolist()==[seed,b] and str(raw["stamp"])==gate["protocol"]
            audit.SEED = seed
            audit.verify_drives(raw,b,groups)
            digest = sha256(raw["drive_A_t"])
            digest.update(raw["drive_A_n"])
            assert digest.digest() not in distinct
            distinct.add(digest.digest())
            for d,odor,t,n in audit.presentations(raw):
                key = f"{d}_{odor}"
                stop = 6250 if role=="recipient" else 3750
                offered = dense_input(t,n,adjacency,stop)
                _,v,g,r = audit.independent_trace(offered[:3750],np.full(96,-52.),np.zeros(96),np.zeros(96,np.int64),*coeffs)
                dv,dg = np.max(abs(v-raw["v_"+key])),np.max(abs(g-raw["g_"+key]))
                assert max(dv,dg)<1e-9 and np.array_equal(r,raw["r_"+key])
                states[role,d,odor] = (v,g,r)
                state_checks.append(dict(block=b,role=role,duration_ms=d,input_odor=odor,max_voltage_error=dv,max_synaptic_error=dg))
                if role=="recipient":
                    stimuli[d,odor] = offered[3750:].copy()
                    sel = (t>=3750)&(t<6250)&(target[n]>=0)
                    natural[d,odor] = (t[sel]-3750)*96+target[n[sel]]
                else:
                    assert np.all(t<3750)
        with np.load(path(b,"own")) as own,np.load(path(b,"transfer")) as both:
            assert str(both["gate"])==f.sha(OUT/"identity_gate.json")
            for (d,odor),stim in stimuli.items():
                key = f"{d}_{odor}"
                assert str(own["input_sha_"+key])==str(both["input_sha_"+key])
                for j,cond in enumerate(CONDITIONS):
                    role = "recipient" if j==0 else "donor"
                    state_odor = ("B" if odor=="A" else "A") if j==2 else odor
                    # A single unsegmented solve supplies both windows. No state is read at 500 ms.
                    spike_matrix,_,_,_ = audit.independent_trace(stim,*states[role,d,state_odor],*coeffs)
                    events = np.flatnonzero(spike_matrix)
                    saved = own["events_"+key] if j==0 else both["events_"+key+"_"+state_odor]
                    assert np.array_equal(events,saved)
                    if j==0:
                        assert np.array_equal(events,natural[d,odor])
                    for wi,(w,start,stop) in enumerate(WINDOWS):
                        k = (b,d,odor,w,cond)
                        i = row_ids.at[k]
                        hist = spike_matrix[start-LEFT:stop-LEFT].sum(axis=0)
                        count = int(hist.sum())
                        assert table.at[k,"state_odor"]==state_odor and table.at[k,"spikes"]==count
                        assert np.array_equal(hist,counts[i])
                        score = hist@coef/max(1,count)-center@coef
                        score_error = max(score_error,abs(score-scores[i]))
                        call = 0 if not count or abs(score)<=1e-10 else int(np.sign(score))
                        assert call==calls[i] and table.at[k,"call"]==("B","tie","A")[call+1]
                        predictions[b-1,(125,250,375).index(d),wi,("A","B").index(odor),j] = call
                        totals[wi,j] += count
    assert len(distinct)==2*N and len(state_checks)==12*N and score_error<1e-12
    assert totals[:,0].tolist()==[gate["matched_spikes"][w] for w in ("early","late")]
    verify_statistics(predictions)
    checks = pd.DataFrame(state_checks)
    checks.to_csv(OUT/"state_checks.csv",index=False)
    continuous_log = pd.read_csv(OUT/"continuous_native_check.csv")
    assert len(continuous_log)==12
    result = dict(blocks=N,distinct_role_drives=len(distinct),direct_edges=adjacency.nnz,independent_states=len(checks),
                  max_voltage_error_mV=checks.max_voltage_error.max(),max_synaptic_error_mV=checks.max_synaptic_error.max(),
                  exact_refractory_states=True,uninterrupted_250ms_replays=N*18,verified_window_scores=len(table),
                  matched_native_spikes=gate["matched_spikes"],all_condition_spikes_by_window=totals.tolist(),
                  paired_intervals_verified=True,max_score_error=float(score_error),continuous_native_events=int(continuous_log.matching_events.sum()))
    (OUT/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("previous","continuous","verify"))
    mode=cli.parse_args().mode
    {"previous":previous_result,"continuous":continuous,"verify":verify}[mode]()
