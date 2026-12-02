"""Recount training data and verify every state, replay, score and paired interval."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
import check_pilot_30 as old
from fit_pilot_31 import WEIGHTS,WINDOWS,parent
from run_pilot_31 import OUT,ROLES,CONDITIONS,N,BOOT,f,path


def write(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")


def reader_params(base,files):
    coefficients = []
    offsets = []
    for file in files:
        with np.load(base/file) as z:
            coefficients.append(z["MBON_coef"])
            offsets.append(z["MBON_coef"]@z["MBON_mean"])
    return np.column_stack(coefficients),np.array(offsets)


def classify(hist,coefficients,offsets):
    total = hist.sum()
    score = hist@coefficients/max(1,total)-offsets
    return score,np.where((total==0)|(abs(score)<=1e-10),0,np.sign(score)).astype(np.int8)


def training():
    lock = f.old.read_json(OUT/"frozen_readers.json")
    for name,digest in lock["files"].items():
        assert f.sha(OUT/name)==digest
    manifest = pd.read_csv(OUT/"training_manifest.csv")
    trials = pd.read_csv(OUT/"training_trials.csv")
    with np.load(OUT/"training_counts.npz") as z:
        target = z["target_indices"]
        stored = {w:z[w] for w in WINDOWS}
    assert np.array_equal(target,pd.read_csv(OUT/"targets.csv").model_index)
    i = 0
    for entry in manifest.itertuples():
        role = {27:"raw",28:"recipient"}[entry.pilot]
        src = OUT.parent/f"pilot_{entry.pilot}"/role/f"block_{entry.block:03}.npz"
        assert src==OUT.parent/entry.source and f.sha(src)==entry.sha256
        with np.load(src) as z:
            assert z["seed"].tolist()==[entry.seed,entry.block] and str(z["stamp"])==entry.protocol
            assert entry.seed not in ROLES.values()
            for d in (125,250,375):
                for odor in "AB":
                    row = trials.iloc[i]
                    assert (row.pilot,row.block,row.duration_ms,row.input_odor)==(entry.pilot,entry.block,d,odor)
                    key = f"blank_{d}_{odor}_"
                    t,n = z[key+"t"],z[key+"n"]
                    # All boundaries fall at or after odor offset. Use post-odor times directly.
                    for w,(a,b) in WINDOWS.items():
                        take = (t>=a-10*d)&(t<b-10*d)
                        ids,counts = np.unique(n[take],return_counts=True)
                        _,slots,idx = np.intersect1d(target,ids,return_indices=True)
                        hist = np.zeros(len(target),np.int32)
                        hist[slots] = counts[idx]
                        assert np.array_equal(hist,stored[w][i]) and hist.sum()==row[w+"_spikes"]
                    i += 1
    assert i==len(trials)==4608 and len(manifest)==768
    y = np.where(trials.input_odor=="A",1.,-1.)
    errors = {}
    for w,c in stored.items():
        x = c/np.maximum(1,c.sum(axis=1,keepdims=True))
        mu = x.mean(axis=0)
        coef = np.linalg.lstsq(np.vstack([x-mu,np.eye(96)]),np.r_[y,np.zeros(96)],rcond=None)[0]
        with np.load(OUT/WEIGHTS[w]) as z:
            assert np.array_equal(z["target_indices"],target) and np.array_equal(mu,z["MBON_mean"])
            errors[w] = float(max(abs(coef-z["MBON_coef"])))
            assert errors[w]<1e-12
    assert f.sha(OUT/"weights.npz")==f.sha(parent.OUT/"weights.npz")
    write("training_check.json",dict(paired_presentations=i,raw_blocks=len(manifest),spikes={w:int(v.sum()) for w,v in stored.items()},
         independent_coefficient_errors=errors,late_weights_byte_identical_to_pilot30=True,training_counts_exact=True))


def previous():
    base = parent.OUT
    targets = pd.read_csv(base/"targets.csv").model_index.to_numpy()
    coefficients,offsets = reader_params(base,WEIGHTS.values())
    predictions = np.empty((parent.N,3,2,2,2),np.int8)
    spikes = 0
    for b in range(1,parent.N+1):
        with np.load(parent.path(b)) as raw,np.load(parent.path(b,"own")) as own,np.load(parent.path(b,"transfer")) as donor:
            for di,d in enumerate((125,250,375)):
                for oi,odor in enumerate("AB"):
                    key = f"{d}_{odor}"
                    t,n = raw["blank_"+key+"_t"]+10*d,raw["blank_"+key+"_n"]
                    use = (t>=5000)&(t<6250)&np.isin(n,targets)
                    expected = (t[use]-3750)*96+np.searchsorted(targets,n[use])
                    saved = own["events_"+key]
                    assert np.array_equal(expected,saved[(saved>=1250*96)&(saved<2500*96)])
                    spikes += len(expected)
                    for ci,donor_odor in enumerate((odor,"BA"[oi])):
                        ev = donor["events_"+key+"_"+donor_odor]
                        late = ev[(ev>=1250*96)&(ev<2500*96)]
                        _,predictions[b-1,di,oi,ci] = classify(np.bincount(late%96,minlength=96),coefficients,offsets)
    a,b = predictions[:,:,0],predictions[:,:,1]
    adj = (((a==1)&(b==-1)).astype(int)-((a==-1)&(b==1)))/2
    gains = (adj[:,:,0]-adj[:,:,1]).mean(axis=1)
    draws = np.random.default_rng(parent.BOOT).integers(parent.N,size=(10000,parent.N))
    archived = pd.read_csv(base/"paired_effects.csv").query("scope=='all'").set_index("reader")
    reproduced = {}
    for name,obs in zip(("early_trained","late_trained","late_minus_early_reader"),(gains[:,0],gains[:,1],gains[:,1]-gains[:,0])):
        interval = old.prior.old.interval(obs,draws)
        assert np.allclose(interval,archived.loc[name,["adjusted_gain","adjusted_lo95","adjusted_hi95"]].to_numpy(float),atol=1e-13,rtol=0)
        reproduced[name] = list(interval)
    write("pilot30_raw_check.json",dict(native_late_spikes=spikes,blocks=parent.N,intervals=reproduced))


def continuous():
    engine = old.prior.old
    engine.OUT,engine.path = OUT,path
    engine.continuous()


def setup():
    old.OUT,old.path,old.ROLES = OUT,path,ROLES
    old.setup_audit()


def verify_block(entry):
    # This archived independent solver regenerates the entire 250 ms trace from v783.
    # block_values checks every spike in both windows and returns the late histograms.
    streams,checks,late_records = old.block_values(entry)
    records = []
    with np.load(path(entry["block"],"own")) as own,np.load(path(entry["block"],"transfer")) as cross:
        for b,d,odor,c,state,late in late_records:
            key = f"events_{d}_{odor}"
            ev = own[key] if c=="recipient_own" else cross[key+"_"+state]
            early = np.bincount(ev[ev//96<1250]%96,minlength=96)
            records.extend([(b,d,odor,c,state,"early",early),(b,d,odor,c,state,"late",late)])
    return streams,checks,records


def verify_statistics(pred):
    # Axes: block, duration, test window, input odor, intervention, reader.
    a,b = pred[:,:,:,0],pred[:,:,:,1]
    correct,reverse = (a==1)&(b==-1),(a==-1)&(b==1)
    values = dict(adjusted=(correct.astype(int)-reverse)/2,correct=correct.astype(int),correct_A=(a==1).astype(int),correct_B=(b==-1).astype(int))
    draws = np.random.default_rng(BOOT).integers(N,size=(10000,N))
    effects = pd.read_csv(OUT/"paired_effects.csv",dtype={"scope":str}).set_index(["scope","test_window","reader"])
    perf = pd.read_csv(OUT/"performance.csv",dtype={"scope":str}).set_index(["scope","test_window","reader","condition"])
    differences = pd.read_csv(OUT/"paired_differences.csv").set_index(["test_window","reader","block","duration_ms"]).sort_index()
    for w_i,w in enumerate(("early","late")):
        for mode,v in values.items():
            g = v[:,:,w_i,1]-v[:,:,w_i,2]
            for name,diff in (("early",g[:,:,0]),("late",g[:,:,1]),("late_minus_early",g[:,:,1]-g[:,:,0])):
                assert np.array_equal(diff.ravel(),differences.loc[(w,name),mode])
                for scope,idx in (("all",[0,1,2]),("125",[0]),("250",[1]),("375",[2])):
                    obs = old.prior.old.interval(diff[:,idx].mean(axis=1),draws)
                    row = effects.loc[scope,w,name]
                    assert np.allclose(obs,[row[mode+"_"+s] for s in ("gain","lo95","hi95")],rtol=0,atol=1e-13)
        for ci,c in enumerate(CONDITIONS):
            for ri,r in enumerate(("early","late")):
                for scope,idx in (("all",[0,1,2]),("125",[0]),("250",[1]),("375",[2])):
                    key = scope,w,r,c
                    row = perf.loc[key]
                    obs = old.prior.old.interval(values["adjusted"][:,idx,w_i,ci,ri].mean(axis=1),draws)
                    assert np.allclose(obs,[row.adjusted,row.lo95,row.hi95],rtol=0,atol=1e-13)
                    assert row.correct==correct[:,idx,w_i,ci,ri].sum() and row.reverse==reverse[:,idx,w_i,ci,ri].sum()
                    expected = ((a[:,idx,w_i,ci,ri]==1).mean()+(b[:,idx,w_i,ci,ri]==-1).mean())/2
                    assert np.isclose(row.accuracy,expected)
    main = pd.read_csv(OUT/"primary_result.csv").iloc[0]
    assert (main.scope,main.test_window,main.reader)==("all","late","late_minus_early")
    assert bool(main.gain_supported)==(main.adjusted_lo95>0)
    for k in ("adjusted_gain","adjusted_lo95","adjusted_hi95"):
        assert np.isclose(main[k],effects.at[("all","late","late_minus_early"),k],atol=1e-13,rtol=0)


def verify(workers):
    code = Path(__file__).parent
    spec = f.old.read_json(OUT/"protocol.json")
    gate = f.old.read_json(OUT/"identity_gate.json")
    for file,key in ((OUT/"PLAN.md","plan_sha256"),(code/"run_pilot_31.py","runner_sha256"),
                     (parent.OUT/"protocol.json","parent_protocol_sha256"),(OUT/"targets.csv","targets_sha256"),
                     (OUT/"frozen_readers.json","frozen_reader_sha256"),(OUT/"weights.npz","weights_sha256"),
                     (OUT/"early_weights.npz","early_weights_sha256"),(OUT/"training_manifest.csv","training_manifest_sha256")):
        assert f.sha(file)==spec[key]
    assert gate["protocol"]==f.sha(OUT/"protocol.json") and gate["identity_sha"]==f.sha(OUT/"identity_check.csv")
    assert gate["replay_code"]==f.sha(code/"replay_pilot_29.py") and gate["all_exact"]
    assert spec["transfer_steps"]==[3750] and spec["readout_windows_ms"]=={"early":[375,500],"late":[500,625]}
    ledger = pd.read_csv(OUT/"block_manifest.csv")
    assert ledger.block.tolist()==list(range(1,N+1))
    keys = ["block","duration_ms","input_odor","condition","test_window"]
    trials = pd.read_csv(OUT/"trials.csv").set_index(keys)
    assert trials.index.is_unique and len(trials)==36*N
    positions = {key:i for i,key in enumerate(trials.index)}
    with np.load(OUT/"responses.npz") as z:
        saved = dict(z)
    assert np.array_equal(saved["target_indices"],pd.read_csv(OUT/"targets.csv").model_index.to_numpy())
    coefficients,offsets = reader_params(OUT,WEIGHTS.values())
    predictions = np.zeros((N,3,2,2,3,2),np.int8)
    checks,drives,error = [],set(),0.
    matched = {"early":0,"late":0}
    with ProcessPoolExecutor(workers,initializer=setup) as pool:
        for streams,states,records in pool.map(verify_block,ledger.to_dict("records"),chunksize=2):
            assert len(set(streams))==2 and drives.isdisjoint(streams)
            drives.update(streams)
            checks.extend(states)
            for b,d,odor,c,state,w,hist in records:
                k = b,d,odor,c,w
                i = positions[k]
                assert trials.at[k,"state_odor"]==state and trials.at[k,"spikes"]==hist.sum()
                assert np.array_equal(saved["counts"][i],hist)
                if c=="recipient_own":
                    matched[w] += int(hist.sum())
                score,calls = classify(hist,coefficients,offsets)
                for ri,reader in enumerate(WEIGHTS):
                    error = max(error,abs(score[ri]-saved[reader+"_scores"][i]),abs(score[ri]-trials.at[k,reader+"_score"]))
                    assert calls[ri]==saved[reader+"_calls"][i] and trials.at[k,reader+"_call"]==("B","tie","A")[calls[ri]+1]
                predictions[b-1,(125,250,375).index(d),("early","late").index(w),"AB".index(odor),CONDITIONS.index(c)] = calls
    assert len(checks)==12*N and len(drives)==2*N and matched==gate["matched_spikes"] and error<1e-12
    verify_statistics(predictions)
    states = pd.DataFrame(checks)
    states.to_csv(OUT/"state_checks.csv",index=False)
    native = pd.read_csv(OUT/"continuous_native_check.csv")
    assert len(native)==12
    assert f.old.read_json(OUT/"training_check.json")["paired_presentations"]==4608
    assert f.old.read_json(OUT/"pilot30_raw_check.json")["blocks"]==384
    write("verification.json",dict(blocks=N,distinct_drives=len(drives),direct_edges=79588,independent_states=len(states),
          max_voltage_error_mV=float(states.max_voltage_error.max()),max_synaptic_error_mV=float(states.max_synaptic_error.max()),
          refractory_exact=True,matched_native_spikes=matched,uninterrupted_spike_sequences=18*N,verified_scores=2*len(trials),
          max_score_error=float(error),paired_intervals_verified=True,continuous_native_events=int(native.matching_events.sum()),
          source_files={p.name:f.sha(p) for p in code.glob("*_pilot_31.py")},
          result_files={n:f.sha(OUT/n) for n in ("primary_result.csv","performance.csv","paired_effects.csv","responses.npz","trials.csv")}))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("training","previous","continuous","verify"))
    cli.add_argument("--workers",type=int,default=5)
    args = cli.parse_args()
    if args.mode=="verify":
        verify(args.workers)
    else:
        {"training":training,"previous":previous,"continuous":continuous}[args.mode]()
