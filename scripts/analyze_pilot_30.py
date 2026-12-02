"""Apply two frozen readers to the same late spike counts and resample intact blocks."""
import numpy as np
import pandas as pd
from analyze_pilot_24 import categories, decisions
from run_pilot_30 import OUT, N, BOOT, ROLES, CONDITIONS, f, path

READERS = {"late_trained":"weights.npz","early_trained":"early_weights.npz"}
DURATION_GROUPS = {"all":f.DURATIONS,**{str(d):[d] for d in f.DURATIONS}}


def score():
    spec = f.old.read_json(OUT/"protocol.json")
    gate = f.sha(OUT/"identity_gate.json")
    assert spec["readout_windows_ms"]=={"late":[500,625]}
    rows,histograms,manifest,changes = [],[],[],[]
    for b in range(1,N+1):
        entry = {"block":b,**{k+"_seed":v for k,v in ROLES.items()}}
        entry.update({k+"_sha":f.sha(path(b,k)) for k in (*ROLES,"own","transfer")})
        manifest.append(entry)
        with np.load(path(b,"own")) as own,np.load(path(b,"transfer")) as both:
            assert str(both["gate"])==gate and str(own["recipient_sha"])==str(both["recipient_sha"])==entry["recipient_sha"]
            assert str(both["donor_sha"])==entry["donor_sha"]
            for d in f.DURATIONS:
                for odor in f.ODORS:
                    key = f"{d}_{odor}"
                    assert str(own["input_sha_"+key])==str(both["input_sha_"+key])
                    other = "B" if odor=="A" else "A"
                    late = []
                    for cond,state,log in zip(CONDITIONS,(odor,odor,other),(own["events_"+key],both["events_"+key+"_"+odor],both["events_"+key+"_"+other])):
                        lo,hi = np.searchsorted(log,[1250*96,2500*96])
                        segment = log[lo:hi]
                        late.append(segment)
                        histograms.append(np.bincount(segment%96,minlength=96))
                        rows.append(dict(block=b,duration_ms=d,input_odor=odor,condition=cond,state_odor=state,spikes=len(segment)))
                    changes.append(dict(block=b,duration_ms=d,input_odor=odor,changed_events=not np.array_equal(late[1],late[2]),
                                        changed_counts=np.count_nonzero(histograms[-2]!=histograms[-1])))
    counts = np.array(histograms,np.int16)
    trials = pd.DataFrame(rows)
    totals = counts.sum(axis=1)
    assert counts.shape==(N*18,96) and np.array_equal(totals,trials.spikes)
    x = counts/np.maximum(1,totals[:,None])
    arrays = dict(counts=counts,target_indices=pd.read_csv(OUT/"targets.csv").model_index.to_numpy())
    for reader,filename in READERS.items():
        assert f.sha(OUT/filename)==spec["weights_sha256" if reader=="late_trained" else "early_weights_sha256"]
        with np.load(OUT/filename) as model:
            scores = (x-model["MBON_mean"])@model["MBON_coef"]
        calls = decisions(scores,totals==0,spec["tie_tolerance"])
        arrays[reader+"_scores"],arrays[reader+"_calls"] = scores,calls
        trials[reader+"_score"] = scores
        trials[reader+"_call"] = np.array(["B","tie","A"])[calls+1]
    trials.to_csv(OUT/"trials.csv",index=False)
    np.savez_compressed(OUT/"responses.npz",**arrays)
    pd.DataFrame(manifest).to_csv(OUT/"block_manifest.csv",index=False)
    changes = pd.DataFrame(changes).set_index(["block","duration_ms","input_odor"])
    for reader in READERS:
        calls = trials.pivot(index=changes.index.names,columns="condition",values=reader+"_call")
        changes[reader+"_changed_call"] = calls.donor_same!=calls.donor_opposite
    changes.to_csv(OUT/"donor_response_changes.csv")
    return trials


def summarize(trials):
    pair_rows = []
    codes = {"A":1,"B":-1,"tie":0}
    for reader in READERS:
        pred = trials.pivot(index=["block","duration_ms","condition"],columns="input_odor",values=reader+"_call")
        flags = pd.DataFrame(categories(pred.A.map(codes),pred.B.map(codes))).astype(int)
        flags["adjusted"] = (flags.correct-flags.reverse)/2
        flags["correct_A"],flags["correct_B"] = (pred.A=="A").astype(int),(pred.B=="B").astype(int)
        flags["reader"] = reader
        pair_rows.append(flags.set_index("reader",append=True))
    flags = pd.concat(pair_rows).sort_index()
    flags.to_csv(OUT/"pair_outcomes.csv")
    measures = ["adjusted","correct","correct_A","correct_B"]
    delta = flags.xs("donor_same",level="condition")[measures]-flags.xs("donor_opposite",level="condition")[measures]
    change = delta.xs("late_trained",level="reader")-delta.xs("early_trained",level="reader")
    change["reader"] = "late_minus_early_reader"
    delta = pd.concat([delta,change.set_index("reader",append=True)]).sort_index()
    delta.to_csv(OUT/"paired_differences.csv")
    delta.groupby(["block","reader"]).mean().to_csv(OUT/"block_differences.csv")
    draws = np.random.default_rng(BOOT).integers(N,size=(10000,N))

    def interval(data):
        values = data.groupby(level="block").mean()
        assert values.index.tolist()==list(range(1,N+1))
        v = values.to_numpy()
        return (v.mean(),*np.quantile(v[draws].mean(axis=1),[.025,.975]))

    effects,performance = [],[]
    for scope,durations in DURATION_GROUPS.items():
        sub = delta[delta.index.get_level_values("duration_ms").isin(durations)]
        for reader,values in sub.groupby("reader"):
            row = dict(scope=scope,reader=reader,blocks=N,pairs=len(values))
            for k in measures:
                for suffix,v in zip(("gain","lo95","hi95"),interval(values[k])):
                    row[k+"_"+suffix] = v
            effects.append(row)
        sub = flags[flags.index.get_level_values("duration_ms").isin(durations)]
        for (reader,condition),values in sub.groupby(["reader","condition"]):
            totals = values[["correct","reverse","same","ties","correct_A","correct_B"]].sum().to_dict()
            score,lo,hi = interval(values.adjusted)
            performance.append(dict(scope=scope,reader=reader,condition=condition,pairs=len(values),**totals,adjusted=score,lo95=lo,hi95=hi))
    result = pd.DataFrame(effects)
    result.to_csv(OUT/"paired_effects.csv",index=False)
    primary = result.query("scope=='all' and reader=='late_trained'").copy()
    primary["gain_supported"] = primary.adjusted_lo95>0
    primary.to_csv(OUT/"primary_result.csv",index=False)
    pd.DataFrame(performance).to_csv(OUT/"performance.csv",index=False)
    print(primary[["blocks","pairs","adjusted_gain","adjusted_lo95","adjusted_hi95","gain_supported"]].to_string(index=False))


if __name__=="__main__":
    summarize(score())
