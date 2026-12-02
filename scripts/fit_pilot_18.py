"""Audit the blank-probe replays, fit reference-identity readers and freeze them."""
from pathlib import Path
import numpy as np
import pandas as pd

import run_pilot_18 as run
from check_pilot_16 import events

TOL = 1e-10


def populations():
    table = pd.read_csv(run.OUT/"readout_cells.csv")
    return {name:table.loc[table.pool==name,"model_index"].to_numpy() for name in run.POOLS}


def window_counts(times,neurons,start,cells):
    lo,hi = np.searchsorted(times,[start,start+run.WIDTH])
    return np.bincount(neurons[lo:hi],minlength=int(cells.max())+1)[cells]


def normalize(x):
    return x/np.maximum(x.sum(axis=-1,keepdims=True),1)


def model_call(count,mean,coef):
    score = (normalize(count)-mean) @ coef
    if count.sum()==0 or abs(score)<=TOL:
        return score,"tie"
    return score,"A" if score>0 else "B"


def collect():
    pools = populations()
    count = {name:[] for name in pools}
    trials,checks = [],[]
    historical = pd.read_csv(run.BASE/"pilot_16"/"motor_afferents.csv")
    prior = pd.read_csv(run.BASE/"pilot_16"/"cell_ids.csv")
    original = np.union1d(historical.pre,prior[prior.pilot_role.isin(run.p16.ROLES)].model_index)
    keep = np.zeros(max(np.r_[original,*pools.values()])+1,dtype=bool)
    keep[original] = True
    training_stamp = run.sha(run.OUT/"training_protocol.json")
    for pilot,seed in run.OLD.items():
        base = run.BASE/f"pilot_{pilot}"
        spec = run.read_json(base/"protocol.json")
        old_stamp = run.sha(base/"protocol.json")
        manifest = pd.read_csv(base/("raw_manifest.csv" if pilot==16 else "validation_raw_manifest.csv")).set_index("block")
        for b in range(1,run.N+1):
            path = run.rawdir(pilot)/f"block_{b:03}.npz"
            original_path = base/"raw"/path.name
            old_sha = run.sha(original_path)
            assert old_sha==manifest.at[b,"sha256"]
            with np.load(original_path) as arr, np.load(path) as replay:
                old,raw = dict(arr),dict(replay)
            assert old["seed"].tolist()==raw["seed"].tolist()==[seed,b]
            assert str(raw["stamp"])==training_stamp and str(old["stamp"])==old_stamp
            for j,ref in enumerate(run.ODORS):
                ref_id = spec["reference_order"].index(ref)
                branch = spec["trials"].index([ref,"blank"])
                check = dict(pilot=pilot,block=b,reference=ref,original_sha256=old_sha,replay_sha256=run.sha(path))
                for phase,old_id in (("ref",ref_id),("probe",branch)):
                    for kind in ("input","spike"):
                        ot,on = events(old,phase,kind,old_id)
                        nt,nn = events(raw,phase,kind,j)
                        retained = keep[nn] if kind=="spike" else slice(None)
                        assert np.array_equal(ot,nt[retained]) and np.array_equal(on,nn[retained]), (b,ref,phase,kind)
                        check[phase+"_"+kind+"_original"] = len(ot)
                assert np.array_equal(raw["motor_checkpoints"][j],old["motor_checkpoints"][branch])
                pt,pn = events(raw,"probe","spike",j)
                ot,on = events(old,"probe","spike",branch)
                for name,cells in pools.items():
                    t,n = (ot,on) if name=="PN" else (pt,pn)
                    count[name].append(window_counts(t,n,0,cells))
                checks.append(check)
                trials.append(dict(pilot=pilot,seed=seed,block=b,reference=ref))
    pd.DataFrame(checks).to_csv(run.OUT/"training_replay_audit.csv",index=False)
    return pd.DataFrame(trials),{k:np.stack(v) for k,v in count.items()}


def main():
    trials,counts = collect()
    pools = populations()
    params = {}
    targets = np.where(trials.reference=="A",1.,-1.)
    for name,x in counts.items():
        scaled = normalize(x)
        mean = scaled.mean(axis=0)
        centered = scaled-mean
        coef = centered.T @ np.linalg.solve(centered@centered.T+np.eye(len(targets)),targets)
        params[name+"_ids"],params[name+"_mean"],params[name+"_coef"] = pools[name],mean,coef
        trials[name+"_total"] = x.sum(axis=1)
    trials.to_csv(run.OUT/"training_trials.csv",index=False)
    np.savez_compressed(run.OUT/"training_counts.npz",**counts)
    np.savez_compressed(run.OUT/"weights.npz",**params)
    run.freeze(run.OUT/"frozen_readers.json",dict(
        training_protocol_sha256=run.sha(run.OUT/"training_protocol.json"),plan_sha256=run.sha(run.OUT/"PLAN.md"),
        weights_sha256=run.sha(run.OUT/"weights.npz"),roster_sha256=run.sha(run.OUT/"readout_cells.csv"),
        counts_sha256=run.sha(run.OUT/"training_counts.npz"),fit_code_sha256=run.sha(Path(__file__)),
        training_blocks=192,training_examples=len(trials),training_probes=["blank"],training_window_ms=[0,125],
        target={"A":1,"B":-1},alpha=1.,threshold=0.,tie_tolerance=TOL,silent_call="tie",
        normalization="counts / max(total spikes in the population,1)",pools={k:len(v) for k,v in pools.items()}))
    print("Frozen blank-probe readers from",len(trials),"historical presentations.",flush=True)


if __name__=="__main__":
    main()
