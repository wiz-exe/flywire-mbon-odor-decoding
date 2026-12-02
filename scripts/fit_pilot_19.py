"""Fit frozen early and late Kenyon reference readers from historical blank probes."""
from pathlib import Path
import numpy as np
import pandas as pd

import run_pilot_18 as old
from fit_pilot_18 import normalize, window_counts
from check_pilot_16 import events

OUT = old.BASE/"pilot_19"
SEED = 2026121301
READERS = ("early","late")


def main():
    previous = old.read_json(old.OUT/"frozen_readers.json")
    assert previous["weights_sha256"]==old.sha(old.OUT/"weights.npz")
    assert previous["roster_sha256"]==old.sha(old.OUT/"readout_cells.csv")
    training_stamp = old.sha(old.OUT/"training_protocol.json")
    assert training_stamp==previous["training_protocol_sha256"]
    roster = pd.read_csv(old.OUT/"readout_cells.csv")
    ids = roster.loc[roster.pool=="KC","model_index"].to_numpy()
    audit = pd.read_csv(old.OUT/"training_replay_audit.csv").drop_duplicates(["pilot","block"]).set_index(["pilot","block"])
    counts,keys,manifest = [],[],[]
    for p,seed in old.OLD.items():
        for block in range(1,old.N+1):
            path = old.rawdir(p)/f"block_{block:03}.npz"
            digest = old.sha(path)
            assert digest==audit.loc[(p,block),"replay_sha256"]
            with np.load(path) as data:
                assert str(data["stamp"])==training_stamp and data["seed"].tolist()==[seed,block]
                raw = {k:data[k] for k in ("probe_spike_step","probe_spike_neuron","probe_spike_id")}
            manifest.append(dict(pilot=p,block=block,sha256=digest))
            for j,ref in enumerate(old.ODORS):
                t,n = events(raw,"probe","spike",j)
                counts.append([window_counts(t,n,w*old.WIDTH,ids) for w in range(2)])
                keys.append(dict(pilot=p,block=block,reference=ref))
    counts = np.asarray(counts)
    with np.load(old.OUT/"training_counts.npz") as original:
        assert np.array_equal(counts[:,0],original["KC"])
    y = np.array([1. if row["reference"]=="A" else -1. for row in keys])
    params = dict(ids=ids)
    for w,name in enumerate(READERS):
        x = normalize(counts[:,w])
        mean = x.mean(axis=0)
        centered = x-mean
        coef = centered.T@np.linalg.solve(centered@centered.T+np.eye(len(y)),y)
        assert np.max(abs(centered.T@(centered@coef-y)+coef))<1e-9
        params[name+"_mean"],params[name+"_coef"] = mean,coef
    with np.load(old.OUT/"weights.npz") as original:
        assert np.array_equal(original["KC_ids"],ids)
        assert np.allclose(original["KC_mean"],params["early_mean"],rtol=0,atol=1e-14)
        early_error = float(max(abs(original["KC_coef"]-params["early_coef"])))
        assert early_error<1e-12
    pd.DataFrame(keys).to_csv(OUT/"training_trials.csv",index=False)
    pd.DataFrame(manifest).to_csv(OUT/"training_manifest.csv",index=False)
    np.savez_compressed(OUT/"weights.npz",**params)
    np.savez_compressed(OUT/"training_counts.npz",counts=counts,ids=ids,windows_ms=[[0,125],[125,250]])
    old.freeze(OUT/"frozen_readers.json",dict(seed=SEED,training_source="Pilot 16 and 17 historical blank probes",
        source_training_protocol_sha256=training_stamp,training_seeds=list(old.OLD.values()),
        manifest_sha256=old.sha(OUT/"training_manifest.csv"),training_counts_sha256=old.sha(OUT/"training_counts.npz"),
        roster_sha256=previous["roster_sha256"],weights_sha256=old.sha(OUT/"weights.npz"),
        fit_sha256=old.sha(Path(__file__)),plan_sha256=old.sha(OUT/"PLAN.md"),
        calibration_blocks=192,training_examples=len(y),KC_cells=len(ids),windows_ms=[[0,125],[125,250]],
        normalization=previous["normalization"],alpha=1.,threshold=0.,tie_tolerance=1e-10,silent_call="tie",
        previous_early_max_abs_coef_error=early_error))
    print("Frozen early and late readers from",len(y),"blank probes.",flush=True)


if __name__=="__main__":
    main()
