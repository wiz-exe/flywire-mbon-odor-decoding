"""Verify the original readers and lock the Pilot 91 archive test before scoring."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from prepare_pilot_90 import RESULTS, read, sha


OUT = RESULTS / "pilot_91"
P48, P89, P90 = [RESULTS / f"pilot_{n}" for n in (48,89,90)]
METRICS = ("chemical","target_spikes","chemical_minus_target_spikes")


def freeze(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Previously locked file differs: {path}")
        return
    with path.open("xb") as handle:
        handle.write(payload)


def prepare():
    archive = read(P89/"extraction.json")
    earlier = read(P48/"score_check.json")
    historical = read(P48/"decision.json")
    spec48 = read(P48/"protocol.json")
    d89,d90 = [read(p/"decision.json") for p in (P89,P90)]
    assert spec48["windows_steps"] == [[5000,6250]] and spec48["source_delay_steps"] == 18 and spec48["target_delay_steps"] == 0
    assert spec48["dt_ms"] == archive["dt_ms"] == .1 and archive["source_emission_steps"] == [4982,6232]
    assert archive["target_emission_steps"] == [5000,6250] and archive["materialization"] == spec48["materialization"] == 783
    assert archive["blocks"] == 6144 and archive["pairs"] == 36864 and archive["presentations"] == 73728
    assert d90["prior_decision_sha256"] == sha(P89/"decision.json") and d89["extraction_sha256"] == sha(P89/"extraction.json")
    locks = {
        "pilot_48/protocol.json": historical["protocol"], "pilot_48/training_lock.json":historical["training_lock"],
        "pilot_48/PLAN.md": spec48["plan"], "pilot_48/score_check.json":historical["score_check"],
        "pilot_48/input_reader.npz":earlier["new_reader"], "pilot_46/donor_reader.npz":earlier["target_reader"],
        "pilot_48/primary_result.csv":historical["primary"], "pilot_48/donor_odor_rates.csv":historical["rates"],
        "pilot_38/targets.csv":spec48["source_files"]["pilot_38/targets.csv"],
        "pilot_89/test_features.npz":archive["features"], "pilot_89/test_index.csv.gz":archive["index"],
        "pilot_89/block_manifest.csv":archive["manifest"], "pilot_89/protocol.json":archive["protocol"],
        "pilot_89/primary_result.csv":d89["files"]["primary_result.csv"],
        "pilot_90/rank_counts.csv":d90["files"]["rank_counts.csv"],
        "pilot_90/block_metrics.csv.gz":d90["files"]["block_metrics.csv.gz"],
        "pilot_90/scores.npz":read(P90/"score_audit.json")["scores_sha256"],
    }
    for name,h in locks.items():
        assert sha(RESULTS/name)==h, name
    for name in ("pilot_46/training_lock.json","pilot_48/decision.json","pilot_89/decision.json","pilot_89/extraction.json",
                 "pilot_89/raw_check.json","pilot_90/decision.json","pilot_90/verification.json","pilot_90/score_audit.json"):
        locks[name] = sha(RESULTS/name)
    known = pd.read_csv(P90/"rank_counts.csv").query("reader=='pilot48' and metric=='same_block' and input_odor=='all'").iloc[0]
    assert (known.wins,known.ties,known.total) == (22763,0,36864)
    roster = pd.read_csv(RESULTS/"pilot_38/targets.csv")
    cells = roster[["root_id","model_index","cell_type","side"]].copy()
    cells.insert(0,"position",np.arange(96))
    for pilot,binary,table,label in ((48,"input_reader.npz","input_weights.csv","chemical"),
                                     (46,"donor_reader.npz","donor_weights.csv","target_spikes")):
        base = RESULTS/f"pilot_{pilot}"
        lock = read(base/"training_lock.json")
        assert sha(base/binary)==lock["reader"] and sha(base/table)==lock["training_files"][table]
        locks[f"pilot_{pilot}/{table}"] = lock["training_files"][table]
        archived = pd.read_csv(base/table,float_precision="round_trip")
        with np.load(base/binary,allow_pickle=False) as model:
            assert model["intercept"].item()==0 and model["tolerance"].item()==spec48["difference_tolerance"]==1e-10
            assert model["penalty"].item()==lock["penalty"] and np.all(model["scale"]>0)
            for key,target in (("target_indices","model_index"),("target_root_ids","root_id")):
                np.testing.assert_array_equal(archived[target],roster[target])
                np.testing.assert_array_equal(model[key],roster[target])
            np.testing.assert_array_equal(model["coef"]/model["scale"],model["raw_coef"])
            for key,col in (("scale","contrast_rms"),("coef","scaled_coef"),("raw_coef","raw_coef")):
                np.testing.assert_array_equal(model[key],archived[col].to_numpy())
                cells[label+"_"+key]=model[key]
    with np.load(P89/"test_features.npz",allow_pickle=False) as native:
        np.testing.assert_array_equal(native["target_root_ids"],roster.root_id)
        np.testing.assert_array_equal(native["target_indices"],roster.model_index)
        assert {"all_signed","mbon_signed","target_counts"} <= set(native.files)
    freeze(OUT/"reader_cells.csv",cells.to_csv(index=False,lineterminator="\n").encode("utf8"))
    spec = dict(pilot=91,archive_pilot=89,cohort_shared_with=[89,90],materialization=783,
                blocks=6144,pairs=36864,presentations=73728,input_odors=list("AB"),durations_ms=[125,250,375],
                readers=["pilot48_chemical","pilot46_target_spikes"],metrics=METRICS,primary_metric=METRICS[-1],
                physical_donors=["A","B"],windows_steps=[[5000,6250]],source_delay_steps=18,target_delay_steps=0,
                target_roots=96,dt_ms=.1,difference_tolerance=1e-10,weights_per_condition=1/6,
                bootstrap_seed=2027022103,bootstrap_draws=10000,bootstrap_unit="complete block with both readers, donors and six conditions",
                quantiles=[.025,.975],primary_success="lower bound strictly above zero",
                historical_pilots=[40,41],previously_known_chemical_wins=22763,previously_known_chemical_ties=0,
                previously_known_chemical_pairs=36864,plan=sha(OUT/"PLAN.md"),reader_cells_sha256=sha(OUT/"reader_cells.csv"),
                historical_audit_sha256=sha(OUT/"historical_audit.json"),source_files=locks)
    dest=OUT/"protocol.json"
    if not dest.exists():
        assert not any((OUT/n).exists() for n in ("donor_pairs.csv.gz","summary.csv","decision.json"))
    freeze(dest,(json.dumps(spec,indent=2)+"\n").encode("utf8"))
    print("Pilot 91 protocol frozen",sha(dest),flush=True)


if __name__=="__main__":
    prepare()
