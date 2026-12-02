"""Lock the Pilot 90 archive, fixed readers, primary estimand and paired resampling."""
import hashlib
import json
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "pilot_90"
P89 = RESULTS / "pilot_89"
READERS = ("pilot51", "pilot48")
METRICS = ("same_block", "different_block", "single_balanced", "pairing_gain")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def prepare():
    decision = read(P89 / "decision.json")
    extraction = read(P89 / "extraction.json")
    models = read(P89 / "score_check.json")
    history = read(RESULTS / "pilot_49/score_check.json")
    old_cut = read(RESULTS / "pilot_50/threshold_audit.json")
    assert decision["blocks"] == 6144 and decision["presentations"] == 73728
    assert decision["primary_metric"] == "chemical_minus_spike_ba"
    assert decision["extraction_sha256"] == sha(P89 / "extraction.json")
    assert decision["protocol"] == extraction["protocol"] == sha(P89 / "protocol.json")
    assert extraction["materialization"] == 783 and extraction["source_emission_steps"] == [4982,6232]
    assert extraction["physical_order"] == ["pilot","block","duration_ms","input_odor","state_odor"]
    expected = {
        "pilot_89/test_features.npz": extraction["features"],
        "pilot_89/test_index.csv.gz": extraction["index"],
        "pilot_89/block_manifest.csv": extraction["manifest"],
        "pilot_89/presentations.csv.gz": decision["files"]["presentations.csv.gz"],
        "pilot_89/reader_results.csv": decision["files"]["reader_results.csv"],
        "pilot_89/primary_result.csv": decision["files"]["primary_result.csv"],
        "pilot_89/score_check.json": decision["files"]["score_check.json"],
        "pilot_51/logistic_reader.npz": models["test_reader_checks"]["chemical"]["reader_sha256"],
        "pilot_48/input_reader.npz": history["input_reader"],
        "pilot_50/thresholds.npz": old_cut["thresholds"],
        "pilot_36/targets.csv": models["target_roster_sha256"],
    }
    for name, value in expected.items():
        assert sha(RESULTS / name) == value, name
    for name in ("pilot_89/decision.json", "pilot_89/extraction.json", "pilot_89/protocol.json",
                 "pilot_89/independent_check.json", "pilot_89/raw_check.json", "pilot_89/README.md",
                 "pilot_48/training_lock.json", "pilot_51/training_lock.json", "pilot_49/score_check.json",
                 "pilot_49/donor_odor_rates.csv", "pilot_50/threshold_audit.json"):
        expected[name] = sha(RESULTS / name)
    with np.load(RESULTS / "pilot_50/thresholds.npz") as frozen:
        cut = float(frozen["chemical_threshold"])
        assert cut == old_cut["candidates"]["chemical"]["threshold"] == 15300.142874018587
    spec = dict(pilot=90, archive_pilot=89, materialization=783, blocks=6144, presentations=73728,
                window_ms=[500,625], duration_ms=[125,125,250,250,375,375], input_odor=list("AB"*3),
                physical_donors=list("AB"), readers=READERS, thresholds=[0.,cut], tolerance=1e-10,
                metrics=METRICS, primary_reader=READERS[0], primary_metric="pairing_gain",
                primary_contrast=["same_block","different_block"], unit="fraction", different_pairs="all ordered original i!=j in the same physical condition",
                readout="same continuous score used for all three estimates within reader",
                condition_weight=1/6, pairs_per_condition=6144, cross_pairs_per_condition=6144*6143,
                single_class_size=36864, bootstrap_seed=2027022003, bootstrap_draws=10000,
                bootstrap_unit="original complete block", off_diagonal_weights="w_i*w_j, i!=j",
                quantiles=[.025,.975], primary_positive="lower_bound > 0", secondary_intervals="pointwise",
                plan=sha(OUT/"PLAN.md"), source_files=expected)
    payload=(json.dumps(spec,ensure_ascii=False,indent=2)+"\n").encode("utf8")
    dest = OUT / "protocol.json"
    if dest.exists():
        assert dest.read_bytes() == payload, "Frozen protocol or source file changed"
    else:
        assert not any((OUT/name).exists() for name in ("scores.npz","summary.csv","bootstrap.npz","decision.json"))
        with dest.open("xb") as stream:
            stream.write(payload)
    print("Pilot 90 frozen",sha(dest),flush=True)
    return spec


if __name__ == "__main__":
    prepare()
