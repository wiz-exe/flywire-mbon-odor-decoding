"""Score archived Pilot 40 target emissions and arriving inputs with the frozen readers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pilot_42 import LABELS, model_calls, save_npz, sha, read_json, freeze
from extract_pilot_42 import DURATIONS, LEFT, MID, RIGHT, SIZE, locked, roster
from run_pilot_39 import CONDITIONS, WINDOWS
from run_pilot_41 import P40, OUT as P41, N, TOL

P42 = P40.parent / "pilot_42"
OUT = P40.parent / "pilot_43"
KEYS = ["block", "duration_ms", "input_odor", "condition", "test_window"]


def independent_streams(manifest):
    names = ["recipient_drive_sha", "donor_drive_sha"]
    tested = set(manifest[names].to_numpy().ravel())
    other_manifest = P41 / "block_manifest.csv"
    locked(other_manifest, read_json(P41 / "raw_check.json")["manifest"])
    last = set(pd.read_csv(other_manifest)[names].to_numpy().ravel())
    assert len(tested) == len(last) == 2 * N and tested.isdisjoint(last)

    # The history digest identifies the actual input trains used to train both readers.
    history = P40.parent / "pilot_34" / "historical_drives.csv"
    sources = read_json(P40.parent / "pilot_36" / "history" / "sources.json")
    locked(history, sources["history_through_33"])
    records = pd.read_csv(history)
    train = records.query("(pilot == 27 and role == 'raw') or (pilot == 28 and role == 'recipient')")
    folds = P41 / "training_folds.csv"
    locked(folds, read_json(P42 / "protocol.json")["training_folds"])
    keys = ["pilot", "seed", "block"]
    assert train[keys].reset_index(drop=True).equals(pd.read_csv(folds)[keys])
    train_drives = set(train.drive_sha)
    assert len(train_drives) == 768 and tested.isdisjoint(train_drives)
    return dict(archive_distinct=len(tested), pilot41_test_distinct=len(last), pilot27_28_training_distinct=len(train_drives),
                overlap_with_pilot41_test=0, overlap_with_training=0, pilot41_manifest=sha(other_manifest),
                training_folds=sha(folds), history=sha(history))


def target_counts(manifest, protocol_sha, gate_sha, workers):
    edges = np.array([0, (MID - LEFT) * SIZE, (RIGHT - LEFT) * SIZE])

    def count_block(row):
        blockfile = f"block_{row.block:03}.npz"
        ownfile = P40 / "own" / blockfile
        transferred = P40 / "transfer" / blockfile
        locked(ownfile, row.own_sha)
        locked(transferred, row.transfer_sha)
        result = []
        with np.load(ownfile) as own, np.load(transferred) as transfer:
            assert own["protocol"].item() == transfer["protocol"].item() == protocol_sha
            assert own["recipient_sha"].item() == transfer["recipient_sha"].item() == row.recipient_sha
            assert transfer["donor_sha"].item() == row.donor_sha and transfer["gate"].item() == gate_sha
            for duration, odor in product(DURATIONS, "AB"):
                prefix = f"{duration}_{odor}"
                assert own["fixed_" + prefix].item() == transfer["fixed_" + prefix].item()
                opposite = "B" if odor == "A" else "A"
                for raw, key in ((own, prefix), (transfer, prefix+"_"+odor), (transfer, prefix+"_"+opposite)):
                    codes = raw["target_" + key]
                    assert np.issubdtype(codes.dtype, np.integer) and np.all(codes[1:] > codes[:-1])
                    bounds = codes.searchsorted(edges)
                    assert bounds[0] == 0 and bounds[-1] == len(codes)
                    for start, end in zip(bounds[:-1], bounds[1:]):
                        result.append(np.bincount(codes[start:end] % SIZE, minlength=SIZE))
        return result

    with ThreadPoolExecutor(workers) as pool:
        counts = np.asarray(list(pool.map(count_block, manifest.itertuples(index=False))))
    assert counts.shape == (N, 36, SIZE) and np.all(counts <= MID - LEFT)
    return counts.astype(np.int16).reshape(-1, SIZE)


def run(workers):
    spec = read_json(OUT / "protocol.json")
    locked(OUT / "PLAN.md", spec["plan"])
    for name, digest in spec["source_files"].items():
        locked(OUT.parent / name, digest)
    prior, target_lock, mixed_lock = [read_json(folder / "protocol.json") for folder in (P40, P42, P41)]
    assert spec["materialization"] == prior["materialization"] == 783 and spec["blocks"] == prior["blocks"] == N
    assert spec["windows_steps"] == prior["windows_steps"] == [[LEFT, MID], [MID, RIGHT]]
    assert prior["delay_steps"] == spec["source_delay_steps"] == 18 and spec["target_delay_steps"] == 0
    assert prior["lif_params"]["dt"] == spec["dt_ms"] and prior["lif_params"] == mixed_lock["lif_params"]
    assert TOL == prior["decision_tolerance"] == target_lock["decision_tolerance"] == mixed_lock["decision_tolerance"]
    target_reader = P42 / "target_reader.npz"
    mixed_reader = P41 / "mixed_reader.npz"
    locked(target_reader, target_lock["target_reader"])
    locked(mixed_reader, target_lock["chemical_reader"])
    locked(mixed_reader, mixed_lock["learned_reader"])
    locked(P40 / "recovery_reader.npz", prior["reader"])
    gate = read_json(P40 / "identity_gate.json")
    raw = read_json(P40 / "raw_check.json")
    checked = read_json(P40 / "verification.json")
    protocol_sha = sha(P40 / "protocol.json")
    assert checked["protocol"] == gate["protocol"] == raw["protocol"] == protocol_sha
    assert raw["all_native_sums_exact"] and raw["all_mbon_arrival_sums_exact"] and gate["all_exact"]
    assert checked["new_input_vectors_rebuilt"] == raw["windows"] == N * 36
    assert gate["presentations"] == N * 6 and checked["independent_population_replays"] == N * 36
    locked(P40 / "signed_inputs.npz", raw["inputs"])
    locked(P40 / "block_manifest.csv", raw["manifest"])
    manifest = pd.read_csv(P40 / "block_manifest.csv")
    np.testing.assert_array_equal(manifest.block, np.arange(1, N + 1))
    independence = independent_streams(manifest)
    mbon, target, root_ids, _ = roster()
    for file in ("mbons.csv", "targets.csv"):
        locked(P40 / file, sha(P41 / file))
    cells = pd.read_csv(P40 / "targets.csv")
    with np.load(target_reader) as decoder:
        np.testing.assert_array_equal(decoder["target_root_ids"], root_ids)

    counts = target_counts(manifest, protocol_sha, sha(P40 / "identity_gate.json"), workers)
    locked(P40 / "identity_check.csv", gate["checks"])
    truth = pd.read_csv(P40 / "identity_check.csv").query("population == 'target'")
    check_rows = list(product(range(1, N+1), DURATIONS, "AB"))
    assert truth.identical.all() and list(truth[["block", "duration_ms", "odor"]].itertuples(index=False,name=None)) == check_rows
    native = counts.reshape(N,3,2,3,2,SIZE)[:,:,:,0].sum(axis=-1).reshape(-1,2)
    np.testing.assert_array_equal(native, truth[["early_spikes","late_spikes"]])

    with np.load(P40 / "signed_inputs.npz") as z, np.load(P40 / "recovery_reader.npz") as decoder:
        np.testing.assert_array_equal(z["target_indices"], target)
        np.testing.assert_array_equal(decoder["source_indices"], mbon)
        np.testing.assert_array_equal(z["source_indices"], mbon)
        aligned = z["aligned"]
        total = aligned.sum(axis=1)
        source_score = (aligned @ decoder["source_directions"][:,0]) / np.maximum(1, total)
        assert np.all(total > 0) and np.all(abs(source_score) > TOL)
        source_call = np.sign(source_score).astype(np.int8)
        mixed_score, mixed_call = model_calls(z["all_signed"], mixed_reader, cells)
    scores, calls = model_calls(counts, target_reader, cells)

    trials = pd.read_csv(P40 / "trials.csv.gz", usecols=[*KEYS, "state_odor", "source_call", "source_score"])
    index = pd.MultiIndex.from_product([range(1, N+1), DURATIONS, list("AB"), CONDITIONS, WINDOWS], names=KEYS)
    assert index.equals(pd.MultiIndex.from_frame(trials[KEYS]))
    np.testing.assert_allclose(trials.source_score, source_score, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(trials.source_call, LABELS[source_call+1])
    trials["source_score"] = source_score
    trials["target_total"] = counts.sum(axis=1)
    trials["target_spikes_score"], trials["target_spikes_call"] = scores, LABELS[calls+1]
    trials["chemical_score"], trials["chemical_call"] = mixed_score, LABELS[mixed_call+1]
    features = dict(target_counts=counts, source_call=source_call, target_indices=target, target_root_ids=root_ids)
    destination = OUT / "target_counts.npz"
    if destination.exists():
        with np.load(destination) as existing:
            for key, value in features.items():
                np.testing.assert_array_equal(existing[key], value)
    else:
        save_npz(destination, features)
    temporary = OUT / "trials.tmp.gz"
    trial_file = OUT / "trials.csv.gz"
    trials.to_csv(temporary, index=False, compression={"method":"gzip", "mtime":0})
    if trial_file.exists():
        locked(trial_file, sha(temporary))
        temporary.unlink()
    else:
        temporary.replace(trial_file)
    freeze(OUT / "score_check.json", dict(plan=spec["plan"], protocol=sha(OUT / "protocol.json"), code=sha(Path(__file__)),
           decision_tolerance=TOL, blocks=N, rows=len(trials), archived_source_calls_exact=True,
           native_target_presentations_matched=len(truth), own_and_transfer_files_checked=N*2, counts=sha(destination),
           trials=sha(trial_file), target_reader=sha(target_reader), chemical_reader=sha(mixed_reader),
           source_reader=prior["reader"], input_vectors=raw["inputs"], independence=independence))
    print(f"Verified and scored {len(trials)} aligned rows in {N} archived blocks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args().workers)
