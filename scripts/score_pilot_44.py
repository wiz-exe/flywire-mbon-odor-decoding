"""Score both frozen readers on the Pilot 38 events and matching Pilot 39 chemical inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pilot_42 import LABELS, freeze, model_calls, read_json, save_npz, sha
from extract_pilot_42 import DURATIONS, LEFT, MID, RIGHT, SIZE, locked, roster
from run_pilot_38 import N, OUT as P38
from run_pilot_39 import CONDITIONS, WINDOWS, OUT as P39
from score_pilot_43 import KEYS, P40, P41, P42, TOL

OUT = P38.parent / "pilot_44"


def stream_check(manifest):
    cols = ["recipient_drive_sha", "donor_drive_sha"]
    streams = set(manifest[cols].to_numpy().ravel())
    assert len(streams) == 2 * N
    report = {"archive_distinct": len(streams)}
    for folder in (P40, P41):
        filename = folder / "block_manifest.csv"
        locked(filename, read_json(folder / "raw_check.json")["manifest"])
        old = set(pd.read_csv(filename, usecols=cols).to_numpy().ravel())
        assert len(old) == 3072 and streams.isdisjoint(old)
        report[folder.name] = {"distinct": len(old), "overlap": 0, "manifest": sha(filename)}
    history = P38.parent / "pilot_34" / "historical_drives.csv"
    sources = read_json(P38.parent / "pilot_36" / "history" / "sources.json")
    locked(history, sources["history_through_33"])
    old = pd.read_csv(history).query("(pilot == 27 and role == 'raw') or (pilot == 28 and role == 'recipient')")
    folds = P41 / "training_folds.csv"
    locked(folds, read_json(P42 / "protocol.json")["training_folds"])
    cols = ["pilot", "seed", "block"]
    assert old[cols].reset_index(drop=True).equals(pd.read_csv(folds)[cols])
    assert old.drive_sha.nunique() == 768 and streams.isdisjoint(old.drive_sha)
    report["training_27_28"] = {"distinct": len(old), "overlap": 0, "folds": sha(folds), "history": sha(history)}
    return report


def raw_archive(path, expected_hash):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"Archive checksum mismatch for {path}")
    return np.load(BytesIO(data), allow_pickle=False)


def count_events(table, source, target, cells, stamp, gate, workers):
    target_slot = np.full(cells, -1, dtype=np.int16)
    target_slot[target] = np.arange(SIZE)
    groups = np.r_[source, target]
    window_size = (MID - LEFT) * SIZE
    assert MID - LEFT == RIGHT - MID

    def block(row):
        filename = f"block_{row.block:03}.npz"
        result = np.empty((3, 2, 3, 2, SIZE), dtype=np.int16)
        with (raw_archive(P38/"recipient"/filename, row.recipient_sha) as raw,
              raw_archive(P38/"own"/filename, row.own_sha) as own,
              raw_archive(P38/"transfer"/filename, row.transfer_sha) as transfer):
            assert raw["stamp"].item() == own["protocol"].item() == transfer["protocol"].item() == stamp
            assert raw["seed"].tolist() == [row.recipient_seed, row.block]
            np.testing.assert_array_equal(raw["targets"], groups)
            assert own["recipient_sha"].item() == transfer["recipient_sha"].item() == row.recipient_sha
            assert transfer["donor_sha"].item() == row.donor_sha and transfer["gate"].item() == gate
            for di, duration in enumerate(DURATIONS):
                for oi, odor in enumerate("AB"):
                    key = f"{duration}_{odor}"
                    assert own["fixed_"+key].item() == transfer["fixed_"+key].item()
                    # Clock zero of the native blank follows the end of the odor presentation.
                    times = raw["blank_"+key+"_t"].astype(np.int32) + duration*10
                    slots = target_slot[raw["blank_"+key+"_n"]]
                    keep = (times >= LEFT) & (times < RIGHT) & (slots >= 0)
                    native = np.sort((times[keep] - LEFT)*SIZE + slots[keep])
                    for ci, (store, suffix) in enumerate(((own, key), (transfer, key+"_"+odor),
                                                           (transfer, key+"_"+"BA"[oi]))):
                        packed = store["target_"+suffix]
                        assert np.issubdtype(packed.dtype, np.integer) and np.all(packed[1:] > packed[:-1])
                        assert np.all((packed >= 0) & (packed < 2*window_size))
                        if ci == 0:
                            np.testing.assert_array_equal(packed, native)
                        bins = (packed // window_size) * SIZE + packed % SIZE
                        result[di, oi, ci] = np.bincount(bins, minlength=2*SIZE).reshape(2, SIZE)
        return result

    counts = np.empty((len(table), 3, 2, 3, 2, SIZE), dtype=np.int16)
    with ThreadPoolExecutor(workers) as pool:
        for i, rows in enumerate(pool.map(block, table.itertuples(index=False))):
            counts[i] = rows
            if (i+1) % 1024 == 0:
                print(f"Raw target records checked: {i+1}/{len(table)}", flush=True)
    return counts.reshape(-1, SIZE)


def validate_archives(spec):
    locked(OUT / "PLAN.md", spec["plan"])
    for name, checksum in spec["source_files"].items():
        locked(OUT.parent / name, checksum)
    earlier = read_json(P38/"protocol.json")
    later = read_json(P39/"protocol.json")
    raw = read_json(P38/"raw_check.json")
    chem = read_json(P39/"raw_check.json")
    gate = read_json(P38/"identity_gate.json")
    assert spec["materialization"] == earlier["materialization"] == later["materialization"] == 783
    assert spec["blocks"] == earlier["blocks"] == later["blocks"] == N
    assert spec["windows_steps"] == earlier["windows_steps"] == later["windows_steps"] == [[LEFT,MID],[MID,RIGHT]]
    assert spec["target_delay_steps"] == 0 and spec["source_delay_steps"] == earlier["delay_steps"] == later["delay_steps"] == 18
    assert spec["dt_ms"] == earlier["lif_params"]["dt"] == .1 and earlier["lif_params"] == read_json(P41/"protocol.json")["lif_params"]
    for name in ("protocol.json", "arrival_counts.npz", "block_manifest.csv", "identity_gate.json", "identity_check.csv",
                 "verification.json", "recovery_reader.npz", "targets.csv", "mbons.csv", "trials.csv.gz"):
        locked(P38/name, later["sources"][name])
    assert raw["protocol"] == gate["protocol"] == sha(P38/"protocol.json") and gate["all_exact"]
    assert gate["presentations"] == N*6 and sha(P38/"identity_check.csv") == gate["checks"]
    assert raw["manifest"] == later["sources"]["block_manifest.csv"]
    assert raw["arrival_archive"] == later["sources"]["arrival_counts.npz"]
    assert read_json(P38/"verification.json")["arrival_boundary_vectors_exact"] == N*36
    assert read_json(P39/"verification.json")["independently_rebuilt_vectors"] == N*36
    assert chem["blocks"] == N and chem["protocol"] == sha(P39/"protocol.json")
    locked(P39/"signed_inputs.npz", chem["inputs"])
    return earlier, gate, chem["inputs"]


def run(workers):
    spec = read_json(OUT/"protocol.json")
    earlier, gate, chemical_hash = validate_archives(spec)
    manifest = pd.read_csv(P38/"block_manifest.csv")
    np.testing.assert_array_equal(manifest.block, np.arange(1, N+1))
    independence = stream_check(manifest)
    mb, target, ids, total_cells = roster()
    for filename in ("targets.csv", "mbons.csv"):
        locked(P38/filename, sha(P41/filename))
    target_reader = P42/"target_reader.npz"
    chemical_reader = P41/"mixed_reader.npz"
    target_lock = read_json(P42/"protocol.json")
    locked(target_reader, target_lock["target_reader"])
    locked(chemical_reader, target_lock["chemical_reader"])
    locked(chemical_reader, read_json(P41/"protocol.json")["learned_reader"])
    assert earlier["tie_tolerance"] == TOL == target_lock["decision_tolerance"]
    with np.load(target_reader) as decoder:
        np.testing.assert_array_equal(decoder["target_root_ids"], ids)
    counts = count_events(manifest, mb, target, total_cells, sha(P38/"protocol.json"), sha(P38/"identity_gate.json"), workers)
    truth = pd.read_csv(P38/"identity_check.csv").query("population == 'target'")
    ordered = list(product(range(1, N+1), DURATIONS, "AB"))
    assert truth.identical.all() and list(truth[["block","duration_ms","odor"]].itertuples(index=False, name=None)) == ordered
    natural = counts.reshape(N,3,2,3,2,SIZE)[:,:,:,0].sum(axis=-1).reshape(-1,2)
    np.testing.assert_array_equal(natural, truth[["early_spikes","late_spikes"]])

    cells = pd.read_csv(P38/"targets.csv")
    with np.load(P38/"arrival_counts.npz") as arrivals, np.load(P38/"recovery_reader.npz") as decoder:
        np.testing.assert_array_equal(mb, arrivals["source_indices"])
        np.testing.assert_array_equal(mb, decoder["source_indices"])
        aligned = arrivals["counts"]
        assert aligned.shape == counts.shape
        total = aligned.sum(axis=1)
        source_score = (aligned @ decoder["source_directions"][:,0]) / np.maximum(1, total)
        assert np.all(total > 0) and np.all(abs(source_score) > TOL)
    source_call = np.sign(source_score).astype(np.int8)
    trial_keys = [*KEYS, "state_odor", "aligned_mbon_call", "aligned_mbon_score"]
    original = pd.read_csv(P38/"trials.csv.gz", usecols=trial_keys)
    chemical_trials = pd.read_csv(P39/"trials.csv.gz", usecols=trial_keys)
    index = pd.MultiIndex.from_product([range(1, N+1), DURATIONS, list("AB"), CONDITIONS, WINDOWS], names=KEYS)
    for table in (original, chemical_trials):
        assert index.equals(pd.MultiIndex.from_frame(table[KEYS]))
        np.testing.assert_allclose(table.aligned_mbon_score, source_score, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(table.aligned_mbon_call, LABELS[source_call+1])
    np.testing.assert_array_equal(original.state_odor, chemical_trials.state_odor)
    with np.load(P39/"signed_inputs.npz") as z:
        np.testing.assert_array_equal(z["target_indices"], target)
        mixed = z["all_signed"]
        assert mixed.shape == counts.shape
        chemical_score, chemical_call = model_calls(mixed, chemical_reader, cells)
    target_score, target_call = model_calls(counts, target_reader, cells)
    trial_file = OUT/"trials.csv.gz"
    trials = original[KEYS + ["state_odor"]].copy()
    trials["source_call"], trials["source_score"] = LABELS[source_call+1], source_score
    trials["target_total"] = counts.sum(axis=1)
    trials["target_spikes_score"], trials["target_spikes_call"] = target_score, LABELS[target_call+1]
    trials["chemical_score"], trials["chemical_call"] = chemical_score, LABELS[chemical_call+1]
    temp = OUT / "trials.tmp.gz"
    trials.to_csv(temp, index=False, compression={"method":"gzip", "mtime":0})
    if trial_file.exists():
        locked(trial_file, sha(temp))
        temp.unlink()
    else:
        temp.replace(trial_file)
    feature_file = OUT/"target_counts.npz"
    arrays = dict(target_counts=counts, source_call=source_call, target_indices=target, target_root_ids=ids)
    if feature_file.exists():
        with np.load(feature_file) as z:
            for key, value in arrays.items():
                np.testing.assert_array_equal(z[key], value)
    else:
        save_npz(feature_file, arrays)
    freeze(OUT/"score_check.json", dict(plan=spec["plan"], protocol=sha(OUT/"protocol.json"), code=sha(Path(__file__)),
           decision_tolerance=TOL, blocks=N, rows=len(trials), archived_source_calls_exact=True,
           native_target_times_and_cells_exact=gate["presentations"], native_own_transfer_archives_checked=N*3,
           counts=sha(feature_file), trials=sha(trial_file), target_reader=sha(target_reader), chemical_reader=sha(chemical_reader),
           aligned_source_counts=sha(P38/"arrival_counts.npz"), chemical_inputs=chemical_hash, independence=independence))
    print(f"Scored {len(trials)} windows in {N} archived blocks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args().workers)
