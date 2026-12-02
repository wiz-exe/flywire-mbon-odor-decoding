"""Count target emissions in absolute time and retain the Pilot 41 source labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from flygwt import config
from check_pilot_25 import presentations
from run_pilot_26 import save_npz
from run_pilot_39 import CONDITIONS, WINDOWS
from run_pilot_41 import OUT as P41, f

OUT = P41.parent / "pilot_42"
P34 = P41.parent / "pilot_34"
P38 = P41.parent / "pilot_38"
DURATIONS = (125, 250, 375)
LEFT, MID, RIGHT = 3750, 5000, 6250
SIZE = 96
DELAY = 18


def locked(path, digest):
    if f.sha(path) != digest:
        raise ValueError(f"Archive digest mismatch: {path}")


def roster():
    spec = f.old.read_json(P41 / "protocol.json")
    assert spec["materialization"] == 783 and spec["delay_steps"] == DELAY
    assert spec["windows_steps"] == [[LEFT, MID], [MID, RIGHT]] and spec["lif_params"]["dt"] == 0.1
    anatomy = f.old.read_json(P41 / "anatomy_lock.json")
    release = config.data_dir() / "shiu" / "Completeness_783.csv"
    ids = pd.read_csv(release, usecols=[0], dtype=np.int64).iloc[:, 0].to_numpy()
    indices = []
    for name in ("mbons.csv", "targets.csv"):
        for directory in (P41, P34):
            locked(directory / name, anatomy["files"][name])
        table = pd.read_csv(P41 / name)
        ix = table.model_index.to_numpy()
        assert ix.shape == (SIZE,) and np.all(np.diff(ix) > 0)
        np.testing.assert_array_equal(ids[ix], table.root_id)
        indices.append(ix)
    assert not np.intersect1d(*indices).size
    return indices[0], indices[1], ids[indices[1]], len(ids)


def count_windows(times, slots, offset):
    steps = times + offset
    use = (steps >= LEFT) & (steps < RIGHT) & (slots >= 0)
    cell_window = (steps[use] >= MID).astype(np.int32) * SIZE + slots[use]
    return np.bincount(cell_window, minlength=2 * SIZE).reshape(2, SIZE)


def source_labels(counts, indices):
    spec = f.old.read_json(P41 / "protocol.json")
    locked(P41 / "recovery_reader.npz", spec["reader"])
    with np.load(P41 / "recovery_reader.npz") as z:
        np.testing.assert_array_equal(indices, z["source_indices"])
        total = counts.sum(axis=1)
        scores = counts @ z["source_directions"][:, 0] / np.maximum(total, 1)
    assert np.all(total > 0) and np.all(abs(scores) > spec["decision_tolerance"])
    return np.sign(scores).astype(np.int8)


def collect_training(workers, mb, target, cells):
    frozen = f.old.read_json(P34 / "frozen_reader.json")
    manifest = P34 / "training_identity.csv"
    locked(manifest, frozen["training_identity"])
    table = pd.read_csv(manifest)
    folds = P41 / "training_folds.csv"
    spec = f.old.read_json(P41 / "protocol.json")
    locked(folds, spec["training_folds"])
    assert table.exact.all() and table[["pilot", "block", "seed"]].equals(pd.read_csv(folds)[["pilot", "block", "seed"]])
    assert list(zip(table.pilot, table.block)) == list(product((27, 28), range(1, 385)))
    lookup_mb = np.full(cells, -1, dtype=np.int16)
    lookup_target = lookup_mb.copy()
    lookup_mb[mb] = lookup_target[target] = np.arange(SIZE)
    stamp = f.sha(P34 / "anatomy_lock.json")

    def count(row):
        path = P34 / f"training_{row.pilot}" / f"block_{row.block:03}.npz"
        locked(path, row.training_sha)
        with np.load(path) as raw:
            assert raw["stamp"].item() == stamp and raw["seed"].tolist() == [row.seed, row.block]
            np.testing.assert_array_equal(raw["targets"], np.r_[mb, target])
            own, arrivals = [], []
            for duration, odor, times, neurons in presentations(raw):
                own.append(count_windows(times, lookup_target[neurons], 0))
                arrivals.append(count_windows(times, lookup_mb[neurons], DELAY))
        return own, arrivals

    with ThreadPoolExecutor(workers) as pool:
        outputs, arrivals = zip(*pool.map(count, table.itertuples(index=False)))
    outputs = np.reshape(outputs, (-1, SIZE))
    arrivals = np.reshape(arrivals, (-1, SIZE))
    locked(P34 / "training_counts.npz", frozen["training_counts"])
    with np.load(P34 / "training_counts.npz") as z:
        np.testing.assert_array_equal(z["target_indices"], target)
        np.testing.assert_array_equal(z["counts"].reshape(-1, SIZE), outputs)
    train_lock = f.old.read_json(P41 / "training_lock.json")
    arrival_path = P38 / "training_arrivals.npz"
    locked(arrival_path, train_lock["arrivals"])
    with np.load(arrival_path) as z:
        np.testing.assert_array_equal(z["source_indices"], mb)
        np.testing.assert_array_equal(z["counts"].reshape(-1, SIZE), arrivals)
    labels = source_labels(arrivals, mb)
    locked(P41 / "training_features.npz", spec["historical_features"])
    with np.load(P41 / "training_features.npz") as z:
        np.testing.assert_array_equal(z["source_call"], labels)
    audit = dict(blocks=len(table), events_from="pilot_34/training_{27,28}", manifest=f.sha(manifest),
                 prior_target_counts=frozen["training_counts"], prior_source_arrivals=train_lock["arrivals"],
                 prior_labels=spec["historical_features"], training_folds=spec["training_folds"])
    return outputs, labels, audit


def collect_test(workers, mb, target):
    stamp = f.sha(P41 / "protocol.json")
    gate = f.old.read_json(P41 / "identity_gate.json")
    gate_hash = f.sha(P41 / "identity_gate.json")
    summary = f.old.read_json(P41 / "raw_check.json")
    assert summary["protocol"] == gate["protocol"] == stamp
    assert gate["all_exact"] and gate["blocks"] == summary["blocks"] == 1536
    manifest = P41 / "block_manifest.csv"
    locked(manifest, summary["manifest"])
    table = pd.read_csv(manifest)
    np.testing.assert_array_equal(table.block, np.arange(1, 1537))

    def count(row):
        output = []
        own_path = P41 / "own" / f"block_{row.block:03}.npz"
        transfer_path = P41 / "transfer" / own_path.name
        locked(own_path, row.own_sha)
        locked(transfer_path, row.transfer_sha)
        with np.load(own_path) as own, np.load(transfer_path) as transfer:
            assert own["protocol"].item() == transfer["protocol"].item() == stamp
            assert own["recipient_sha"].item() == transfer["recipient_sha"].item() == row.recipient_sha
            assert transfer["donor_sha"].item() == row.donor_sha and transfer["gate"].item() == gate_hash
            for duration, odor in product(DURATIONS, "AB"):
                key = f"{duration}_{odor}"
                assert own["fixed_"+key].item() == transfer["fixed_"+key].item()
                other = "B" if odor == "A" else "A"
                for raw, suffix in ((own, key), (transfer, key+"_"+odor), (transfer, key+"_"+other)):
                    codes = raw["target_"+suffix]
                    assert np.issubdtype(codes.dtype, np.integer)
                    assert np.all((codes >= 0) & (codes < (RIGHT - LEFT) * SIZE))
                    times = LEFT + codes // SIZE
                    output.append(count_windows(times, codes % SIZE, 0))
        return output

    with ThreadPoolExecutor(workers) as pool:
        counts = np.asarray(list(pool.map(count, table.itertuples(index=False))))
    counts = counts.reshape(1536, 3, 2, 3, 2, SIZE)
    locked(P41 / "identity_check.csv", gate["checks"])
    natural = pd.read_csv(P41 / "identity_check.csv").query("population == 'target'")
    assert natural.identical.all()
    identity = list(product(range(1, 1537), DURATIONS, "AB"))
    assert list(natural[["block", "duration_ms", "odor"]].itertuples(index=False, name=None)) == identity
    np.testing.assert_array_equal(counts[:, :, :, 0].sum(axis=-1).reshape(-1, 2),
                                  natural[["early_spikes", "late_spikes"]])
    locked(P41 / "signed_inputs.npz", summary["inputs"])
    with np.load(P41 / "signed_inputs.npz") as z:
        np.testing.assert_array_equal(z["target_indices"], target)
        np.testing.assert_array_equal(z["source_indices"], mb)
        labels = source_labels(z["aligned"], mb)
    order = ["block", "duration_ms", "input_odor", "condition", "test_window"]
    trials = pd.read_csv(P41 / "trials.csv.gz", usecols=[*order, "source_call"])
    expected = pd.MultiIndex.from_product([range(1, 1537), DURATIONS, list("AB"), CONDITIONS, WINDOWS], names=order)
    assert expected.equals(pd.MultiIndex.from_frame(trials[order]))
    np.testing.assert_array_equal(labels, trials.source_call.map({"A": 1, "B": -1}))
    audit = dict(blocks=len(table), events_from="pilot_41/{own,transfer}", manifest=summary["manifest"],
                 prior_source_inputs=summary["inputs"], prior_labels=f.sha(P41 / "trials.csv.gz"),
                 own_identity_gate=gate_hash)
    return counts.reshape(-1, SIZE), labels, audit


def run(stage, workers):
    mb, target, root_ids, cells = roster()
    if stage == "training":
        counts, labels, audit = collect_training(workers, mb, target, cells)
    else:
        if not (OUT / "protocol.json").is_file():
            raise FileNotFoundError("Freeze the historical target reader before extracting test features.")
        counts, labels, audit = collect_test(workers, mb, target)
        audit["target_reader_freeze"] = f.sha(OUT / "protocol.json")
    expected = 9216 if stage == "training" else 55296
    assert counts.shape == (expected, SIZE) and labels.shape == (expected,)
    assert np.all((counts >= 0) & (counts <= MID - LEFT))
    dest = OUT / f"{stage}_counts.npz"
    data = dict(target_counts=counts.astype(np.int16), source_call=labels, target_indices=target, target_root_ids=root_ids)
    if dest.exists():
        with np.load(dest) as saved:
            for name, value in data.items():
                np.testing.assert_array_equal(saved[name], value)
    else:
        save_npz(dest, data)
    audit.update(rows=expected, cells=SIZE, windows_steps=[[LEFT, MID], [MID, RIGHT]], target_delay_steps=0,
                 source_delay_steps=DELAY, plan=f.sha(OUT / "PLAN.md"), extractor=f.sha(Path(__file__)),
                 prior_protocol=f.sha(P41 / "protocol.json"), counts=f.sha(dest))
    f.old.freeze(OUT / f"{stage}_extraction.json", audit)
    print(f"{stage}: {expected} observations, {SIZE} target cells; block hashes and source calls verified", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["training", "test"])
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    run(args.stage, args.workers)
