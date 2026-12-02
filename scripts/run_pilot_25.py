"""Replicate the fixed Pilot 24 order contrast with new whole-brain seed blocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from flygwt import config, lif
import pilot_24_features as p
import run_pilot_24 as previous_run

f = p.f
OUT = p.OUT.parent / "pilot_25"
N, SEED, BOOT = 384, 2026121901, 2026121902


def raw_path(block):
    return OUT / "raw" / f"block_{block:03}.npz"


def worker_setup(folder, groups, measured, motors):
    # Only redirect the archived simulator's seed and output in the worker process.
    # Its dynamics, matching, recording code and model parameters are identical.
    previous_run.p.SEED = SEED
    previous_run.p.OUT = OUT
    f.p16.setup(folder, groups, measured, motors)


def freeze():
    prior = f.old.read_json(p.OUT / "protocol.json")
    lock = f.old.read_json(p.OUT / "frozen_readers.json")
    assert prior["frozen_sha256"] == f.sha(p.OUT / "frozen_readers.json")
    assert prior["runner_sha256"] == f.sha(Path(previous_run.__file__))
    assert lock["feature_code_sha256"] == f.sha(Path(p.__file__))
    for name, digest in lock["files"].items():
        assert f.sha(p.OUT / name) == digest
    for name, digest in prior["anatomy_files"].items():
        assert f.sha(p.parent.OUT / name) == digest
    assert prior["materialization"] == 783 and prior["lif_params"] == asdict(f.PARAM)
    assert prior["lif_sha256"] == f.sha(Path(lif.__file__))
    assert prior["engine_sha256"] == f.sha(Path(f.p6.engine.__file__))
    assert prior["source_sha256"] == f.p6.p2.pilot1.inputs(config.data_dir(), f.p6.p2.P1 / "sources")
    for path in OUT.parent.glob("pilot_*/protocol.json"):
        if path.parent != OUT:
            assert f.old.read_json(path).get("seed") != SEED, path
    weights = OUT / "weights.npz"
    if not weights.exists():
        copyfile(p.OUT / weights.name, weights)
    assert f.sha(weights) == lock["files"][weights.name]
    spec = prior.copy()
    del spec["shuffle_seed"]
    spec.update(seed=SEED, blocks=N, bootstrap_seed=BOOT, bootstrap_draws=10000,
                plan_sha256=f.sha(OUT / "PLAN.md"), runner_sha256=f.sha(Path(__file__)),
                parent_protocol_sha256=f.sha(p.OUT / "protocol.json"),
                parent_runner_sha256=prior["runner_sha256"], parent_frozen_sha256=prior["frozen_sha256"],
                weights_sha256=f.sha(weights), training_presentations=lock["training_presentations"],
                tie_tolerance=lock["tie_tolerance"], parent_pilot=24, permutations=119,
                primary="ordered_minus_mean_nonidentity_pair_excess",
                decision="lower endpoint of paired 95 percent block bootstrap interval > 0")
    del spec["frozen_sha256"]
    f.old.freeze(OUT / "protocol.json", spec)
    return f.sha(OUT / "protocol.json")


def main(workers):
    stamp = freeze()
    raw_path(1).parent.mkdir(exist_ok=True)
    jobs = []
    for b in range(1, N + 1):
        if raw_path(b).exists():
            with np.load(raw_path(b)) as z:
                assert str(z["stamp"]) == stamp and z["seed"].tolist() == [SEED, b]
        else:
            jobs.append(b)
    if not jobs:
        return
    ids, net = f.p16.p9.read_model()
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT / "cell_ids.csv"))
    motors = np.array([groups[r].item() for r in f.p16.MOTORS])
    sources, targets, registry = [pd.read_csv(p.parent.OUT / name) for name in
                                 ("sources.csv", "readout_cells.csv", "stimulus_motor_registry.csv")]
    for table in (sources, targets, registry):
        assert np.array_equal(ids[table.model_index], table.root_id)
    measured = np.unique(np.r_[sources.model_index, targets.model_index, motors])
    assert len(measured) == 10412 and (targets.pool == "MBON").sum() == 96
    print("Frozen reader verified. New blocks scheduled:", len(jobs), flush=True)
    with TemporaryDirectory(prefix="fly25_") as folder:
        for name in ("indptr", "indices", "weights"):
            np.save(Path(folder) / (name + ".npy"), getattr(net, name))
        del net
        with ProcessPoolExecutor(workers, initializer=worker_setup,
                                 initargs=(folder, groups, measured, motors)) as pool:
            jobs_done = [pool.submit(previous_run.simulate, b, stamp) for b in jobs]
            for i, job in enumerate(as_completed(jobs_done), 1):
                job.result()
                if i % 32 == 0 or i == len(jobs):
                    print(f"Completed {i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args().workers)
