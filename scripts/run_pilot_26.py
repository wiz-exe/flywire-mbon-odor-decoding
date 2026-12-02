"""Collect v783 afferent spikes and exact native MBON states at 375 ms."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from flygwt import lif, config
import run_pilot_25 as prior

f, p = prior.f, prior.p
OUT = prior.OUT.parent / "pilot_26"
N, SEED, BOOT = 384, 2026122001, 2026122002
LEFT, RIGHT, BIN = 3750, 5000, 250
ANATOMY = p.parent.OUT


def path(block, sub="raw"):
    return OUT / sub / f"block_{block:03}.npz"


def save_npz(dst, data):
    tmp = dst.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    tmp.replace(dst)


def setup(folder, groups, recorded, motors, targets):
    global MB
    f.p16.setup(folder, groups, recorded, motors)
    MB = targets


def simulate(block, stamp):
    prep = f.p6.PREP
    assert prep.params.bg_rate == 0 and np.all(prep.rest == prep.params.v0)
    assert np.all(prep.ref_inc[MB] == 22)
    raw = dict(seed=[SEED, block], stamp=stamp, targets=MB)
    for odor in f.ODORS:
        groups = f.p6.p2.GROUPS
        t, n = f.p6.combine(*(f.p6.draw(SEED, block, 1, groups[odor+"_"+side], 50, 5000) for side in f.p6.SIDES))
        valid = t >= 1250
        t, n = t[valid] - 1250, n[valid]
        raw["drive_"+odor+"_t"], raw["drive_"+odor+"_n"] = t, n
        ref_state = f.p6.engine.initial(prep)
        times, cells = [], []
        start = 0
        for duration in f.DURATIONS:
            end = duration * 10
            take = (t >= start) & (t < end)
            ref_state, steps, neurons = f.p6.engine.advance(ref_state, prep, end-start, (t[take]-start, n[take]))
            s, c = f.prior.prev.retained(steps, neurons)
            times.append(s + start)
            cells.append(c)
            gap = LEFT - end
            if gap:
                boundary, s, c = f.p6.engine.advance(ref_state, prep, gap, f.p6.EMPTY)
                part_t, part_n = f.prior.prev.retained(s, c)
            else:
                boundary = ref_state
                part_t, part_n = np.empty(0, np.int32), np.empty(0, np.int32)
            key = f"{duration}_{odor}"
            raw["v_"+key] = boundary.voltage[MB]
            raw["g_"+key] = boundary.conductance[MB]
            raw["r_"+key] = boundary.refractory_end[MB]
            _, s, c = f.p6.engine.advance(boundary, prep, 5000-gap, f.p6.EMPTY)
            last_t, last_n = f.prior.prev.retained(s, c)
            raw["blank_"+key+"_t"] = np.r_[part_t, last_t+gap]
            raw["blank_"+key+"_n"] = np.r_[part_n, last_n]
            start = end
        raw["ref_"+odor+"_t"], raw["ref_"+odor+"_n"] = np.concatenate(times), np.concatenate(cells)
    save_npz(path(block), raw)


def main(workers):
    parent = f.old.read_json(prior.OUT/"protocol.json")
    assert parent["materialization"] == 783 and parent["lif_params"] == asdict(f.PARAM)
    assert parent["runner_sha256"] == f.sha(Path(prior.__file__))
    assert parent["lif_sha256"] == f.sha(Path(lif.__file__)) and parent["engine_sha256"] == f.sha(Path(f.p6.engine.__file__))
    assert parent["source_sha256"] == f.p6.p2.pilot1.inputs(config.data_dir(), f.p6.p2.P1/"sources")
    for name, sha in parent["anatomy_files"].items():
        assert f.sha(ANATOMY/name) == sha
    for file in OUT.parent.glob("pilot_*/protocol.json"):
        if file.parent != OUT:
            assert f.old.read_json(file).get("seed") != SEED
    weights = OUT/"weights.npz"
    if not weights.exists():
        copyfile(prior.OUT/weights.name, weights)
    assert parent["weights_sha256"] == f.sha(weights) == f.sha(prior.OUT/weights.name)
    ids, net = f.p16.p9.read_model()
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    motors = np.array([groups[r].item() for r in f.p16.MOTORS])
    src = pd.read_csv(ANATOMY/"sources.csv")
    roster = pd.read_csv(ANATOMY/"readout_cells.csv")
    mb = roster[roster.pool=="MBON"].copy()
    targets = mb.model_index.to_numpy()
    assert len(targets) == 96 and np.all(np.diff(targets) > 0)
    for table in (src, roster, pd.read_csv(ANATOMY/"stimulus_motor_registry.csv")):
        assert np.array_equal(ids[table.model_index], table.root_id)
    recorded = np.unique(np.r_[src.model_index, roster.model_index, motors])
    assert len(recorded) == parent["recorded_cells"] and len(src) == 10405
    mb.to_csv(OUT/"targets.csv", index=False)
    spec = parent.copy()
    spec.pop("parent_frozen_sha256")
    spec.update(parent_pilot=25, parent_protocol_sha256=f.sha(prior.OUT/"protocol.json"),
                parent_runner_sha256=parent["runner_sha256"], runner_sha256=f.sha(Path(__file__)),
                plan_sha256=f.sha(OUT/"PLAN.md"), seed=SEED, blocks=N, bootstrap_seed=BOOT,
                targets_sha256=f.sha(OUT/"targets.csv"), reader="fixed MBON spike counts",
                checkpoint_step=LEFT, last_step_exclusive=RIGHT, bin_steps=BIN,
                intervention="permute recorded arrivals before refractory gating; local open-loop MBON replay",
                identity_gate="all chronological target spike cells and steps must match")
    f.old.freeze(OUT/"protocol.json", spec)
    stamp = f.sha(OUT/"protocol.json")
    path(1).parent.mkdir(exist_ok=True)
    pending = []
    for b in range(1, N+1):
        if path(b).exists():
            with np.load(path(b)) as z:
                assert z["seed"].tolist() == [SEED,b] and str(z["stamp"]) == stamp
        else:
            pending.append(b)
    if not pending:
        return
    print("New native recordings scheduled:", len(pending), flush=True)
    with TemporaryDirectory(prefix="fly26_") as folder:
        for name in ("indptr","indices","weights"):
            np.save(Path(folder)/(name+".npy"), getattr(net,name))
        del net
        with ProcessPoolExecutor(workers, initializer=setup, initargs=(folder,groups,recorded,motors,targets)) as pool:
            for i, job in enumerate(as_completed([pool.submit(simulate,b,stamp) for b in pending]),1):
                job.result()
                if i % 32 == 0 or i == len(pending):
                    print(f"Recorded {i}/{len(pending)} blocks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args().workers)
