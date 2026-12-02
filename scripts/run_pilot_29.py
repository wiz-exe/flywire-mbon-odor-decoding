"""Acquire fresh recipient/donor blocks using the frozen Pilot 28 recording process."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from flygwt import config, lif
import run_pilot_28 as previous

native, f, anatomy = previous.native, previous.f, previous.anatomy
OUT = previous.OUT.parent / "pilot_29"
N, RECIPIENT, DONOR, BOOT = 384, 2026122301, 2026122302, 2026122303
ROLES = {"recipient": RECIPIENT, "donor": DONOR}
LEFT, MID, RIGHT = 3750, 5000, 6250
WINDOWS = (("early", LEFT, MID), ("late", MID, RIGHT))
CONDITIONS = ("recipient_own", "donor_same", "donor_opposite")


def path(block, kind="recipient"):
    return OUT / kind / f"block_{block:03}.npz"


def initialize(folder, groups, measured, motors, targets):
    # Acquisition is identical to Pilot 28. Only the two independent streams and destination change.
    previous.RECIPIENT, previous.DONOR, previous.path = RECIPIENT, DONOR, path
    native.setup(folder, groups, measured, motors, targets)


def main(workers):
    prior = previous.OUT
    spec = f.old.read_json(prior / "protocol.json")
    assert spec["materialization"] == 783 and spec["lif_params"] == asdict(f.PARAM)
    assert spec["runner_sha256"] == f.sha(Path(previous.__file__))
    assert spec["native_runner_sha256"] == f.sha(Path(native.__file__))
    assert spec["lif_sha256"] == f.sha(Path(lif.__file__)) and spec["engine_sha256"] == f.sha(Path(f.p6.engine.__file__))
    assert spec["source_sha256"] == f.p6.p2.pilot1.inputs(config.data_dir(), f.p6.p2.P1/"sources")
    for name, digest in spec["anatomy_files"].items():
        assert f.sha(anatomy/name) == digest
    for q in OUT.parent.glob("pilot_*/protocol.json"):
        if q.parent != OUT:
            old = f.old.read_json(q)
            assert all(old.get(k) not in (RECIPIENT, DONOR, BOOT) for k in ("seed","donor_seed","bootstrap_seed"))
    for name, key in (("weights.npz","weights_sha256"),("targets.csv","targets_sha256")):
        if not (OUT/name).exists():
            copyfile(prior/name, OUT/name)
        assert f.sha(prior/name) == f.sha(OUT/name) == spec[key]
    spec.update(parent_pilot=28, parent_protocol_sha256=f.sha(prior/"protocol.json"),
                parent_runner_sha256=spec["runner_sha256"], runner_sha256=f.sha(Path(__file__)),
                plan_sha256=f.sha(OUT/"PLAN.md"), seed=RECIPIENT, donor_seed=DONOR, bootstrap_seed=BOOT,
                blocks=N, last_step_exclusive=RIGHT, window_from_onset_ms=[375,625],
                readout_windows_ms={"early":[375,500],"late":[500,625]}, transfer_steps=[LEFT],
                primary="late_independent_same_minus_opposite_adjusted_pair_score",
                intervention="one initialization at 375 ms per replay; uninterrupted native recipient arrivals to 625 ms")
    f.old.freeze(OUT/"protocol.json",spec)
    stamp = f.sha(OUT/"protocol.json")
    for role in ROLES:
        path(1,role).parent.mkdir(exist_ok=True)
    jobs = []
    for b in range(1,N+1):
        for role,seed in ROLES.items():
            if path(b,role).exists():
                with np.load(path(b,role)) as z:
                    assert str(z["stamp"]) == stamp and z["seed"].tolist() == [seed,b]
            else:
                jobs.append((b,role,stamp))
    if not jobs:
        return
    ids,net = f.p16.p9.read_model()
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    motors = np.array([groups[r].item() for r in f.p16.MOTORS])
    src,roster = [pd.read_csv(anatomy/name) for name in ("sources.csv","readout_cells.csv")]
    targets = pd.read_csv(OUT/"targets.csv").model_index.to_numpy()
    assert len(targets)==96 and np.array_equal(targets,roster.loc[roster.pool=="MBON","model_index"])
    for table in (src,roster,pd.read_csv(anatomy/"stimulus_motor_registry.csv")):
        assert np.array_equal(ids[table.model_index],table.root_id)
    measured = np.unique(np.r_[src.model_index,roster.model_index,motors])
    assert len(measured)==spec["recorded_cells"] and len(src)==10405
    print("Scheduled native role recordings:",len(jobs),flush=True)
    with TemporaryDirectory(prefix="fly29_") as folder:
        for name in ("indptr","indices","weights"):
            np.save(Path(folder)/(name+".npy"),getattr(net,name))
        del net
        with ProcessPoolExecutor(workers,initializer=initialize,initargs=(folder,groups,measured,motors,targets)) as pool:
            futures = [pool.submit(previous.record,*job) for job in jobs]
            for i,job in enumerate(as_completed(futures),1):
                job.result()
                if i%64==0 or i==len(jobs):
                    print(f"Recorded {i}/{len(jobs)}",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=8)
    main(cli.parse_args().workers)
