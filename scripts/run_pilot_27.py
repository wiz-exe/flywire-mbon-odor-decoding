"""Collect new matched whole-brain records with the exact Pilot 26 acquisition."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from flygwt import config, lif
import run_pilot_26 as native

f, p = native.f, native.p
OUT = native.OUT.parent / "pilot_27"
ANATOMY = native.ANATOMY
N, SEED, BOOT = 384, 2026122101, 2026122102


def path(block, kind="raw"):
    return OUT / kind / f"block_{block:03}.npz"


def worker_setup(folder, groups, recorded, motors, targets):
    # The archived acquisition has a seed and an output directory as worker-local settings.
    native.SEED, native.OUT = SEED, OUT
    native.setup(folder, groups, recorded, motors, targets)


def main(workers):
    parent = native.OUT
    old = f.old.read_json(parent / "protocol.json")
    assert old["runner_sha256"] == f.sha(Path(native.__file__))
    assert old["materialization"] == 783 and old["lif_params"] == asdict(f.PARAM)
    assert old["lif_sha256"] == f.sha(Path(lif.__file__)) and old["engine_sha256"] == f.sha(Path(f.p6.engine.__file__))
    assert old["source_sha256"] == f.p6.p2.pilot1.inputs(config.data_dir(), f.p6.p2.P1/"sources")
    for name, digest in old["anatomy_files"].items():
        assert f.sha(ANATOMY/name) == digest
    for filename in OUT.parent.glob("pilot_*/protocol.json"):
        if filename.parent != OUT:
            assert f.old.read_json(filename).get("seed") != SEED
    for name, key in (("weights.npz","weights_sha256"),("targets.csv","targets_sha256")):
        assert f.sha(parent/name) == old[key]
        if not (OUT/name).exists():
            copyfile(parent/name, OUT/name)
        assert f.sha(OUT/name) == old[key]
    spec = {k:v for k,v in old.items() if k not in ("permutations","bin_edges_ms","bin_steps")}
    spec.update(parent_pilot=26, parent_protocol_sha256=f.sha(parent/"protocol.json"),
                parent_runner_sha256=old["runner_sha256"], runner_sha256=f.sha(Path(__file__)),
                plan_sha256=f.sha(OUT/"PLAN.md"), seed=SEED, blocks=N, bootstrap_seed=BOOT,
                state_components=["voltage_mV","synaptic_state_mV","remaining_refractory_steps"],
                crossed_factors=["input_odor","state_odor"], class_label="input_odor",
                intervention="chronological open-loop afferents crossed with the same-duration paired donor state",
                primary="own_state_minus_other_state_adjusted_pair_score")
    f.old.freeze(OUT/"protocol.json", spec)
    stamp = f.sha(OUT/"protocol.json")
    path(1).parent.mkdir(exist_ok=True)
    pending = []
    for b in range(1,N+1):
        if path(b).exists():
            with np.load(path(b)) as z:
                assert str(z["stamp"]) == stamp and z["seed"].tolist() == [SEED,b]
        else:
            pending.append(b)
    if not pending:
        return
    ids, net = f.p16.p9.read_model()
    src = pd.read_csv(ANATOMY/"sources.csv")
    roster = pd.read_csv(ANATOMY/"readout_cells.csv")
    targets = pd.read_csv(OUT/"targets.csv").model_index.to_numpy()
    assert np.array_equal(targets,roster.loc[roster.pool=="MBON","model_index"]) and len(targets)==96
    for table in (src,roster,pd.read_csv(ANATOMY/"stimulus_motor_registry.csv")):
        assert np.array_equal(ids[table.model_index], table.root_id)
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    motors = np.array([groups[r].item() for r in f.p16.MOTORS])
    recorded = np.unique(np.r_[src.model_index,roster.model_index,motors])
    assert len(recorded)==spec["recorded_cells"] and len(src)==10405
    print("Scheduled",len(pending),"new native blocks",flush=True)
    with TemporaryDirectory(prefix="fly27_") as folder:
        for name in ("indptr","indices","weights"):
            np.save(Path(folder)/(name+".npy"),getattr(net,name))
        del net
        with ProcessPoolExecutor(workers,initializer=worker_setup,initargs=(folder,groups,recorded,motors,targets)) as pool:
            for i,job in enumerate(as_completed([pool.submit(native.simulate,b,stamp) for b in pending]),1):
                job.result()
                if i%32==0 or i==len(pending):
                    print(f"Recorded {i}/{len(pending)}",flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=8)
    main(cli.parse_args().workers)
