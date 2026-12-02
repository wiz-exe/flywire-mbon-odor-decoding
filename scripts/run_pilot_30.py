"""Acquire new, independent recipient and donor blocks after the late reader is frozen."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from flygwt import config, lif
from fit_pilot_30 import OUT, fit, f, p29

native, recorders = p29.native, p29.previous
N, RECIPIENT, DONOR, BOOT = 384, 2026122401, 2026122402, 2026122403
ROLES = {"recipient":RECIPIENT,"donor":DONOR}
CONDITIONS = p29.CONDITIONS


def path(block,kind="recipient"):
    return OUT/kind/f"block_{block:03}.npz"


def initialize(folder, groups, measured, motors, targets):
    recorders.RECIPIENT,recorders.DONOR,recorders.path = RECIPIENT,DONOR,path
    native.setup(folder,groups,measured,motors,targets)


def acquire(workers):
    reader = fit()
    spec = f.old.read_json(p29.OUT/"protocol.json")
    assert spec["runner_sha256"]==f.sha(Path(p29.__file__)) and spec["parent_runner_sha256"]==f.sha(Path(recorders.__file__))
    assert spec["lif_params"]==asdict(f.PARAM) and spec["materialization"]==783
    assert spec["native_runner_sha256"]==f.sha(Path(native.__file__))
    assert spec["lif_sha256"]==f.sha(Path(lif.__file__)) and spec["engine_sha256"]==f.sha(Path(f.p6.engine.__file__))
    assert spec["source_sha256"]==f.p6.p2.pilot1.inputs(config.data_dir(),f.p6.p2.P1/"sources")
    assert spec["weights_sha256"]==reader["files"]["early_weights.npz"]
    for name,digest in spec["anatomy_files"].items():
        assert f.sha(p29.anatomy/name)==digest
    for q in OUT.parent.glob("pilot_*/protocol.json"):
        if q.parent!=OUT:
            prior = f.old.read_json(q)
            assert all(prior.get(k) not in (RECIPIENT,DONOR,BOOT) for k in ("seed","donor_seed","bootstrap_seed"))
    spec.update(parent_pilot=29,parent_protocol_sha256=f.sha(p29.OUT/"protocol.json"),parent_runner_sha256=spec["runner_sha256"],
                plan_sha256=reader["plan"],runner_sha256=f.sha(Path(__file__)),seed=RECIPIENT,donor_seed=DONOR,bootstrap_seed=BOOT,
                weights_sha256=reader["files"]["weights.npz"],early_weights_sha256=reader["files"]["early_weights.npz"],
                training_manifest_sha256=reader["files"]["training_manifest.csv"],training_presentations=reader["presentations"],
                training_sources=["pilot_27/raw","pilot_28/recipient"],training_blocks=reader["blocks"],
                reader="late-trained L1-normalized 96 MBON spike counts, ridge alpha=1",
                frozen_reader_sha256=f.sha(OUT/"frozen_reader.json"),readout_windows_ms={"late":[500,625]},
                replay_identity_windows_ms={"early":[375,500],"late":[500,625]},
                primary="late-trained reader, late-window independent same-minus-opposite adjusted pair score")
    f.old.freeze(OUT/"protocol.json",spec)
    stamp = f.sha(OUT/"protocol.json")
    jobs = []
    for role,seed in ROLES.items():
        path(1,role).parent.mkdir(exist_ok=True)
        for b in range(1,N+1):
            if path(b,role).exists():
                with np.load(path(b,role)) as z:
                    assert str(z["stamp"])==stamp and z["seed"].tolist()==[seed,b]
            else:
                jobs.append((b,role,stamp))
    if not jobs:
        return
    ids,net = f.p16.p9.read_model()
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    motors = np.array([groups[r].item() for r in f.p16.MOTORS])
    src,roster = [pd.read_csv(p29.anatomy/name) for name in ("sources.csv","readout_cells.csv")]
    targets = pd.read_csv(OUT/"targets.csv").model_index.to_numpy()
    assert len(targets)==96 and np.array_equal(targets,roster.loc[roster.pool=="MBON","model_index"])
    for table in (src,roster,pd.read_csv(p29.anatomy/"stimulus_motor_registry.csv")):
        assert np.array_equal(ids[table.model_index],table.root_id)
    measured = np.unique(np.r_[src.model_index,roster.model_index,motors])
    assert len(measured)==spec["recorded_cells"] and len(src)==10405
    with TemporaryDirectory(prefix="fly30_") as folder:
        for name in ("indptr","indices","weights"):
            np.save(Path(folder)/(name+".npy"),getattr(net,name))
        del net
        with ProcessPoolExecutor(workers,initializer=initialize,initargs=(folder,groups,measured,motors,targets)) as pool:
            jobs = sorted(jobs)
            futures = [pool.submit(recorders.record,*job) for job in jobs]
            for i,job in enumerate(as_completed(futures),1):
                job.result()
                if i%64==0 or i==len(jobs):
                    print(f"Native recordings {i}/{len(jobs)}",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=8)
    acquire(cli.parse_args().workers)
