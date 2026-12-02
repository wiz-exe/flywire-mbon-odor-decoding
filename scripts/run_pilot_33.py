"""Collect held-out Pilot 33 roles with the previously validated recording kernels."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from flygwt import config,lif
from shutil import copyfile
import run_pilot_32 as parent

f = parent.f
OUT = parent.OUT.parent/"pilot_33"

native,recorders,p29 = parent.native,parent.recorders,parent.p29
N,RECIPIENT,DONOR,BOOT = 1536,2026122701,2026122702,2026122703
ROLES = {"recipient":RECIPIENT,"donor":DONOR}
CONDITIONS = parent.CONDITIONS


def path(block,kind="recipient"):
    return OUT/kind/f"block_{block:03}.npz"


def initialize(folder,groups,measured,motors,targets):
    recorders.RECIPIENT,recorders.DONOR,recorders.path = RECIPIENT,DONOR,path
    native.setup(folder,groups,measured,motors,targets)


def acquire(workers):
    old = parent.OUT
    spec = f.old.read_json(old/"protocol.json")
    assert spec["materialization"]==783 and spec["lif_params"]==asdict(f.PARAM)
    assert spec["runner_sha256"]==f.sha(Path(parent.__file__)) and spec["native_runner_sha256"]==f.sha(Path(native.__file__))
    assert spec["engine_sha256"]==f.sha(Path(f.p6.engine.__file__)) and spec["lif_sha256"]==f.sha(Path(lif.__file__))
    assert spec["source_sha256"]==f.p6.p2.pilot1.inputs(config.data_dir(),f.p6.p2.P1/"sources")
    lock = old/"frozen_readers.json"
    assert f.sha(lock)==spec["frozen_reader_sha256"]
    frozen = f.old.read_json(lock)
    files = dict(frozen["files"], **{"frozen_readers.json":spec["frozen_reader_sha256"]})
    for name,digest in files.items():
        assert f.sha(old/name)==digest
        target = OUT/name
        if not target.exists():
            copyfile(old/name,target)
        assert f.sha(target)==digest
    for name,digest in spec["anatomy_files"].items():
        assert f.sha(p29.anatomy/name)==digest
    for q in OUT.parent.glob("pilot_*/protocol.json"):
        if q.parent!=OUT:
            other = f.old.read_json(q)
            assert all(other.get(k) not in (RECIPIENT,DONOR,BOOT) for k in ("seed","donor_seed","bootstrap_seed"))
    spec.update(blocks=N,parent_pilot=32,parent_protocol_sha256=f.sha(old/"protocol.json"),parent_runner_sha256=spec["runner_sha256"],
                runner_sha256=f.sha(Path(__file__)),seed=RECIPIENT,donor_seed=DONOR,bootstrap_seed=BOOT,
                plan_sha256=f.sha(OUT/"PLAN.md"),frozen_reader_sha256=f.sha(OUT/"frozen_readers.json"),
                weights_sha256=frozen["files"]["weights.npz"],early_weights_sha256=frozen["files"]["early_weights.npz"],
                training_windows_ms=frozen["windows_ms"],readout_windows_ms=frozen["windows_ms"],
                pooled_weights_sha256=frozen["files"]["pooled_weights.npz"],training_row_weight=.5,
                reader="single time-blind normalized-count reader, common center, 96 weights, ridge alpha=1",
                simultaneous_interval="paired block percentile bootstrap, 10000 common draws; two 97.5% Bonferroni intervals",
                decision="both pooled same-minus-opposite lower confidence bounds > 0",
                primary="pooled-reader same-minus-opposite adjusted pair gain positive in BOTH early and late windows")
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
    with TemporaryDirectory(prefix="fly33_") as folder:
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
    cli.add_argument("--workers",type=int,default=12)
    acquire(cli.parse_args().workers)
