"""Run an independent fixed-size replication with the exact frozen Pilot 35 readers."""
import argparse
from pathlib import Path
from shutil import copyfile
from dataclasses import asdict
from flygwt import lif, config
import run_pilot_35 as acquisition

OLD=acquisition.OUT
OUT=OLD.parent/"pilot_36"
N,RECIPIENT,DONOR,BOOT=6144,2026123001,2026123002,2026123003
f=acquisition.f


def path(block,role):
    return OUT/role/f"block_{block:03}.npz"


def freeze():
    old=f.old.read_json(OLD/"protocol.json")
    assert old["runner"]==f.sha(Path(acquisition.__file__))
    assert old["materialization"]==783 and old["lif_params"]==asdict(f.PARAM)
    assert old["windows_steps"]==[[3750,5000],[5000,6250]] and old["delay_steps"]==18
    assert old["bootstrap_draws"]==10000 and old["quantiles"]==[.0125,.9875]
    assert old["threshold"]==0 and old["tie_tolerance"]==1e-10 and old["zero_vector"]=="tie"
    origin=acquisition.parent.previous
    original=f.old.read_json(origin.OUT/"protocol.json")
    assert original["source_sha256"]==f.p6.p2.pilot1.inputs(config.data_dir(),f.p6.p2.P1/"sources")
    assert original["lif_sha256"]==f.sha(Path(lif.__file__)) and original["engine_sha256"]==f.sha(Path(f.p6.engine.__file__))
    assert old["parent_protocol"]==f.sha(acquisition.parent.OUT/"protocol.json")
    earlier=f.old.read_json(acquisition.parent.OUT/"protocol.json")
    assert earlier["runner"]==f.sha(Path(acquisition.parent.__file__))
    assert earlier["native_runner"]==f.sha(Path(acquisition.parent.native.__file__))
    assert earlier["donor_runner"]==f.sha(Path(acquisition.parent.recorders.__file__))
    for other in OUT.parent.glob("pilot_*/protocol.json"):
        if other.parent!=OUT:
            s=f.old.read_json(other)
            assert not {s.get(k) for k in ("seed","donor_seed","bootstrap_seed")}.intersection([RECIPIENT,DONOR,BOOT])
    files=dict(old["controls"],**{"input_reader.npz":old["reader"],"anatomy_lock.json":old["anatomy"]})
    for name,h in files.items():
        assert f.sha(OLD/name)==h
        if not (OUT/name).exists():
            copyfile(OLD/name,OUT/name)
        assert f.sha(OUT/name)==h
    for key,file in (("training","training_inputs.npz"),("training_trials","training_trials.csv")):
        assert f.sha(OLD/file)==old[key]
    s=dict(old,parent=35,parent_protocol=f.sha(OLD/"protocol.json"),seed=RECIPIENT,donor_seed=DONOR,
           bootstrap_seed=BOOT,blocks=N,plan=f.sha(OUT/"PLAN.md"),runner=f.sha(Path(__file__)),
           native_acquisition=old["runner"],reader_refit=False,validation_blocks_from_prior=0)
    f.old.freeze(OUT/"protocol.json",s)
    return s


def record(b,role,seed,stamp):
    acquisition.parent.OUT=OUT
    acquisition.parent.record(b,role,seed,stamp)


def run(workers):
    acquisition.OUT,acquisition.N,acquisition.RECIPIENT,acquisition.DONOR=OUT,N,RECIPIENT,DONOR
    acquisition.freeze,acquisition.record=freeze,record
    acquisition.acquire(workers)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=12)
    run(cli.parse_args().workers)
