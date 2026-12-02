"""Freeze the training-only affine offsets and generate new Pilot 38 whole-brain paired records."""
import argparse
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
import numpy as np
import pandas as pd
from flygwt import lif,config
from check_pilot_25 import presentations
import run_pilot_36 as p36
import run_pilot_37 as p37

acq=p36.acquisition
f=p36.f
P35,P36,P37=p36.OLD,p36.OUT,p37.OUT
OUT=P37.parent/"pilot_38"
N,RECIPIENT,DONOR,BOOT=6144,2026123101,2026123102,2026123103


def path(block,role):
    return OUT/role/f"block_{block:03}.npz"


def training():
    old=f.old.read_json(P35/"protocol.json")
    train=acq.parent.TRAIN
    assert old["training_manifest"]==f.sha(acq.parent.previous.OUT/"training_manifest.csv")
    assert set(train.pilot)=={27,28} and train.groupby("pilot").size().tolist()==[384,384]
    with np.load(OUT/"recovery_reader.npz") as reader:
        mb=reader["source_indices"]
        W=reader["signed_weights"]
        residual=reader["source_directions"]-reader["projected_directions"]
    counts=[]
    for row in train.itertuples():
        src=OUT.parent/row.source
        assert f.sha(src)==row.sha256
        with np.load(src) as z:
            assert np.array_equal(z["targets"],mb) and z["seed"].tolist()==[row.seed,row.block] and str(z["stamp"])==row.protocol
            epochs={k:z[k] for k in z.files if k.startswith(("ref_","blank_"))}
            for _,_,t,n in presentations(epochs):
                use=(t>=3732)&(t<6232)&np.isin(n,mb)
                counts.append(acq.delayed_counts(t[use],np.searchsorted(mb,n[use])))
    counts=np.array(counts,dtype=np.int16)
    assert counts.shape==(4608,2,96) and old["training"]==f.sha(P35/"training_inputs.npz")
    with np.load(P35/"training_inputs.npz") as z:
        assert np.array_equal(counts@W,z["signed_synapse_units"])
    average=counts.mean(axis=(0,1))
    constants=average@residual
    np.savez_compressed(OUT/"training_arrivals.npz",counts=counts,source_indices=mb)
    np.savez_compressed(OUT/"fixed_correction.npz",mean_source=average,offsets=constants,source_indices=mb)
    return dict(training_pilots=[27,28],training_blocks=len(train),training_presentations=len(counts),training_windows=2*len(counts),
                training_manifest=old["training_manifest"],training_arrivals=f.sha(OUT/"training_arrivals.npz"),
                correction=f.sha(OUT/"fixed_correction.npz"),numerator_offset=float(constants[0]),total_offset=float(constants[1]))


def freeze():
    p=f.old.read_json(P36/"protocol.json")
    parent=f.old.read_json(P37/"protocol.json")
    assert parent["parent_protocol"]==f.sha(P36/"protocol.json") and parent["runner"]==f.sha(Path(p37.__file__))
    assert p["runner"]==f.sha(Path(p36.__file__)) and p["native_acquisition"]==f.sha(Path(acq.__file__))
    assert p["lif_params"]==asdict(f.PARAM) and p["materialization"]==783 and p["delay_steps"]==18
    original=f.old.read_json(acq.parent.previous.OUT/"protocol.json")
    assert original["lif_sha256"]==f.sha(Path(lif.__file__)) and original["engine_sha256"]==f.sha(Path(f.p6.engine.__file__))
    assert original["source_sha256"]==f.p6.p2.pilot1.inputs(config.data_dir(),f.p6.p2.P1/"sources")
    oldraw=f.old.read_json(acq.parent.OUT/"protocol.json")
    assert oldraw["runner"]==f.sha(Path(acq.parent.__file__)) and oldraw["native_runner"]==f.sha(Path(acq.parent.native.__file__))
    assert oldraw["donor_runner"]==f.sha(Path(acq.parent.recorders.__file__))
    for other in OUT.parent.glob("pilot_*/protocol.json"):
        if other.parent!=OUT:
            s=f.old.read_json(other)
            assert not {s.get(k) for k in ("seed","donor_seed","bootstrap_seed")}.intersection((RECIPIENT,DONOR,BOOT))
    files=dict(p["controls"],**{"input_reader.npz":p["reader"],"anatomy_lock.json":p["anatomy"],
                               "recovery_reader.npz":parent["projection"]})
    for name,h in files.items():
        src=(P37 if name=="recovery_reader.npz" else P36)/name
        assert f.sha(src)==h
        if not (OUT/name).exists():
            copyfile(src,OUT/name)
        assert f.sha(OUT/name)==h
    dst=OUT/"protocol.json"
    if dst.exists():
        spec=f.old.read_json(dst)
        assert spec["runner"]==f.sha(Path(__file__)) and spec["plan"]==f.sha(OUT/"PLAN.md")
        assert spec["correction"]==f.sha(OUT/"fixed_correction.npz") and spec["training_arrivals"]==f.sha(OUT/"training_arrivals.npz")
        return spec
    assert not path(1,"recipient").parent.exists() and not path(1,"donor").parent.exists()
    correction=training()
    spec=dict(p,parent=37,parent_protocol=f.sha(P37/"protocol.json"),native_parent=f.sha(P36/"protocol.json"),
              seed=RECIPIENT,donor_seed=DONOR,bootstrap_seed=BOOT,blocks=N,plan=f.sha(OUT/"PLAN.md"),
              projection=parent["projection"],runner=f.sha(Path(__file__)),primary="uncorrected Pilot 37 gain minus Pilot 35 gain",
              secondary="corrected minus uncorrected agreement and directional errors against aligned MBON",**{
                  k:v for k,v in correction.items() if k!="training_manifest"})
    assert spec["training_manifest"]==correction["training_manifest"]
    f.old.freeze(dst,spec)
    print("Frozen offsets:",spec["numerator_offset"],spec["total_offset"],flush=True)
    return spec


def record(b,role,seed,stamp):
    acq.parent.OUT=OUT
    acq.parent.record(b,role,seed,stamp)


def run(workers):
    acq.OUT,acq.N,acq.RECIPIENT,acq.DONOR=OUT,N,RECIPIENT,DONOR
    acq.freeze,acq.record=freeze,record
    acq.acquire(workers)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=12)
    run(cli.parse_args().workers)
