"""Replay historical blank probes with KC/MBON recording, then simulate held-out probes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from flygwt import config, lif
import run_pilot_16 as p16

BASE = p16.OUT.parent
OUT = BASE/"pilot_18"
OLD = {16:2026121001,17:2026121101}
SEED = 2026121201
N = 96
WIDTH = p16.BIN//2
ODORS = ("A","B")
ALL = ("A","B","blank")
POOLS = ("PN","KC","MBON")
sha, read_json, freeze = p16.p7.sha,p16.p7.read_json,p16.p7.freeze


def rawdir(pilot):
    return OUT/"raw" if pilot==18 else OUT/"training"/f"pilot_{pilot}"/"raw"


def prepare(training):
    first = read_json(BASE/"pilot_16"/"protocol.json")
    second = read_json(BASE/"pilot_17"/"protocol.json")
    fourth = read_json(BASE/"pilot_04a"/"protocol.json")
    for key in ("materialization","lif_params","source_sha256","files","refractory_zero","trials","sensory_threshold"):
        assert first[key]==second[key]
    assert first["materialization"]==fourth["materialization"]==783
    assert first["lif_params"]==asdict(lif.LIFParams()) and first["annotation"]==fourth["annotation_release"]
    assert sha(Path(p16.__file__))==first["runner_sha256"]==second["pilot16_runner_sha256"]
    assert sha(Path(lif.__file__))==first["lif_sha256"]
    assert sha(Path(p16.p6.engine.__file__))==first["engine_sha256"]
    assert sha(Path(p16.p6.__file__))==first["reader06_sha256"]
    assert first["source_sha256"]==p16.p6.p2.pilot1.inputs(config.data_dir(),p16.p6.p2.P1/"sources")
    assert first["files"]["cell_ids.csv"]==sha(BASE/"pilot_16"/"cell_ids.csv")
    assert first["files"]["motor_afferents.csv"]==sha(BASE/"pilot_16"/"motor_afferents.csv")
    assert fourth["ids_sha256"]==sha(BASE/"pilot_04a"/"cell_ids.csv")
    groups = p16.p6.make_groups(pd.read_csv(p16.p6.OUT/"cell_ids.csv"))
    ids,net = p16.p9.read_model()
    prior = pd.read_csv(BASE/"pilot_16"/"cell_ids.csv")
    older = pd.read_csv(BASE/"pilot_04a"/"cell_ids.csv")
    pns = prior[prior.pilot_role.isin(p16.PNS)].assign(pool="PN")
    memory = older[older.selected & older.role.isin(["KC","MBON"])].assign(pool=lambda x:x.role)
    roster = pd.concat([pns,memory])[["pool","root_id","supervoxel_id","model_index","cell_type","side"]]
    roster = roster.sort_values(["pool","model_index"]).reset_index(drop=True)
    assert roster.model_index.is_unique and np.array_equal(ids[roster.model_index],roster.root_id)
    assert roster.pool.value_counts().to_dict()=={"KC":5177,"MBON":96,"PN":4}
    assert set(pns.root_id)==set(older[older.role.isin(["pn_A","pn_B"]) & older.selected].root_id)
    ann = pd.read_csv(config.data_dir()/"Supplemental_file1_neuron_annotations.tsv",sep="\t",
                      usecols=["root_id","cell_class","cell_type","side"])
    audit = roster.merge(ann,on="root_id",validate="one_to_one",suffixes=("","_release"))
    assert len(audit)==len(roster)
    assert audit.cell_type.fillna("").equals(audit.cell_type_release.fillna(""))
    assert audit.side.fillna("").equals(audit.side_release.fillna(""))
    assert set(audit[audit.pool=="KC"].cell_class)=={"Kenyon_Cell"}
    assert set(audit[audit.pool=="MBON"].cell_class)=={"MBON"}
    historical = pd.read_csv(BASE/"pilot_16"/"motor_afferents.csv")
    shared = np.union1d(historical.pre,prior[prior.pilot_role.isin(p16.ROLES)].model_index)
    assert len(shared)==first["recorded_cells"]
    seen = np.union1d(shared,roster.model_index)
    motor = np.array(first["motor_indices"])
    if training:
        roster.to_csv(OUT/"readout_cells.csv",index=False)
        prior.to_csv(OUT/"stimulus_motor_registry.csv",index=False)
    else:
        assert pd.read_csv(OUT/"readout_cells.csv").equals(roster)
    schedule = [(r,p) for r in (ODORS if training else ALL) for p in (("blank",) if training else ALL)]
    spec = dict(materialization=783,annotation=first["annotation"],lif_params=first["lif_params"],
                source_sha256=first["source_sha256"],refractory_zero=first["refractory_zero"],
                motor_indices=motor.tolist(),sensory_threshold=first["sensory_threshold"],
                reference_order=list(ODORS if training else ALL),trials=[list(x) for x in schedule],
                epochs_ms=first["windows_ms"],analysis_windows_ms=[[0,125],[125,250]],primary_window=0,
                odor_Hz_per_cell=50,odor_cells_per_antenna=33,streams={"reference":1,"probe":2},
                blocks_per_seed=N,history_seeds={str(k):v for k,v in OLD.items()},validation_seed=SEED,
                retained_indices=seen.tolist(),historical_retained_count=len(shared),
                readout_roster_sha256=sha(OUT/"readout_cells.csv"),
                stimulus_motor_sha256=sha(OUT/"stimulus_motor_registry.csv"),plan_sha256=sha(OUT/"PLAN.md"),
                historical_protocols={str(k):sha(BASE/f"pilot_{k}"/"protocol.json") for k in OLD},
                runner_sha256=sha(Path(__file__)),pilot16_runner_sha256=first["runner_sha256"],
                lif_sha256=first["lif_sha256"],engine_sha256=first["engine_sha256"])
    for k in OLD:
        assert read_json(BASE/f"pilot_{k}"/"protocol.json")["seed"]==OLD[k]!=SEED
    protocol = OUT/("training_protocol.json" if training else "protocol.json")
    if not training:
        model = read_json(OUT/"frozen_readers.json")
        assert model["training_protocol_sha256"]==sha(OUT/"training_protocol.json")
        assert model["weights_sha256"]==sha(OUT/"weights.npz") and model["plan_sha256"]==spec["plan_sha256"]
        spec["frozen_readers_sha256"]=sha(OUT/"frozen_readers.json")
    freeze(protocol,spec)
    return net,(groups,seen,motor),sha(protocol)


def simulate(job):
    pilot,seed,block,stamp = job
    p16.OUT = rawdir(pilot).parent
    p16.SEED = seed
    p16.REFS = ODORS if pilot!=18 else ALL
    p16.PROBES = ("blank",) if pilot!=18 else ALL
    p16.SCHEDULE = [(r,p) for r in p16.REFS for p in p16.PROBES]
    return p16.simulate((block,stamp))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["training","validation"])
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    training = args.phase=="training"
    net,init,stamp = prepare(training)
    jobs = []
    for pilot,seed in (OLD if training else {18:SEED}).items():
        folder = rawdir(pilot)
        folder.mkdir(exist_ok=True,parents=True)
        for b in range(1,N+1):
            path = folder/f"block_{b:03}.npz"
            if path.exists():
                with np.load(path) as d:
                    assert str(d["stamp"])==stamp and d["seed"].tolist()==[seed,b]
            else:
                jobs.append((pilot,seed,b,stamp))
    if jobs:
        with tempfile.TemporaryDirectory(prefix="fly18_") as folder:
            for name in ("indices","indptr","weights"):
                np.save(Path(folder)/(name+".npy"),getattr(net,name))
            del net
            with ProcessPoolExecutor(args.workers,initializer=p16.setup,initargs=(folder,*init)) as pool:
                for i,result in enumerate(as_completed([pool.submit(simulate,job) for job in jobs]),1):
                    result.result()
                    if i%24==0:
                        print(args.phase,i,"/",len(jobs),flush=True)


if __name__=="__main__":
    main()
