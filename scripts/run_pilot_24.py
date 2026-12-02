"""Run held-out paired odor references with the Pilot 23 v783 activity recording."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from flygwt import config,lif
import pilot_24_features as p

f,OUT = p.f,p.OUT


def simulate(block,stamp):
    prep = f.p6.PREP
    assert prep.params.bg_rate==0 and np.all(prep.rest==prep.params.v0)
    raw = dict(seed=[p.SEED,block],stamp=stamp)
    for ref in f.ODORS:
        groups = f.p6.p2.GROUPS
        t,n = f.p6.combine(*(f.p6.draw(p.SEED,block,1,groups[f"{ref}_{side}"],50,5000) for side in f.p6.SIDES))
        use = t>=1250
        t,n = t[use]-1250,n[use]
        raw["drive_"+ref+"_t"],raw["drive_"+ref+"_n"] = t,n
        state = f.p6.engine.initial(prep)
        times,cells = [],[]
        start = 0
        for d in f.DURATIONS:
            end = 10*d
            take = (t>=start)&(t<end)
            state,steps,neurons = f.p6.engine.advance(state,prep,end-start,(t[take]-start,n[take]))
            a,b = f.prior.prev.retained(steps,neurons)
            times.append(a+start)
            cells.append(b)
            _,steps,neurons = f.p6.engine.advance(state,prep,5000,f.p6.EMPTY)
            raw[f"blank_{d}_{ref}_t"],raw[f"blank_{d}_{ref}_n"] = f.prior.prev.retained(steps,neurons)
            start = end
        raw["ref_"+ref+"_t"],raw["ref_"+ref+"_n"] = np.concatenate(times),np.concatenate(cells)
    path = p.raw_path(block)
    with path.with_suffix(".tmp").open("wb") as h:
        np.savez_compressed(h,**raw)
    path.with_suffix(".tmp").replace(path)


def main(workers):
    base = p.parent.OUT
    prev = f.old.read_json(base/"protocol.json")
    lock = f.old.read_json(OUT/"frozen_readers.json")
    assert lock["seed"]==p.SEED and lock["blocks"]==p.N and lock["parent_protocol_sha256"]==f.sha(base/"protocol.json")
    assert prev["materialization"]==783 and prev["lif_params"]==asdict(f.PARAM)
    assert prev["lif_sha256"]==f.sha(Path(lif.__file__)) and prev["engine_sha256"]==f.sha(Path(f.p6.engine.__file__))
    assert prev["source_sha256"]==f.p6.p2.pilot1.inputs(config.data_dir(),f.p6.p2.P1/"sources")
    assert prev["runner_sha256"]==f.sha(Path(p.parent.__file__))
    assert lock["plan_sha256"]==f.sha(OUT/"PLAN.md") and lock["feature_code_sha256"]==f.sha(Path(p.__file__))
    for name,digest in lock["files"].items():
        assert f.sha(OUT/name)==digest
    assert p.SEED not in [*f.old.OLD.values(),p.parent.SEED,p.parent.prev.SEED,f.SEED,f.prior.SEED,f.old.SEED,
                          f.old.read_json(f.prior.prev.OUT/"protocol.json")["seed"]]
    ids,net = f.p16.p9.read_model()
    for name in ("readout_cells.csv","sources.csv","stimulus_motor_registry.csv","edges.csv","anatomy.json"):
        assert prev["files"][name]==f.sha(base/name)
    roster = pd.read_csv(base/"readout_cells.csv")
    source = pd.read_csv(base/"sources.csv")
    for table in (roster,source,pd.read_csv(base/"stimulus_motor_registry.csv")):
        assert np.array_equal(ids[table.model_index],table.root_id)
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    motors = np.array([groups[r].item() for r in f.p16.MOTORS])
    measured = np.unique(np.r_[source.model_index,roster.model_index,motors])
    assert len(measured)==prev["recorded_cells"]
    spec = {k:prev[k] for k in ("materialization","annotation","lif_params","lif_sha256","engine_sha256","source_sha256",
        "refractory_zero","rest_ms","probe_ms","post_ms","step_ms","native_rate_Hz","cells_per_antenna","window_from_onset_ms",
        "recorded_cells","reference_durations_ms","reference_input","reference_odors","probes")}
    spec.update(seed=p.SEED,blocks=p.N,bin_edges_ms=lock["slots_ms"],bootstrap_seed=p.BOOT,shuffle_seed=p.SHUFFLE,
        training_manifest_sha256=lock["files"]["training_raw_manifest.csv"],plan_sha256=lock["plan_sha256"],
        frozen_sha256=f.sha(OUT/"frozen_readers.json"),runner_sha256=f.sha(Path(__file__)),
        parent_protocol_sha256=lock["parent_protocol_sha256"],anatomy_files={x:prev["files"][x] for x in
        ("sources.csv","readout_cells.csv","stimulus_motor_registry.csv","edges.csv","anatomy.json")},trials_per_block=6)
    f.old.freeze(OUT/"protocol.json",spec)
    stamp = f.sha(OUT/"protocol.json")
    p.raw_path(1).parent.mkdir(exist_ok=True)
    jobs = []
    for b in range(1,p.N+1):
        path = p.raw_path(b)
        if path.exists():
            with np.load(path) as z:
                assert str(z["stamp"])==stamp and z["seed"].tolist()==[p.SEED,b]
        else:
            jobs.append(b)
    if jobs:
        with TemporaryDirectory(prefix="fly24_") as folder:
            for name in ("indptr","indices","weights"):
                np.save(Path(folder)/(name+".npy"),getattr(net,name))
            del net
            with ProcessPoolExecutor(workers,initializer=f.p16.setup,initargs=(folder,groups,measured,motors)) as pool:
                for i,job in enumerate(as_completed([pool.submit(simulate,b,stamp) for b in jobs]),1):
                    job.result()
                    if i%24==0:
                        print("Completed",i,"/",len(jobs),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    main(parser.parse_args().workers)
