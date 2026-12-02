"""Run paired reference/probe trials with a shared reference state and two cue delays."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
import tempfile
import numpy as np
import pandas as pd
from flygwt import config, lif
from fit_pilot_19 import OUT, SEED
import run_pilot_18 as old

P16 = old.p16
P6 = P16.p6
N = old.N
BIN = P16.BIN
HALF = BIN//2
FINE = HALF//5
ALL = old.ALL
GAPS = (0,125)
TRIALS = [(ref,gap,probe) for ref in ALL for gap in GAPS for probe in ALL]


def path_for(b):
    return OUT/"raw"/f"block_{b:03}.npz"


def get(raw,key):
    return raw[key+"_t"],raw[key+"_n"]


def prepare():
    prev = old.read_json(old.OUT/"protocol.json")
    fixed = old.read_json(OUT/"frozen_readers.json")
    assert fixed["plan_sha256"]==old.sha(OUT/"PLAN.md") and fixed["weights_sha256"]==old.sha(OUT/"weights.npz")
    assert fixed["seed"]==SEED and SEED not in [*fixed["training_seeds"],prev["validation_seed"]]
    assert prev["materialization"]==783 and prev["lif_params"]==asdict(lif.LIFParams())
    assert prev["lif_sha256"]==old.sha(Path(lif.__file__)) and prev["engine_sha256"]==old.sha(Path(P6.engine.__file__))
    assert prev["pilot16_runner_sha256"]==old.sha(Path(P16.__file__))
    assert old.read_json(P16.OUT/"protocol.json")["reader06_sha256"]==old.sha(Path(P6.__file__))
    assert prev["source_sha256"]==P6.p2.pilot1.inputs(config.data_dir(),P6.p2.P1/"sources")
    for name,tag in (("readout_cells.csv","readout_roster_sha256"),("stimulus_motor_registry.csv","stimulus_motor_sha256")):
        assert prev[tag]==old.sha(old.OUT/name)
        copyfile(old.OUT/name,OUT/name)
    roster = pd.read_csv(OUT/"readout_cells.csv")
    inputs = pd.read_csv(OUT/"stimulus_motor_registry.csv")
    groups = P6.make_groups(pd.read_csv(P6.OUT/"cell_ids.csv"))
    ids,net = P16.p9.read_model()
    assert np.array_equal(ids[roster.model_index],roster.root_id) and np.array_equal(ids[inputs.model_index],inputs.root_id)
    selected = np.union1d(roster.model_index.to_numpy(),prev["motor_indices"])
    assert len(selected)==5281 and fixed["roster_sha256"]==prev["readout_roster_sha256"]
    spec = dict(materialization=783,annotation=prev["annotation"],lif_params=prev["lif_params"],
        source_sha256=prev["source_sha256"],refractory_zero=prev["refractory_zero"],seed=SEED,blocks=N,
        lif_sha256=prev["lif_sha256"],engine_sha256=prev["engine_sha256"],pilot18_protocol_sha256=old.sha(old.OUT/"protocol.json"),
        runner_sha256=old.sha(Path(__file__)),frozen_sha256=old.sha(OUT/"frozen_readers.json"),plan_sha256=fixed["plan_sha256"],
        readout_roster_sha256=prev["readout_roster_sha256"],stimulus_motor_sha256=prev["stimulus_motor_sha256"],
        trials=[list(x) for x in TRIALS],epochs_ms=dict(rest=250,reference=250,gap=list(GAPS),probe=250,post=250),
        streams={"reference":1,"probe":2},odor_Hz_per_cell=50,odor_cells_per_antenna=33,recorded=len(selected),
        sensory_threshold=prev["sensory_threshold"],half_ms=125,bin_ms=25,profile_ref_offset_ms=[0,375],
        bootstrap_seed=2026121302,bootstrap_draws=10000)
    old.freeze(OUT/"protocol.json",spec)
    return net,(groups,selected,np.array(prev["motor_indices"])),old.sha(OUT/"protocol.json")


def initialize(folder,groups,selected,motor):
    P16.SEED = SEED
    P16.setup(folder,groups,selected,motor)


def retained(t,n):
    keep = P16.KEEP[n]
    return t[keep],n[keep]


def simulate(job):
    b,stamp = job
    prep = P6.PREP
    rest = P6.engine.initial(prep)
    assert prep.params.bg_rate==0 and np.all(prep.rest==prep.params.v0)
    raw = dict(seed=[SEED,b],stamp=stamp)
    def save(key,t,n):
        raw[key+"_t"],raw[key+"_n"] = t,n
    drives = {}
    for phase in ("reference","probe"):
        for label in ALL:
            drives[phase,label] = P16.event_train(b,phase,label,P6.p2.GROUPS)
            save(f"drive_{phase}_{label}",*drives[phase,label])
    for ref in ALL:
        branch,t,n = P6.engine.advance(rest,prep,BIN,drives["reference",ref])
        save("reference_"+ref,*retained(t-BIN,n))
        delayed,t,n = P6.engine.advance(branch,prep,HALF,P6.EMPTY)
        gap_t,gap_n = retained(t,n)
        save("gap_"+ref,gap_t,gap_n)
        _,t,n = P6.engine.advance(delayed,prep,2*BIN,P6.EMPTY)
        blank_t,blank_n = retained(t,n)
        save(f"probe_{ref}_125_blank",blank_t,blank_n)
        cut = np.searchsorted(blank_t,2*BIN-HALF)
        save(f"probe_{ref}_0_blank",np.r_[gap_t,blank_t[:cut]+HALF],np.r_[gap_n,blank_n[:cut]])
        for probe in old.ODORS:
            for gap,state in zip(GAPS,(branch,delayed)):
                if gap and ref=="blank":
                    # A blank reference leaves the entire zero-drive network at rest.
                    assert not len(gap_t) and np.array_equal(branch.voltage,delayed.voltage)
                    assert np.array_equal(branch.conductance,delayed.conductance)
                    assert np.array_equal(branch.refractory_end,delayed.refractory_end)
                    assert not len(branch.pending_neurons) and not len(delayed.pending_neurons)
                    t,n = get(raw,f"probe_{ref}_0_{probe}")
                else:
                    _,t,n = P6.engine.advance(state,prep,2*BIN,drives["probe",probe])
                    t,n = retained(t,n)
                save(f"probe_{ref}_{gap}_{probe}",t,n)
    path = path_for(b)
    with path.with_suffix(".tmp").open("wb") as handle:
        np.savez_compressed(handle,**raw)
    path.with_suffix(".tmp").replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    workers = parser.parse_args().workers
    net,init,stamp = prepare()
    path_for(1).parent.mkdir(exist_ok=True)
    todo = []
    for b in range(1,N+1):
        path = path_for(b)
        if path.exists():
            with np.load(path) as d:
                assert d["seed"].tolist()==[SEED,b] and str(d["stamp"])==stamp
        else:
            todo.append((b,stamp))
    if todo:
        with tempfile.TemporaryDirectory(prefix="fly19_") as folder:
            for key in ("indptr","indices","weights"):
                np.save(Path(folder)/(key+".npy"),getattr(net,key))
            del net
            with ProcessPoolExecutor(workers,initializer=initialize,initargs=(folder,*init)) as pool:
                for i,f in enumerate(as_completed([pool.submit(simulate,job) for job in todo]),1):
                    f.result()
                    if i%16==0:
                        print("Validation",i,"of",len(todo),flush=True)


if __name__=="__main__":
    main()
