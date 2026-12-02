"""Vary reference duration with onset, offset and per-cell count matched odor drives."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
import tempfile
import numpy as np
import pandas as pd
from flygwt import config, lif
import run_pilot_19 as prev

OUT = prev.OUT.parent/"pilot_20"
SEED,N = 2026121401,96
DRIVES = (("base",250),("start",125),("start",375),("end",125),("end",375),("count",125),("count",375))
ODORS = ("A","B")
PROBES = (*ODORS,"blank")
READERS = ("early","late")
get = prev.get
sha = prev.old.sha


def key(mode,d):
    return "base250" if d==250 else f"{mode}{d}"


def path_for(block):
    return OUT/"raw"/f"block_{block:03}.npz"


def stretch(t,n,length):
    """Map each spike to a distinct step within its own cell, preserving event order."""
    result = np.empty_like(t)
    for cell in np.unique(n):
        pos = np.flatnonzero(n==cell)
        ordered = pos[np.argsort(t[pos],kind="stable")]
        m = len(ordered)
        assert m<=length
        target = ((2*t[ordered]+1)*length)//(2*prev.BIN)
        # Project onto distinct ordered steps while reserving room for later events.
        j = np.arange(m)
        adjusted = j+np.minimum(length-m,np.maximum.accumulate(np.maximum(0,target-j)))
        result[ordered] = adjusted
    return result,n.copy()


def drives(block,odor,groups):
    chans = [groups[f"{odor}_{s}"] for s in prev.P6.SIDES]
    master_t,master_n = prev.P6.combine(*(prev.P6.draw(SEED,block,1,g,50,length=5000) for g in chans))
    probe = prev.P6.combine(*(prev.P6.draw(SEED,block,2,g,50,length=2500) for g in chans))
    def clip(start,length):
        use = (master_t>=start)&(master_t<start+length)
        return master_t[use]-start,master_n[use]
    base = clip(1250,2500)
    out = {"base250":base}
    for d in (125,375):
        length = 10*d
        out[key("start",d)] = clip(1250,length)
        out[key("end",d)] = clip(3750-length,length)
        out[key("count",d)] = stretch(*base,length)
    return out,probe


def prepare():
    parent = prev.old.read_json(prev.OUT/"protocol.json")
    model = prev.old.read_json(prev.OUT/"frozen_readers.json")
    assert parent["materialization"]==783 and parent["lif_params"]==asdict(lif.LIFParams())
    assert parent["lif_sha256"]==sha(Path(lif.__file__)) and parent["engine_sha256"]==sha(Path(prev.P6.engine.__file__))
    assert parent["source_sha256"]==prev.P6.p2.pilot1.inputs(config.data_dir(),prev.P6.p2.P1/"sources")
    assert model["weights_sha256"]==sha(prev.OUT/"weights.npz") and parent["frozen_sha256"]==sha(prev.OUT/"frozen_readers.json")
    assert SEED not in [parent["seed"],*model["training_seeds"]]
    for name,digest in (("weights.npz",model["weights_sha256"]),("readout_cells.csv",parent["readout_roster_sha256"]),
                        ("stimulus_motor_registry.csv",parent["stimulus_motor_sha256"])):
        assert sha(prev.OUT/name)==digest
        copyfile(prev.OUT/name,OUT/name)
    ids,net = prev.P16.p9.read_model()
    roster = pd.read_csv(OUT/"readout_cells.csv")
    stim = pd.read_csv(OUT/"stimulus_motor_registry.csv")
    for table in (roster,stim):
        assert np.array_equal(ids[table.model_index],table.root_id)
    groups = prev.P6.make_groups(pd.read_csv(prev.P6.OUT/"cell_ids.csv"))
    motor = np.array([groups[r].item() for r in prev.P16.MOTORS])
    measured = np.union1d(roster.model_index,motor)
    with np.load(OUT/"weights.npz") as w:
        assert np.array_equal(w["ids"],roster.loc[roster.pool=="KC","model_index"]) and len(w["ids"])==5177
    assert len(measured)==parent["recorded"]
    spec = dict(materialization=783,annotation=parent["annotation"],lif_params=parent["lif_params"],
        source_sha256=parent["source_sha256"],lif_sha256=parent["lif_sha256"],engine_sha256=parent["engine_sha256"],
        refractory_zero=parent["refractory_zero"],weights_sha256=model["weights_sha256"],frozen19_sha256=parent["frozen_sha256"],
        pilot19_protocol_sha256=sha(prev.OUT/"protocol.json"),readout_roster_sha256=parent["readout_roster_sha256"],
        stimulus_motor_sha256=parent["stimulus_motor_sha256"],runner_sha256=sha(Path(__file__)),plan_sha256=sha(OUT/"PLAN.md"),
        seed=SEED,blocks=N,bootstrap_seed=2026121402,bootstrap_draws=10000,drives=[list(x) for x in DRIVES],
        reference_odors=list(ODORS),probes=list(PROBES),rest_ms=250,probe_ms=250,post_ms=250,step_ms=.1,bin_ms=25,
        master_ms=500,base_slice_ms=[125,375],native_rate_Hz=50,cells_per_antenna=33,sensory_threshold=parent["sensory_threshold"],
        primary_reader="early",primary_probe="blank",recorded_cells=len(measured),unique_trials_per_block=42)
    prev.old.freeze(OUT/"protocol.json",spec)
    return net,(groups,measured,motor),sha(OUT/"protocol.json")


def simulate(job):
    block,stamp = job
    prep = prev.P6.PREP
    rest = prev.P6.engine.initial(prep)
    assert prep.params.bg_rate==0 and np.all(prep.rest==prep.params.v0)
    raw = dict(seed=[SEED,block],stamp=stamp)
    probes = {"blank":prev.P6.EMPTY}
    stimuli = {}
    def put(name,t,n):
        raw[name+"_t"],raw[name+"_n"] = t,n
    for odor in ODORS:
        stimuli[odor],probes[odor] = drives(block,odor,prev.P6.p2.GROUPS)
    for odor,events in probes.items():
        put("drive_probe_"+odor,*events)
    for odor,by_drive in stimuli.items():
        for mode,d in DRIVES:
            variant = key(mode,d)
            source = f"{variant}_{odor}"
            put("drive_ref_"+source,*by_drive[variant])
            branch,t,n = prev.P6.engine.advance(rest,prep,d*10,by_drive[variant])
            put("ref_"+source,*prev.retained(t,n))
            for probe,events in probes.items():
                _,t,n = prev.P6.engine.advance(branch,prep,2*prev.BIN,events)
                put(f"probe_{source}_{probe}",*prev.retained(t,n))
    path = path_for(block)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,**raw)
    path.with_suffix(".tmp").replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    workers = parser.parse_args().workers
    net,init,stamp = prepare()
    path_for(1).parent.mkdir(exist_ok=True)
    todos = []
    for b in range(1,N+1):
        path = path_for(b)
        if path.exists():
            with np.load(path) as data:
                assert str(data["stamp"])==stamp and data["seed"].tolist()==[SEED,b]
        else:
            todos.append((b,stamp))
    if todos:
        with tempfile.TemporaryDirectory(prefix="fly20_") as folder:
            for name in ("indptr","indices","weights"):
                np.save(Path(folder)/(name+".npy"),getattr(net,name))
            del net
            with ProcessPoolExecutor(workers,initializer=prev.P16.setup,initargs=(folder,*init)) as pool:
                for i,f in enumerate(as_completed([pool.submit(simulate,j) for j in todos]),1):
                    f.result()
                    if i%8==0:
                        print("Completed",i,"/",len(todos),flush=True)


if __name__=="__main__":
    main()
