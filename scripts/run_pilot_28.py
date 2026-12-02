"""Record paired but independent recipient and donor A/B streams for state transfer."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from flygwt import config, lif
import run_pilot_27 as previous

native, f, anatomy = previous.native, previous.f, previous.ANATOMY
OUT = previous.OUT.parent / "pilot_28"
N, RECIPIENT, DONOR, BOOT = 384, 2026122201, 2026122202, 2026122203
ROLES = {"recipient": RECIPIENT, "donor": DONOR}


def path(block, kind="recipient"):
    return OUT / kind / f"block_{block:03}.npz"


def donor_record(block, stamp):
    prep = f.p6.PREP
    targets = native.MB
    assert prep.params.bg_rate==0 and np.all(prep.rest==prep.params.v0) and np.all(prep.ref_inc[targets]==22)
    raw = dict(seed=[DONOR,block],stamp=stamp,targets=targets)
    for odor in f.ODORS:
        groups = f.p6.p2.GROUPS
        t,n = f.p6.combine(*(f.p6.draw(DONOR,block,1,groups[odor+"_"+s],50,5000) for s in f.p6.SIDES))
        take = t>=1250
        t,n = t[take]-1250,n[take]
        raw["drive_"+odor+"_t"],raw["drive_"+odor+"_n"] = t,n
        state = f.p6.engine.initial(prep)
        times,cells = [],[]
        start = 0
        for d in f.DURATIONS:
            end = 10*d
            take = (t>=start)&(t<end)
            state,steps,neurons = f.p6.engine.advance(state,prep,end-start,(t[take]-start,n[take]))
            s,c = f.prior.prev.retained(steps,neurons)
            times.append(s+start)
            cells.append(c)
            key = f"{d}_{odor}"
            if end<native.LEFT:
                boundary,s,c = f.p6.engine.advance(state,prep,native.LEFT-end,f.p6.EMPTY)
                s,c = f.prior.prev.retained(s,c)
            else:
                boundary = state
                s,c = np.empty(0,np.int32),np.empty(0,np.int32)
            raw["blank_"+key+"_t"],raw["blank_"+key+"_n"] = s,c
            raw["v_"+key],raw["g_"+key],raw["r_"+key] = (
                boundary.voltage[targets],boundary.conductance[targets],boundary.refractory_end[targets])
            start=end
        raw["ref_"+odor+"_t"],raw["ref_"+odor+"_n"] = np.concatenate(times),np.concatenate(cells)
    native.save_npz(path(block,"donor"),raw)


def record(block,role,stamp):
    if role=="donor":
        donor_record(block,stamp)
    else:
        native.SEED = RECIPIENT
        native.path = path
        native.simulate(block,stamp)


def main(workers):
    parent = previous.OUT
    old = f.old.read_json(parent/"protocol.json")
    assert old["runner_sha256"]==f.sha(Path(previous.__file__)) and old["parent_runner_sha256"]==f.sha(Path(native.__file__))
    assert old["materialization"]==783 and old["lif_params"]==asdict(f.PARAM)
    assert old["lif_sha256"]==f.sha(Path(lif.__file__)) and old["engine_sha256"]==f.sha(Path(f.p6.engine.__file__))
    assert old["source_sha256"]==f.p6.p2.pilot1.inputs(config.data_dir(),f.p6.p2.P1/"sources")
    for filename,digest in old["anatomy_files"].items():
        assert f.sha(anatomy/filename)==digest
    for q in OUT.parent.glob("pilot_*/protocol.json"):
        if q.parent!=OUT:
            earlier=f.old.read_json(q)
            assert all(earlier.get(k) not in (RECIPIENT,DONOR,BOOT) for k in ("seed","donor_seed","bootstrap_seed"))
    for filename,key in (("weights.npz","weights_sha256"),("targets.csv","targets_sha256")):
        if not (OUT/filename).exists():
            copyfile(parent/filename,OUT/filename)
        assert f.sha(parent/filename)==f.sha(OUT/filename)==old[key]
    spec = dict(old,parent_pilot=27,parent_protocol_sha256=f.sha(parent/"protocol.json"),
                parent_runner_sha256=old["runner_sha256"], native_runner_sha256=f.sha(Path(native.__file__)),
                runner_sha256=f.sha(Path(__file__)),plan_sha256=f.sha(OUT/"PLAN.md"),seed=RECIPIENT,
                donor_seed=DONOR,bootstrap_seed=BOOT,blocks=N,donor_stop_ms=375,donor_reuse=False,
                primary="independent_same_minus_independent_opposite_adjusted_pair_score",
                intervention="paired recipient chronological arrivals with both independent donor odor states",
                conditions=["recipient_own","donor_same","donor_opposite"],trials_per_role_per_block=6,
                replays_per_block=18)
    f.old.freeze(OUT/"protocol.json",spec)
    stamp=f.sha(OUT/"protocol.json")
    for role in ROLES:
        path(1,role).parent.mkdir(exist_ok=True)
    jobs=[]
    for b in range(1,N+1):
        for role,seed in ROLES.items():
            dst=path(b,role)
            if dst.exists():
                with np.load(dst) as z:
                    assert str(z["stamp"])==stamp and z["seed"].tolist()==[seed,b]
            else:
                jobs.append((b,role,stamp))
    if not jobs:
        return
    ids,net=f.p16.p9.read_model()
    groups=f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    motors=np.array([groups[r].item() for r in f.p16.MOTORS])
    src=pd.read_csv(anatomy/"sources.csv")
    roster=pd.read_csv(anatomy/"readout_cells.csv")
    targets=pd.read_csv(OUT/"targets.csv").model_index.to_numpy()
    assert len(targets)==96 and np.array_equal(targets,roster.loc[roster.pool=="MBON","model_index"])
    for table in (src,roster,pd.read_csv(anatomy/"stimulus_motor_registry.csv")):
        assert np.array_equal(ids[table.model_index],table.root_id)
    measured=np.unique(np.r_[src.model_index,roster.model_index,motors])
    assert len(measured)==spec["recorded_cells"] and len(src)==10405
    print("Scheduled native role recordings:",len(jobs),flush=True)
    with TemporaryDirectory(prefix="fly28_") as folder:
        for name in ("indptr","indices","weights"):
            np.save(Path(folder)/(name+".npy"),getattr(net,name))
        del net
        with ProcessPoolExecutor(workers,initializer=native.setup,initargs=(folder,groups,measured,motors,targets)) as pool:
            for i,job in enumerate(as_completed([pool.submit(record,*args) for args in jobs]),1):
                job.result()
                if i%64==0 or i==len(jobs):
                    print(f"Recorded {i}/{len(jobs)}",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=8)
    main(ap.parse_args().workers)
