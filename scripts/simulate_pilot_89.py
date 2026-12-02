"""Pilot 54 replication on new native v783 recipient and donor event streams."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from flygwt import config, lif
from analyze_pilot_42 import GZIP, freeze, save_npz, sha
from check_pilot_25 import presentations
from check_pilot_35 import edge_sums
from fit_pilot_34 import codes
import replay_pilot_34 as replay
import run_pilot_34 as recording
from score_pilot_46 import late_codes
from score_pilot_50 import anatomy, PRESENTATION


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pilot_89"
HIST = OUT.with_name("pilot_36")
BASELINE = OUT.with_name("pilot_54")
PARENT = OUT.with_name("pilot_34")
FIRST, MID, END, DELAY = 3750, 5000, 6250, 18
DURATIONS = (125, 250, 375)
FEATURES = ("source_counts", "target_counts", "mbon_signed", "all_signed")


def read_json(p):
    return json.loads(p.read_bytes())


def file_for(block):
    return OUT / "raw" / f"block_{block:04d}.npz"


def save_block(path, data):
    tmp = path.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for key, value in data.items():
            with archive.open(key+".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
    tmp.replace(path)


def get_network():
    historical = read_json(HIST / "protocol.json")
    assert historical["lif_params"] == asdict(lif.LIFParams()) and historical["materialization"] == 783
    assert historical["windows_steps"] == [[FIRST, MID], [MID, END]] and historical["delay_steps"] == DELAY
    origin = read_json(OUT.with_name("pilot_33") / "protocol.json")
    assert origin["source_sha256"] == recording.f.p6.p2.pilot1.inputs(config.data_dir(), recording.f.p6.p2.P1 / "sources")
    assert origin["lif_sha256"] == sha(Path(lif.__file__)) and origin["engine_sha256"] == sha(Path(recording.f.p6.engine.__file__))
    ids, net = recording.f.p16.p9.read_model()
    source,target,source_roots,target_roots,matrix = anatomy()
    np.testing.assert_array_equal(ids[source],source_roots)
    np.testing.assert_array_equal(ids[target],target_roots)
    for key, arr in (("source_indices",source),("target_indices",target),
                     ("source_root_ids",source_roots),("target_root_ids",target_roots)):
        with np.load(BASELINE / "test_features.npz") as z:
            np.testing.assert_array_equal(z[key], arr)
    groups = recording.f.p6.make_groups(pd.read_csv(recording.f.p6.OUT/"cell_ids.csv"))
    return net, groups, (source,target,source_roots,target_roots), matrix


def initialize(folder, groups, axes, matrix):
    global SRC, TGT, SOURCE_SLOT, TARGET_SLOT, WATCH, MBON_WEIGHTS, EDGES, SOURCE_ROOTS, TARGET_ROOTS
    SRC,TGT,SOURCE_ROOTS,TARGET_ROOTS = axes
    recording.f.p6.setup(folder,groups)
    replay.OUT = PARENT
    replay.setup()
    np.testing.assert_array_equal(replay.MB,SRC)
    np.testing.assert_array_equal(replay.TARGET,TGT)
    assert recording.f.p6.PREP.delay == DELAY
    assert np.all(recording.f.p6.PREP.ref_inc[np.r_[SRC,TGT]] == 22)
    assert len(SRC) == len(TGT) == 96 and not len(np.intersect1d(SRC,TGT))
    n = len(recording.f.p6.PREP.rest)
    SOURCE_SLOT = np.full(n,-1,np.int32)
    TARGET_SLOT = np.full(n,-1,np.int32)
    SOURCE_SLOT[SRC] = TARGET_SLOT[TGT] = np.arange(96)
    WATCH = (np.diff(replay.MB_INPUT[0])>0) | (np.diff(replay.TARGET_INPUT[0])>0)
    WATCH[np.r_[SRC,TGT]] = True
    MBON_WEIGHTS = matrix[SRC].toarray()
    EDGES = matrix.indptr,matrix.indices,matrix.data


def stimulus(seed,block,odor):
    f = recording.f
    t,n = f.p6.combine(*(f.p6.draw(seed,block,1,f.p6.p2.GROUPS[odor+"_"+side],50,5000) for side in f.p6.SIDES))
    keep = t>=1250
    return t[keep]-1250,n[keep]


def acquire(block, seed, donor):
    """Run all native histories. Unused post-625 ms evolution cannot affect this experiment."""
    p6 = recording.f.p6
    audience = SRC if donor else np.r_[SRC,TGT]
    data = {}
    for odor in "AB":
        t,n = stimulus(seed,block,odor)
        data["drive_"+odor+"_t"],data["drive_"+odor+"_n"] = t,n
        state = p6.engine.initial(p6.PREP)
        start = 0
        for duration in DURATIONS:
            stop = duration*10
            key = f"{duration}_{odor}"
            selected = (t>=start)&(t<stop)
            state,steps,neurons = p6.engine.advance(state,p6.PREP,stop-start,(t[selected]-start,n[selected]))
            gap = FIRST-stop
            if gap:
                boundary,steps,neurons = p6.engine.advance(state,p6.PREP,gap,p6.EMPTY)
            else:
                boundary = state
            for label, field in (("v","voltage"),("g","conductance"),("r","refractory_end")):
                data[label+"_"+key] = getattr(boundary,field)[audience]
            if not donor:
                # The inherited delay queue supplies emissions from the preceding 1.8 ms.
                retained = WATCH[boundary.pending_neurons]
                pre_t = boundary.pending_steps[retained].astype(np.int32)+FIRST
                pre_n = boundary.pending_neurons[retained]
                _,steps,neurons = p6.engine.advance(boundary,p6.PREP,END-FIRST,p6.EMPTY)
                retained = WATCH[neurons]
                data["step_"+key] = np.r_[pre_t,steps[retained]+FIRST]
                data["cell_"+key] = np.r_[pre_n,neurons[retained]]
            start = stop
    return data


def drive_hash(data):
    return replay.digest(*(data["drive_"+odor+"_"+axis] for odor in "AB" for axis in ("t","n")))


def emit(recipient, donor):
    raw = {}
    values = {field:np.empty((3,2,2,96),np.int32) for field in FEATURES}
    for di,duration in enumerate(DURATIONS):
        for oi,odor in enumerate("AB"):
            key = f"{duration}_{odor}"
            t,n = recipient["step_"+key],recipient["cell_"+key]
            assert t.shape==n.shape and np.all(np.diff(t)>=0) and np.all((t>=FIRST-DELAY)&(t<END))
            a = replay.kernel.arrival_edges(t,n,replay.MB_INPUT[0],DELAY,FIRST,END)
            eligible = t<END-DELAY
            fixed = eligible & ((t<FIRST)|(SOURCE_SLOT[n]<0))
            fixed_t,fixed_n = t[fixed],n[fixed]
            late = (t>=MID-DELAY)&eligible
            bg_sel = late & (SOURCE_SLOT[n]<0)
            bg = edge_sums(t[bg_sel],n[bg_sel],*EDGES)[1]
            native_sum = edge_sums(t[late],n[late],*EDGES)[1]
            for label in ("own","A","B"):
                selected = recipient if label=="own" else donor
                state_key = key if label=="own" else f"{duration}_{label}"
                src_codes = replay.replay(selected,state_key,slice(0,96),a,replay.MB_INPUT)
                tt,nn = replay.splice(fixed_t,fixed_n,src_codes)
                arrivals = replay.kernel.arrival_edges(tt,nn,replay.TARGET_INPUT[0],DELAY,FIRST,END)
                tgt_codes = replay.replay(recipient,key,slice(96,None),arrivals,replay.TARGET_INPUT)
                name = f"{key}_{label}"
                raw["source_"+name],raw["target_"+name] = src_codes,tgt_codes
                counts = np.bincount(late_codes(src_codes,DELAY)%96,minlength=96)
                isolated = counts@MBON_WEIGHTS
                if label=="own":
                    np.testing.assert_array_equal(src_codes,codes(t,n,SRC))
                    np.testing.assert_array_equal(tgt_codes,codes(t,n,TGT))
                    np.testing.assert_array_equal(tt,t[eligible])
                    np.testing.assert_array_equal(nn,n[eligible])
                    np.testing.assert_array_equal(bg+isolated,native_sum)
                else:
                    ix = di,oi,"AB".index(label)
                    values["source_counts"][ix] = counts
                    values["target_counts"][ix] = np.bincount(late_codes(tgt_codes,0)%96,minlength=96)
                    values["mbon_signed"][ix] = isolated
                    values["all_signed"][ix] = bg+isolated
    return raw,values


def simulate(job):
    block,rs,ds,protocol,runner,rhash,dhash = job
    out = file_for(block)
    if out.is_file():
        with np.load(out) as z:
            assert str(z["protocol"])==protocol and str(z["runner"])==runner
            assert list(z["seeds"])==[rs,ds,block] and str(z["recipient_drive_sha"])==rhash and str(z["donor_drive_sha"])==dhash
        return block
    rec,donor = acquire(block,rs,False),acquire(block,ds,True)
    assert drive_hash(rec)==rhash and drive_hash(donor)==dhash and rhash!=dhash
    log,features = emit(rec,donor)
    payload = dict(protocol=protocol,runner=runner,seeds=[rs,ds,block],recipient_drive_sha=rhash,donor_drive_sha=dhash,
                   source_indices=SRC,target_indices=TGT)
    for name,values in (("recipient",rec),("donor",donor)):
        payload.update({name+"_"+k:v for k,v in values.items()})
    save_block(out,{**payload,**log,**features})
    return block


def verify_historical():
    """Blind equivalence check against archived P36 block one and P54 physical features."""
    b = 1
    spec = read_json(HIST/"protocol.json")
    rec,donor = acquire(b,spec["seed"],False),acquire(b,spec["donor_seed"],True)
    for name,values in (("recipient",rec),("donor",donor)):
        with np.load(HIST/name/"block_001.npz") as z:
            for k,value in values.items():
                if k.startswith(("v_","g_","r_")):
                    np.testing.assert_array_equal(value,z[k][:len(value)])
                elif k.startswith("drive_"):
                    np.testing.assert_array_equal(value,z[k])
            if name=="recipient":
                for d,o,t,n in presentations(z):
                    use=(t>=FIRST-DELAY)&(t<END)&WATCH[n]
                    np.testing.assert_array_equal(t[use],rec[f"step_{d}_{o}"])
                    np.testing.assert_array_equal(n[use],rec[f"cell_{d}_{o}"])
    log,features = emit(rec,donor)
    for group in ("own","transfer"):
        with np.load(HIST/group/"block_001.npz") as z:
            for d in DURATIONS:
                for o in "AB":
                    for donor_name in (("own",) if group=="own" else ("A","B")):
                        key = f"{d}_{o}"+("" if group=="own" else "_"+donor_name)
                        for pop,rawname in (("source","mbon"),("target","target")):
                            np.testing.assert_array_equal(log[f"{pop}_{d}_{o}_{donor_name}"],z[f"{rawname}_{key}"])
    with np.load(BASELINE/"test_features.npz") as z:
        for k,a in features.items():
            np.testing.assert_array_equal(a.reshape(-1,96),z[k][:12])
    return dict(archived_block=1,matching_own_trajectories=6,matching_donor_trajectories=12,
                matching_features_per_population=12,source_pilot=36,feature_pilot=54,
                all_checkpoint_values_and_drives_exact=True, source_and_target_spikes_exact=True)


def extract(spec,axes,protocol,runner,jobs):
    frame = pd.MultiIndex.from_product([[89],range(1,6145),DURATIONS,list("AB"),list("AB")],names=PRESENTATION).to_frame(index=False)
    frame["condition"] = np.where(frame.input_odor==frame.state_odor,"donor_same","donor_opposite")
    frame["test_window"] = "late"
    fields = {k:np.empty((len(frame),96),np.int32) for k in FEATURES}
    manifest = []
    for block,rs,ds,_,_,rhash,dhash in jobs:
        f = file_for(block)
        with np.load(f) as z:
            assert str(z["protocol"])==protocol and str(z["runner"])==runner and z["seeds"].tolist()==[rs,ds,block]
            assert (str(z["recipient_drive_sha"]),str(z["donor_drive_sha"]))==(rhash,dhash)
            for k in fields:
                fields[k][12*(block-1):12*block] = z[k].reshape(12,96)
        manifest.append(dict(block=block,recipient_seed=rs,donor_seed=ds,recipient_drive_sha=rhash,donor_drive_sha=dhash,
                             raw_sha256=sha(f),own_verified=6))
    files = OUT/"test_features.npz",OUT/"test_index.csv.gz",OUT/"block_manifest.csv"
    labels = {k:frame[k].to_numpy(dtype="U1" if k.endswith("odor") else np.int64) for k in PRESENTATION}
    axes = dict(zip(("source_indices","target_indices","source_root_ids","target_root_ids"),axes,strict=True))
    save_npz(files[0],{**fields,**labels,**axes})
    frame.to_csv(files[1],index=False,compression=GZIP)
    pd.DataFrame(manifest).to_csv(files[2],index=False,lineterminator="\n")
    freeze(OUT/"extraction.json",dict(protocol=protocol,plan=sha(OUT/"PLAN.md"),code=runner,features=sha(files[0]),
           index=sha(files[1]),manifest=sha(files[2]),blocks=6144,pairs=36864,presentations=73728,
           materialization=783,source_delay_steps=DELAY,source_emission_steps=[MID-DELAY,END-DELAY],target_emission_steps=[MID,END],
           native_own_exact=36864,chronological_donor_presentations=73728,physical_order=PRESENTATION,dt_ms=.1,
           historical_reference=sha(OUT/"native_reference.json")))


def run(workers, reference_only):
    net,groups,axes,matrix = get_network()
    with TemporaryDirectory(prefix="fly89_") as folder:
        for name in ("indptr","indices","weights"):
            np.save(Path(folder)/(name+".npy"),getattr(net,name))
        del net
        args=folder,groups,axes,matrix
        if reference_only:
            # A worker releases its read-only Windows memory mappings before cleanup.
            with ProcessPoolExecutor(1,initializer=initialize,initargs=args) as pool:
                audit=pool.submit(verify_historical).result()
            audit["runner"] = sha(Path(__file__))
            path=OUT/"native_reference.json"
            if path.exists():
                old=read_json(path)
                assert {k:v for k,v in old.items() if k!="runner"}=={k:v for k,v in audit.items() if k!="runner"}
            scratch=path.with_suffix(".tmp")
            scratch.write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
            scratch.replace(path)
            print("Historical P36/P54 reference block matched.",flush=True)
            return
        spec=read_json(OUT/"protocol.json")
        assert spec["blocks"]==6144 and spec["materialization"]==783
        assert sha(OUT/"PLAN.md")==spec.get("plan",spec.get("plan_sha256"))
        protocol,runner=sha(OUT/"protocol.json"),sha(Path(__file__))
        assert read_json(OUT/"native_reference.json")["runner"]==runner
        seeds=pd.read_csv(OUT/"seeds.csv")
        assert seeds.block.tolist()==list(range(1,6145))
        jobs=[(int(r.block),int(spec["seed"]),int(spec["donor_seed"]),protocol,runner,r.recipient_drive_sha,r.donor_drive_sha) for r in seeds.itertuples()]
        (OUT/"raw").mkdir(exist_ok=True)
        with ProcessPoolExecutor(workers,initializer=initialize,initargs=args) as pool:
            jobs_done = [pool.submit(simulate,j) for j in jobs]
            try:
                for n,result in enumerate(as_completed(jobs_done),1):
                    b=result.result()
                    if n<=1 or n%128==0: print(f"Verified {n}/6144 native blocks (block {b})",flush=True)
            except BaseException:
                pool.terminate_workers()
                raise
    extract(spec,axes,protocol,runner,jobs)
    print("Extracted 73,728 physical presentations with matching native own-state trajectories.",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=12,choices=range(1,33))
    cli.add_argument("--historical-only",action="store_true")
    args=cli.parse_args()
    run(args.workers,args.historical_only)
