"""Matched target-only tonic drive with native P89 replay as the zero-current standard."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from numba import njit

import check_pilot_89 as independent
import simulate_pilot_89 as native
from prepare_pilot_89 import sha, freeze, encoded

OUT = native.OUT.parent / "pilot_92/stage_4"
REGIMES = [(0,375),(2,500),(2,375),(5,500),(5,375),(8,500),(8,375)]
RS, DS = 2027039201, 2027039202


def seeds():
    groups = independent.antennas()
    columns = ["recipient_drive_sha","donor_drive_sha"]
    past = set(pd.read_csv(native.PARENT/"historical_drives.csv").drive_sha)
    for n in (*independent.PRIOR_MANIFESTS, 89):
        table = pd.read_csv(native.OUT.with_name(f"pilot_{n}")/"block_manifest.csv")
        past.update(table[columns].to_numpy().ravel())
    for n in range(83,89):
        spec = native.read_json(native.OUT.with_name(f"pilot_{n}")/"protocol.json")
        past.update(independent.drive_digest(spec["donor_seed"], b, groups) for b in range(1,spec["blocks"]+1))
    other = native.read_json(native.OUT/"earlier_orn_streams.json")["earlier_pilots"]
    for pilot,item in other.items():
        directory = native.OUT.with_name("pilot_"+pilot)
        metadata = directory/"raw_manifest.csv"
        assert sha(metadata)==item["manifest_sha256"]
        variants = {"20":["drive_ref_start375_","drive_ref_end375_","drive_ref_count375_"],
                    "21":["drive_ref_375_"]}.get(pilot,["drive_"])
        recorded = set()
        for b in pd.read_csv(metadata).block:
            with np.load(directory/"raw"/f"block_{b:03d}.npz") as data:
                for variant in variants:
                    recorded.add(native.replay.digest(*(data[variant+o+"_"+k].astype("<i4",copy=False)
                                                       for o in "AB" for k in ("t","n"))))
        assert len(recorded)==item["distinct_streams"]
        past.update(recorded)
    frame = pd.DataFrame({"block":range(1,385),"recipient_seed":RS,"donor_seed":DS})
    for key,seed in zip(columns,(RS,DS)):
        frame[key] = [independent.drive_digest(seed,b,groups) for b in frame.block]
    streams = set(frame[columns].to_numpy().ravel())
    assert len(streams)==768 and not streams.intersection(past)
    freeze(OUT/"test_seeds.csv",frame.to_csv(index=False,lineterminator="\n").encode())
    freeze(OUT/"seed_audit.json",encoded(dict(unique_test_streams=len(streams),historical_distinct=len(past),
            overlap=0,includes_training_and_calibration=True,plan_sha256=sha(OUT/"PLAN.md"))))
    return frame


@njit(cache=True)
def target_events(v0,g0,r0,offset,edges,post,weight,em,es,coupling,rest,threshold,reset,inc,u,onset):
    v,g,r = v0.copy(),g0.copy(),r0.copy()
    log = np.empty(((len(offset)-1)//inc+2)*len(v),np.int32)
    size = 0
    for step in range(len(offset)-1):
        equilibrium = rest + (u if step >= onset else 0.)
        for m in range(len(v)):
            if step >= r[m]:
                v[m] = equilibrium + (v[m]-equilibrium)*em + coupling*g[m]
                g[m] *= es
                if v[m] > threshold:
                    v[m], g[m], r[m] = reset, 0., step+inc
                    log[size] = step*len(v)+m
                    size += 1
        for q in range(offset[step],offset[step+1]):
            e = edges[q]
            m = post[e]
            if step >= r[m]:
                g[m] += weight[e]
    return log[:size]


def run_targets(rec,log):
    replay = native.replay
    param = replay.f.PARAM
    adj = replay.TARGET_INPUT
    counts = np.zeros((len(REGIMES),3,2,2,5,96),np.int16)
    source = np.zeros((3,2,2,96),np.int16)
    for i,duration in enumerate(native.DURATIONS):
        for j,odor in enumerate("AB"):
            key = f"{duration}_{odor}"
            t,n = rec["step_"+key],rec["cell_"+key]
            fixed = (t<native.END-native.DELAY) & ((t<native.FIRST)|(~replay.MB_MASK[n]))
            states = [rec[name+"_"+key][96:] for name in "vgr"]
            for k,donor in enumerate("AB"):
                suffix = key+"_"+donor
                emissions = log["source_"+suffix]
                source[i,j,k] = np.bincount(native.late_codes(emissions,18)%96,minlength=96)
                tt,nn = replay.splice(t[fixed],n[fixed],emissions)
                arrivals = replay.kernel.arrival_edges(tt,nn,adj[0],18,native.FIRST,native.END)
                for z,(dose,onset) in enumerate(REGIMES):
                    events = target_events(*states,*arrivals,*adj[1:],*replay.COEFS,param.v0,param.v_th,
                                           param.v_rst,22,dose,(onset-375)*10)
                    if z==0:
                        np.testing.assert_array_equal(events,log["target_"+suffix])
                    late = events[events>=1250*96]
                    slots = ((late//96-1250)//250)*96 + late%96
                    counts[z,i,j,k] = np.bincount(slots,minlength=480).reshape(5,96)
    return counts,source


def initialize_new(folder,groups,axes,matrix):
    native.initialize(folder,groups,axes,matrix)


def block_job(job):
    mode,b,stamp,rhash,dhash,archive_digest = job
    name = f"block_{b:04d}.npz"
    dest = OUT/mode/name
    if dest.exists():
        with np.load(dest) as z:
            assert str(z["stamp"])==stamp and str(z["recipient_drive_sha"])==rhash and str(z["donor_drive_sha"])==dhash
            assert z["bins"].shape==(7,3,2,2,5,96)
        return b
    raw = (native.OUT/"raw" if mode=="calibration" else OUT/"native_test")/name
    if mode=="test" and not raw.exists():
        rec = native.acquire(b,RS,False)
        donor = native.acquire(b,DS,True)
        assert native.drive_hash(rec)==rhash and native.drive_hash(donor)==dhash
        log,features = native.emit(rec,donor)
        payload = {f"recipient_{k}":val for k,val in rec.items()}
        payload.update({f"donor_{k}":val for k,val in donor.items()})
        native.save_block(raw,dict(**payload,**log,**features,recipient_drive_sha=rhash,donor_drive_sha=dhash,
                                   stamp=stamp,seeds=[RS,DS,b]))
    digest = sha(raw)
    if mode=="calibration":
        assert digest==archive_digest
    with np.load(raw,allow_pickle=False) as z:
        if mode=="test":
            assert str(z["stamp"])==stamp
        assert str(z["recipient_drive_sha"])==rhash and str(z["donor_drive_sha"])==dhash
        rec = {k[10:]:z[k] for k in z.files if k.startswith("recipient_")}
        log = {k:z[k] for k in z.files if k.startswith(("source_","target_")) and k.rsplit("_",1)[-1] in ("A","B")}
        counts,source = run_targets(rec,log)
        np.testing.assert_array_equal(counts[0].sum(axis=-2),z["target_counts"])
        np.testing.assert_array_equal(source,z["source_counts"])
    native.save_block(dest,dict(bins=counts,source_counts=source,regimes=REGIMES,stamp=stamp,block=b,
        target_indices=native.replay.TARGET,recipient_drive_sha=rhash,donor_drive_sha=dhash,raw_sha256=digest))
    return b


def run(mode,workers):
    (OUT/mode).mkdir(exist_ok=True)
    lock = OUT/"frozen.json"
    inputs = dict(implementation=sha(Path(__file__)),plan=sha(OUT/"PLAN.md"),native=sha(Path(native.__file__)),
                  regimes=REGIMES,dt_ms=0.1,target_current_unit="mV equivalent tonic drive u")
    if mode=="test":
        inputs["locked_before_test"]=sha(lock)
        table = seeds()
        (OUT/"native_test").mkdir(exist_ok=True)
    else:
        table = pd.read_csv(native.OUT/"block_manifest.csv").iloc[:192]
    config = OUT/(mode+"_config.json")
    freeze(config,encoded(inputs))
    jobs=[(mode,int(r.block),sha(config),r.recipient_drive_sha,r.donor_drive_sha,getattr(r,"raw_sha256",""))
          for r in table.itertuples()]
    if mode=="test":
        net,groups,axes,matrix = native.get_network()
    with TemporaryDirectory(prefix="fly92_") as folder:
        if mode=="test":
            for k in ("indptr","indices","weights"):
                np.save(Path(folder)/(k+".npy"),getattr(net,k))
            del net
            initializer, args = initialize_new,(folder,groups,axes,matrix)
        else:
            initializer, args = native.replay.setup,()
        with ProcessPoolExecutor(workers,initializer=initializer,initargs=args) as pool:
            for i,b in enumerate(pool.map(block_job,jobs,chunksize=1),1):
                if i in (1,len(jobs)) or i%32==0:
                    print(mode,i,len(jobs),flush=True)
    manifest = [dict(block=b,sha256=sha(OUT/mode/f"block_{b:04d}.npz")) for _,b,*_ in jobs]
    freeze(OUT/(mode+"_manifest.csv"),pd.DataFrame(manifest).to_csv(index=False,lineterminator="\n").encode())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("calibration","test"))
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    run(args.mode,args.workers)
