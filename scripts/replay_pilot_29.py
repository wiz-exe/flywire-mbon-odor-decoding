"""Replay 250 ms from a single checkpoint, with native recipient events in fixed order."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import replay_pilot_26 as kernel
from run_pilot_29 import OUT, N, RECIPIENT, DONOR, LEFT, MID, RIGHT, WINDOWS, f, native, path

# Each 25 ms successor inherits its predecessor's complete, evolving LIF state.
SEGMENTS = (RIGHT - LEFT) // kernel.BIN
CHAIN = (np.arange(-1,SEGMENTS,dtype=np.int32), np.arange(-1,SEGMENTS,dtype=np.int32),
         np.arange(SEGMENTS+1,dtype=np.int32), np.array([SEGMENTS],np.int32))


def setup():
    kernel.OUT = OUT
    kernel.setup()


def continuous_events(states, key, offsets, edges):
    pointer,log,counts = kernel.run_tree(states["v_"+key],states["g_"+key],states["r_"+key],
                        offsets,edges,kernel.EDGES[1],kernel.EDGES[2],*CHAIN,*kernel.COEFS,
                        f.PARAM.v0,f.PARAM.v_th,f.PARAM.v_rst,22)
    events = kernel.full_codes(pointer,log,SEGMENTS,CHAIN[0])
    assert np.array_equal(counts[0],np.bincount(events%96,minlength=96))
    return events


def block_replay(block,stage,gate):
    with np.load(path(block)) as z:
        recipient = dict(z)
    assert str(recipient["stamp"])==kernel.STAMP and recipient["seed"].tolist()==[RECIPIENT,block]
    assert np.array_equal(recipient["targets"],kernel.TARGETS)
    meta = dict(protocol=kernel.STAMP, recipient_sha=f.sha(path(block)), gate=gate,
                code_sha=f.sha(Path(__file__)), kernel_sha=f.sha(Path(kernel.__file__)))
    if stage=="transfer":
        with np.load(path(block,"donor")) as z:
            assert str(z["stamp"])==kernel.STAMP and z["seed"].tolist()==[DONOR,block]
            assert np.array_equal(z["targets"],kernel.TARGETS)
            donor = {k:z[k] for k in z.files if k.startswith(("v_","g_","r_"))}
        meta["donor_sha"] = f.sha(path(block,"donor"))
        with np.load(path(block,"own")) as z:
            reference_hashes = {k:str(z[k]) for k in z.files if k.startswith("input_sha_")}
    dst = path(block,stage)
    if dst.exists():
        with np.load(dst) as z:
            assert all(str(z[k])==v for k,v in meta.items())
        return
    data = meta.copy()
    for duration,odor,t,n in native.p.parent.trials(recipient):
        key = f"{duration}_{odor}"
        # Native acquisition follows each odor for 500 ms through at least the late window endpoint.
        assert duration*10+5000 >= RIGHT and np.all(t[1:]>=t[:-1])
        offsets,edges = kernel.arrival_edges(t,n,kernel.EDGES[0],f.DELAY,LEFT,RIGHT)
        assert len(offsets)==RIGHT-LEFT+1
        h = sha256(offsets)
        h.update(edges)
        data["input_sha_"+key] = h.hexdigest()
        if stage=="own":
            events = continuous_events(recipient,key,offsets,edges)
            take = (t>=LEFT)&(t<RIGHT)&(kernel.TARGET_MAP[n]>=0)
            expected = (t[take]-LEFT)*96+kernel.TARGET_MAP[n[take]]
            if not np.array_equal(events,expected):
                raise ValueError(f"Native MBON mismatch, block {block}, {key}")
            data["events_"+key] = events
            for window,start,stop in WINDOWS:
                data[f"arrivals_{window}_{key}"] = offsets[stop-LEFT]-offsets[start-LEFT]
        else:
            assert reference_hashes["input_sha_"+key]==h.hexdigest()
            for state_odor in f.ODORS:
                data["events_"+key+"_"+state_odor] = continuous_events(donor,f"{duration}_{state_odor}",offsets,edges)
    native.save_npz(dst,data)


def stage_run(stage,workers):
    assert len(list(path(1).parent.glob("block_*.npz")))==N
    path(1,stage).parent.mkdir(exist_ok=True)
    gate = ""
    if stage=="transfer":
        lock = f.old.read_json(OUT/"identity_gate.json")
        assert lock["protocol"]==f.sha(OUT/"protocol.json") and lock["all_exact"] and lock["presentations"]==6*N
        assert lock["identity_sha"]==f.sha(OUT/"identity_check.csv") and lock["replay_code"]==f.sha(Path(__file__))
        assert len(list(path(1,"donor").parent.glob("block_*.npz")))==N
        ledger = pd.read_csv(OUT/"identity_check.csv").groupby("block").first()
        assert ledger.index.tolist()==list(range(1,N+1))
        for b,row in ledger.iterrows():
            assert f.sha(path(b))==row.recipient_sha and f.sha(path(b,"own"))==row.own_sha
        gate = f.sha(OUT/"identity_gate.json")
    with ProcessPoolExecutor(workers,initializer=setup) as pool:
        jobs = [pool.submit(block_replay,b,stage,gate) for b in range(1,N+1)]
        for i,job in enumerate(as_completed(jobs),1):
            job.result()
            if i%96==0:
                print(stage,i,"/",N,flush=True)
    if stage=="own":
        rows=[]
        for b in range(1,N+1):
            own_sha = f.sha(path(b,"own"))
            with np.load(path(b,"own")) as z:
                for d in f.DURATIONS:
                    for odor in f.ODORS:
                        key = f"{d}_{odor}"
                        events = z["events_"+key]
                        for w,start,stop in WINDOWS:
                            lo,hi = np.searchsorted(events,[(start-LEFT)*96,(stop-LEFT)*96])
                            rows.append(dict(block=b,duration_ms=d,input_odor=odor,window=w,spikes=int(hi-lo),
                                arrivals=int(z[f"arrivals_{w}_{key}"]),exact=True,recipient_sha=str(z["recipient_sha"]),own_sha=own_sha))
        table = pd.DataFrame(rows)
        table.to_csv(OUT/"identity_check.csv",index=False)
        f.old.freeze(OUT/"identity_gate.json",dict(protocol=f.sha(OUT/"protocol.json"),blocks=N,presentations=6*N,
                    all_exact=True,matched_spikes=table.groupby("window").spikes.sum().astype(int).to_dict(),
                    arrivals=table.groupby("window").arrivals.sum().astype(int).to_dict(),
                    replay_code=f.sha(Path(__file__)),kernel=f.sha(Path(kernel.__file__)),
                    identity_sha=f.sha(OUT/"identity_check.csv")))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("own","transfer"))
    cli.add_argument("--workers",type=int,default=8)
    args=cli.parse_args()
    stage_run(args.stage,args.workers)
