"""Chronological local replay of MBONs and their fixed-state direct targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from flygwt import lif
import replay_pilot_26 as kernel
from replay_pilot_29 import CHAIN, SEGMENTS
from fit_pilot_34 import codes
from check_pilot_25 import presentations
from run_pilot_34 import OUT,N,RECIPIENT,DONOR,LEFT,MID,RIGHT,f,native,path,previous


def adjacency(frame,targets,size):
    assert frame.csr_index.is_monotonic_increasing
    slot=np.searchsorted(targets,frame.post)
    assert np.array_equal(targets[slot],frame.post)
    ptr=np.r_[0,np.bincount(frame.pre,minlength=size).cumsum()]
    return ptr,slot,frame.weight_mV.to_numpy()


def setup():
    global MB, TARGET, MB_MASK, TARGET_INPUT, MB_INPUT, COEFS, STAMP
    MB,TARGET=[pd.read_csv(OUT/n).model_index.to_numpy() for n in ("mbons.csv","targets.csv")]
    size=f.old.read_json(previous.p29.anatomy/"anatomy.json")["network_cells"]
    MB_MASK=np.zeros(size,bool)
    MB_MASK[MB]=True
    info=f.old.read_json(OUT/"anatomy_lock.json")
    assert f.sha(previous.p29.anatomy/"edges.csv")==info["mbon_inputs"]
    assert f.sha(OUT/"target_inputs.csv.gz")==info["files"]["target_inputs.csv.gz"]
    frames=[pd.read_csv(p,float_precision="round_trip") for p in (previous.p29.anatomy/"edges.csv",OUT/"target_inputs.csv.gz")]
    MB_INPUT,TARGET_INPUT=[adjacency(df,roster,size) for df,roster in zip(frames,(MB,TARGET))]
    COEFS=lif._coefficients(f.PARAM)
    STAMP=f.sha(OUT/"protocol.json")


def replay(states,key,slots,arrivals,adj):
    pointer,events,_=kernel.run_tree(*(states[k+"_"+key][slots] for k in "vgr"),*arrivals,*adj[1:],
                                     *CHAIN,*COEFS,f.PARAM.v0,f.PARAM.v_th,f.PARAM.v_rst,22)
    return kernel.full_codes(pointer,events,SEGMENTS,CHAIN[0])


def digest(*arrays):
    h=sha256()
    for x in arrays:
        h.update(np.ascontiguousarray(x))
    return h.hexdigest()


def splice(fixed_t,fixed_n,mb_events):
    mt=LEFT+mb_events//96
    use=mt<RIGHT-18
    t=np.r_[fixed_t,mt[use]]
    n=np.r_[fixed_n,MB[mb_events[use]%96]]
    order=np.lexsort((n,t))
    return t[order],n[order]


def work(job):
    block,stage,gate=job
    dst=path(block,stage)
    meta=dict(protocol=STAMP,recipient_sha=f.sha(path(block,"recipient")),gate=gate,code=f.sha(Path(__file__)))
    if stage=="transfer":
        meta["donor_sha"]=f.sha(path(block,"donor"))
    if dst.exists():
        with np.load(dst) as z:
            assert all(str(z[k])==v for k,v in meta.items())
        return
    with np.load(path(block,"recipient")) as z:
        assert str(z["stamp"])==STAMP and z["seed"].tolist()==[RECIPIENT,block] and np.array_equal(z["targets"],np.r_[MB,TARGET])
        raw=dict(z)
    if stage=="transfer":
        with np.load(path(block,"donor")) as z:
            assert str(z["stamp"])==STAMP and z["seed"].tolist()==[DONOR,block] and np.array_equal(z["targets"],np.r_[MB,TARGET])
            states={k:z[k] for k in z.files if k.startswith(("v_","g_","r_"))}
        with np.load(path(block,"own")) as z:
            hashes={k:str(z[k]) for k in z.files if k.startswith("fixed_")}
    else:
        states=raw
    result=meta.copy()
    for d,odor,t,n in presentations(raw):
        key=f"{d}_{odor}"
        observed=[codes(t,n,roster) for roster in (MB,TARGET)]
        use=(t>=LEFT-18)&(t<RIGHT-18)
        t,n=t[use],n[use]
        mbon_arrivals=kernel.arrival_edges(t,n,MB_INPUT[0],18,LEFT,RIGHT)
        fixed=(t<LEFT)|(~MB_MASK[n])
        fixed_t,fixed_n=t[fixed],n[fixed]
        result["fixed_"+key]=digest(*mbon_arrivals,fixed_t,fixed_n,*(raw[k+"_"+key][96:] for k in "vgr"))
        if stage=="transfer":
            assert result["fixed_"+key]==hashes["fixed_"+key]
        for source in ([odor] if stage=="own" else (odor, "B" if odor=="A" else "A")):
            emitted=replay(states,f"{d}_{source}",slice(0,96),mbon_arrivals,MB_INPUT)
            t2,n2=splice(fixed_t,fixed_n,emitted)
            target_arrivals=kernel.arrival_edges(t2,n2,TARGET_INPUT[0],18,LEFT,RIGHT)
            received=replay(raw,key,slice(96,None),target_arrivals,TARGET_INPUT)
            if stage=="own":
                assert np.array_equal(t2,t) and np.array_equal(n2,n)
                assert np.array_equal(emitted,observed[0]) and np.array_equal(received,observed[1]),(block,key)
            label=key if stage=="own" else key+"_"+source
            result["mbon_"+label]=emitted
            result["target_"+label]=received
    native.save_npz(dst,result)


def run(stage,workers):
    path(1,stage).parent.mkdir(exist_ok=True)
    if stage=="transfer":
        gate=f.old.read_json(OUT/"identity_gate.json")
        assert gate["all_exact"] and gate["blocks"]==N and gate["checks"]==f.sha(OUT/"identity_check.csv")
        gate=f.sha(OUT/"identity_gate.json")
    else:
        gate=""
    with ProcessPoolExecutor(workers,initializer=setup) as pool:
        for b,_ in enumerate(pool.map(work,((b,stage,gate) for b in range(1,N+1))),1):
            if b%128==0 or b==N:
                print(stage,b,N,flush=True)
    if stage=="own":
        rows=[]
        for b in range(1,N+1):
            with np.load(path(b,"own")) as z:
                for d in f.DURATIONS:
                    for odor in "AB":
                        for pop in ("mbon","target"):
                            ev=z[f"{pop}_{d}_{odor}"]
                            cut=np.searchsorted(ev,(MID-LEFT)*96)
                            rows.append(dict(block=b,duration_ms=d,odor=odor,population=pop,
                                             early_spikes=cut,late_spikes=len(ev)-cut,identical=True))
        pd.DataFrame(rows).to_csv(OUT/"identity_check.csv",index=False)
        f.old.freeze(OUT/"identity_gate.json",dict(blocks=N,presentations=N*6,all_exact=True,
                     checks=f.sha(OUT/"identity_check.csv"),protocol=f.sha(OUT/"protocol.json"),replay_code=f.sha(Path(__file__))))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["own","transfer"])
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    run(args.stage,args.workers)
