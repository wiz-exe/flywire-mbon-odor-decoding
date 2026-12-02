"""Anatomical KC to MBON projection and onset-aligned observations for Pilot 21."""
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from flygwt import lif
import run_pilot_20 as prior

OUT = prior.OUT.parent/"pilot_21"
old = prior.prev.old
p16 = prior.prev.P16
p6 = prior.prev.P6
SEED, BLOCKS = 2026121501, 96
DURATIONS = (125,250,375)
ODORS, PROBES = prior.ODORS, prior.PROBES
READERS = ("KC","input","MBON")
START, STOP = 3750, 5000
PARAM = lif.LIFParams()
DELAY = lif._delay_steps(PARAM.t_dly,PARAM.dt)
REFRACTORY = lif._timestep(PARAM.t_rfc,PARAM.dt)
sha = old.sha


def projection(ids,net,roster):
    kc = roster.loc[roster.pool=="KC","model_index"].to_numpy()
    mb = roster.loc[roster.pool=="MBON","model_index"].to_numpy()
    assert len(kc)==5177 and len(mb)==96 and np.array_equal(ids[roster.model_index],roster.root_id)
    kmap = np.full(net.n,-1,np.int32)
    mmap = kmap.copy()
    kmap[kc],mmap[mb] = np.arange(len(kc)),np.arange(len(mb))
    parts = []
    for pre in kc:
        lo,hi = net.indptr[pre:pre+2]
        ix = np.flatnonzero(mmap[net.indices[lo:hi]]>=0)+lo
        if len(ix):
            parts.append(pd.DataFrame(dict(pre=pre,post=net.indices[ix],csr_index=ix,weight_mV=net.weights[ix])))
    edges = pd.concat(parts,ignore_index=True)
    edges["pre_root_id"],edges["post_root_id"] = ids[edges.pre],ids[edges.post]
    edges["signed_synapses"] = np.rint(edges.weight_mV/PARAM.w_syn).astype(np.int64)
    assert np.allclose(edges.signed_synapses*PARAM.w_syn,edges.weight_mV,rtol=0,atol=1e-12)
    return edges


def maps():
    roster = pd.read_csv(OUT/"readout_cells.csv")
    kc = roster.loc[roster.pool=="KC","model_index"].to_numpy()
    mb = roster.loc[roster.pool=="MBON","model_index"].to_numpy()
    # Historical recordings also include cells absent from this roster.
    n = old.read_json(OUT/"anatomy.json")["network_cells"]
    kmap = np.full(n,-1,np.int32)
    mmap = kmap.copy()
    kmap[kc],mmap[mb] = np.arange(len(kc)),np.arange(len(mb))
    edges = pd.read_csv(OUT/"kc_mbon_edges.csv")
    ptr = np.r_[0,np.bincount(kmap[edges.pre],minlength=len(kc)).cumsum()]
    assert edges.pre.is_monotonic_increasing
    return (kmap,mmap,ptr,mmap[edges.post],edges.signed_synapses.to_numpy())


@njit(cache=True)
def observe(t,n,kmap,mmap,ptr,post,weight):
    kc = np.zeros(len(ptr)-1,np.int32)
    mb = np.zeros(96,np.int32)
    attempted = np.zeros(96,np.int64)
    accepted = np.zeros(96,np.int64)
    blocked = np.zeros((STOP-START,96),np.bool_)
    for i in range(np.searchsorted(t,START-REFRACTORY+1),np.searchsorted(t,STOP)):
        target = mmap[n[i]]
        if target>=0:
            step = t[i]
            blocked[max(step-START,0):min(step+REFRACTORY,STOP)-START,target] = True
            if step>=START:
                mb[target] += 1
    for i in range(np.searchsorted(t,START-DELAY),np.searchsorted(t,STOP)):
        source = kmap[n[i]]
        if source<0:
            continue
        if t[i]>=START:
            kc[source] += 1
        arrival = t[i]+DELAY-START
        if arrival<STOP-START:
            for edge in range(ptr[source],ptr[source+1]):
                target = post[edge]
                attempted[target] += weight[edge]
                if not blocked[arrival,target]:
                    accepted[target] += weight[edge]
    return kc,accepted*PARAM_WEIGHT,mb,attempted*PARAM_WEIGHT


PARAM_WEIGHT = PARAM.w_syn


def trials(raw):
    for d in DURATIONS:
        for ref in ODORS:
            rt,rn = prior.get(raw,f"ref_{d}_{ref}")
            for probe in PROBES:
                pt,pn = prior.get(raw,f"probe_{d}_{ref}_{probe}")
                yield (d,ref,probe),np.r_[rt,pt+d*10],np.r_[rn,pn]


def normalize(x):
    total = np.abs(x).sum(axis=-1,keepdims=True)
    return x/np.where(total>0,total,1.)


def raw_path(b):
    return OUT/"raw"/f"block_{b:03}.npz"
