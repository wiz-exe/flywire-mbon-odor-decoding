"""Validate chronology first, then replay each distinct bin prefix with its own LIF state."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import permutations
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from flygwt import lif
from run_pilot_26 import OUT, ANATOMY, N, SEED, LEFT, RIGHT, BIN, path, save_npz, f, p

ORDERS = np.array(list(permutations(range(5))), dtype=np.int32)


def prefix_tree():
    prefixes = [()]
    for length in range(1, 6):
        prefixes.extend(permutations(range(5), length))
    ix = {prefix: i for i, prefix in enumerate(prefixes)}
    parent = np.array([-1] + [ix[x[:-1]] for x in prefixes[1:]], np.int32)
    slot = np.array([-1] + [x[-1] for x in prefixes[1:]], np.int32)
    depth = np.array([len(x) for x in prefixes], np.int32)
    leaves = np.array([ix[tuple(order)] for order in ORDERS], np.int32)
    return parent, slot, depth, leaves


TREE = prefix_tree()
CHAIN = (np.arange(-1,5,dtype=np.int32), np.arange(-1,5,dtype=np.int32),
         np.arange(6,dtype=np.int32), np.array([5],np.int32))


def setup():
    global EDGES, TARGETS, TARGET_MAP, STAMP, COEFS
    spec = f.old.read_json(OUT/"protocol.json")
    STAMP = f.sha(OUT/"protocol.json")
    assert spec["anatomy_files"]["edges.csv"] == f.sha(ANATOMY/"edges.csv")
    assert spec["targets_sha256"] == f.sha(OUT/"targets.csv")
    TARGETS = pd.read_csv(OUT/"targets.csv").model_index.to_numpy()
    size = f.old.read_json(ANATOMY/"anatomy.json")["network_cells"]
    TARGET_MAP = np.full(size, -1, np.int32)
    TARGET_MAP[TARGETS] = np.arange(len(TARGETS))
    edges = pd.read_csv(ANATOMY/"edges.csv", float_precision="round_trip")
    assert len(edges) == 79588 and edges.csr_index.is_monotonic_increasing
    counts = np.bincount(edges.pre.to_numpy(), minlength=size)
    post = TARGET_MAP[edges.post]
    assert np.all(post >= 0) and np.allclose(edges.weight_mV, edges.signed_synapses*f.PARAM.w_syn, atol=1e-12, rtol=0)
    EDGES = np.r_[0, counts.cumsum()], post, edges.weight_mV.to_numpy()
    COEFS = lif._coefficients(f.PARAM)


@njit(cache=True)
def arrival_edges(t, n, ptr, delay, start, stop):
    # The archive preserves native source order at each step; each row preserves native edge order.
    left = np.searchsorted(t, start-delay)
    right = np.searchsorted(t, stop-delay)
    offsets = np.zeros(stop-start+1, np.int64)
    for i in range(left,right):
        offsets[t[i]+delay-start+1] += ptr[n[i]+1]-ptr[n[i]]
    offsets = np.cumsum(offsets)
    edges = np.empty(offsets[-1], np.int32)
    k = 0
    for i in range(left,right):
        for e in range(ptr[n[i]], ptr[n[i]+1]):
            edges[k] = e
            k += 1
    return offsets, edges


@njit(cache=True)
def run_tree(v0, g0, r0, offsets, events, post, weights, parent, slot, depth, leaves,
             em, es, coupling, rest, threshold, reset, refractory):
    size, targets = len(parent), len(v0)
    v = np.empty((size,targets))
    g = np.empty_like(v)
    ref = np.empty((size,targets),np.int32)
    counts = np.zeros((size,targets),np.int16)
    v[0],g[0],ref[0] = v0,g0,r0
    end_ptr = np.zeros(size+1,np.int32)
    # At most ceil(250/22) spikes per cell in one bin. Grow only with actual events.
    log = np.empty(max(1024, size * 220), np.uint16)
    used = 0
    for j in range(1,size):
        k = parent[j]
        v[j],g[j],ref[j],counts[j] = v[k],g[k],ref[k],counts[k]
        vol, cond, until = v[j],g[j],ref[j]
        clock0, input0 = (depth[j]-1)*BIN, slot[j]*BIN
        for within in range(BIN):
            step, arrival = clock0+within, input0+within
            for m in range(targets):
                if step >= until[m]:
                    vol[m] = rest + (vol[m]-rest)*em + coupling*cond[m]
                    cond[m] *= es
            for m in range(targets):
                if step >= until[m] and vol[m] > threshold:
                    vol[m],cond[m],until[m] = reset,0.,step+refractory
                    counts[j,m] += 1
                    if used == len(log):
                        bigger = np.empty(len(log)*2, np.uint16)
                        bigger[:used] = log
                        log = bigger
                    log[used] = within*targets+m
                    used += 1
            for q in range(offsets[arrival], offsets[arrival+1]):
                edge = events[q]
                m = post[edge]
                if step >= until[m]:
                    cond[m] += weights[edge]
        end_ptr[j+1] = used
    return end_ptr, log[:used].copy(), counts[leaves]


def full_codes(pointer, events, leaf, parent):
    chain = []
    while leaf > 0:
        chain.append(events[pointer[leaf]:pointer[leaf+1]].astype(np.int32))
        leaf = parent[leaf]
    return np.concatenate([values+i*BIN*96 for i,values in enumerate(reversed(chain))])


def run_block(block, stage, gate):
    filename = path(block)
    raw_hash = f.sha(filename)
    with np.load(filename) as z:
        raw = dict(z)
    assert str(raw["stamp"]) == STAMP and raw["seed"].tolist() == [SEED,block]
    assert np.array_equal(TARGETS,raw["targets"])
    tree = CHAIN if stage == "identity" else TREE
    dest = path(block,stage)
    if dest.exists():
        with np.load(dest) as z:
            assert str(z["raw_sha"]) == raw_hash and str(z["protocol"]) == STAMP and str(z["gate"]) == gate
            assert str(z["code_sha"]) == f.sha(Path(__file__))
        return
    saved = dict(raw_sha=raw_hash, protocol=STAMP, gate=gate, code_sha=f.sha(Path(__file__)))
    for duration,odor,t,n in p.parent.trials(raw):
        key = f"{duration}_{odor}"
        assert np.all(t[1:] >= t[:-1])
        offsets, events = arrival_edges(t,n,EDGES[0],f.DELAY,LEFT,RIGHT)
        pointer, log, counts = run_tree(raw["v_"+key],raw["g_"+key],raw["r_"+key],offsets,events,
                                        EDGES[1],EDGES[2],*tree,*COEFS,f.PARAM.v0,f.PARAM.v_th,f.PARAM.v_rst,22)
        chronological = full_codes(pointer,log,tree[3][0],tree[0])
        selected = (t>=LEFT)&(t<RIGHT)&(TARGET_MAP[n]>=0)
        expected = (t[selected]-LEFT)*96+TARGET_MAP[n[selected]]
        if not np.array_equal(chronological,expected):
            raise ValueError(f"Native event mismatch at block {block}, {key}")
        assert np.array_equal(counts[0], np.bincount(expected%96,minlength=96))
        if stage == "identity":
            saved["native_"+key] = expected
            saved["replay_"+key] = chronological
        else:
            saved["ptr_"+key],saved["events_"+key],saved["counts_"+key] = pointer,log,counts
        saved["arrivals_"+key] = len(events)
    save_npz(dest,saved)


def stage_run(stage, workers):
    assert len(list(path(1).parent.glob("block_*.npz"))) == N
    gate = ""
    if stage == "orders":
        record = f.old.read_json(OUT/"identity_gate.json")
        assert record["blocks"] == N and record["presentations"] == N*6 and record["all_exact"]
        assert record["raw_manifest_sha256"] == f.sha(OUT/"identity_check.csv")
        assert record["protocol"] == f.sha(OUT/"protocol.json") and record["replay_code"] == f.sha(Path(__file__))
        tab = pd.read_csv(OUT/"identity_check.csv").groupby("block").first()
        for b,row in tab.iterrows():
            assert f.sha(path(b)) == row.raw_sha256 and f.sha(path(b,"identity")) == row.identity_sha256
        gate = f.sha(OUT/"identity_gate.json")
        save_npz(OUT/"orders.npz", dict(orders=ORDERS+1,parent=TREE[0],input_bin=TREE[1]+1,depth=TREE[2],leaves=TREE[3]))
    path(1,stage).parent.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers,initializer=setup) as pool:
        for i,job in enumerate(as_completed([pool.submit(run_block,b,stage,gate) for b in range(1,N+1)]),1):
            job.result()
            if i%64 == 0:
                print(stage,i,"/",N,flush=True)
    if stage == "identity":
        rows = []
        for b in range(1,N+1):
            identity_sha = f.sha(path(b,stage))
            with np.load(path(b,stage)) as z:
                for d in f.DURATIONS:
                    for odor in f.ODORS:
                        key = f"{d}_{odor}"
                        orig,copy = z["native_"+key], z["replay_"+key]
                        assert np.array_equal(orig,copy)
                        rows.append(dict(block=b,duration_ms=d,reference=odor,exact=True,spikes=len(orig),
                                         arrivals=int(z["arrivals_"+key]),raw_sha256=str(z["raw_sha"]),identity_sha256=identity_sha))
        data = pd.DataFrame(rows)
        data.to_csv(OUT/"identity_check.csv",index=False)
        f.old.freeze(OUT/"identity_gate.json",dict(blocks=N,presentations=len(data),targets=96,all_exact=True,
                     matched_spikes=int(data.spikes.sum()),offered_arrivals=int(data.arrivals.sum()),
                     raw_manifest_sha256=f.sha(OUT/"identity_check.csv"),protocol=f.sha(OUT/"protocol.json"),
                     replay_code=f.sha(Path(__file__))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("identity","orders"))
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    stage_run(args.stage,args.workers)
