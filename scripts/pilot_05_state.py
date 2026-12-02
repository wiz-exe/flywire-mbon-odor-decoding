"""Continue the original Shiu kernel from an exact, branchable delay-queue state."""
from dataclasses import dataclass

import numpy as np
from flygwt import lif


@dataclass
class State:
    voltage: np.ndarray
    conductance: np.ndarray
    refractory_end: np.ndarray
    pending_neurons: np.ndarray
    pending_steps: np.ndarray


def initial(prep):
    n = len(prep.rest)
    return State(np.full(n, prep.params.v0), np.zeros(n), np.zeros(n, np.int64),
                 np.empty(0, np.int32), np.empty(0, np.int64))


def advance(state, prep, length, events):
    """Input and output steps are relative to this epoch. Its parent is immutable."""
    p, delay = prep.params, prep.delay
    end = delay + length
    assert delay > 0 and length >= delay
    v, g = state.voltage.copy(), state.conductance.copy()
    ref = state.refractory_end + delay
    prefix = len(state.pending_steps)
    capacity = prefix + len(v) + max(65536, 56 * length)
    neurons = np.empty(capacity, np.int32)
    neurons[:prefix] = state.pending_neurons
    ptr = np.zeros(end + 1, np.int64)
    ptr[:delay+1] = np.searchsorted(state.pending_steps + delay, np.arange(delay+1))
    steps, cells = events
    order = np.argsort(steps, kind="stable")
    if len(steps) and (steps.min() < 0 or steps.max() >= length):
        raise ValueError("Input outside epoch")
    ext_ptr = np.searchsorted(steps[order], np.arange(length+1))
    ext_cells = cells[order]
    empty = np.empty(0,np.int32)
    bg_ptr = np.zeros(length+1,np.int64)
    coeffs = lif._coefficients(p)
    applied = np.zeros(3,np.int64)
    step, n = delay, prefix
    while step < end:
        if n + len(v) > len(neurons):
            grown = np.empty(len(neurons)*2, np.int32)
            grown[:n] = neurons[:n]
            neurons = grown
        step,n = lif._advance(step,end,delay,v,g,ref,prep.ref_inc,prep.rest,*coeffs,p.v_th,p.v_rst,
                              delay,prep.indptr,prep.indices,prep.weights,prep.silenced,neurons,ptr,n,
                              ext_ptr,ext_cells,p.f_poi*p.w_syn,bg_ptr,empty,0.,applied)
    ptr[end] = n
    returned = neurons[prefix:n]
    times = np.repeat(np.arange(length,dtype=np.int32), np.diff(ptr[delay:]))
    tail = np.searchsorted(times, length-delay)
    child = State(v,g,np.maximum(ref-end,0),returned[tail:].copy(),times[tail:].astype(np.int64)-length)
    return child, times, returned
