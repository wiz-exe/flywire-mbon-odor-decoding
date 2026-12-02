"""Whole-brain leaky integrate-and-fire model (Layer C), after Shiu et al. 2024.

SPECIFICATION (contract).  Function bodies are implemented against these
docstrings; signatures and documented behaviour must not change.

Reference implementation
------------------------
Shiu et al. (2024) Nature 634:210-219; code github.com/philshiu/Drosophila_brain_model
(``model.py``, MIT licence), simulated with Brian2 at its default time step
(0.1 ms) and default schedule.  This module re-implements that model with numba
so that whole-brain trials run fast on one workstation.  On small networks it
must reproduce Brian2's spike trains EXACTLY (same neuron, same time step) when
both receive identical input spike trains; that equivalence is the module's
primary validation.  Where this docstring and Brian2's behaviour for Shiu's
model differ, Brian2's behaviour wins and the difference is reported.

Model (units: ms, mV, Hz)
-------------------------
Per neuron i::

    dv/dt = (v0 - v + g + u_i) / t_mbr      (frozen while refractory)
    dg/dt = -g / tau                         (frozen while refractory)

* ``u_i`` is a constant external drive (0 in Shiu et al.; this project uses it
  for tonic background and for the neuromodulatory gain term ``gain * M_i``).
* Spike when ``v > v_th`` and the neuron is not refractory; reset ``v = v_rst``,
  ``g = 0``; the neuron is then refractory for ``rfc_i`` (``t_rfc`` by default,
  0 for neurons that receive Poisson stimulation, as in Shiu et al.).
* A spike of neuron j adds ``w_ji`` to ``g_i`` after the axonal delay
  ``t_dly`` (rounded to whole steps as Brian2 does).  ``w_ji = w_syn *``
  signed synapse count.
* Poisson stimulation (Shiu's ``PoissonInput`` with ``N = 1`` on ``v``): in every
  step in which the stimulus is on, a stimulated neuron receives one event with
  probability ``rate * dt`` (per ms), and each event adds ``f_poi * w_syn`` to
  ``v``.
* Optional Poisson background (this project's extension, off by default): every
  neuron receives independent events at ``bg_rate`` Hz, each adding ``bg_weight``
  mV to ``g``.

Integration is the exact solution of the linear system over one step (Brian2
method "linear"); with ``e_m = exp(-dt/t_mbr)``, ``e_s = exp(-dt/tau)``::

    g' = g * e_s
    v' = v0 + u + (v - v0 - u) * e_m + g * tau / (tau - t_mbr) * (e_s - e_m)

Order of operations inside one step must follow Brian2's default schedule for
Shiu's objects (state update; threshold; synaptic and Poisson events; reset),
including Brian2's exact refractoriness convention.  The implementer verifies
each of these against Brian2 itself rather than relying on this summary.
"""

from __future__ import annotations

import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

# Schedule of one step, as verified against Brian2 2.11 (numpy target) for Shiu's objects:
#   1. "groups": not_refractory = timestep(t - lastspike) >= timestep(rfc); v and g of
#      non-refractory neurons advance by the exact one-step solution, the others stay frozen.
#   2. "thresholds": spike if v > v_th and not_refractory; the spiking neuron is marked
#      refractory for the rest of this step whatever its rfc, and lastspike = t.
#   3. "synapses": deliveries of spikes emitted D = (int)(t_dly / dt + 0.5) steps earlier
#      (g += w), then Poisson input (v += f_poi * w_syn).  Both are conditional writes:
#      an event whose target is refractory at this moment is discarded, not deferred.
#   4. "resets": v = v_rst, g = 0 for this step's spiking neurons.
# Because a spiking neuron discards every event of step 3, applying its reset in step 2
# gives identical states.  A neuron that spiked at step s is therefore not refractory
# again from step s + max(timestep(rfc), 1) on.

_MS = 1e-3              # seconds per ms (Brian2's unit ms)
_EPSILON_DT = 1e-4      # Brian2 Clock.epsilon_dt
_TIMESTEP_SHIFT = 1e-3  # Brian2 timestep(): shift by 1e-3 dt before truncating
_CHUNK_STEPS = 250      # steps per kernel call; external events are drawn chunk by chunk (results do not
                        # depend on it; 250 keeps the background-event arrays of a whole-brain chunk near 150 MB)
_INITIAL_SPIKE_CAPACITY = 1 << 16

_CONNECTIVITY_COLUMNS = (
    "Presynaptic_ID", "Postsynaptic_ID", "Presynaptic_Index", "Postsynaptic_Index",
    "Excitatory x Connectivity",
)


@dataclass(frozen=True)
class LIFParams:
    """Model constants (Shiu et al. 2024 defaults)."""

    dt: float = 0.1          # ms
    v0: float = -52.0        # mV, resting potential
    v_rst: float = -52.0     # mV, reset potential
    v_th: float = -45.0      # mV, threshold
    t_mbr: float = 20.0      # ms, membrane time constant
    tau: float = 5.0         # ms, synaptic decay
    t_rfc: float = 2.2       # ms, refractory period
    t_dly: float = 1.8       # ms, synaptic delay
    w_syn: float = 0.275     # mV per synapse
    f_poi: float = 250.0     # Poisson event weight in units of w_syn
    bg_rate: float = 0.0     # Hz, background events per neuron (extension)
    bg_weight: float = 0.0   # mV added to g per background event (extension)


@dataclass(frozen=True)
class LIFNetwork:
    """Outgoing-synapse CSR of a network.

    ``indptr`` int64 (n + 1,), ``indices`` int32 postsynaptic neuron, ``weights``
    float64 mV (``w_syn`` times signed synapse count); entries of each row sorted
    by postsynaptic index; zero weights are not stored.
    """

    n: int
    indptr: np.ndarray
    indices: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class Stimulus:
    """Poisson stimulation of ``neurons`` at ``rate`` Hz while ``t_on <= t < t_off`` (ms)."""

    neurons: np.ndarray
    rate: float
    t_on: float = 0.0
    t_off: float = float("inf")


@dataclass(frozen=True)
class LIFResult:
    """Spikes of one trial: ``neuron`` (int32) and ``step`` (int64), sorted by (step, neuron).

    ``time`` (ms) is ``step * dt``.  ``n_steps`` is the number of simulated steps.
    ``info`` holds wall time and event counts.
    """

    neuron: np.ndarray
    step: np.ndarray
    dt: float
    n_steps: int
    info: dict = field(default_factory=dict)

    @property
    def time(self) -> np.ndarray:
        return self.step * self.dt


# ----------------------------------------------------------------------------- numba kernel


@njit(cache=True)
def _advance(
    step0, step1, base, v, g, ref_end, ref_inc, rest, e_m, e_s, coupling, v_th, v_rst, delay,
    indptr, indices, weights, silenced, spk_neuron, spk_ptr, n_spk,
    ext_ptr, ext_neuron, ext_amount, bg_ptr, bg_neuron, bg_weight, applied,
):
    """Advance steps ``step0 .. step1 - 1`` in place (schedule in the comment at the top of the module).

    ``ref_end[i]``: first step at which neuron i is not refractory.  ``spk_ptr[s]``:
    offset of step s's spikes in ``spk_neuron``.  ``ext_ptr`` / ``bg_ptr`` index the
    chunk's v events and g events by ``step - base``.  Stops early, before a step
    whose spikes might not fit into ``spk_neuron``; returns the next step to
    simulate and the spike count.
    """
    n = v.shape[0]
    n_syn = 0
    n_ext = 0
    n_bg = 0
    step = step0
    while step < step1 and n_spk + n <= spk_neuron.shape[0]:
        spk_ptr[step] = n_spk
        # Separate update and threshold loops keep the update branch-free (vectorised).
        for i in range(n):
            v_old = v[i]
            g_old = g[i]
            if step >= ref_end[i]:
                v_new = rest[i] + (v_old - rest[i]) * e_m + coupling * g_old
                g_new = g_old * e_s
            else:
                v_new = v_old
                g_new = g_old
            v[i] = v_new
            g[i] = g_new
        for i in range(n):
            if v[i] > v_th and step >= ref_end[i]:
                spk_neuron[n_spk] = i
                n_spk += 1
                ref_end[i] = step + ref_inc[i]
                v[i] = v_rst
                g[i] = 0.0
        src = step - delay
        if src >= 0:
            hi = spk_ptr[src + 1] if src < step else n_spk
            for k in range(spk_ptr[src], hi):
                j = spk_neuron[k]
                if silenced[j]:
                    continue
                for e in range(indptr[j], indptr[j + 1]):
                    post = indices[e]
                    if step >= ref_end[post]:
                        g[post] += weights[e]
                        n_syn += 1
        r = step - base
        for k in range(ext_ptr[r], ext_ptr[r + 1]):
            i = ext_neuron[k]
            if step >= ref_end[i]:
                v[i] += ext_amount
                n_ext += 1
        for k in range(bg_ptr[r], bg_ptr[r + 1]):
            i = bg_neuron[k]
            if step >= ref_end[i]:
                g[i] += bg_weight
                n_bg += 1
        step += 1
    applied[0] += n_syn
    applied[1] += n_ext
    applied[2] += n_bg
    return step, n_spk


# ----------------------------------------------------------------------------- preparation


# Brian2 holds times in seconds and rounds them to steps there; doing the same with
# 1 ms = 1e-3 s reproduces its step counts for times given in ms, including at half
# steps, where the rounding in ms can differ (e.g. t_dly = 0.35 ms at dt = 0.1 ms).


def _duration_steps(duration: float, dt: float) -> int:
    """Whole steps of ``dt`` in ``duration`` (ms) as Brian2's ``Clock._calc_timestep`` counts them.

    The nearest whole number if it lies within ``1e-4 * dt`` of ``duration``,
    otherwise the next whole number up.
    """
    target, step = duration * _MS, dt * _MS
    nearest = round(target / step)
    if nearest * step == target or abs(nearest * step - target) / step <= _EPSILON_DT:
        return int(nearest)
    return int(math.ceil(target / step))


def _timestep(t: float, dt: float) -> int:
    """Brian2's ``timestep(t, dt)`` (refractory periods) for ``t`` and ``dt`` in ms."""
    t_s, dt_s = t * _MS, dt * _MS
    return int((t_s + _TIMESTEP_SHIFT * dt_s) / dt_s)


def _delay_steps(t_dly: float, dt: float) -> int:
    """Brian2's spike-queue delay in steps, ``(int)(delay / dt + 0.5)``."""
    return int((t_dly * _MS) / (dt * _MS) + 0.5)


def _check_params(params: LIFParams) -> None:
    values = (params.dt, params.v0, params.v_rst, params.v_th, params.t_mbr, params.tau, params.t_rfc,
              params.t_dly, params.w_syn, params.f_poi, params.bg_rate, params.bg_weight)
    if not all(math.isfinite(x) for x in values):
        raise ValueError("all LIFParams fields must be finite")
    if params.dt <= 0 or params.t_mbr <= 0 or params.tau <= 0:
        raise ValueError("dt, t_mbr and tau must be positive")
    if params.t_rfc < 0 or params.t_dly < 0 or params.bg_rate < 0:
        raise ValueError("t_rfc, t_dly and bg_rate must be non-negative")


def _coefficients(params: LIFParams) -> tuple[float, float, float]:
    """``e_m``, ``e_s`` and the coupling ``tau / (tau - t_mbr) * (e_s - e_m)``.

    The coupling is evaluated as ``e_m * tau * expm1(x) / (tau - t_mbr)`` with
    ``x = dt * (tau - t_mbr) / (tau * t_mbr)``: the same quantity, without
    cancellation when ``tau`` is close to ``t_mbr``.  At ``tau == t_mbr`` the exact
    solution has the limit ``e_m * dt / t_mbr``.
    """
    dt, t_mbr, tau = params.dt, params.t_mbr, params.tau
    e_m = math.exp(-dt / t_mbr)
    e_s = math.exp(-dt / tau)
    if tau == t_mbr:
        return e_m, e_s, e_m * dt / t_mbr
    return e_m, e_s, e_m * tau * math.expm1(dt * (tau - t_mbr) / (tau * t_mbr)) / (tau - t_mbr)


def _integer_array(values, what: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{what} must be one-dimensional")
    if array.size == 0:
        return np.empty(0, dtype=np.int64)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{what} must have an integer dtype, got {array.dtype}")
    return array.astype(np.int64)


def _neuron_indices(values, n: int, what: str) -> np.ndarray:
    array = _integer_array(values, what)
    if array.size and (array.min() < 0 or array.max() >= n):
        raise ValueError(f"{what} contains indices outside [0, {n})")
    return array


def _check_network(net: LIFNetwork) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = net.n
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0 or n > np.iinfo(np.int32).max:
        raise ValueError("LIFNetwork.n must be a non-negative int32-sized integer")
    indptr, indices, weights = np.asarray(net.indptr), np.asarray(net.indices), np.asarray(net.weights)
    if not (indptr.ndim == indices.ndim == weights.ndim == 1):
        raise ValueError("LIFNetwork arrays must be one-dimensional")
    if not (np.issubdtype(indptr.dtype, np.integer) and np.issubdtype(indices.dtype, np.integer)
            and np.issubdtype(weights.dtype, np.floating)):
        raise ValueError("LIFNetwork.indptr and indices must be integer arrays and weights a float array")
    if indptr.shape != (n + 1,) or indptr[0] != 0 or indptr[-1] != indices.size or np.any(np.diff(indptr) < 0):
        raise ValueError("LIFNetwork.indptr is not a valid CSR pointer for n rows")
    if weights.size != indices.size:
        raise ValueError("LIFNetwork.weights and indices differ in length")
    if indices.size and (indices.min() < 0 or indices.max() >= n):
        raise ValueError("LIFNetwork.indices contains neurons outside [0, n)")
    if not np.all(np.isfinite(weights)):
        raise ValueError("LIFNetwork.weights must be finite")
    return (np.ascontiguousarray(indptr, dtype=np.int64), np.ascontiguousarray(indices, dtype=np.int32),
            np.ascontiguousarray(weights, dtype=np.float64))


@dataclass(frozen=True)
class _Prepared:
    """Validated, kernel-ready description of one trial (everything except external events)."""

    params: LIFParams
    n_steps: int
    indptr: np.ndarray
    indices: np.ndarray
    weights: np.ndarray
    silenced: np.ndarray
    rest: np.ndarray
    ref_inc: np.ndarray
    delay: int


def _prepare(
    net: LIFNetwork,
    params: LIFParams,
    t_run: float,
    zero_refractory: np.ndarray,
    silenced: np.ndarray | None,
    drive: np.ndarray | float,
) -> _Prepared:
    _check_params(params)
    indptr, indices, weights = _check_network(net)
    n = int(net.n)
    if not (math.isfinite(t_run) and t_run >= 0):
        raise ValueError("t_run must be finite and non-negative")
    mask = np.zeros(n, dtype=np.bool_)
    if silenced is not None:
        mask[_neuron_indices(silenced, n, "silenced")] = True
    u = np.asarray(drive, dtype=np.float64)
    if u.ndim == 0:
        u = np.full(n, float(u))
    elif u.shape != (n,):
        raise ValueError(f"drive must be a scalar or an array of length {n}")
    if not np.all(np.isfinite(u)):
        raise ValueError("drive must be finite")
    # A spiking neuron is refractory for the rest of its spike step even when rfc = 0.
    ref_inc = np.full(n, max(_timestep(params.t_rfc, params.dt), 1), dtype=np.int64)
    ref_inc[zero_refractory] = max(_timestep(0.0, params.dt), 1)
    return _Prepared(
        params=params,
        n_steps=_duration_steps(t_run, params.dt),
        indptr=indptr,
        indices=indices,
        weights=weights,
        silenced=mask,
        rest=params.v0 + u,
        ref_inc=ref_inc,
        delay=_delay_steps(params.t_dly, params.dt),
    )


# Events of one chunk [c0, c1): (v-event pointer by step - c0, v-event neurons, g-event pointer, g-event neurons).
_ChunkEvents = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _no_events(c0: int, c1: int) -> tuple[np.ndarray, np.ndarray]:
    return np.zeros(c1 - c0 + 1, dtype=np.int64), np.empty(0, dtype=np.int32)


def _pointer(sorted_steps: np.ndarray, c0: int, c1: int) -> np.ndarray:
    return np.searchsorted(sorted_steps, np.arange(c0, c1 + 1)).astype(np.int64)


def _run(
    prep: _Prepared, events: Callable[[int, int], _ChunkEvents], ext_amount: float, bg_weight: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the kernel chunk by chunk; returns spike neurons, spike steps and applied-event counts."""
    p = prep.params
    e_m, e_s, coupling = _coefficients(p)
    n = prep.rest.shape[0]
    v = np.full(n, p.v0, dtype=np.float64)
    g = np.zeros(n, dtype=np.float64)
    ref_end = np.zeros(n, dtype=np.int64)
    spk_neuron = np.empty(_INITIAL_SPIKE_CAPACITY + n, dtype=np.int32)
    spk_ptr = np.zeros(prep.n_steps + 1, dtype=np.int64)
    applied = np.zeros(3, dtype=np.int64)
    n_spk = 0
    for c0 in range(0, prep.n_steps, _CHUNK_STEPS):
        c1 = min(c0 + _CHUNK_STEPS, prep.n_steps)
        ext_ptr, ext_neuron, bg_ptr, bg_neuron = events(c0, c1)
        step = c0
        while step < c1:
            if n_spk + n > spk_neuron.shape[0]:
                grown = np.empty(2 * spk_neuron.shape[0] + n, dtype=np.int32)
                grown[:n_spk] = spk_neuron[:n_spk]
                spk_neuron = grown
            step, n_spk = _advance(
                step, c1, c0, v, g, ref_end, prep.ref_inc, prep.rest, e_m, e_s, coupling, p.v_th, p.v_rst,
                prep.delay, prep.indptr, prep.indices, prep.weights, prep.silenced, spk_neuron, spk_ptr, n_spk,
                ext_ptr, ext_neuron, float(ext_amount), bg_ptr, bg_neuron, float(bg_weight), applied,
            )
    spk_ptr[prep.n_steps] = n_spk
    steps = np.repeat(np.arange(prep.n_steps, dtype=np.int64), np.diff(spk_ptr))
    return spk_neuron[:n_spk].copy(), steps, applied


def _step_at(t: float, dt: float, n_steps: int) -> int:
    """First step whose time is at least ``t`` (Brian2 clock tolerance), clipped to ``[0, n_steps]``."""
    if t <= 0:
        return 0
    if math.isinf(t):
        return n_steps
    return min(_duration_steps(t, dt), n_steps)


# ----------------------------------------------------------------------------- public API


def build_network(src: np.ndarray, dst: np.ndarray, signed_count: np.ndarray, n: int, params: LIFParams) -> LIFNetwork:
    """Build the outgoing CSR from directed pairs with signed synapse counts.

    Duplicate (src, dst) pairs are summed; pairs whose summed count is 0 are not
    stored.  Self-connections are allowed (Brian2 would simulate them).
    ``ValueError`` for indices outside ``[0, n)`` or mismatched lengths.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0 or n > np.iinfo(np.int32).max:
        raise ValueError("n must be a non-negative int32-sized integer")
    n = int(n)
    src = _neuron_indices(src, n, "src")
    dst = _neuron_indices(dst, n, "dst")
    count = _integer_array(signed_count, "signed_count")
    if not (src.size == dst.size == count.size):
        raise ValueError("src, dst and signed_count must have the same length")
    if not math.isfinite(params.w_syn):
        raise ValueError("params.w_syn must be finite")
    if src.size:
        order = np.lexsort((dst, src))
        src, dst, count = src[order], dst[order], count[order]
        first = np.ones(src.size, dtype=np.bool_)
        first[1:] = (src[1:] != src[:-1]) | (dst[1:] != dst[:-1])
        starts = np.flatnonzero(first)
        src, dst, count = src[starts], dst[starts], np.add.reduceat(count, starts)
        keep = count != 0
        src, dst, count = src[keep], dst[keep], count[keep]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(src, minlength=n), out=indptr[1:])
    return LIFNetwork(n=n, indptr=indptr, indices=dst.astype(np.int32),
                      weights=params.w_syn * count.astype(np.float64))


def simulate(
    net: LIFNetwork,
    params: LIFParams,
    t_run: float,
    stimuli: Sequence[Stimulus] = (),
    *,
    silenced: np.ndarray | None = None,
    drive: np.ndarray | float = 0.0,
    seed: int = 0,
) -> LIFResult:
    """Simulate one trial of ``t_run`` ms from rest (``v = v0``, ``g = 0``).

    ``silenced``: neurons whose OUTGOING synapses are set to 0 (Shiu's
    ``silence``).  ``drive``: ``u`` per neuron (array of length n) or a scalar.
    Neurons in any stimulus have refractory period 0 for the whole trial.
    Several stimuli may target the same neuron (events add).  Random numbers come
    only from ``numpy.random.SeedSequence(seed)`` (independent streams for
    stimulation and background); the result is bit-identical for the same
    inputs and seed.  Must handle 1.4e5 neurons and 1.5e7 synapses with sparse
    activity at a few seconds per simulated second on one core.
    """
    start = time.perf_counter()
    stimuli = tuple(stimuli)
    n = int(net.n)
    targets = [_neuron_indices(s.neurons, n, "Stimulus.neurons") for s in stimuli]
    zero_refractory = np.concatenate(targets) if targets else np.empty(0, dtype=np.int64)
    prep = _prepare(net, params, t_run, zero_refractory, silenced, drive)
    windows, probabilities = [], []
    for s in stimuli:
        if not (math.isfinite(s.rate) and s.rate >= 0):
            raise ValueError("Stimulus.rate must be finite and non-negative")
        if math.isnan(s.t_on) or math.isnan(s.t_off) or s.t_off < s.t_on:
            raise ValueError("Stimulus needs t_on <= t_off (ms)")
        probability = s.rate * params.dt / 1000.0
        if probability > 1:
            raise ValueError(f"Stimulus.rate {s.rate} Hz exceeds one event per step at dt = {params.dt} ms")
        probabilities.append(probability)
        windows.append((_step_at(s.t_on, params.dt, prep.n_steps), _step_at(s.t_off, params.dt, prep.n_steps)))

    stim_seq, bg_seq = np.random.SeedSequence(seed).spawn(2)
    stim_rngs = [np.random.default_rng(child) for child in stim_seq.spawn(len(stimuli))]
    count_rng, target_rng = (np.random.default_rng(child) for child in bg_seq.spawn(2))
    bg_mean = n * params.bg_rate * params.dt / 1000.0
    generated = np.zeros(2, dtype=np.int64)

    def events(c0: int, c1: int) -> _ChunkEvents:
        # Each stimulus and each background stream is consumed in step order, so the
        # draws do not depend on the chunk length.
        steps, neurons = [], []
        for rng, target, probability, (k_on, k_off) in zip(stim_rngs, targets, probabilities, windows):
            lo, hi = max(c0, k_on), min(c1, k_off)
            if hi > lo and target.size and probability > 0:
                rows, cols = np.nonzero(rng.random((hi - lo, target.size)) < probability)
                steps.append(rows + lo)
                neurons.append(target[cols])
        if steps:
            step_all = np.concatenate(steps)
            order = np.argsort(step_all, kind="stable")
            ext_ptr = _pointer(step_all[order], c0, c1)
            ext_neuron = np.concatenate(neurons)[order].astype(np.int32)
        else:
            ext_ptr, ext_neuron = _no_events(c0, c1)
        if bg_mean > 0:
            # Independent Poisson processes per neuron: a Poisson total per step, spread uniformly.
            per_step = count_rng.poisson(bg_mean, size=c1 - c0)
            bg_ptr = np.zeros(c1 - c0 + 1, dtype=np.int64)
            np.cumsum(per_step, out=bg_ptr[1:])
            bg_neuron = (target_rng.random(int(bg_ptr[-1])) * n).astype(np.int32)
        else:
            bg_ptr, bg_neuron = _no_events(c0, c1)
        generated[0] += ext_neuron.size
        generated[1] += bg_neuron.size
        return ext_ptr, ext_neuron, bg_ptr, bg_neuron

    neuron, step, applied = _run(prep, events, params.f_poi * params.w_syn, params.bg_weight)
    info = {
        "wall_time_s": time.perf_counter() - start,
        "seed": seed,
        "n_spikes": int(neuron.size),
        "n_stimulus_events": int(generated[0]),
        "n_stimulus_events_applied": int(applied[1]),
        "n_background_events": int(generated[1]),
        "n_background_events_applied": int(applied[2]),
        "n_synaptic_events_applied": int(applied[0]),
    }
    return LIFResult(neuron=neuron, step=step, dt=params.dt, n_steps=prep.n_steps, info=info)


def simulate_with_input_spikes(
    net: LIFNetwork,
    params: LIFParams,
    t_run: float,
    input_neuron: np.ndarray,
    input_step: np.ndarray,
    input_weight: float,
    *,
    zero_refractory: np.ndarray | None = None,
    silenced: np.ndarray | None = None,
    drive: np.ndarray | float = 0.0,
) -> LIFResult:
    """Deterministic variant used to compare with Brian2.

    Instead of Poisson stimulation, event k adds ``input_weight`` mV to ``v`` of
    ``input_neuron[k]`` at step ``input_step[k]``, in the same place of the
    schedule where Poisson events are applied in :func:`simulate`.  Neurons in
    ``zero_refractory`` have refractory period 0.  No background.
    """
    start = time.perf_counter()
    n = int(net.n)
    zero = _neuron_indices([] if zero_refractory is None else zero_refractory, n, "zero_refractory")
    prep = _prepare(net, params, t_run, zero, silenced, drive)
    neurons = _neuron_indices(input_neuron, n, "input_neuron")
    steps = _integer_array(input_step, "input_step")
    if steps.size != neurons.size:
        raise ValueError("input_neuron and input_step must have the same length")
    if steps.size and (steps.min() < 0 or steps.max() >= prep.n_steps):
        raise ValueError(f"input_step contains steps outside [0, {prep.n_steps})")
    if not math.isfinite(input_weight):
        raise ValueError("input_weight must be finite")
    order = np.argsort(steps, kind="stable")
    steps = steps[order]
    neurons = neurons[order].astype(np.int32)

    def events(c0: int, c1: int) -> _ChunkEvents:
        lo, hi = np.searchsorted(steps, [c0, c1])
        return (_pointer(steps[lo:hi], c0, c1), neurons[lo:hi]) + _no_events(c0, c1)

    neuron, step, applied = _run(prep, events, input_weight, 0.0)
    info = {
        "wall_time_s": time.perf_counter() - start,
        "n_spikes": int(neuron.size),
        "n_input_events": int(neurons.size),
        "n_input_events_applied": int(applied[1]),
        "n_synaptic_events_applied": int(applied[0]),
    }
    return LIFResult(neuron=neuron, step=step, dt=params.dt, n_steps=prep.n_steps, info=info)


_WORKER_ARGS: dict = {}
# Networks handed to worker processes through files rather than pipes: a large
# network pickled through a Windows pipe can fail under memory pressure
# (OSError 22, "pickle data was truncated"), and every worker would hold its
# own copy.  Files are written once per network and opened memory-mapped
# (copy-on-write) by the workers, which then share the pages.
_SHARED_FILES: dict[int, tuple[str, LIFNetwork]] = {}


def _shared_network_file(net: LIFNetwork) -> str:
    cached = _SHARED_FILES.get(id(net))
    if cached is not None and cached[1] is net:
        return cached[0]
    import atexit
    import shutil
    import tempfile

    folder = tempfile.mkdtemp(prefix="flygwt_lif_")
    for name in ("indptr", "indices", "weights"):
        np.save(f"{folder}/{name}.npy", np.ascontiguousarray(getattr(net, name)))
    atexit.register(shutil.rmtree, folder, True)
    _SHARED_FILES[id(net)] = (folder, net)
    return folder


def _init_worker(folder: str, n: int, params: LIFParams, t_run: float, stimuli: tuple, silenced, drive) -> None:
    arrays = {name: np.load(f"{folder}/{name}.npy", mmap_mode="c") for name in ("indptr", "indices", "weights")}
    net = LIFNetwork(n, np.asarray(arrays["indptr"]), np.asarray(arrays["indices"]), np.asarray(arrays["weights"]))
    _WORKER_ARGS["args"] = (net, params, t_run, stimuli, silenced, drive)


def _trial_in_worker(seed: int) -> LIFResult:
    net, params, t_run, stimuli, silenced, drive = _WORKER_ARGS["args"]
    return simulate(net, params, t_run, stimuli, silenced=silenced, drive=drive, seed=seed)


def simulate_trials(
    net: LIFNetwork,
    params: LIFParams,
    t_run: float,
    stimuli: Sequence[Stimulus],
    n_trials: int,
    seed: int,
    *,
    silenced: np.ndarray | None = None,
    drive: np.ndarray | float = 0.0,
    workers: int = 1,
) -> list[LIFResult]:
    """Independent trials; trial k uses ``int(SeedSequence(seed).spawn(n_trials)[k].generate_state(1, uint64)[0])``.

    Results are identical for any ``workers`` (processes; must work under the
    Windows spawn start method, passing the network once per worker).
    """
    if isinstance(n_trials, bool) or not isinstance(n_trials, (int, np.integer)) or n_trials < 0:
        raise ValueError("n_trials must be a non-negative integer")
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    seeds = [int(child.generate_state(1, np.uint64)[0]) for child in np.random.SeedSequence(seed).spawn(int(n_trials))]
    stimuli = tuple(stimuli)
    if workers == 1 or len(seeds) <= 1:
        return [simulate(net, params, t_run, stimuli, silenced=silenced, drive=drive, seed=s) for s in seeds]
    with ProcessPoolExecutor(
        max_workers=min(int(workers), len(seeds)),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(_shared_network_file(net), net.n, params, t_run, stimuli, silenced, drive),
    ) as pool:
        return list(pool.map(_trial_in_worker, seeds))


def binned_rates(result: LIFResult, groups: dict[str, np.ndarray], bin_ms: float, t_run: float) -> dict[str, np.ndarray]:
    """Mean firing rate (Hz per neuron) of each group in consecutive bins of ``bin_ms``.

    Returns, per group, a float64 array of length ``ceil(t_run / bin_ms)``; the
    last bin may be shorter and is normalised by its own length.
    """
    if not (math.isfinite(bin_ms) and bin_ms > 0):
        raise ValueError("bin_ms must be finite and positive")
    if not (math.isfinite(t_run) and t_run >= 0):
        raise ValueError("t_run must be finite and non-negative")
    n_bins = _duration_steps(t_run, bin_ms)
    lengths = np.full(n_bins, float(bin_ms))
    if n_bins:
        last = t_run - (n_bins - 1) * bin_ms
        if abs(last - bin_ms) / bin_ms > _EPSILON_DT:
            lengths[-1] = last
    # A spike at step k lies at k * dt; the shift keeps whole multiples of dt out of the preceding bin.
    spike_bin = np.floor((result.step * result.dt + _TIMESTEP_SHIFT * result.dt) / bin_ms).astype(np.int64)
    inside = spike_bin < n_bins
    neuron = result.neuron[inside]
    spike_bin = spike_bin[inside]
    rates = {}
    for name, members in groups.items():
        members = _integer_array(members, f"group {name!r}")
        if members.size == 0:
            raise ValueError(f"group {name!r} is empty")
        if members.min() < 0:
            raise ValueError(f"group {name!r} contains negative neuron indices")
        if np.unique(members).size != members.size:
            raise ValueError(f"group {name!r} contains duplicate neurons")
        size = int(max(members.max(), neuron.max() if neuron.size else 0)) + 1
        is_member = np.zeros(size, dtype=np.bool_)
        is_member[members] = True
        counts = np.bincount(spike_bin[is_member[neuron]], minlength=n_bins)
        rates[name] = counts / (members.size * lengths / 1000.0)
    return rates


def _int64_column(table, name: str, *, exact_floats: bool) -> np.ndarray:
    column = table.column(name)
    if column.null_count:
        raise ValueError(f"column {name!r} contains missing values")
    values = column.to_numpy()
    if np.issubdtype(values.dtype, np.integer):
        if values.dtype == np.uint64 and values.size and values.max() > np.iinfo(np.int64).max:
            raise ValueError(f"column {name!r} exceeds the int64 range")
        return values.astype(np.int64)
    if exact_floats and np.issubdtype(values.dtype, np.floating):
        if not np.all(np.isfinite(values)) or np.any(values != np.round(values)) or np.any(np.abs(values) > 2**53):
            raise ValueError(f"column {name!r} is not integer-valued")
        return values.astype(np.int64)
    raise ValueError(f"column {name!r} must be integer, got {values.dtype}")


def read_shiu_files(connectivity_path: str, completeness_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read Shiu et al.'s ``Connectivity_783.parquet`` and ``Completeness_783.csv``.

    Returns ``(root_ids, src, dst, signed_count)``: ``root_ids`` (int64) in the
    order of the completeness file (Brian index order), and per connection the
    presynaptic and postsynaptic Brian indices and the column
    ``Excitatory x Connectivity``.  Ids are read as int64, never through float.
    """
    completeness = pd.read_csv(completeness_path, dtype=str, keep_default_na=False)
    if completeness.shape[1] < 1:
        raise ValueError(f"{completeness_path}: no columns")
    try:
        root_ids = np.array([int(x) for x in completeness.iloc[:, 0]], dtype=np.int64)
    except (ValueError, OverflowError) as err:
        raise ValueError(f"{completeness_path}: first column must hold int64 root ids") from err
    if np.unique(root_ids).size != root_ids.size:
        raise ValueError(f"{completeness_path}: duplicate root ids")
    table = pq.read_table(connectivity_path)
    missing = [c for c in _CONNECTIVITY_COLUMNS if c not in table.column_names]
    if missing:
        raise ValueError(f"{connectivity_path}: missing columns {missing}")
    pre_id = _int64_column(table, "Presynaptic_ID", exact_floats=False)
    post_id = _int64_column(table, "Postsynaptic_ID", exact_floats=False)
    src = _int64_column(table, "Presynaptic_Index", exact_floats=False)
    dst = _int64_column(table, "Postsynaptic_Index", exact_floats=False)
    signed_count = _int64_column(table, "Excitatory x Connectivity", exact_floats=True)
    n = root_ids.size
    for index, what in ((src, "Presynaptic_Index"), (dst, "Postsynaptic_Index")):
        if index.size and (index.min() < 0 or index.max() >= n):
            raise ValueError(f"{connectivity_path}: {what} outside [0, {n})")
    if np.any(root_ids[src] != pre_id) or np.any(root_ids[dst] != post_id):
        raise ValueError("connectivity ids do not match the completeness order at the given indices")
    return root_ids, src, dst, signed_count
