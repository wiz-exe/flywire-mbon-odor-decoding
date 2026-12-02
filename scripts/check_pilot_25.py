"""Verify fixed weights, afferent arrivals, all decisions and paired block intervals."""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from flygwt import lif
import check_pilot_24 as old
from run_pilot_25 import OUT, N, SEED, BOOT, f, p, raw_path

ORDERS = np.array([x for x in permutations(range(5)) if x != tuple(range(5))])


def presentations(raw):
    for duration in (125, 250, 375):
        for odor in ("A", "B"):
            end = duration * 10
            t, n = raw["ref_" + odor + "_t"], raw["ref_" + odor + "_n"]
            prefix = f"blank_{duration}_{odor}_"
            yield duration, odor, np.r_[t[t < end], raw[prefix + "t"] + end], np.r_[n[t < end], raw[prefix + "n"]]


def replay():
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT / "cell_ids.csv"))
    spec = f.old.read_json(OUT / "protocol.json")
    zero = np.concatenate([groups[x] for x in spec["refractory_zero"]])
    _, net = f.p16.p9.read_model()
    keep = np.zeros(net.n, bool)
    keep[np.r_[pd.read_csv(p.parent.OUT / "sources.csv").model_index,
               pd.read_csv(p.parent.OUT / "readout_cells.csv").model_index,
               [groups[x].item() for x in f.p16.MOTORS]]] = True
    assert keep.sum() == spec["recorded_cells"]
    with np.load(raw_path(1)) as z:
        raw = dict(z)
    report = []
    for duration, ref, t, n in presentations(raw):
        steps, cells = f.prior.get(raw, "drive_" + ref)
        take = steps < duration * 10
        trace = lif.simulate_with_input_spikes(net, f.PARAM, 750 + duration, cells[take], steps[take] + 2500,
                                               f.PARAM.w_syn * f.PARAM.f_poi, zero_refractory=zero)
        use = keep[trace.neuron]
        assert np.array_equal(trace.step[use] - 2500, t) and np.array_equal(trace.neuron[use], n)
        report.append(dict(block=1, duration_ms=duration, reference=ref, exact=True, retained_events=len(n),
                           full_events=len(trace.step)))
    pd.DataFrame(report).to_csv(OUT / "native_replay.csv", index=False)
    print("Continuous full-network replay matched all six presentations.", flush=True)


def verify_drive(raw, block, groups):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, block, 1]))
    steps, ranks = np.nonzero(rng.random((5000, 33))[1250:] < .005)
    for odor in ("A", "B"):
        t, n = f.prior.get(raw, "drive_" + odor)
        assert len(t) == len(steps) * 2
        for side in f.p6.SIDES:
            cells = groups[odor + "_" + side]
            mask = np.isin(n, cells)
            sort = np.lexsort((n[mask], t[mask]))
            expected = np.lexsort((cells[ranks], steps))
            assert np.array_equal(t[mask][sort], steps[expected])
            assert np.array_equal(n[mask][sort], cells[ranks][expected])


def codes(vec, scores):
    return np.where((abs(scores) <= 1e-10) | (not vec.any()), 0, np.sign(scores)).astype(np.int8)


def recount(previous=False):
    base, blocks = (p.OUT, p.N) if previous else (OUT, N)
    spec = f.old.read_json(base / "protocol.json")
    stamp = f.sha(base / "protocol.json")
    seeds = (2026121801, 2026121802) if previous else (SEED, BOOT)
    assert (spec["seed"], spec["bootstrap_seed"]) == seeds and spec["blocks"] == blocks
    origin = f.old.read_json(p.OUT / "frozen_readers.json")
    assert f.sha(base / "weights.npz") == origin["files"]["weights.npz"]
    if not previous:
        assert spec["parent_frozen_sha256"] == f.sha(p.OUT / "frozen_readers.json")
        assert spec["parent_protocol_sha256"] == f.sha(p.OUT / "protocol.json")
        assert spec["plan_sha256"] == f.sha(OUT / "PLAN.md")
        for name, digest in spec["anatomy_files"].items():
            assert f.sha(p.parent.OUT / name) == digest
    target, matrix = old.oldcheck.matrix_from_release()
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT / "cell_ids.csv"))
    manifest = pd.read_csv(base / "raw_manifest.csv").set_index("block")
    assert manifest.index.tolist() == list(range(1, blocks + 1))
    rows = pd.read_csv(base / "trials.csv")
    with np.load(base / "weights.npz") as z:
        w = dict(z)
    with np.load(base / "features.npz") as z:
        archive, mb = z["signed_counts"], z["MBON"]
    with np.load(base / "permutation_scores.npz") as z:
        assert np.array_equal(z["orders"], ORDERS + 1)
        perm_scores, perm_calls = z["scores"], z["calls"]
    assert perm_calls.shape == perm_scores.shape == (blocks * 6, 119)
    calls = {name: [] for name in ("ordered", "total", "MBON", "shuffle_mean")}
    max_error, i = 0., 0
    for block, line in manifest.iterrows():
        path = base / "raw" / f"block_{block:03}.npz"
        assert line.sha256 == f.sha(path) and line.bytes == path.stat().st_size
        with np.load(path) as z:
            raw = dict(z)
        assert str(raw["stamp"]) == stamp and raw["seed"].tolist() == [seeds[0], block]
        if not previous:
            verify_drive(raw, block, groups)
        for d, odor, t, n in presentations(raw):
            bins, spikes = old.measure(t, n, target, matrix)
            assert np.array_equal(bins, archive[i]) and np.array_equal(spikes, mb[i])
            row = rows.iloc[i]
            assert (row.block, row.duration_ms, row.reference) == (block, d, odor)
            x = old.design(bins)
            for name, vec in (("ordered", x.ravel()), ("total", old.design(bins.sum(axis=0, keepdims=True)).ravel()),
                              ("MBON", spikes / max(1, spikes.sum()))):
                score = (vec - w[name + "_mean"]) @ w[name + "_coef"]
                max_error = max(max_error, abs(score - row[name + "_score"]))
                call = int(codes(vec, score))
                assert ("B", "tie", "A")[call + 1] == row[name + "_call"]
                calls[name].append(call)
            alternative = x[ORDERS].reshape(119, -1) @ w["ordered_coef"] - w["ordered_mean"] @ w["ordered_coef"]
            max_error = max(max_error, np.max(abs(alternative - perm_scores[i])))
            code = codes(x, alternative)
            assert np.array_equal(code, perm_calls[i])
            calls["shuffle_mean"].append(code)
            i += 1
    assert i == len(rows) == blocks * 6 and max_error < 1e-12
    raw_correct, excess = {}, {}
    for name, pred in calls.items():
        grid = np.asarray(pred).reshape(blocks, 3, 2, -1)
        a, b = grid[:, :, 0], grid[:, :, 1]
        good, rev = (a == 1) & (b == -1), (a == -1) & (b == 1)
        raw_correct[name] = good.mean(axis=-1)
        excess[name] = (good.sum(axis=-1) - rev.sum(axis=-1)) / (2 * good.shape[-1])
    effects = pd.read_csv(base / "paired_effects.csv", dtype={"scope": str}).set_index(["scope", "reader", "baseline"])
    perf = pd.read_csv(base / "performance.csv", dtype={"scope": str}).set_index(["scope", "reader"])
    draws = np.random.default_rng(seeds[1]).integers(blocks, size=(10000, blocks))
    def stats(block_means):
        return [block_means.mean(), *np.percentile(block_means[draws].mean(axis=1), [2.5, 97.5])]
    for scope, slots in (("all", [0, 1, 2]), ("125", [0]), ("250", [1]), ("375", [2])):
        for name in calls:
            row = perf.loc[(scope, name)]
            assert np.allclose(stats(excess[name][:, slots].mean(axis=1)), [row.excess, row.lo95, row.hi95],
                               atol=1e-13, rtol=0)
        for control in ("shuffle_mean", "total"):
            row = effects.loc[(scope, "ordered", control)]
            for data, expected in ((excess, [row.gain, row.lo95, row.hi95]),
                                   (raw_correct, [row.raw_correct_gain, row.raw_lo95, row.raw_hi95])):
                by_block = (data["ordered"] - data[control])[:, slots].mean(axis=1)
                assert np.allclose(stats(by_block), expected, atol=1e-13, rtol=0)
    result = effects.loc[("all", "ordered", "shuffle_mean")]
    report = dict(blocks=blocks, presentations=i, edges=matrix.nnz, recount_bins=i * 5,
                  single_reader_scores=i * 3, alternative_scores=int(perm_scores.size), max_score_error=float(max_error),
                  weights_sha256=f.sha(base / "weights.npz"), gain=result.gain, lo95=result.lo95, hi95=result.hi95,
                  raw_recount_and_block_intervals_verified=True)
    if not previous:
        diffs = pd.read_csv(OUT / "paired_differences.csv").sort_values(["block", "duration_ms"])
        pair_grid = pd.MultiIndex.from_product([range(1, N + 1), [125, 250, 375]], names=["block", "duration_ms"])
        assert diffs.set_index(["block", "duration_ms"]).index.equals(pair_grid)
        for name in ("shuffle_mean", "total"):
            assert np.allclose(diffs["ordered_minus_" + name], (excess["ordered"] - excess[name]).ravel(),
                               atol=1e-14, rtol=0)
        primary = pd.read_csv(OUT / "primary_result.csv").iloc[0]
        assert (primary.scope, primary.reader, primary.baseline) == ("all", "ordered", "shuffle_mean")
        assert np.allclose([primary.gain, primary.lo95, primary.hi95], [result.gain, result.lo95, result.hi95])
        assert bool(primary.gain_supported) == (result.lo95 > 0)
        native = pd.read_csv(OUT / "native_replay.csv")
        assert len(native) == 6 and native.exact.all()
        report.update(native_replays=6, matching_native_events=int(native.retained_events.sum()),
                      all_384_drives_matched=True, historical_training_unchanged=True)
    name = "pilot24_raw_check.json" if previous else "verification.json"
    (OUT / name).write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("previous", "replay", "verify"))
    mode = parser.parse_args().mode
    if mode == "replay":
        replay()
    else:
        recount(previous=mode == "previous")
