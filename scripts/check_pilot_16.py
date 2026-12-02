"""Independently replay block one and recount the paired decisions from the archive."""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import run_pilot_16 as run
from flygwt import lif


def events(raw, phase, kind, branch):
    prefix = f"{phase}_{kind}_"
    keep = raw[prefix + "id"] == branch
    return raw[prefix + "step"][keep], raw[prefix + "neuron"][keep]


def replay():
    spec = json.loads((run.OUT / "protocol.json").read_text())
    registry = pd.read_csv(run.p6.OUT / "cell_ids.csv")
    groups = run.p6.make_groups(registry)
    zero = np.concatenate([groups[name] for name in spec["refractory_zero"]])
    aff = pd.read_csv(run.OUT / "motor_afferents.csv")
    measured = pd.read_csv(run.OUT / "cell_ids.csv").query("pilot_role in @run.ROLES")
    kept = np.union1d(aff.pre, measured.model_index)
    _, network = run.p9.read_model()
    params = lif.LIFParams(**spec["lif_params"])
    with np.load(run.path_for(1)) as archive:
        raw = dict(archive)
    result = []
    for i, (ref, probe) in enumerate(spec["trials"]):
        j = spec["reference_order"].index(ref)
        ref_t, ref_n = events(raw, "ref", "input", j)
        probe_t, probe_n = events(raw, "probe", "input", i)
        spikes = lif.simulate_with_input_spikes(
            network, params, 1000., np.r_[ref_n, probe_n],
            np.r_[ref_t, probe_t] + 2 * run.BIN, params.w_syn * params.f_poi,
            zero_refractory=zero,
        )
        rt, rn = events(raw, "ref", "spike", j)
        pt, pn = events(raw, "probe", "spike", i)
        selection = np.isin(spikes.neuron, kept)
        assert np.array_equal(spikes.step[selection] - 2 * run.BIN, np.r_[rt, pt])
        assert np.array_equal(spikes.neuron[selection], np.r_[rn, pn])
        result.append(dict(block=1, reference=ref, probe=probe, input_events=len(ref_t)+len(probe_t),
                           full_graph_spikes=len(spikes.step), recorded_spikes=selection.sum(),
                           exact_cell_and_step=True))
    pd.DataFrame(result).to_csv(run.OUT / "native_replay.csv", index=False)


def recount():
    spec = json.loads((run.OUT / "protocol.json").read_text())
    stamp = run.p7.sha(run.OUT/"protocol.json")
    pairs = []
    for b in range(1, spec["blocks"]+1):
        with np.load(run.path_for(b)) as archive:
            assert str(archive["stamp"]) == stamp
            t, cell, branch = (archive[f"probe_spike_{k}"] for k in ("step", "neuron", "id"))
        active = (0 <= t) & (t < run.BIN)
        answers = {}
        for i, (ref, probe) in enumerate(spec["trials"]):
            if ref not in ("A", "B") or probe not in ("A", "B"):
                continue
            selected = cell[active & (branch==i)]
            feed = np.isin(selected, spec["motor_indices"][:2]).any()
            walk = np.isin(selected, spec["motor_indices"][2:]).any()
            answers[ref,probe] = feed and not walk if ref==probe else walk and not feed
        pairs.append([answers["A","A"] and answers["B","A"], answers["A","B"] and answers["B","B"]])
    pairs = np.array(pairs)
    original = pd.read_csv(run.OUT / "switch_blocks.csv").sort_values("block")
    assert np.array_equal(pairs, original[["A","B"]].to_numpy())
    any_ci, both_ci = (binomtest(int(v.sum()), len(pairs)).proportion_ci(.975, method="exact")
                       for v in (pairs.any(axis=1), pairs.all(axis=1)))
    bounds = np.mean([any_ci, both_ci], axis=0)
    primary = pd.read_csv(run.OUT / "primary_summary.csv").set_index("outcome").loc["overall"]
    assert np.allclose([pairs.mean(), *bounds], primary[["rate","lo95","hi95"]].astype(float))
    (run.OUT / "primary_verification.json").write_text(json.dumps(dict(blocks=len(pairs),
        A=int(pairs[:,0].sum()), B=int(pairs[:,1].sum()), any=int(pairs.any(axis=1).sum()),
        both=int(pairs.all(axis=1).sum()), rate=pairs.mean(), lo95=bounds[0], hi95=bounds[1],
        exact_raw_recount=True, protocol_sha256=stamp), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["replay","primary"])
    if parser.parse_args().check == "replay":
        replay()
    else:
        recount()
