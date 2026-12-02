"""Record anatomical ALPN populations and descending pairs on matched v783 trials."""
import argparse
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flygwt import config, io, lif
import run_pilot_06 as p6

OUT = ROOT / "results/pilot_07"
SEEDS = {"calibration": 2026120101, "validation": 2026120102}
BLOCKS = {"calibration": 32, "validation": 24}
LATERAL = [(odor, side, 50) for odor in p6.ODORS for side in p6.SIDES]
CONTROLS = [("sham", "none", 0), ("A", "bilateral", 50), ("B", "bilateral", 50),
            ("DNa03", "left", 100), ("DNa03", "right", 100)]
BIN = p6.BIN
sha = p6.sha


def conditions(phase):
    return LATERAL + (CONTROLS if phase == "validation" else [])


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"Frozen record differs: {path}")
    else:
        p6.p2.save_json(path, data)


def prepare():
    data = config.data_dir()
    parent = read_json(p6.OUT / "protocol.json")
    assert parent["materialization"] == 783 and parent["lif_params"] == asdict(lif.LIFParams())
    assert parent["lif_sha256"] == sha(Path(lif.__file__))
    assert parent["runner_sha256"] == sha(Path(p6.__file__))
    assert parent["continuation_sha256"] == sha(Path(p6.engine.__file__))
    assert parent["ids_sha256"] == sha(p6.OUT / "cell_ids.csv")
    assert parent["source_sha256"] == p6.p2.pilot1.inputs(data, p6.p2.P1 / "sources")
    ids, src, dst, w = lif.read_shiu_files(data / "shiu/Connectivity_783.parquet", data / "shiu/Completeness_783.csv")
    net = lif.build_network(src, dst, w, len(ids), lif.LIFParams())
    del src, dst, w
    old = pd.read_csv(p6.OUT / "cell_ids.csv", dtype={"root_id": str, "supervoxel_id": str})
    groups = p6.make_groups(old)
    assert np.array_equal(ids[old.loc[old.selected, "model_index"]], old.loc[old.selected,"root_id"].astype("int64"))
    anno = pd.read_csv(data / "Supplemental_file1_neuron_annotations.tsv", sep="\t", dtype=str, keep_default_na=False)
    fields = ["root_id","supervoxel_id","cell_type","cell_class","cell_sub_class","side"]
    alpn = anno.loc[anno.cell_class.eq("ALPN"), fields].copy()
    alpn["model_index"] = pd.Index(ids).get_indexer(alpn.root_id.astype("int64"))
    alpn["proofread"] = alpn.root_id.astype("int64").isin(io.load_root_ids(data / "proofread_root_ids_783.npy"))
    valid = alpn.model_index.ge(0) & alpn.proofread & alpn.side.isin(p6.SIDES)
    sources = []
    for odor in p6.ODORS:
        connected = np.zeros(len(ids), bool)
        for side in p6.SIDES:
            inputs = groups[f"{odor}_{side}"]
            assert len(inputs) == 33
            signed = np.zeros(len(ids), np.int64)
            degree = np.zeros(len(ids), int)
            for rank, neuron in enumerate(inputs):
                start, end = net.indptr[neuron:neuron+2]
                targets = net.indices[start:end]
                signed[targets] += np.rint(net.weights[start:end] / parent["lif_params"]["w_syn"]).astype(int)
                degree[targets] += 1
                sources.append(dict(odor=odor, side=side, rank=rank, root_id=str(ids[neuron]), model_index=int(neuron)))
            connected |= degree > 0
            for suffix, vector in [("signed_synapses",signed),("presynaptic_ORNs",degree)]:
                alpn[f"{odor}_{side}_{suffix}"] = np.where(alpn.model_index >= 0, vector[alpn.model_index], 0)
        alpn["use_"+odor] = valid & connected[alpn.model_index]
    alpn.sort_values("root_id").to_csv(OUT / "alpn_inventory.csv", index=False)
    pd.DataFrame(sources).to_csv(OUT / "orn_inputs.csv", index=False)
    selected = alpn[alpn.use_A | alpn.use_B].copy()
    selected["role"] = "ALPN"
    selected["reference"] = selected.root_id.map(old[old.role.str.startswith("pn_")].set_index("root_id").role).fillna("")
    motor = old[old.role.isin([r + "_" + s for r in ["DNa03","turn"] for s in p6.SIDES])].copy()
    motor["role"] = motor.role.str.replace("turn_", "DNa02_", regex=False)
    motor = motor.merge(anno[["root_id","cell_class"]], on="root_id", validate="one_to_one")
    motor = motor.assign(use_A=False, use_B=False, reference="")
    cols = fields + ["model_index","role","reference","use_A","use_B"]
    cells = pd.concat([selected[cols], motor[cols]]).sort_values("root_id").reset_index(drop=True)
    cells.index.name = "channel"
    cells.to_csv(OUT / "readouts.csv")
    assert len(motor) == 4 and cells.root_id.is_unique
    assert not set(cells.model_index).intersection(row["model_index"] for row in sources)
    for odor in p6.ODORS:
        pool = cells[cells["use_"+odor]]
        assert len(pool) > 2 and set(pool.side) == set(p6.SIDES)
        assert set(pool.reference) >= {f"pn_{odor}_{s}" for s in p6.SIDES}
    spec = {k:parent[k] for k in ("materialization","annotation_release","source_sha256","lif_sha256","lif_params","nerve_refractory_zero")}
    spec.update(seeds=SEEDS, blocks=BLOCKS, windows_ms=[[-250,0],[0,250],[250,500]],
                conditions={p:[list(z) for z in conditions(p)] for p in SEEDS},
                plan_sha256=sha(OUT/"PLAN.md"), runner_sha256=sha(Path(__file__)),
                source_protocol_sha256=sha(p6.OUT/"protocol.json"), source_code_sha256=sha(Path(p6.__file__)),
                helper_sha256={x.name:sha(x) for x in map(Path,[p6.engine.__file__,p6.p2.__file__])},
                membership_sha256={f:sha(OUT/f) for f in ["alpn_inventory.csv","orn_inputs.csv","readouts.csv"]},
                n_neurons=net.n, n_recorded=len(cells), variance_floor_counts_squared=1)
    freeze(OUT / "protocol.json", spec)
    return net, groups, cells


def worker(storage, groups, indices):
    global CHANNELS
    p6.setup(storage, groups)
    CHANNELS = np.full(p6.p2.NETWORK.n, -1, np.int32)
    CHANNELS[indices] = np.arange(len(indices))


def raw_path(phase, block):
    return OUT / "raw" / phase / f"block_{block:02}.npz"


def simulate(job):
    phase, block, protocol_hash, decoder_hash = job
    seed = SEEDS[phase]
    state = p6.engine.initial(p6.PREP)
    pre, pre_steps, pre_neurons = p6.engine.advance(state, p6.PREP, BIN, p6.EMPTY)
    arrays = {key:[] for key in ["spike_trial","spike_channel","spike_step","input_trial","input_neuron","input_step"]}
    for trial, (role, side, hz) in enumerate(conditions(phase)):
        events = p6.stimulus(seed, block, role, side, hz, p6.p2.GROUPS)
        _, steps, neurons = p6.engine.advance(pre, p6.PREP, 2*BIN, events)
        channels = CHANNELS[np.concatenate([pre_neurons, neurons])]
        mask = channels >= 0
        times = np.concatenate([pre_steps-BIN, steps])[mask]
        arrays["spike_step"].append(times)
        arrays["spike_channel"].append(channels[mask])
        arrays["spike_trial"].append(np.full(len(times), trial, np.int8))
        arrays["input_step"].append(events[0])
        arrays["input_neuron"].append(events[1])
        arrays["input_trial"].append(np.full(len(events[0]), trial, np.int8))
    dest = raw_path(phase, block)
    temp = dest.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **{k:np.concatenate(v) for k,v in arrays.items()},
                            seed=[seed,block], protocol_hash=protocol_hash, decoder_hash=decoder_hash)
    temp.replace(dest)


def pulse_counts(raw, n_trials, n_cells):
    sel = (raw["spike_step"] >= 0) & (raw["spike_step"] < BIN)
    flat = raw["spike_trial"][sel].astype(int)*n_cells + raw["spike_channel"][sel]
    return np.bincount(flat, minlength=n_trials*n_cells).reshape(n_trials,n_cells)


def fit(cells):
    paths = [raw_path("calibration",b) for b in range(1,BLOCKS["calibration"]+1)]
    samples = []
    for path in paths:
        with np.load(path) as raw:
            samples.append(pulse_counts(raw,len(LATERAL),len(cells)))
    train = np.stack(samples)
    models = {}
    for odor in p6.ODORS:
        l,r = [train[:,LATERAL.index((odor,s,50)),:] for s in p6.SIDES]
        ref = [cells.index[cells.reference == f"pn_{odor}_{s}"].item() for s in p6.SIDES]
        models[odor] = {}
        for name, channels in [("ALPN",cells.index[cells["use_"+odor]].tolist()), ("reference_PN",ref),
                               ("DNa03_cal",cells.index[cells.role.str.startswith("DNa03")].tolist()),
                               ("DNa02_cal",cells.index[cells.role.str.startswith("DNa02")].tolist())]:
            a,b = l[:,channels],r[:,channels]
            means = (a.mean(axis=0)+b.mean(axis=0))/2
            weight = (a.mean(axis=0)-b.mean(axis=0))/(1+(a.var(axis=0,ddof=1)+b.var(axis=0,ddof=1))/2)
            models[odor][name] = dict(channels=channels, center=means.tolist(), weight=weight.tolist())
        dl = (l[:,ref[0]]-l[:,ref[1]]).mean()
        dr = (r[:,ref[0]]-r[:,ref[1]]).mean()
        models[odor]["reference_06"] = dict(channels=ref,center=[float((dl+dr)/2),0.],
                                             weight=[float(np.sign(dl-dr)),float(np.sign(dr-dl))])
    return dict(models=models, calibration_inputs={p.name:sha(p) for p in paths},
                protocol_hash=sha(OUT/"protocol.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    net, groups, cells = prepare()
    stamp = sha(OUT/"protocol.json")
    print("ALPN A/B",int(cells.use_A.sum()),int(cells.use_B.sum()),"recorded",len(cells),flush=True)
    with tempfile.TemporaryDirectory(prefix="fly07_") as storage:
        for name in ("indptr","indices","weights"):
            np.save(Path(storage)/(name+".npy"),getattr(net,name))
        del net
        with ProcessPoolExecutor(args.workers,initializer=worker,
                                 initargs=(storage,groups,cells.model_index.to_numpy())) as pool:
            decoder_hash = ""
            for phase,n in BLOCKS.items():
                raw_path(phase,1).parent.mkdir(parents=True,exist_ok=True)
                todo = []
                for b in range(1,n+1):
                    dest = raw_path(phase,b)
                    if dest.exists():
                        with np.load(dest) as raw:
                            if (raw["seed"].tolist()!=[SEEDS[phase],b] or str(raw["protocol_hash"])!=stamp
                                    or str(raw["decoder_hash"])!=decoder_hash):
                                raise ValueError(f"Incompatible {dest}")
                    else:
                        todo.append((phase,b,stamp,decoder_hash))
                list(pool.map(simulate,todo))
                if phase == "calibration":
                    freeze(OUT/"frozen_decoders.json",fit(cells))
                    decoder_hash = sha(OUT/"frozen_decoders.json")
                print(phase,n,"blocks complete",flush=True)


if __name__ == "__main__":
    main()
