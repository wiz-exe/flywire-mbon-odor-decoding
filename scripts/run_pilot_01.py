"""Run the two matched sugar/MN9 comparisons on Shiu's FlyWire v783 network."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

# The checkout can differ from the one installed in the machine's virtual environment.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flygwt import config, io, lif


TRIALS = 30
DURATION_MS = 1000.0
STIM_HZ = 100.0
SEED = 20261126
SHIU = "https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960/"
ANNOT = "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/"
CURRENT = "annotated_sugar"
HISTORICAL = "shiu_sugarR"


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(data, sources):
    # SHA-256 of the versioned upstream files (local data also in data/PROVENANCE.json).
    files = [
        (data / "proofread_root_ids_783.npy", "https://zenodo.org/records/10676866/files/proofread_root_ids_783.npy",
         "7c7b7e818e9232e5ab64793d52ba20574dbe9da3a6509fbc74193b0f259a01be"),
        (data / "shiu/Connectivity_783.parquet", SHIU + "Connectivity_783.parquet",
         "efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347"),
        (data / "shiu/Completeness_783.csv", SHIU + "Completeness_783.csv",
         "bbb847a4cc2caaa7a16349722d220c087317b946d148d4d592d94d250617a311"),
        (data / "Supplemental_file1_neuron_annotations.tsv",
         ANNOT + "v3.2.0/supplemental_files/Supplemental_file1_neuron_annotations.tsv",
         "b214970b55d2fbe0853bba536fdcb9e28730f4eb7ab06f600491df795da683cd"),
        (sources / "annotations_v1.1.0.tsv", ANNOT + "v1.1.0/supplemental_files/Supplemental_file1_annotations.tsv",
         "55c99c61eecf8db6cc36f1a684b35e4c4208afbab02197d753ccc8dc2a6e2e76"),
        (sources / "example.ipynb", SHIU + "example.ipynb",
         "1737c3043af700504c4791c4bfc02d1856bbeb0d36c469832e4b9399dfddda3a"),
        (sources / "sugarR_100Hz.parquet", SHIU + "results/example/sugarR_100Hz.parquet",
         "93722ec03c3faa5a85790d77ed16bdd7f1e38a7c847ed0bc3af3dc2e4d0c3d34"),
    ]
    for path, _, expected in files:
        if sha256(path) != expected:
            raise ValueError(f"Checksum mismatch: {path}")
    return {path.name: {"url": url, "sha256": digest} for path, url, digest in files}


def notebook_ids(path):
    # Read only literal assignments, without executing the upstream notebook.
    wanted = {}
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        for line_no, line in enumerate(cell["source"]):
            for key in ("neu_sugar", "id_mn9"):
                if line.startswith(key + " = "):
                    node = ast.parse("".join(cell["source"][line_no:])).body[0]
                    wanted[key] = ast.literal_eval(node.value)
    return list(map(str, wanted["neu_sugar"])), str(wanted["id_mn9"])


def identify(data, sources, ids):
    legacy, mn9 = notebook_ids(sources / "example.ipynb")
    old = pd.read_csv(sources / "annotations_v1.1.0.tsv", sep="\t", dtype=str,
                      usecols=["root_id", "supervoxel_id"]).rename(columns={"root_id": "root_id_v630"})
    fields = ["root_id", "supervoxel_id", "side", "flow", "super_class", "cell_class",
              "cell_sub_class", "cell_type", "nerve"]
    new = pd.read_csv(data / "Supplemental_file1_neuron_annotations.tsv", sep="\t", dtype=str,
                      usecols=fields).rename(columns={"root_id": "root_id_v783"})
    anchors = old[old.root_id_v630.isin(legacy + [mn9])].merge(new, on="supervoxel_id", validate="1:1")
    if len(legacy) != 21 or set(anchors.root_id_v630) != set(legacy + [mn9]) or len(anchors) != 22:
        raise ValueError("Incomplete or ambiguous notebook-to-v783 anchor mapping")
    published = anchors[anchors.root_id_v630.isin(legacy)]
    if not ((published.super_class == "sensory") & (published.cell_class == "gustatory") &
            (published.side == "left") & (published.nerve == "MxLbN")).all():
        raise ValueError("Unexpected historical sugarR identity")
    motor = anchors.set_index("root_id_v630").loc[mn9]
    pair = new[new.cell_type == motor.cell_type]
    if (motor.cell_type != "CB0701" or motor.side != "right" or set(pair.side) != {"left", "right"}
            or len(pair) != 2 or not (pair.super_class == "motor").all()
            or not (pair.cell_sub_class == "ingestion_motor_neuron").all()):
        raise ValueError("Unexpected MN9 identity or laterality")
    current = new[(new.super_class == "sensory") & (new.cell_class == "gustatory") &
                  (new.nerve == "MxLbN") & (new.side == "left") &
                  new.cell_sub_class.isin(["sugar", "sugar/low_salt"])]
    if current.empty:
        raise ValueError("Empty annotation-based stimulus set")
    selected = set(current.root_id_v783) | set(published.root_id_v783) | set(pair.root_id_v783)
    cells = new[new.root_id_v783.isin(selected)]
    old_anchors = old[old.supervoxel_id.isin(cells.supervoxel_id)]
    cells = cells.merge(old_anchors, on="supervoxel_id", how="left", validate="1:1")
    cells["in_annotated_sugar"] = cells.root_id_v783.isin(current.root_id_v783)
    cells["in_shiu_sugarR"] = cells.root_id_v630.isin(legacy)
    cells["readout"] = cells.root_id_v783.map(dict(zip(pair.root_id_v783, pair.side.map(
        {"right": "contra", "left": "ipsi"})))).fillna("")
    cells = cells.sort_values("root_id_v783").reset_index(drop=True)
    neuron_ids = pd.Index(ids)
    roots = cells.root_id_v783.astype("int64")
    cells["model_index"] = neuron_ids.get_indexer(roots)
    proofread = io.load_root_ids(data / "proofread_root_ids_783.npy")
    if (not roots.is_unique or not roots.isin(proofread).all() or (cells.model_index < 0).any()
            or not cells.loc[cells.readout != "", "root_id_v630"].notna().all()):
        raise ValueError("Incomplete model/readout ID match")
    return cells


def reference_trials(path, motors):
    spikes = pd.read_parquet(path)
    trials = pd.Index(range(TRIALS), name="trial")
    if (set(spikes.trial) != set(trials) or set(spikes.exp_name) != {"sugarR_100Hz"}
            or not spikes.t.between(0, DURATION_MS / 1000, inclusive="left").all()):
        raise ValueError("Unexpected reference protocol")
    table = pd.DataFrame({"trial": trials + 1, "source_trial": trials})
    for side, motor in motors.iterrows():
        events = spikes[spikes.flywire_id == int(motor.root_id_v630)]
        counts = events.groupby("trial").size().reindex(trials, fill_value=0)
        table[f"mn9_{side}_hz"] = counts.to_numpy() / (DURATION_MS / 1000)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=config.data_dir())
    parser.add_argument("--sources", type=Path, default=ROOT / "results/pilot_01/sources")
    parser.add_argument("--out", type=Path, default=ROOT / "results/pilot_01")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    provenance = inputs(args.data, args.sources)
    params = lif.LIFParams()
    ids, src, dst, signed = lif.read_shiu_files(args.data / "shiu/Connectivity_783.parquet",
                                                args.data / "shiu/Completeness_783.csv")
    cells = identify(args.data, args.sources, ids)
    motors = cells[cells.readout != ""].set_index("readout")
    reference = reference_trials(args.sources / "sugarR_100Hz.parquet", motors)
    cells.to_csv(args.out / "cell_ids.csv", index=False)
    reference.to_csv(args.out / "reference_trials_v630.csv", index=False)
    net = lif.build_network(src, dst, signed, ids.size, params)
    del src, dst, signed
    parameters = {
        "materialization": 783, "annotation_release": "v3.2.0", "reference_materialization": 630,
        "n_neurons": net.n, "n_directed_connections": len(net.indices), "duration_ms": DURATION_MS,
        "spike_count_window_ms_half_open": [0, DURATION_MS], "rates_hz_per_target": [0, STIM_HZ],
        "n_trials_per_group_and_rate": TRIALS, "master_seed": SEED, "workers": args.workers,
        "trial_seed_policy": "Same ordered child seeds in each condition; see trials.csv (uint64).",
        "model": "flygwt.lif; Shiu signed synapse counts; exact linear update",
        "lif_params": asdict(params), "units": {"time": "ms", "voltage": "mV", "rate": "Hz"},
        "initial_v_mv": params.v0, "initial_g_mv": 0, "tonic_drive_mv": 0, "silenced": [],
        "stimulus": "Independent Bernoulli events per target per time step (p = Hz * dt_ms / 1000).",
        "target_refractory_ms_both_rates": 0, "target_order": "ascending v783 root ID",
        "primary_readout": "contra", "input_groups": {
            CURRENT: "Left MxLbN sensory, gustatory, sugar or sugar/low_salt in v3.2.0.",
            HISTORICAL: "All 21 Shiu notebook sugarR neurons remapped via the v1.1.0/v3.2.0 supervoxel anchor."},
        "prediction_before_simulation": "No control spikes at rest; stimulating either group increases contralateral MN9 firing.",
        "sources": provenance, "python": platform.python_version(),
        "package_versions": {p: version(p) for p in ("numpy", "numba", "pandas", "pyarrow", "scipy")},
        "code_sha256": {"lif.py": sha256(Path(lif.__file__)), "run_pilot_01.py": sha256(Path(__file__))},
    }
    (args.out / "parameters.json").write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")
    rows = []
    for group in (CURRENT, HISTORICAL):
        targets = cells.loc[cells["in_" + group], "model_index"].to_numpy()
        for hz in (0.0, STIM_HZ):
            print(f"{group}: {len(targets)} targets at {hz:g} Hz, {TRIALS} trials", flush=True)
            stimulus = lif.Stimulus(targets, hz, 0, DURATION_MS)
            runs = lif.simulate_trials(net, params, DURATION_MS, [stimulus], TRIALS, SEED, workers=args.workers)
            for trial, run in enumerate(runs, 1):
                counts = np.bincount(run.neuron, minlength=net.n)
                row = {"input_group": group, "input_hz": hz, "trial": trial, "seed_uint64": str(run.info["seed"]),
                       "duration_ms": DURATION_MS, "target_count": len(targets),
                       "input_events": run.info["n_stimulus_events"], "network_spikes": len(run.neuron),
                       "mean_grn_hz": counts[targets].mean() / (DURATION_MS / 1000)}
                for side, motor in motors.iterrows():
                    count = int(counts[motor.model_index])
                    row[f"mn9_{side}_spikes"] = count
                    row[f"mn9_{side}_hz"] = count / (DURATION_MS / 1000)
                rows.append(row)
    trials = pd.DataFrame(rows)
    trials.to_csv(args.out / "trials.csv", index=False)
    key = ["input_group", "input_hz"]
    both = pd.concat([trials, reference.assign(input_group="shiu_reference_v630", input_hz=STIM_HZ)])
    summary = both.groupby(key, sort=False).agg(
        n=("trial", "count"), contra_mean_hz=("mn9_contra_hz", "mean"),
        contra_sd_hz=("mn9_contra_hz", "std"), contra_active_trials=("mn9_contra_hz", np.count_nonzero),
        ipsi_mean_hz=("mn9_ipsi_hz", "mean"), ipsi_sd_hz=("mn9_ipsi_hz", "std"))
    summary.to_csv(args.out / "summary.csv")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
