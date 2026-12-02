"""Run the v783 full-field ON surrogate and the separate looming-path control."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

import run_pilot_01 as pilot1
from flygwt import config, io, lif

ROOT = pilot1.ROOT
OUT = ROOT / "results/pilot_02"
P1 = ROOT / "results/pilot_01"
DT = 0.1
ON = 7500           # Time steps; individual spike times are exact integer multiples of DT.
OFF = 10000
END = 12500
GRID = [0, 10, 25, 50, 100, 200]
MASTER = 2026112602
PHASE = {"positive": 1, "explore": 2, "confirm": 3}
N = {"positive": 12, "explore": 4, "confirm": 24}
ON_SOURCE = "https://pubmed.ncbi.nlm.nih.gov/25043016/"
GF_SOURCE = "https://pubmed.ncbi.nlm.nih.gov/30827912/"


def save_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def prepare(out, data):
    previous = json.loads((P1 / "parameters.json").read_text())
    source = pilot1.inputs(data, P1 / "sources")
    if (previous["sources"] != source or previous["lif_params"] != asdict(lif.LIFParams())
            or previous["code_sha256"]["lif.py"] != pilot1.sha256(Path(lif.__file__))):
        raise ValueError("Pilot 01 inputs or LIF implementation changed")
    ids, src, dst, signed = lif.read_shiu_files(data / "shiu/Connectivity_783.parquet", data / "shiu/Completeness_783.csv")
    p1 = pd.read_csv(P1 / "cell_ids.csv", dtype={"root_id_v783": str, "root_id_v630": str})
    p1 = p1[p1.in_shiu_sugarR | p1.readout.notna()].copy()
    p1["role"] = p1.readout.map({"contra": "mn9_contra", "ipsi": "mn9_ipsi"}).fillna("sugar")
    checked = pilot1.identify(data, P1 / "sources", ids)
    checked = checked[checked.in_shiu_sugarR | (checked.readout != "")]
    pd.testing.assert_frame_equal(
        p1[["root_id_v783","model_index","in_shiu_sugarR","readout"]].fillna("").reset_index(drop=True),
        checked[["root_id_v783","model_index","in_shiu_sugarR","readout"]].reset_index(drop=True), check_dtype=False)
    ann = pd.read_csv(data / "Supplemental_file1_neuron_annotations.tsv", sep="\t", dtype=str, keep_default_na=False)
    ann = ann[ann.cell_type.isin(["Mi1", "LC4", "LPLC2", "DNp01", "R1-6"]) | ann.root_id.isin(p1.root_id_v783)].copy()
    ann["role"] = ann.root_id.map(p1.set_index("root_id_v783").role)
    ann.loc[ann.cell_type == "R1-6", "role"] = "retinal_candidate_unused"
    ann.loc[ann.cell_type == "Mi1", "role"] = "Mi1_noncolumnar_label_unused"
    ann.loc[(ann.cell_type == "Mi1") & (ann.cell_sub_class == "columnar"), "role"] = "full_field_ON_Mi1"
    ann.loc[ann.cell_type.isin(["LC4","LPLC2"]), "role"] = "looming_path_input"
    gf = ann.cell_type == "DNp01"
    if (set(ann.loc[gf, "hemibrain_type"]) != {"Giant Fiber"} or set(ann.loc[gf, "super_class"]) != {"descending"}
            or sorted(ann.loc[gf, "side"]) != ["left", "right"]):
        raise ValueError("GF identities do not match")
    ann.loc[gf, "role"] = "gf_" + ann.loc[gf, "side"]
    ann["model_index"] = pd.Index(ids).get_indexer(ann.root_id.astype("int64"))
    ann["proofread_v783"] = ann.root_id.astype("int64").isin(io.load_root_ids(data / "proofread_root_ids_783.npy"))
    selected = ann[~ann.role.str.endswith("unused")].sort_values("root_id")
    if (not selected.root_id.is_unique or not selected.proofread_v783.all() or (selected.model_index < 0).any()
            or (selected.role == "sugar").sum() != 21):
        raise ValueError("Unverified input or readout")
    ann["anatomy_source"] = source["Supplemental_file1_neuron_annotations.tsv"]["url"]
    ann["functional_source"] = np.select(
        [ann.cell_type.eq("R1-6"), ann.cell_type.eq("Mi1"), ann.cell_type.isin(["LC4","LPLC2","DNp01"])],
        ["https://pubmed.ncbi.nlm.nih.gov/19180195/", ON_SOURCE, GF_SOURCE], default=source["example.ipynb"]["url"])
    cols = ["root_id","supervoxel_id","model_index","proofread_v783","role","side","cell_type","hemibrain_type",
            "flow","super_class","cell_class","cell_sub_class","nerve","anatomy_source","functional_source"]
    ann.sort_values(["role","side","root_id"])[cols].to_csv(out / "cell_ids.csv", index=False)
    ann.groupby(["role","cell_type","side"]).agg(annotated=("root_id","size"),
        present_in_model=("model_index",lambda x: (x >= 0).sum())).to_csv(out / "cell_counts.csv")
    full_ann = pd.read_csv(data / "Supplemental_file1_neuron_annotations.tsv", sep="\t",
                           usecols=["root_id","cell_type"], dtype=str).set_index("root_id")
    typ = full_ann.cell_type.reindex(ids.astype(str)).fillna("").to_numpy(dtype=str)
    audit = []
    for input_type, output_types in [("R1-6", ["L1","L2","L3"]), ("LC4", ["DNp01"]), ("LPLC2", ["DNp01"])]:
        pre = np.flatnonzero(typ == input_type)
        groups = ({"L1-3": np.flatnonzero(np.isin(typ,output_types))} if input_type == "R1-6"
                  else {r.role: [r.model_index] for r in selected[selected.cell_type == "DNp01"].itertuples()})
        for label, posts in groups.items():
            w = signed[np.isin(src,pre) & np.isin(dst,posts)]
            audit.append(dict(input_type=input_type, target=label, positive_pairs=int((w>0).sum()),
                              negative_pairs=int((w<0).sum()), positive_synapses=int(w[w>0].sum()),
                              negative_synapses=int(-w[w<0].sum())))
    pd.DataFrame(audit).to_csv(out / "connectivity_audit.csv", index=False)
    net = lif.build_network(src, dst, signed, len(ids), lif.LIFParams())
    groups = {role: frame.model_index.to_numpy() for role,frame in selected.groupby("role")}
    protocol = {
        "materialization":783,"annotation_release":"v3.2.0","lif_params":asdict(lif.LIFParams()),
        "source_sha256":source, "pilot01_cell_ids_sha256":pilot1.sha256(P1/"cell_ids.csv"),
        "lif_sha256":previous["code_sha256"]["lif.py"],"runner_sha256":pilot1.sha256(Path(__file__)),
        "n_neurons":net.n,"n_directed_connections":len(net.indices),"initial_v_mv":-52,"initial_g_mv":0,
        "drive_mv":0,"background_hz":0,"silenced":[],"target_refractory_ms_all_conditions":0,
        "sugar_hz_per_target_when_on":100, "sugar_window_ms":[0,1250], "pulse_window_ms":[750,1000],
        "analysis_windows_ms":{"pre":[500,750],"pulse":[750,1000],"post":[1000,1250]},
        "interval_convention":"left closed, right open","input_units":"nominal Hz per cell",
        "retinal_calibration":None,"primary":"MN9 contra: pulse Hz (combined minus sugar only), per matched seed",
        "defense_endpoint":"either GF fires at least once in pulse; first event minus onset, nonresponses missing; also each side",
        "testable_surrogate":"Bilateral Mi1 (cell_type Mi1, cell_sub_class columnar), independent equal-rate inputs for 250 ms.",
        "optical_flash_status":"sınanamadı","positive_control":"Bilateral LC4 and LPLC2, 100 Hz, no sugar; matched 0 Hz sham",
        "prediction":"LC4/LPLC2 activate GF. Direction of the Mi1 effect on MN9 is left open.",
        "explore_grid_hz":GRID,"n_pairs":N,"master_seed":MASTER,"phase_streams":PHASE,
        "matching":"Explicit sugar events replayed for all sugar-on conditions; visual events replayed across sugar states. Within each seed, visual rates share uniform variates.",
        "settling_rule":"Both MN9s in sugar-only exploration: both means >=30 Hz in [250,500), [500,750); absolute mean drift <=15 Hz.",
        "level_selection_rule":"First nonzero Mi1 visual-only level with either-GF spikes in at least 2/4 scout trials. If <=25 Hz use [0,5,10,15,25,50]; otherwise retain scout grid (also when no such level).",
        "inference":"Pointwise 95% paired t intervals for rate differences; Wilson for response probability; trial-bootstrap percentile CI for conditional median latency. Repeats represent simulation noise."}
    save_json(out/"protocol.json",protocol)
    return net, groups


def worker_setup(folder, groups):
    global NETWORK, GROUPS
    arrays = [np.load(Path(folder)/(key+".npy"), mmap_mode="r") for key in ("indptr","indices","weights")]
    NETWORK = lif.LIFNetwork(len(arrays[0])-1, *arrays)
    GROUPS = groups


def drive_events(uniform, rate, targets, start=0):
    steps, cells = np.nonzero(uniform < rate * DT / 1000)
    return (steps + start).astype(np.int32), targets[cells].astype(np.int32)


def digest(events):
    return hashlib.sha256(np.column_stack(events).astype("<i4").tobytes()).hexdigest()


def simulate_pair(job):
    phase, pair, rates = job
    seed = [MASTER, PHASE[phase], pair]
    sugar_rng, visual_rng = [np.random.default_rng(k) for k in np.random.SeedSequence(seed).spawn(2)]
    positive = phase == "positive"
    sugar = GROUPS["sugar"]
    visual = GROUPS["looming_path_input" if positive else "full_field_ON_Mi1"]
    fixed_targets = visual if positive else np.concatenate((sugar,visual))
    sg = drive_events(sugar_rng.random((END,len(sugar))),100,sugar)
    vr = visual_rng.random((OFF-ON,len(visual)))
    output = []
    params = lif.LIFParams()
    for hz in rates:
        vis = drive_events(vr,hz,visual,ON)
        for sugar_on in ([False] if positive else [False,True]):
            st, cell = vis
            if sugar_on:
                st = np.concatenate((sg[0],st))
                cell = np.concatenate((sg[1],cell))
            run = lif.simulate_with_input_spikes(NETWORK,params,END*DT,cell,st,params.f_poi*params.w_syn,
                                                 zero_refractory=fixed_targets)
            spikes = {role:run.step[run.neuron==GROUPS[role].item()].tolist()
                      for role in ("mn9_contra","mn9_ipsi","gf_left","gf_right")}
            during = (run.step >= ON) & (run.step < OFF)
            visual_actual = np.isin(run.neuron[during],visual).sum() / (0.25 * len(visual))
            output.append(dict(visual_hz=hz,sugar_on=sugar_on,sugar_event_count=len(sg[0]) if sugar_on else 0,
                sugar_event_sha256=digest(sg) if sugar_on else None, visual_event_count=len(vis[0]),
                visual_event_sha256=digest(vis),visual_population_pulse_hz=float(visual_actual),spike_steps=spikes))
    return dict(phase=phase,pair=pair,seed=seed,dt_ms=DT,runs=output)


def stage(out, pool, phase, rates):
    jobs = [(phase,p,rates) for p in range(1,N[phase]+1)]
    results = []
    folder = out / "spike_records" / phase
    folder.mkdir(parents=True,exist_ok=True)
    for record in pool.map(simulate_pair,jobs):
        save_json(folder/f"pair_{record['pair']:02}.json",record)
        results.append(record)
        print(f"{phase} {record['pair']}/{N[phase]}",flush=True)
    return results


def count_window(steps,lo,hi):
    return sum(lo <= s < hi for s in steps)


def select_levels(scout):
    settling, gf_hits = {}, {r:0 for r in GRID}
    for role in ["mn9_contra","mn9_ipsi"]:
        trains = [r["spike_steps"][role] for p in scout for r in p["runs"] if r["sugar_on"] and not r["visual_hz"]]
        means = [float(np.mean([4*count_window(s,lo,lo+2500) for s in trains])) for lo in (2500,5000)]
        settling[role] = means
        if min(means) < 30 or abs(means[0]-means[1]) > 15:
            raise ValueError(f"Sugar response not settled at 750 ms: {settling}")
    for p in scout:
        for r in p["runs"]:
            if not r["sugar_on"]:
                hits = sum(count_window(r["spike_steps"][side],ON,OFF) for side in ("gf_left","gf_right"))
                gf_hits[r["visual_hz"]] += int(hits > 0)
    first = next((hz for hz in GRID if hz and gf_hits[hz] >= 2),None)
    rates = [0,5,10,15,25,50] if first is not None and first <= 25 else GRID
    return {"visual_only_GF_hits_of_4":gf_hits, "settling_means_250_500_and_500_750_ms_hz":settling,
            "first_level_at_least_half_hz":first,"confirmation_levels_hz":rates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    net, groups = prepare(args.out,config.data_dir())
    with tempfile.TemporaryDirectory(prefix="pilot02_") as folder:
        for key in ("indptr","indices","weights"):
            np.save(Path(folder)/(key+".npy"),getattr(net,key))
        del net
        with ProcessPoolExecutor(args.workers,initializer=worker_setup,initargs=(folder,groups)) as pool:
            positive = stage(args.out,pool,"positive",[0,100])
            control = {}
            for role in ("gf_left","gf_right"):
                control[role] = {str(rate):sum(count_window(r["spike_steps"][role],ON,OFF)>0
                    for p in positive for r in p["runs"] if r["visual_hz"]==rate) for rate in (0,100)}
            save_json(args.out/"positive_control_check.json",control)
            if not all(v["100"]>0 and v["100"]>v["0"] for v in control.values()):
                raise ValueError(f"Positive control failed: {control}")
            scout = stage(args.out,pool,"explore",GRID)
            choice = select_levels(scout)
            save_json(args.out/"discovery_selection.json",choice)
            print(choice,flush=True)
            stage(args.out,pool,"confirm",choice["confirmation_levels_hz"])


if __name__ == "__main__":
    main()
