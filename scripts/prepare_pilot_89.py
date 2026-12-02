"""Freeze the Figure 2 confirmation design, physical streams and original readers."""
import csv
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from flygwt import config


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "pilot_89"
N = 6144
RECIPIENT, DONOR, BOOT = 2027021901, 2027021902, 2027021903
TOL = 1e-10


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze(path, content):
    if path.is_file():
        if path.read_bytes() != content:
            raise ValueError(f"Frozen data changed: {path}")
        return
    with path.open("xb") as stream:
        stream.write(content)


def read(path):
    return json.loads(path.read_bytes())


def encoded(data):
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf8")


def check_previous_seeds():
    candidates = set()
    for folder in RESULTS.glob("pilot_*"):
        pilot = re.fullmatch(r"pilot_(\d+)[a-z]*", folder.name)
        if not pilot or int(pilot[1]) >= 89:
            continue
        # Some early pilots kept acquisition seeds in follow-up subdirectories.
        locations = [folder, *(f for f in folder.iterdir() if f.is_dir() and f.name in
                               ("discovery", "confirmation", "causal", "followup", "sources", "history"))]
        for loc in locations:
            for pattern in ("*protocol*.json", "*config*.json", "*param*.json", "*seed*.csv",
                            "*manifest*.csv", "*manifest*.json", "PLAN*.md", "README*.md", "templates.csv"):
                candidates.update(loc.glob(pattern))
    for script in (ROOT/"scripts").glob("*.py"):
        pilots = re.findall(r"pilot_?(\d+)", script.name, re.I)
        if pilots and max(map(int,pilots)) < 89:
            candidates.add(script)
    pattern = re.compile(rb"(?<!\d)(?:" + b"|".join(str(s).encode() for s in (RECIPIENT,DONOR,BOOT)) + rb")(?!\d)")
    seen = []
    for item in sorted(candidates):
        if pattern.search(item.read_bytes()):
            raise ValueError(f"Previously recorded base seed in {item}")
        seen.append(item.relative_to(ROOT).as_posix())
    assert "results/pilot_88/seeds.csv" in seen and "results/pilot_54/protocol.json" in seen
    return seen


def antenna_spikes(seed, block, groups):
    """Compute the exact P26/P36 byte order without simulating or reading any outcome."""
    uniform = np.random.default_rng(np.random.SeedSequence([seed, block, 1])).random((5000, 33))
    step, rank = np.nonzero(uniform[1250:] < 0.005)
    ticks = np.tile(step.astype("<i4"), 2)
    digest = hashlib.sha256()
    for odor in ("A","B"):
        digest.update(ticks)
        for side in ("left","right"):
            digest.update(groups[odor,side][rank])
    return digest.hexdigest()


def freeze_streams(previous):
    antenna = pd.read_csv(RESULTS/"pilot_07/orn_inputs.csv").sort_values("rank")
    groups = {key:group.model_index.to_numpy("<i4") for key, group in antenna.groupby(["odor","side"])}
    assert len(groups)==4 and all(len(v)==len(set(v))==33 for v in groups.values())
    old = RESULTS/"pilot_34/historical_drives.csv"
    prior = {old.relative_to(ROOT).as_posix():set(pd.read_csv(old).drive_sha)}
    historical = pd.read_csv(old)
    assert set(historical.pilot)==set(range(26,34))
    for number in (34,35,36,38,40,41):
        path = RESULTS/f"pilot_{number:02}/block_manifest.csv"
        table = pd.read_csv(path)
        baseline = table.iloc[0]
        for role in ("recipient","donor"):
            assert antenna_spikes(int(baseline[role+"_seed"]),int(baseline.block),groups)==baseline[role+"_drive_sha"]
        prior[path.relative_to(ROOT).as_posix()] = set(table[["recipient_drive_sha","donor_drive_sha"]].to_numpy().ravel())
    # P83 to P88 also use the P28 recipe for their donors; P84 reuses P83.
    for number in range(83,89):
        path = RESULTS/f"pilot_{number:02}/protocol.json"
        spec = read(path)
        prior[path.relative_to(ROOT).as_posix()] = {antenna_spikes(spec["donor_seed"], b, groups)
                                                    for b in range(1,spec["blocks"]+1)}
    seen = set()
    output = io.StringIO(newline="")
    writer = csv.writer(output,lineterminator="\n")
    writer.writerow(("block","recipient_seed","donor_seed","stream","recipient_key","donor_key",
                     "recipient_drive_sha","donor_drive_sha","bootstrap_seed"))
    for b in range(1,N+1):
        r,d = (antenna_spikes(base,b,groups) for base in (RECIPIENT,DONOR))
        if r==d or r in seen or d in seen:
            raise ValueError(f"Duplicated physical ORN stream in block {b}")
        seen.update((r,d))
        writer.writerow((b,RECIPIENT,DONOR,1,f"{RECIPIENT}:{b}:1",f"{DONOR}:{b}:1",r,d,BOOT))
    assert len(seen)==2*N
    audit = {}
    for name, streams in prior.items():
        assert streams.isdisjoint(seen),name
        audit[name]=dict(distinct=len(streams),overlap=0,sha256=sha(ROOT/name))
    freeze(OUT/"seeds.csv",output.getvalue().encode("ascii"))
    freeze(OUT/"seed_audit.json", encoded(dict(new_distinct=len(seen),internal_collisions=0,
           unique_historical_streams=len(set.union(*prior.values())),historical_overlap=0,
           earlier_inputs=audit,previous_seed_files_count=len(previous),previous_seed_files=previous,
           comparable_drive_digest="A times, A indices, B times, B indices, little-endian int32; left then right")))


def main():
    OUT.mkdir(exist_ok=True)
    baseline = RESULTS/"pilot_54"
    p36 = RESULTS/"pilot_36"
    p54 = read(baseline/"protocol.json")
    check = read(baseline/"score_check.json")
    protocol36 = read(p36/"protocol.json")
    anatomy = read(p36/"anatomy_lock.json")
    assert sha(baseline/"PLAN.md")==p54["plan"]==check["plan"]
    assert sha(baseline/"protocol.json")==check["protocol"] and p54["test_pilot"]==36
    assert p54["test_blocks"]==N and p54["features"]==96 and p54["windows_steps"]==[[5000,6250]]
    old33 = read(RESULTS/"pilot_33/protocol.json")
    assert protocol36["materialization"]==783 and protocol36["lif_params"]==old33["lif_params"]
    assert sha(ROOT/"src/flygwt/lif.py")==old33["lif_sha256"]
    assert sha(ROOT/"scripts/pilot_05_state.py")==old33["engine_sha256"]
    files = {f"pilot_36/{f}":h for f,h in anatomy["files"].items()
             if f in ("targets.csv","mbons.csv","mbon_to_targets.csv","target_inputs.csv.gz")}
    files.update({name:p54["source_files"][name] for name in (
        "pilot_36/anatomy_lock.json","pilot_36/protocol.json","pilot_49/source_reader.npz",
        "pilot_49/training_lock.json","pilot_50/thresholds.npz","pilot_50/training_lock.json",
        "pilot_51/logistic_reader.npz","pilot_51/training_lock.json","pilot_53/logistic_reader.npz",
        "pilot_53/training_lock.json")})
    for k,v in files.items():
        assert sha(RESULTS/k)==v,k
    axes = {}
    release = config.data_dir()/"shiu/Completeness_783.csv"
    assert sha(release)==old33["source_sha256"][release.name]["sha256"]
    root_ids = pd.read_csv(release,usecols=[0]).iloc[:,0].to_numpy(np.int64)
    for role, filename in (("source","mbons.csv"),("target","targets.csv")):
        table = pd.read_csv(p36/filename)
        indices,roots = table.model_index.to_numpy(),table.root_id.to_numpy()
        assert len(np.unique(indices))==len(np.unique(roots))==96
        np.testing.assert_array_equal(root_ids[indices],roots)
        axes[role]=(indices,roots)
    for model,role,filename in (("chemical","target","pilot_51/logistic_reader.npz"),
                                ("spike","target","pilot_53/logistic_reader.npz"),
                                ("source","source","pilot_49/source_reader.npz")):
        path=RESULTS/filename
        assert check["readers"][model]==files[filename]==read(path.parent/"training_lock.json")["reader"]
        with np.load(path,allow_pickle=False) as z:
            for key,axis in zip(("indices","root_ids"),axes[role],strict=True):
                np.testing.assert_array_equal(z[role+"_"+key],axis)
            assert z["tolerance"].item()==TOL
            if role=="target":
                assert z["scale"].shape==z["center"].shape==z["coef"].shape==(96,)
                assert np.all(z["scale"]>0)
    with np.load(RESULTS/"pilot_50/thresholds.npz") as thresholds:
        assert thresholds["source_threshold"].item()==check["readers_thresholds"]["source"]==-0.11287405051600446
        assert thresholds["tolerance"].item()==TOL
    freeze_streams(check_previous_seeds())
    common=("materialization","training_pilot","blocks","test_blocks","blocks_per_pilot","test_pairs",
            "test_presentations","features","dt_ms","source_delay_steps","target_delay_steps","target_emission_shift_steps",
            "windows_steps","primary_window","difference_tolerance","threshold_tolerance","probability_cutoff",
            "logit_cutoff","bootstrap_draws","primary_coverage","secondary_coverage","primary_metric",
            "frozen_chemical_reader_pilot","frozen_spike_reader_pilot","source_weights_pilot","source_threshold_pilot")
    spec={k:p54[k] for k in common}
    spec.update(pilot=89,parent_pilot=54,test_pilot=89,test_pilots=[89],seed=RECIPIENT,recipient_seed=RECIPIENT,
                donor_seed=DONOR,bootstrap_seed=BOOT,durations_ms=[125,250,375],recipient_odors=["A","B"],
                donor_odors=["A","B"],transfer_ms=375,primary=p54["primary"],secondary=p54["secondary"],
                decision_thresholds=check["readers_thresholds"],source_sha256=old33["source_sha256"],
                lif_params=protocol36["lif_params"],engine_sha256=old33["engine_sha256"],
                lif_sha256=old33["lif_sha256"],source_files=files,
                plan=sha(OUT/"PLAN.md"),seeds_sha256=sha(OUT/"seeds.csv"),seed_audit_sha256=sha(OUT/"seed_audit.json"),
                predecessor_protocol_sha256=sha(baseline/"protocol.json"),preparation_sha256=sha(Path(__file__)),
                bootstrap_unit="whole paired recipient/donor block",quantiles=[0.025,0.975],
                threshold_credit=0.5,positive_class="physical donor A",reader_refit=False)
    freeze(OUT/"protocol.json",encoded(spec))
    print("Pilot 89 frozen; 6,144 blocks, 12,288 unique external streams, protocol SHA256",sha(OUT/"protocol.json"),flush=True)


if __name__=="__main__":
    main()
