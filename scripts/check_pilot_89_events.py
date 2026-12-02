"""Recount the four Figure 2 feature vectors from saved neuronal emission times."""
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parents[1]/"results"
OUT, OLD, HIST = [RESULTS/f"pilot_{n}" for n in (89,54,36)]
FEATURES = ("all_signed", "mbon_signed", "source_counts", "target_counts")
CONDITIONS = [(d,o) for d in (125,250,375) for o in "AB"]
SUBSET = np.arange(1,6145,96)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


@dataclass
class Anatomy:
    source: np.ndarray
    target: np.ndarray
    pre: np.ndarray
    target_slot: np.ndarray
    signed: np.ndarray
    mbon_edges: np.ndarray
    size: int


def anatomy():
    files = read(HIST/"anatomy_lock.json")["files"]
    for name in ("mbons.csv","targets.csv","target_inputs.csv.gz"):
        assert sha(HIST/name)==files[name]
    source,target = [pd.read_csv(HIST/name).model_index.to_numpy() for name in ("mbons.csv","targets.csv")]
    assert len(source)==len(target)==96 and not np.intersect1d(source,target).size
    edge = pd.read_csv(HIST/"target_inputs.csv.gz")
    target_slot = pd.Index(target).get_indexer(edge.post)
    pre, signed = edge.pre.to_numpy(),edge.signed_synapses.to_numpy()
    assert np.issubdtype(signed.dtype,np.integer) and len(edge)==69_223 and (target_slot>=0).all()
    assert np.count_nonzero(signed)==len(edge) and not edge.duplicated(["pre","post"]).any()
    mb = np.isin(pre,source)
    np.testing.assert_array_equal(mb,edge.from_mbon)
    assert mb.sum()==1929
    # Model indices extend beyond the sources that have an edge to these 96 targets.
    return Anatomy(source,target,pre,target_slot,signed,mb,max(pre.max(),source.max(),target.max())+1)


def emitted(codes, delay):
    code = np.asarray(codes,dtype=np.int64)
    assert np.all((0<=code)&(code<2500*96))
    time, slot = np.divmod(code,96)
    arrival = 3750+time+delay
    return np.bincount(slot[(5000<=arrival)&(arrival<6250)],minlength=96)


def recount(a, native_times, native_cells, own_spikes, donor_spikes):
    """Project raw presynaptic counts through all anatomical edges in one operation."""
    assert native_times.shape==native_cells.shape
    arrived = native_times+18
    counts = np.bincount(native_cells[(5000<=arrived)&(arrived<6250)],minlength=a.size)
    sv, tv = own_spikes
    actual = np.bincount(native_cells[(5000<=native_times)&(native_times<6250)],minlength=a.size)
    np.testing.assert_array_equal(emitted(sv,18),counts[a.source])
    np.testing.assert_array_equal(emitted(tv,0),actual[a.target])
    rows = {field:[] for field in FEATURES}
    for donor in "AB":
        source_codes, target_codes = donor_spikes[donor]
        source_counts = emitted(source_codes,18)
        target_counts = emitted(target_codes,0)
        replaced = counts.copy()
        replaced[a.source] = source_counts
        direct = replaced[a.pre]*a.signed
        chemical = np.zeros(96,np.int64)
        isolated = np.zeros(96,np.int64)
        np.add.at(chemical,a.target_slot,direct)
        np.add.at(isolated,a.target_slot[a.mbon_edges],direct[a.mbon_edges])
        for name,value in zip(FEATURES,(chemical,isolated,source_counts,target_counts),strict=True):
            rows[name].append(value)
    np.testing.assert_array_equal(rows["all_signed"][0]-rows["mbon_signed"][0],
                                  rows["all_signed"][1]-rows["mbon_signed"][1])
    return rows


def historical(a):
    block = 1
    row = pd.read_csv(HIST/"block_manifest.csv").set_index("block").loc[block]
    paths = [HIST/role/"block_001.npz" for role in ("recipient","own","transfer")]
    for role,path in zip(("recipient","own","transfer"),paths,strict=True):
        assert sha(path)==row[role+"_sha"]
    with np.load(paths[0]) as native, np.load(paths[1]) as own, np.load(paths[2]) as transfer, np.load(OLD/"test_features.npz") as stored:
        reference = {name:stored[name][:12] for name in FEATURES}
        for i,(duration,odor) in enumerate(CONDITIONS):
            key = f"{duration}_{odor}"
            t = native[f"blank_{key}_t"].astype(np.int64)+duration*10
            own_events = [own[x+"_"+key] for x in ("mbon","target")]
            donor_events = {d:[transfer[f"{x}_{key}_{d}"] for x in ("mbon","target")] for d in "AB"}
            observed = recount(a,t,native[f"blank_{key}_n"],own_events,donor_events)
            for field in FEATURES:
                np.testing.assert_array_equal(observed[field],reference[field][2*i:2*i+2])
    return {"raw_pilot":36,"published_features_pilot":54,"block":1,"new_recounted_vectors_per_feature":12,
            "recipient_file_sha256":sha(paths[0]),"own_replay_file_sha256":sha(paths[1]),
            "donor_replay_file_sha256":sha(paths[2])}


def earlier_odor_streams():
    """Compare full 375-ms bilateral stimuli also used before the transfer pilots."""
    seeds = pd.read_csv(OUT/"seeds.csv")
    assert len(seeds)==6144
    new = set(seeds.recipient_drive_sha) | set(seeds.donor_drive_sha)
    assert len(new)==12288
    all_before = set()
    by_pilot = {}
    for number in range(20,26):
        p=RESULTS/f"pilot_{number}"
        manifest=p/"raw_manifest.csv"
        table=pd.read_csv(manifest)
        # Verify manifest block coverage while reading the stimulus members directly.
        assert table.block.is_unique
        if number==20:
            variants = [f"drive_ref_{kind}375_" for kind in ("start","end","count")]
        elif number==21:
            variants = ["drive_ref_375_"]
        else:
            variants = ["drive_"]
        distinct=set()
        archived_seed = {}
        for b in table.block:
            with np.load(p/"raw"/f"block_{b:03}.npz",allow_pickle=False) as z:
                seed,block = map(int,z["seed"])
                assert block==b
                archived_seed[seed]=archived_seed.get(seed,0)+1
                for variant in variants:
                    digest=hashlib.sha256()
                    for odor in "AB":
                        times,indices = (z[variant+odor+"_"+key].astype("<i4",copy=False) for key in ("t","n"))
                        assert times.shape==indices.shape and np.all((times>=0)&(times<3750))
                        digest.update(times)
                        digest.update(indices)
                    distinct.add(digest.hexdigest())
        assert not distinct.intersection(new)
        all_before.update(distinct)
        by_pilot[str(number)]=dict(blocks=len(table),distinct_streams=len(distinct),
                seeds=archived_seed,streams_per_block=len(variants),manifest_sha256=sha(manifest),overlap=0)
    note=dict(earlier_pilots=by_pilot,earlier_distinct=len(all_before),new_distinct=len(new),
              seed_table_sha256=sha(OUT/"seeds.csv"),overlap=0)
    path=OUT/"earlier_orn_streams.json"
    data=json.dumps(note,indent=2)+"\n"
    if path.exists():
        assert path.read_text(encoding="utf8")==data
    else:
        path.write_text(data,encoding="utf8")
    print(f"Verified {len(all_before):,} physically recorded 375-ms ORN streams from Pilots 20–25, zero overlap.",flush=True)
    return path


def run(reference_only):
    a = anatomy()
    old = historical(a)
    print("Historical Pilot 36/54 block 1 matched all four features for 12 donor presentations.",flush=True)
    previous_orn_file=earlier_odor_streams()
    if reference_only:
        return
    manifest_file = OUT/"block_manifest.csv"
    features_file = OUT/"test_features.npz"
    ex = read(OUT/"extraction.json")
    assert ex["manifest"]==sha(manifest_file) and ex["features"]==sha(features_file)
    assert ex["protocol"]==sha(OUT/"protocol.json") and ex["blocks"]==6144 and ex["presentations"]==73_728
    manifest = pd.read_csv(manifest_file).set_index("block")
    assert manifest.index.tolist()==list(range(1,6145)) and len(SUBSET)==64 and SUBSET[-1]==6049
    digests = {key:hashlib.sha256() for key in FEATURES}
    rows_per = 12
    selected = np.concatenate([np.arange((b-1)*12,b*12) for b in SUBSET])
    with np.load(features_file,allow_pickle=False) as features:
        np.testing.assert_array_equal(features["source_indices"],a.source)
        np.testing.assert_array_equal(features["target_indices"],a.target)
        expected = {key:features[key][selected].reshape(64,12,96) for key in FEATURES}
        np.testing.assert_array_equal(features["block"][selected],np.repeat(SUBSET,12))
        for key,pos in (("duration_ms",0),("input_odor",1)):
            np.testing.assert_array_equal(features[key][selected],np.tile(np.repeat([c[pos] for c in CONDITIONS],2),64))
        np.testing.assert_array_equal(features["state_odor"][selected],np.tile(["A","B"],6*64))
    for j,block in enumerate(SUBSET):
        path = OUT/"raw"/f"block_{block:04}.npz"
        row = manifest.loc[block]
        assert row.raw_sha256==sha(path)
        with np.load(path,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["source_indices"],a.source)
            np.testing.assert_array_equal(z["target_indices"],a.target)
            assert str(z["protocol"])==ex["protocol"] and str(z["runner"])==ex["code"]
            np.testing.assert_array_equal(z["seeds"],[row.recipient_seed,row.donor_seed,block])
            for role in ("recipient","donor"):
                assert str(z[role+"_drive_sha"])==row[role+"_drive_sha"]
            for i,(duration,odor) in enumerate(CONDITIONS):
                key = f"{duration}_{odor}"
                own_events=[z[f"{role}_{key}_own"] for role in ("source","target")]
                donor_events={d:[z[f"{role}_{key}_{d}"] for role in ("source","target")] for d in "AB"}
                observed = recount(a,z["recipient_step_"+key].astype(np.int64),z["recipient_cell_"+key],
                                   own_events,donor_events)
                for field in FEATURES:
                    calculated = np.asarray(observed[field],dtype="<i4")
                    np.testing.assert_array_equal(calculated,expected[field][j][2*i:2*i+2])
                    np.testing.assert_array_equal(calculated,z[field].reshape(rows_per,96)[2*i:2*i+2])
                    digests[field].update(calculated)
    audit=dict(historical_validation=old, blocks=SUBSET.tolist(), block_sampling="one every 96, starting at 1",
               matched_native_own_pairs=64*6,matched_raw_donor_states_per_feature=64*rows_per,
               feature_length=96,features_sha256=sha(features_file),manifest_sha256=sha(manifest_file),
               protocol_sha256=ex["protocol"],code_sha256=sha(Path(__file__)),edge_count=len(a.pre),
               earlier_physical_ORNs_sha256=sha(previous_orn_file),
               source_arrival_and_target_emission_steps=[5000,6250],source_emission_steps=[4982,6232],
               sample_sha256={k:v.hexdigest() for k,v in digests.items()})
    path=OUT/"raw_check.json"
    if path.exists():
        assert read(path)==audit
    else:
        path.write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
    print("Verified 64 new raw blocks, 768 paired donor presentations and four independent feature counts.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-only",action="store_true")
    run(parser.parse_args().historical_only)
