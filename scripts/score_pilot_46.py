"""Read two independent late-window test archives and apply three previously frozen scores."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pilot_42 import LABELS, freeze, model_calls, read_json, save_npz, sha
from extract_pilot_42 import DURATIONS, LEFT, MID, RIGHT, SIZE, locked, roster
from replay_pilot_34 import digest
from run_pilot_06 import make_groups
from run_pilot_39 import CONDITIONS
from score_pilot_43 import KEYS, P42, TOL
from score_pilot_44 import raw_archive

RESULTS = P42.parent
OUT = RESULTS / "pilot_46"
P34, P35, P36, P37, P38, P40, P41 = [RESULTS/f"pilot_{i}" for i in (34,35,36,37,38,40,41)]
N, DELAY = 1536, 18
STREAMS = ["recipient_drive_sha", "donor_drive_sha"]
BLOCK_COLS = ["block","recipient_seed","donor_seed","recipient_sha","donor_sha","own_sha","transfer_sha",*STREAMS]


def check_streams(tables):
    halves = [set(t[STREAMS].to_numpy().ravel()) for t in tables]
    assert all(len(streams) == N*2 for streams in halves) and halves[0].isdisjoint(halves[1])
    tested = set.union(*halves)
    overlap = {"test_streams":len(tested), "between_test_pilots":0}
    for folder in (P36,P38,P40,P41):
        manifest = folder/"block_manifest.csv"
        expected = read_json(P37/"raw_check.json")["source_manifest"] if folder == P36 else read_json(folder/"raw_check.json")["manifest"]
        locked(manifest, expected)
        old = set(pd.read_csv(manifest,usecols=STREAMS).to_numpy().ravel())
        assert len(old) == read_json(folder/"protocol.json")["blocks"]*2 and tested.isdisjoint(old)
        overlap[folder.name] = dict(streams=len(old), overlap=0, manifest=expected)
    history = P34/"historical_drives.csv"
    locked(history, read_json(P36/"history"/"sources.json")["history_through_33"])
    natural = pd.read_csv(history).query("(pilot == 27 and role == 'raw') or (pilot == 28 and role == 'recipient')")
    folds = read_json(P42/"protocol.json")["training_folds"]
    locked(P42/"training_folds.csv",folds)
    keys = ["pilot","seed","block"]
    assert natural[keys].reset_index(drop=True).equals(pd.read_csv(P42/"training_folds.csv")[keys])
    assert natural.drive_sha.nunique() == 768 and tested.isdisjoint(natural.drive_sha)
    overlap["natural_27_28"] = dict(streams=768, overlap=0, history=sha(history), folds=folds)
    return overlap


def setup(mb, target, cell_count, allowed, archive, stamp, gate):
    global ARCHIVE, STAMP, GATE, ROSTER, SLOTS, ODORS
    ARCHIVE, STAMP, GATE, ODORS = archive, stamp, gate, allowed
    ROSTER = np.r_[mb,target]
    SLOTS = np.full(cell_count, -1, dtype=np.int32)
    SLOTS[ROSTER] = np.arange(2*SIZE)


def check_drive(raw, expected):
    stream = []
    for odor in "AB":
        times, cells = raw[f"drive_{odor}_t"], raw[f"drive_{odor}_n"]
        assert times.size == cells.size > 0 and np.all(ODORS[odor][cells])
        stream.extend((times, cells))
    assert digest(*stream) == expected


def late_codes(packed, delay):
    # Replay starts at 375 ms. A spike before onset of the replay cannot reach 500 ms.
    bounds = (np.array([MID,RIGHT])-LEFT-delay)*SIZE
    start, end = np.searchsorted(packed, bounds)
    return packed[start:end]


def block_counts(job):
    b, rseed, dseed, rsha, dsha, osha, tsha, rdrive, ddrive = job
    name = f"block_{b:03}.npz"
    outputs = np.empty((3,2,3,SIZE), dtype=np.int16)
    arrivals, emitted = np.empty_like(outputs), np.empty_like(outputs)
    with (raw_archive(ARCHIVE/"recipient"/name,rsha) as raw, raw_archive(ARCHIVE/"donor"/name,dsha) as donor,
          raw_archive(ARCHIVE/"own"/name,osha) as own, raw_archive(ARCHIVE/"transfer"/name,tsha) as tx):
        assert raw["stamp"].item() == donor["stamp"].item() == own["protocol"].item() == tx["protocol"].item() == STAMP
        assert raw["seed"].tolist()==[rseed,b] and donor["seed"].tolist()==[dseed,b]
        assert own["recipient_sha"].item()==tx["recipient_sha"].item()==rsha
        assert tx["donor_sha"].item()==dsha and tx["gate"].item()==GATE
        np.testing.assert_array_equal(raw["targets"], ROSTER)
        np.testing.assert_array_equal(donor["targets"], ROSTER)
        check_drive(raw,rdrive)
        check_drive(donor,ddrive)
        for di,duration in enumerate(DURATIONS):
            for oi,odor in enumerate("AB"):
                key = f"{duration}_{odor}"
                assert own["fixed_"+key].item()==tx["fixed_"+key].item()
                times = raw[f"blank_{key}_t"].astype(np.int32) + 10*duration
                slots = SLOTS[raw[f"blank_{key}_n"]]
                source = (slots>=0)&(slots<SIZE)&(times>=MID-DELAY)&(times<RIGHT-DELAY)
                target = (slots>=SIZE)&(times>=MID)&(times<RIGHT)
                native_source = np.sort((times[source]-LEFT)*SIZE+slots[source])
                native_target = np.sort((times[target]-LEFT)*SIZE+slots[target]-SIZE)
                for ci,(archive,suffix) in enumerate(((own,key),(tx,key+"_"+odor),(tx,key+"_"+"BA"[oi]))):
                    mbon = archive["mbon_"+suffix]
                    targets = archive["target_"+suffix]
                    for events in (mbon,targets):
                        assert np.issubdtype(events.dtype,np.integer) and np.all(events[1:]>events[:-1])
                        assert np.all((events>=0)&(events<(RIGHT-LEFT)*SIZE))
                    delivered = late_codes(mbon,DELAY)
                    local = late_codes(targets,0)
                    if ci==0:
                        np.testing.assert_array_equal(delivered,native_source)
                        np.testing.assert_array_equal(local,native_target)
                    outputs[di,oi,ci] = np.bincount(local%SIZE,minlength=SIZE)
                    arrivals[di,oi,ci] = np.bincount(delivered%SIZE,minlength=SIZE)
                    emitted[di,oi,ci] = np.bincount(late_codes(mbon,0)%SIZE,minlength=SIZE)
    return outputs, arrivals, emitted


def extract(pilot, table, mb, target, cell_count, odors, workers, matrix):
    folder = RESULTS/f"pilot_{pilot}"
    spec = read_json(folder/"protocol.json")
    gate = read_json(folder/"identity_gate.json")
    assert spec["materialization"]==783 and spec["delay_steps"]==DELAY and spec["lif_params"]["dt"]==0.1
    assert spec["blocks"]==gate["blocks"]==N and gate["all_exact"] and gate["protocol"]==sha(folder/"protocol.json")
    assert read_json(folder/"verification.json")["independent_population_replays"]==N*36
    locked(folder/"identity_check.csv",gate["checks"])
    for name in ("targets.csv","mbons.csv"):
        locked(folder/name,sha(P41/name))
    counts = np.empty((N,3,2,3,SIZE),dtype=np.int16)
    arrivals, emitted = np.empty_like(counts), np.empty_like(counts)
    args = mb,target,cell_count,odors,folder,gate["protocol"],sha(folder/"identity_gate.json")
    with ProcessPoolExecutor(workers,initializer=setup,initargs=args) as pool:
        jobs = table[BLOCK_COLS].itertuples(index=False,name=None)
        for i,(out,arr,emit) in enumerate(pool.map(block_counts,jobs,chunksize=8)):
            counts[i],arrivals[i],emitted[i] = out,arr,emit
            if (i+1)%512==0:
                print(f"Pilot {pilot} raw records {i+1}/{N}", flush=True)
    counts,arrivals,emitted = [a.reshape(-1,SIZE) for a in (counts,arrivals,emitted)]
    index = pd.MultiIndex.from_product([range(1,N+1),DURATIONS,list("AB"),CONDITIONS,["late"]],names=KEYS)
    original = pd.read_csv(folder/"trials.csv", usecols=KEYS+["state_odor","target_spikes","mbon_spikes"])
    late = original.loc[original.test_window=="late"]
    assert index.equals(pd.MultiIndex.from_frame(late[KEYS]))
    state = np.where(late.condition=="donor_opposite",late.input_odor.map({"A":"B","B":"A"}),late.input_odor)
    np.testing.assert_array_equal(late.state_odor,state)
    np.testing.assert_array_equal(counts.sum(axis=1),late.target_spikes)
    np.testing.assert_array_equal(emitted.sum(axis=1),late.mbon_spikes)
    # The native trial tables differ in the ordering of condition and window. Use each
    # table's original row index when checking its legacy emission-count arrays.
    with np.load(folder/"responses.npz") as z:
        np.testing.assert_array_equal(z["target_indices"],target)
        np.testing.assert_array_equal(z["mbon_indices"],mb)
        suffix = "_counts" if pilot==34 else ""
        np.testing.assert_array_equal(z["target"+suffix][late.index],counts)
        np.testing.assert_array_equal(z["mbon"+suffix][late.index],emitted)
        if pilot==35:
            np.testing.assert_array_equal(arrivals.astype(np.int32)@matrix.astype(np.int32),z["signed_input"][late.index])
    frame = index.to_frame(index=False)
    frame.insert(0,"pilot",pilot)
    frame["state_odor"] = state
    return frame,counts,arrivals


def run(workers):
    protocol = read_json(OUT/"protocol.json")
    training = read_json(OUT/"training_lock.json")
    locked(OUT/"PLAN.md",protocol["plan"])
    locked(OUT/"protocol.json",training["protocol"])
    assert training["plan"]==protocol["plan"] and training["training_window"]=="late"
    assert protocol["test_pilots"]==[34,35] and protocol["blocks_per_pilot"]==N
    assert protocol["windows_steps"]==[[MID,RIGHT]] and protocol["source_delay_steps"]==DELAY and protocol["target_delay_steps"]==0
    locked(OUT/"donor_reader.npz",training["reader"])
    for name,checksum in protocol["source_files"].items():
        locked(RESULTS/name,checksum)
    p42_reader = P42/"target_reader.npz"
    locked(p42_reader,read_json(P42/"protocol.json")["target_reader"])
    source_reader = P37/"recovery_reader.npz"
    locked(source_reader,read_json(P37/"protocol.json")["projection"])
    mb,target,roots,cell_count = roster()
    with np.load(source_reader) as z, np.load(OUT/"donor_reader.npz") as donor:
        np.testing.assert_array_equal(z["target_indices"],target)
        np.testing.assert_array_equal(z["source_indices"],mb)
        np.testing.assert_array_equal(donor["target_indices"],target)
        np.testing.assert_array_equal(donor["target_root_ids"],roots)
        assert float(donor["intercept"]) == 0 and float(donor["tolerance"]) == TOL
        coef = donor["raw_coef"]
        direction, matrix = z["source_directions"][:,0],z["signed_weights"]
    p6 = RESULTS/"pilot_06"
    locked(p6/"cell_ids.csv",read_json(p6/"protocol.json")["ids_sha256"])
    groups = make_groups(pd.read_csv(p6/"cell_ids.csv"))
    odors = {o:np.isin(np.arange(cell_count),np.r_[groups[o+"_left"],groups[o+"_right"]]) for o in "AB"}
    assert not (odors["A"]&odors["B"]).any() and all(c.sum()==66 for c in odors.values())
    tables = []
    history = read_json(P36/"history"/"sources.json")
    for pilot,folder in ((34,P34),(35,P35)):
        locked(folder/"block_manifest.csv",history[f"pilot{pilot}"])
        table = pd.read_csv(folder/"block_manifest.csv")
        np.testing.assert_array_equal(table.block,np.arange(1,N+1))
        tables.append(table)
    independence = check_streams(tables)
    records = [extract(p,tab,mb,target,cell_count,odors,workers,matrix) for p,tab in zip((34,35),tables)]
    frame = pd.concat([r[0] for r in records],ignore_index=True)
    counts = np.concatenate([r[1] for r in records])
    arrivals = np.concatenate([r[2] for r in records])
    totals = arrivals.sum(axis=1)
    source_score = (arrivals@direction)/np.maximum(totals,1)
    assert np.all(totals>0) and np.isfinite(source_score).all()
    frame["source_score"] = source_score
    frame["source_call"] = LABELS[np.where(abs(source_score)>TOL,np.sign(source_score),0).astype(np.int8)+1]
    target_score,target_call = model_calls(counts,p42_reader,pd.read_csv(P34/"targets.csv"))
    frame["target_spikes_score"],frame["target_spikes_call"] = target_score,LABELS[target_call+1]
    donor_score = counts.astype(np.float64)@coef
    frame["donor_trained_score"] = donor_score
    frame["donor_trained_call"] = LABELS[np.where(abs(donor_score)>TOL,np.sign(donor_score),0).astype(np.int8)+1]
    frame["target_total"],frame["source_total"] = counts.sum(axis=1),totals
    trial_file = OUT/"trials.csv.gz"
    temp = OUT/"trials.tmp.gz"
    frame.to_csv(temp,index=False,compression={"method":"gzip","mtime":0})
    if trial_file.exists():
        locked(trial_file,sha(temp))
        temp.unlink()
    else:
        temp.replace(trial_file)
    feature_file = OUT/"test_counts.npz"
    arrays = dict(target_counts=counts,source_counts=arrivals,target_indices=target,target_root_ids=roots,source_indices=mb)
    if feature_file.exists():
        with np.load(feature_file) as prior:
            for k,v in arrays.items():
                np.testing.assert_array_equal(prior[k],v)
    else:
        save_npz(feature_file,arrays)
    freeze(OUT/"score_check.json",dict(plan=protocol["plan"],protocol=sha(OUT/"protocol.json"),
           training_lock=sha(OUT/"training_lock.json"),code=sha(Path(__file__)),decision_tolerance=TOL,rows=len(frame),
           trials=sha(trial_file),counts=sha(feature_file),target_reader=sha(p42_reader),source_reader=sha(source_reader),
           donor_reader=training["reader"],raw_archives_checked=8*N,native_target_and_source_presentations=12*N,
           source_arrival_window_steps=[MID-DELAY,RIGHT-DELAY],target_window_steps=[MID,RIGHT],independence=independence,
           original_late_target_and_mbon_emission_vectors_matched=len(frame),pilot35_signed_arrival_vectors_matched=18*N))
    print(f"Verified and scored {len(frame)} late-window observations", flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=6)
    run(cli.parse_args().workers)
