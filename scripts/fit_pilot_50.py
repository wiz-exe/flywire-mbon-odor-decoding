"""Calibrate individual-donor thresholds on frozen Pilot 48/49 scores in Pilot 38."""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_pilot_42 import GZIP, freeze, read_json, save_npz, sha
from analyze_pilot_44 import DURATIONS
from check_pilot_42 import digest_vectors
from fit_pilot_46 import TOL, TRAIN_BLOCKS
from fit_pilot_48 import KEYS, PAIRS, RESULTS
from run_pilot_39 import CONDITIONS, WINDOWS


OUT,P38,P39,P47,P48,P49 = (RESULTS/f"pilot_{p}" for p in (50,38,39,47,48,49))
READERS = ("chemical","source")


def training_states():
    physical = read_json(P47/"training_extraction.json")
    raw = read_json(P49/"training_raw_audit.json")
    previous = read_json(P48/"training_raw_audit.json")["38"]
    gate = read_json(P38/"raw_check.json")
    mixed = read_json(P39/"raw_check.json")
    assert physical["physical_donor_drives_verified"] == raw["blocks"] == previous["blocks"] == TRAIN_BLOCKS
    assert raw["exact_raw_arrivals_and_signed_inputs"] and previous["other_input_identical_across_all_three_states"]
    assert gate["arrival_archive"] == sha(P38/"arrival_counts.npz") and mixed["inputs"] == sha(P39/"signed_inputs.npz")
    assert gate["protocol"]==sha(P38/"protocol.json") and mixed["protocol"]==sha(P39/"protocol.json")
    model = read_json(P38/"protocol.json")
    assert model["materialization"]==783 and model["delay_steps"]==18 and model["windows_steps"][1]==[5000,6250]
    columns = [*KEYS,"state_odor"]
    old = pd.read_csv(P38/"trials.csv.gz",usecols=columns)
    table = pd.read_csv(P39/"trials.csv.gz",usecols=columns)
    order = pd.MultiIndex.from_product([range(1,TRAIN_BLOCKS+1),DURATIONS,list("AB"),CONDITIONS,WINDOWS],names=KEYS)
    assert pd.MultiIndex.from_frame(table[KEYS]).equals(order) and table[columns].equals(old[columns])
    donor = table.loc[(table.test_window=="late") & table.condition.isin(("donor_same","donor_opposite"))].copy()
    assert len(donor)==TRAIN_BLOCKS*12 and donor.groupby(["input_odor","duration_ms","state_odor"]).size().eq(TRAIN_BLOCKS).all()
    np.testing.assert_array_equal(donor.state_odor,np.where(donor.condition=="donor_same",donor.input_odor,
                                                           donor.input_odor.map({"A":"B","B":"A"})))
    assert physical["index"]==sha(P47/"training_pairs_index.csv.gz")
    index = pd.read_csv(P47/"training_pairs_index.csv.gz")
    a,b = (donor.loc[donor.state_odor==label] for label in "AB")
    for label,state in (("A",a),("B",b)):
        assert state[PAIRS].reset_index(drop=True).equals(index[PAIRS])
        np.testing.assert_array_equal(state.index,index[f"donor_{label}_trial_row"])
    donor["archive_row"] = donor.index

    roster = pd.read_csv(P38/"targets.csv")
    with np.load(P39/"signed_inputs.npz") as z,np.load(P48/"input_reader.npz") as r:
        np.testing.assert_array_equal(z["target_indices"],roster.model_index)
        np.testing.assert_array_equal(r["target_indices"],roster.model_index)
        np.testing.assert_array_equal(r["target_root_ids"],roster.root_id)
        assert r["intercept"].item()==0 and r["tolerance"].item()==TOL and r["mV_per_unit"]==z["mV_per_unit"]
        full = z["all_signed"]
        isolated = z["mbon_signed"]
        assert full.shape==isolated.shape==(len(table),len(roster)) and np.issubdtype(full.dtype,np.signedinteger)
        delta = full[a.index].astype(np.int64)-full[b.index]
        np.testing.assert_array_equal(delta,isolated[a.index].astype(np.int64)-isolated[b.index])
        assert digest_vectors(delta)==previous["chemical_delta"]==raw["signed_delta"]
        # Full individual-state scores include the common recipient's non-MBON synaptic input.
        donor["chemical_score"] = full[donor.index]@r["raw_coef"]

    mb = pd.read_csv(P38/"mbons.csv")
    with np.load(P38/"arrival_counts.npz") as z,np.load(P49/"source_reader.npz") as r:
        np.testing.assert_array_equal(z["source_indices"],mb.model_index)
        np.testing.assert_array_equal(r["source_indices"],mb.model_index)
        np.testing.assert_array_equal(r["source_root_ids"],mb.root_id)
        assert r["intercept"].item()==0 and r["tolerance"].item()==TOL
        counts = z["counts"]
        assert counts.shape==(len(table),len(mb)) and np.issubdtype(counts.dtype,np.integer) and (counts>=0).all()
        for label,state in (("A",a),("B",b)):
            assert digest_vectors(counts[state.index])==raw["source_"+label]==previous["source_"+label]
        donor["source_score"] = counts[donor.index]@r["raw_coef"]
    return donor.reset_index(drop=True)


def boundary(sorted_scores, thresholds, upper):
    """Vectorized binary search using the exact signed subtraction used for final calls."""
    left = np.zeros(len(thresholds),dtype=np.int64)
    right = np.full(len(thresholds),len(sorted_scores),dtype=np.int64)
    while np.any(left<right):
        middle = (left+right)//2
        gap = sorted_scores[np.minimum(middle,len(sorted_scores)-1)]-thresholds
        before = gap<=TOL if upper else gap < -TOL
        active = left<right
        left = np.where(active & before,middle+1,left)
        right = np.where(active & ~before,middle,right)
    return left


def calibrate(scores, donor_a):
    assert np.isfinite(scores).all()
    unique = np.unique(scores)
    assert len(unique)>1
    thresholds = (unique[:-1]+unique[1:])/2
    median = float(np.median(scores))
    distance = abs(thresholds-median)
    counts = {}
    for label,mask in (("A",donor_a),("B",~donor_a)):
        sorted_scores = np.sort(scores[mask])
        low,high = (boundary(sorted_scores,thresholds,upper) for upper in (False,True))
        counts["correct_"+label] = len(sorted_scores)-high if label=="A" else low
        counts["tied_"+label] = high-low
    n_a,n_b = int(donor_a.sum()),int((~donor_a).sum())
    assert n_a==n_b
    # Equal physical class sizes allow exact comparison of all candidate balanced scores in half credits.
    doubled = 2*(counts["correct_A"]+counts["correct_B"])+counts["tied_A"]+counts["tied_B"]
    balanced = doubled/(2*len(scores))
    winner = int(np.lexsort((thresholds,distance,-doubled))[0])
    candidates = pd.DataFrame(dict(score_below=unique[:-1],score_above=unique[1:],threshold=thresholds,**counts,
                                   balanced=balanced,median_distance=distance,selected=np.arange(len(thresholds))==winner))
    threshold = float(thresholds[winner])
    gap = scores-threshold
    call = np.select([gap>TOL,gap < -TOL],["A","B"],"tie")
    correct = (call==np.where(donor_a,"A","B")).astype(float)+.5*(call=="tie")
    for label,mask in (("A",donor_a),("B",~donor_a)):
        assert (call[mask]==label).sum()==counts["correct_"+label][winner]
        assert (call[mask]=="tie").sum()==counts["tied_"+label][winner]
    assert correct.mean()==balanced[winner]
    summary = dict(threshold=threshold,pooled_score_median=median,samples=len(scores),physical_A=n_a,physical_B=n_b,
                   distinct_scores=len(unique),candidates=len(thresholds),maximizers=int((doubled==doubled.max()).sum()),
                   correct_A=int(counts["correct_A"][winner]),correct_B=int(counts["correct_B"][winner]),
                   tied_A=int(counts["tied_A"][winner]),tied_B=int(counts["tied_B"][winner]),
                   recognition_A=correct[donor_a].mean(),recognition_B=correct[~donor_a].mean(),balanced=balanced[winner])
    return candidates,summary,call,correct


def fit():
    spec = read_json(OUT/"protocol.json")
    assert spec["plan"]==sha(OUT/"PLAN.md") and spec["difference_tolerance"]==spec["threshold_tolerance"]==TOL
    assert spec["training_blocks"]==TRAIN_BLOCKS and spec["training_presentations"]==12*TRAIN_BLOCKS
    source_files = {name:digest for name,digest in spec["source_files"].items()
                    if name.startswith(("pilot_38/","pilot_39/","pilot_47/training_","pilot_48/","pilot_49/"))}
    assert all(sha(RESULTS/name)==digest for name,digest in source_files.items())
    old_chem,old_source = (read_json(p/"training_lock.json")["reader"] for p in (P48,P49))
    assert old_chem==sha(P48/"input_reader.npz") and old_source==sha(P49/"source_reader.npz")
    marker = OUT/"training_lock.json"
    if marker.exists():
        lock = read_json(marker)
        assert lock["thresholds"]==sha(OUT/"thresholds.npz") and lock["protocol"]==sha(OUT/"protocol.json")
        assert lock["fit_code"]==sha(Path(__file__)) and (old_chem,old_source)==(lock["chemical_reader"],lock["source_reader"])
        assert all(sha(OUT/file)==digest for file,digest in lock["training_files"].items())
        return
    assert not (OUT/"score_check.json").exists() and not (OUT/"trials.csv.gz").exists()
    data = training_states()
    donor_a = (data.state_odor=="A").to_numpy()
    selections,rows,thresholds = [],[],{}
    for reader in READERS:
        candidates,summary,call,credit = calibrate(data[reader+"_score"].to_numpy(),donor_a)
        candidates.insert(0,"reader",reader)
        selections.append(candidates)
        rows.append(dict(reader=reader,**summary))
        thresholds[reader+"_threshold"] = summary["threshold"]
        data[reader+"_call"],data[reader+"_credit"] = call,credit
    save_npz(OUT/"thresholds.npz",dict(**thresholds,tolerance=TOL))
    pd.concat(selections,ignore_index=True).to_csv(OUT/"threshold_candidates.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(rows).to_csv(OUT/"training_summary.csv",index=False)
    data.to_csv(OUT/"training_states.csv.gz",index=False,compression=GZIP)
    files = ("threshold_candidates.csv.gz","training_summary.csv","training_states.csv.gz")
    freeze(marker,dict(protocol=sha(OUT/"protocol.json"),plan=spec["plan"],fit_code=sha(Path(__file__)),
           thresholds=sha(OUT/"thresholds.npz"),chemical_reader=old_chem,source_reader=old_source,
           training_files={name:sha(OUT/name) for name in files},source_files=source_files,
           training_blocks=TRAIN_BLOCKS,training_pairs=len(data)//2,training_states=len(data),
           physical_donor_map=sha(P47/"training_pairs_index.csv.gz"),physical_donor_audit=sha(P47/"training_extraction.json"),
           window_ms=[500,625],tolerance=TOL,score_orientation="higher score indicates donor A",
           train_input="full individual signed chemical inputs and raw MBON arrival counts",
           candidate_rule="all midpoints of consecutive distinct training scores",
           tie_break="nearest pooled training-score median, then smaller threshold"))
    print(pd.DataFrame(rows)[["reader","threshold","samples","candidates","maximizers","balanced"]].to_string(index=False),flush=True)


if __name__=="__main__":
    fit()
