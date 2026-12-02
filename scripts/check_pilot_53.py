"""Audit donor classification from absolute emitted target spikes and its two controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import check_pilot_43 as release
import check_pilot_50 as native
from check_pilot_42 import digest_vectors,read,sha
from check_pilot_51 import classcode,pooled_fits


RESULTS=Path(__file__).resolve().parents[1]/"results"
P38,P44,P46,P50,P51,OUT=(RESULTS/f"pilot_{i}" for i in (38,44,46,50,51,53))
PILOTS=(34,35)
N, TRAIN, BOOT, TOL=1536,6144,2027011303,1e-10
READERS=("spike","chemical","source")
KEY=["block","duration_ms","input_odor","condition","test_window"]
PHYS=["block","duration_ms","input_odor","state_odor"]
STRATA=[("all","all")]+[(str(d),o) for d in (125,250,375) for o in "AB"]


def save(name,record):
    path=OUT/name
    if path.exists():
        assert read(path)==record,name
        return
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


def select_physical(frame,n,late_only):
    windows=("late",) if late_only else ("early","late")
    expected=pd.MultiIndex.from_product([range(1,n+1),(125,250,375),list("AB"),
        ("recipient_own","donor_same","donor_opposite"),windows],names=KEY)
    assert expected.equals(pd.MultiIndex.from_frame(frame[KEY]))
    labels=np.where(frame.condition=="donor_opposite",frame.input_odor.map({"A":"B","B":"A"}),frame.input_odor)
    assert np.array_equal(labels,frame.state_odor)
    selected=frame[(frame.test_window=="late")&(frame.condition!="recipient_own")].sort_values(PHYS)
    order=pd.MultiIndex.from_product([range(1,n+1),(125,250,375),list("AB"),list("AB")],names=PHYS)
    assert order.equals(pd.MultiIndex.from_frame(selected[PHYS]))
    return selected


def emitted_counts(manifest_row,pilot):
    raw=RESULTS/f"pilot_{pilot}/transfer/block_{manifest_row.block:03}.npz"
    assert sha(raw)==manifest_row.transfer_sha
    rows=[]
    with np.load(raw) as rec:
        assert str(rec["recipient_sha"])==manifest_row.recipient_sha and str(rec["donor_sha"])==manifest_row.donor_sha
        for duration in (125,250,375):
            for receiver in "AB":
                for donor in "AB":
                    packed=rec[f"target_{duration}_{receiver}_{donor}"]
                    assert np.all(np.diff(packed.astype(np.int64))>0)
                    # Packed keys have time as major index (0.1 ms since 375 ms).
                    # Select emitted spikes before taking remainders to identify targets.
                    lo,hi=np.searchsorted(packed,[1250*96,2500*96])
                    rows.append(np.bincount(packed[lo:hi]%96,minlength=96))
    return np.array(rows)


def training_data():
    frame=pd.read_csv(P38/"trials.csv.gz",usecols=KEY+["state_odor"])
    legacy=pd.read_csv(P44/"trials.csv.gz",usecols=KEY+["state_odor"])
    assert frame.equals(legacy[frame.columns])
    state=select_physical(frame,TRAIN,False)
    raw=read(P44/"raw_audit.json")
    manifest=pd.read_csv(P38/"block_manifest.csv")
    assert raw["pilot38_manifest"]==sha(P38/"block_manifest.csv")
    roster=pd.read_csv(P38/"targets.csv")
    with np.load(P44/"target_counts.npz") as z:
        spikes=z["target_counts"]
        assert spikes.shape==(36*TRAIN,96) and digest_vectors(spikes)==raw["target_counts_sha"]
        assert np.array_equal(z["target_indices"],roster.model_index) and np.array_equal(z["target_root_ids"],roster.root_id)
    x=spikes[state.index]
    assert np.all(x>=0) and np.issubdtype(x.dtype,np.integer)
    for row in manifest.iloc[::96].itertuples(index=False):
        assert np.array_equal(x[(row.block-1)*12:row.block*12],emitted_counts(row,38))
    return state,x


def test_data():
    labels=pd.read_csv(P46/"trials.csv.gz",usecols=["pilot",*KEY,"state_odor"])
    legacy=read(P46/"test_raw_audit.json")
    with np.load(P46/"test_counts.npz") as z:
        target,arrivals=z["target_counts"],z["source_counts"]
        assert digest_vectors(target)==legacy["target_counts_sha"] and digest_vectors(arrivals)==legacy["source_counts_sha"]
        assert np.array_equal(z["target_indices"],pd.read_csv(P38/"targets.csv").model_index)
        assert np.array_equal(z["target_root_ids"],pd.read_csv(P38/"targets.csv").root_id)
        assert np.array_equal(z["source_indices"],pd.read_csv(P38/"mbons.csv").model_index)
    checked=read(P50/"test_raw_audit.json")
    with np.load(P50/"test_features.npz") as z:
        chemical,source,only=z["all_signed"],z["source_counts"],z["mbon_signed"]
        assert digest_vectors(chemical)==checked["chemical_sha"] and digest_vectors(source)==checked["source_sha"]
        assert digest_vectors(only)==checked["mbon_signed_sha"]
        for axis,file in (("source","mbons"),("target","targets")):
            roster=pd.read_csv(P38/f"{file}.csv")
            assert np.array_equal(z[axis+"_indices"],roster.model_index) and np.array_equal(z[axis+"_root_ids"],roster.root_id)
    old=pd.read_csv(P50/"presentations.csv.gz",usecols=["pilot",*KEY,"state_odor","pilot46_row"])
    release.P40=P38
    network=release.anatomy()
    native.setup(network)
    streams=set()
    for pilot in (38,40,41,36):
        manifest=pd.read_csv(RESULTS/f"pilot_{pilot}/block_manifest.csv")
        drives=set(manifest.recipient_drive_sha)|set(manifest.donor_drive_sha)
        assert len(drives)==2*len(manifest) and drives.isdisjoint(streams)
        streams.update(drives)
    joined=[]
    for j,pilot in enumerate(PILOTS):
        folder=RESULTS/f"pilot_{pilot}"
        states=select_physical(labels[labels.pilot==pilot],N,True)
        historical=pd.read_csv(folder/"trials.csv",usecols=KEY+["state_odor"])
        # Pilot 34 nests condition within window; late condition order is
        # identical in both acquisition cohorts once the time window is keyed.
        historical=select_physical(historical[historical.test_window=="late"],N,True)
        assert states[KEY+["state_odor"]].reset_index(drop=True).equals(historical[KEY+["state_odor"]].reset_index(drop=True))
        submitted=old[old.pilot==pilot]
        assert states.index.tolist()==submitted.pilot46_row.to_list()
        assert np.array_equal(source[submitted.index],arrivals[states.index])
        manifest=pd.read_csv(folder/"block_manifest.csv")
        drives=set(manifest.recipient_drive_sha)|set(manifest.donor_drive_sha)
        assert len(drives)==2*N and drives.isdisjoint(streams)
        streams.update(drives)
        for row in manifest.iloc[::48].itertuples(index=False):
            local=slice((row.block-1)*12,row.block*12)
            rows=states.index[local]
            assert np.array_equal(target[rows],emitted_counts(row,pilot))
            raw=native.native_block((pilot,row.block,row.recipient_sha,row.transfer_sha,row.donor_sha))
            idx=submitted.index[local]
            for original,recounted in zip((chemical[idx],source[idx],only[idx]),raw):
                assert np.array_equal(original,recounted)
        joined.append(states)
    states=pd.concat(joined)
    x=target[states.index]
    assert np.array_equal(chemical[::2]-only[::2],chemical[1::2]-only[1::2])
    assert np.array_equal(source@network[-1],only)
    submitted=pd.read_csv(OUT/"presentations.csv.gz")
    assert np.array_equal(submitted.input_row,states.index)
    assert submitted[states.columns].equals(states.reset_index(drop=True))
    with np.load(OUT/"test_features.npz") as z:
        for k in ["pilot",*PHYS]:
            assert np.array_equal(z[k],submitted[k])
        assert np.array_equal(z["input_row"],states.index) and np.array_equal(z["pilot50_row"],old.index)
        for key,v in (("all_signed",chemical),("source_counts",source),("target_counts",x)):
            assert np.array_equal(z[key],v)
        for axis,name in (("source","mbons"),("target","targets")):
            r=pd.read_csv(P38/f"{name}.csv")
            assert np.array_equal(z[axis+"_indices"],r.model_index) and np.array_equal(z[axis+"_root_ids"],r.root_id)
    tested=[]
    for directory,features in ((OUT,x),(P51,chemical)):
        model=directory/"logistic_reader.npz"
        assert sha(model)==read(directory/"fit_audit.json")["reader"]==read(directory/"training_lock.json")["reader"]
        with np.load(model) as z:
            assert np.array_equal(z["target_root_ids"],pd.read_csv(P38/"targets.csv").root_id)
            assert np.array_equal(z["target_indices"],pd.read_csv(P38/"targets.csv").model_index)
            assert z["tolerance"]==TOL and np.array_equal(z["raw_coef"],z["coef"]/z["scale"])
            score=features@z["raw_coef"]+z["raw_intercept"]
            smooth=(features-z["center"])/z["scale"]@z["coef"]+z["intercept"]
            np.testing.assert_allclose(score,smooth,rtol=2e-12,atol=2e-12)
            assert np.array_equal(classcode(score),classcode(smooth))
        tested.append((score,0.))
    assert sha(P50/"thresholds.npz")==read(P50/"threshold_audit.json")["thresholds"]
    with np.load(P50/"thresholds.npz") as z:
        tested.append((source@native.coefs()[1],float(z["source_threshold"])))
    sign=np.where(states.state_odor=="A",1,-1)
    predictions=[]
    for name,(score,threshold) in zip(READERS,tested):
        pred=classcode(score-threshold)
        assert np.array_equal(pred,submitted[name+"_call"].map({"A":1,"B":-1,"tie":0}))
        np.testing.assert_allclose(submitted[name+"_score"],score,rtol=2e-12,atol=2e-12)
        assert np.array_equal(1+pred*sign,2*submitted[name+"_hit"])
        predictions.append(pred.reshape(2,N,6,2))
    save("test_raw_audit.json",dict(test_blocks=2*N,test_states=24*N,prior_full_target_audit=sha(P46/"test_raw_audit.json"),
         prior_full_chemical_and_source_audit=sha(P50/"test_raw_audit.json"),raw_spot_blocks_per_test_pilot=32,
         raw_spot_states_per_modality=768,all_three_feature_archives_match=True,
         drive_overlap_training_and_earlier_tests=0,test_target_sha=digest_vectors(x),test_chemical_sha=digest_vectors(chemical),
         test_source_sha=digest_vectors(source),training_lock=sha(OUT/"training_lock.json")))
    return predictions


def training():
    spec = read(OUT/"protocol.json")
    assert sha(OUT/"PLAN.md") == spec["plan"]
    states, x = training_data()
    labels = states.state_odor.eq("A").to_numpy(dtype=int)
    groups = pd.read_csv(P51/"training_folds.csv")
    assert sha(OUT/"training_folds.csv")==sha(P51/"training_folds.csv")
    assert groups.block.tolist() == list(range(1, TRAIN+1))
    donor_drives = ["recipient_drive_sha", "donor_drive_sha"]
    assert pd.read_csv(P38/"block_manifest.csv")[donor_drives].equals(groups[donor_drives])
    assert np.bincount(groups.fold).tolist() == [1024]*6
    folds = groups.fold.to_numpy()[states.block.to_numpy()-1]
    with np.load(OUT/"training_features.npz") as features:
        archive_rows = features["archive_row"]
        loc = states.index.get_indexer(archive_rows)
        assert sorted(loc) == list(range(len(x)))
        assert np.array_equal(x[loc], features["target_counts"])
        assert np.array_equal(labels[loc], features["donor_A"])
        for key in ("block","duration_ms","input_odor","condition"):
            assert np.array_equal(states.iloc[loc][key], features[key])
        assert np.array_equal(folds[loc], features["fold"])
        roster = pd.read_csv(P38/"targets.csv")
        assert np.array_equal(roster.root_id, features["target_root_ids"])
        assert np.array_equal(roster.model_index, features["target_indices"])
    with np.load(OUT/"training_scores.npz") as cache:
        grid = cache["penalties"]
        assert np.array_equal(np.sort(grid), np.sort(spec["penalties"]))
        assert np.array_equal(cache["fold"], folds[loc])
        oof = cache["oof_logits"][np.argsort(loc)]
        centers, scales = cache["fold_centers"], cache["fold_scales"]
        stored = cache["fold_coef_and_intercept"]
    assert oof.shape == (TRAIN*12, 7)
    independent = np.empty_like(oof)
    grad, iterations = 0., 0
    for k in range(6):
        test = folds == k
        assert np.count_nonzero(test) == 12288
        mean, scale, fits = pooled_fits(x[~test], labels[~test], x[test], grid)
        np.testing.assert_allclose(centers[k], mean, rtol=3e-14, atol=5e-13)
        np.testing.assert_allclose(scales[k], scale, rtol=3e-13, atol=1e-12)
        np.testing.assert_allclose(np.stack([f[1] for f in fits]), np.roll(stored[k],1,axis=1), rtol=1e-7, atol=1e-9)
        independent[test] = np.column_stack([f[0] for f in fits])
        grad = max(grad, max(f[2] for f in fits))
        iterations = max(iterations, max(f[3] for f in fits))
    discrepancy = float(np.max(abs(independent-oof)))
    np.testing.assert_allclose(independent, oof, atol=1e-8, rtol=1e-7)
    cls = classcode(independent)
    assert np.array_equal(cls, classcode(oof))
    credit = 1 + cls * (2*labels[:, None] - 1)
    correct = credit.sum(axis=0)
    best = float(grid[correct == correct.max()].max())
    cv = pd.read_csv(OUT/"training_cv.csv").set_index("penalty").loc[grid]
    bcol = "balanced" if "balanced" in cv else "balanced_accuracy"
    np.testing.assert_allclose(cv[bcol], correct/(2.*len(x)), rtol=0, atol=5e-15)
    assert grid[cv.chosen].tolist() == [best]
    for s,label in (("A",1),("B",0)):
        in_class=labels==label
        assert np.array_equal(cv["correct_"+s],(credit[in_class]==2).sum(axis=0))
        assert np.array_equal(cv["tied_"+s],(credit[in_class]==1).sum(axis=0))
    mean, scale, fits = pooled_fits(x, labels, x, [best])
    model = OUT/"logistic_reader.npz"
    with np.load(model) as fit:
        assert float(fit["penalty"]) == best
        assert np.array_equal(fit["target_root_ids"], roster.root_id)
        assert np.array_equal(fit["target_indices"], roster.model_index)
        np.testing.assert_allclose(fit["center"], mean, rtol=3e-14, atol=5e-13)
        np.testing.assert_allclose(fit["scale"], scale, rtol=3e-13, atol=1e-12)
        coef = np.r_[fit["intercept"], fit["coef"]]
        np.testing.assert_allclose(coef, fits[0][1], rtol=1e-7, atol=1e-9)
        pred = x @ fit["raw_coef"] + fit["raw_intercept"]
        np.testing.assert_allclose(pred, fits[0][0], atol=1e-8, rtol=1e-7)
        assert np.array_equal(classcode(pred), classcode(fits[0][0]))
        assert fit["tolerance"] == TOL
    lock = read(OUT/"training_lock.json")
    assert lock["reader"] == sha(model) and lock["protocol"] == sha(OUT/"protocol.json")
    assert all(sha(OUT/name) == digest for name, digest in lock["training_files"].items())
    save("fit_audit.json", dict(training_states=len(x), independent_fits=43, held_out_logits_checked=int(oof.size),
         block_folds=6, groups_separate=True, absolute_target_emissions=True, raw_spot_training_blocks=64, raw_spot_training_states=768, all_held_out_calls_exact=True,
         max_abs_oof_logit_error=discrepancy, max_independent_gradient=max(grad, fits[0][2]),
         max_majorization_iterations=max(iterations,fits[0][3]), penalty=best,
         training_balanced=float(correct.max()/(2*len(x))), raw_source=sha(P44/"raw_audit.json"),
         reader=sha(model), lock=sha(OUT/"training_lock.json")))


def test_intervals(calls):
    metrics = {}
    for r, c in zip(READERS, calls):
        dual = 1 + c*np.array([1,-1])
        # Integer quarters for aggregate and class metrics.
        metrics[r+"_recall_A"] = 2*dual[...,0]
        metrics[r+"_recall_B"] = 2*dual[...,1]
        metrics[r+"_ba"] = dual.sum(axis=-1)
    for r in READERS[1:]:
        metrics["spike_minus_"+r+"_ba"] = metrics["spike_ba"] - metrics[r+"_ba"]
    values = np.stack(list(metrics.values()),axis=-1)
    rates = pd.read_csv(OUT/"test_rates.csv",dtype={"cohort":str,"duration_ms":str}).set_index(
        ["cohort","duration_ms","input_odor","metric"])
    conf = pd.read_csv(OUT/"confusion.csv",dtype={"cohort":str,"duration_ms":str}).set_index(
        ["cohort","duration_ms","input_odor","reader","state_odor"])
    blocks = pd.read_csv(OUT/"block_metrics.csv.gz").set_index(["pilot","block"])
    assert blocks.index.equals(pd.MultiIndex.from_product([PILOTS,range(1,N+1)],names=blocks.index.names))
    np.testing.assert_allclose(blocks[list(metrics)],(values.mean(axis=2)/4).reshape(2*N,-1),rtol=0,atol=1e-14)

    def mix(count):
        pilots = count/(4*N)
        cohorts = np.concatenate([pilots,pilots.mean(axis=-3,keepdims=True)],axis=-3)
        return np.concatenate([cohorts.mean(axis=-2,keepdims=True),cohorts],axis=-2)

    points = mix(values.sum(axis=1))
    rng = np.random.default_rng(BOOT)
    draws = []
    for _ in range(500):
        ids = rng.integers(N,size=(20,2,N))
        totals = np.stack([values[k][ids[:,k]].sum(axis=1) for k in (0,1)],axis=1)
        draws.append(mix(totals))
    limits = np.quantile(np.concatenate(draws), [.025,.975],axis=0)
    for i, cohort in enumerate(("34","35","all")):
        choose = slice(i,i+1) if i<2 else slice(None)
        for j, (d,o) in enumerate(STRATA):
            pairs = (1 if i<2 else 2)*N*(6 if j==0 else 1)
            for k,name in enumerate(metrics):
                row = rates.loc[cohort,d,o,name]
                assert row.eligible == pairs*(2 if name.endswith("_ba") else 1)
                assert row.coverage == .95 and row.valid_bootstrap_draws == 10000
                np.testing.assert_allclose([row.estimate,row.lo,row.hi],
                    [points[i,j,k],*limits[:,i,j,k]],rtol=0,atol=2e-13)
            for r, c in zip(READERS,calls):
                bypilot = c[choose]
                for state, true in enumerate(("A","B")):
                    v = bypilot[...,state] if j==0 else bypilot[:,:,j-1,state]
                    row = conf.loc[cohort,d,o,r,true]
                    a,b,t = (int((v==pred).sum()) for pred in (1,-1,0))
                    assert [row.call_A,row.call_B,row.call_tie,row.eligible]==[a,b,t,pairs]
                    assert row.weighted_correct == (a if state==0 else b) + t/2
    assert len(rates)==231 and len(conf)==126
    p = rates.loc["all","all","all","spike_ba"]
    primary = pd.read_csv(OUT/"primary_result.csv")
    assert len(primary)==1 and primary.metric.item()=="spike_ba" and primary.cohort.item()=="all"
    assert (primary[["estimate","lo","hi"]].iloc[0]==p[["estimate","lo","hi"]]).all()
    passed = bool(p.lo>.5)
    assert primary.lower_above_chance.item() == read(OUT/"decision.json")["lower_above_chance"] == passed
    return len(rates),len(conf),passed


def test():
    protocol = read(OUT/"protocol.json")
    assert protocol["bootstrap_draws"]==10000 and protocol["bootstrap_seed"]==BOOT
    assert all(sha(RESULTS/name)==digest for name,digest in protocol["source_files"].items())
    assert read(OUT/"fit_audit.json")["reader"]==sha(OUT/"logistic_reader.npz")
    calls = test_data()
    intervals,confusion,passed = test_intervals(calls)
    save("verification.json", dict(single_presentations=24*N,matched_pairs=12*N,readers=3,
         exact_class_calls=72*N,paired_intervals=intervals,class_confusion_rows=confusion,
         independent_logistic_gradient_and_predictions=sha(OUT/"fit_audit.json"),
         verified_target_chemical_and_source_data=sha(OUT/"test_raw_audit.json"),primary_lower_above_chance=passed,
         all_frozen_legacy_thresholds_match=True,decision=sha(OUT/"decision.json"),auditor=sha(Path(__file__))))
    print("All absolute inputs, 110592 classifications, 126 confusion rows and 231 clustered intervals verified.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["training","test"])
    stage=parser.parse_args().stage
    training() if stage=="training" else test()
