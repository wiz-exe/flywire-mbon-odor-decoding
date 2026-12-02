"""Independent audit of physical-donor classification from absolute signed inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit

import check_pilot_43 as release
import check_pilot_50 as native
from check_pilot_42 import digest_vectors, read, sha
from check_pilot_48 import physical_indices


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "pilot_51"
PILOTS = (40, 41)
N, TRAIN = 1536, 6144
TOL, BOOT = 1e-10, 2027011103
READERS = ("logistic", "chemical", "source")
KEY = ["block", "duration_ms", "input_odor", "condition", "test_window"]
PHYS = ["block", "duration_ms", "input_odor", "state_odor"]
STRATA = [("all", "all")] + [(str(d), o) for d in (125, 250, 375) for o in "AB"]


def base(i):
    return RESULTS / f"pilot_{i}"


def save(name, record):
    path = OUT / name
    if path.exists():
        assert read(path) == record, name
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def archive(pilot):
    folder = base(pilot)
    n = TRAIN if pilot == 38 else N
    df = pd.read_csv(folder / "trials.csv.gz", usecols=KEY + ["state_odor"])
    order = pd.MultiIndex.from_product([range(1, n + 1), (125, 250, 375), list("AB"),
                ("recipient_own", "donor_same", "donor_opposite"), ("early", "late")], names=KEY)
    assert order.equals(pd.MultiIndex.from_frame(df[KEY]))
    assert np.array_equal(df.state_odor, np.where(df.condition == "donor_opposite",
                          df.input_odor.map({"A": "B", "B": "A"}), df.input_odor))
    chemfile = (base(39) if pilot == 38 else folder) / "signed_inputs.npz"
    with np.load(chemfile) as z:
        x, mb = z["all_signed"], z["mbon_signed"]
        assert np.array_equal(z["target_indices"], pd.read_csv(base(38)/"targets.csv").model_index)
        if pilot == 38:
            with np.load(folder/"arrival_counts.npz") as source:
                s, src = source["counts"], source["source_indices"]
        else:
            s, src = z["aligned"], z["source_indices"]
    assert np.array_equal(src, pd.read_csv(base(38)/"mbons.csv").model_index)
    for roster in ("targets", "mbons"):
        ids = ["model_index", "root_id"]
        assert pd.read_csv(folder/f"{roster}.csv")[ids].equals(pd.read_csv(base(38)/f"{roster}.csv")[ids])
    fullsha, sourcesha = digest_vectors(x), digest_vectors(s)
    manifest = folder / "block_manifest.csv"
    if pilot == 38:
        raw = read(base(44)/"raw_audit.json")
        assert (fullsha, sourcesha, sha(manifest)) == (raw["all_chemical_sha"], raw["source_arrivals_sha"], raw["pilot38_manifest"])
    elif pilot == 40:
        raw = read(base(43)/"raw_audit.json")
        assert (fullsha, sourcesha, sha(manifest)) == (raw["all_input_sha"], raw["source_arrivals_sha"], raw["manifest"])
    else:
        # P41 independently checked each native non-MBON background, each MBON
        # contribution and the combined archive. P42 recounted its source arrivals.
        raw = read(folder/"raw_check.json")
        assert (sha(chemfile), sha(manifest)) == (raw["inputs"], raw["manifest"])
        assert read(folder/"verification.json")["signed_arrival_vectors_checked"] == 36*n
        assert sourcesha == read(base(42)/"test_raw_audit.json")["source_counts_sha"]
    ia, ib = physical_indices(n)
    assert df.state_odor.iloc[ia].eq("A").all() and df.state_odor.iloc[ib].eq("B").all()
    idx = np.column_stack([ia, ib]).ravel()
    assert not df.condition.iloc[idx].eq("recipient_own").any()
    phys = df.iloc[idx]
    expected = pd.MultiIndex.from_product([range(1, n + 1), (125, 250, 375), list("AB"), list("AB")], names=PHYS)
    assert expected.equals(pd.MultiIndex.from_frame(phys[PHYS]))
    x, s, mb = x[idx], s[idx], mb[idx]
    assert np.array_equal(x[::2]-mb[::2], x[1::2]-mb[1::2])
    return phys, x, s, mb


def classcode(margin):
    return np.where(margin > TOL, 1, np.where(margin < -TOL, -1, 0))


def pooled_fits(training, donor, validation, grid):
    # The logistic Hessian is bounded above by the zero-logit curvature.
    # Reuse a Cholesky factor of that convex majorizer instead of recomputing
    # the exact Hessian as in the production optimizer.
    mean = training.mean(axis=0)
    scale = training.std(axis=0)
    scale[scale == 0] = 1
    z = np.column_stack([np.ones(len(donor)), (training - mean) / scale])
    valid = np.column_stack([np.ones(len(validation)), (validation - mean) / scale])
    assert int(donor.sum())*2 == len(donor)
    gram = z.T @ z / (4*len(z))
    y = donor.astype(float)
    solutions = []
    for penalty in grid:
        ridge = np.r_[0., np.repeat(penalty, z.shape[1] - 1)]
        factor = cho_factor(gram + np.diag(ridge))
        coef = np.zeros(z.shape[1])
        for iteration in range(200):
            fitted = z @ coef
            gradient = z.T @ (expit(fitted) - y) / len(y) + ridge * coef
            step = cho_solve(factor, gradient)
            coef -= step
            if np.abs(step).max() < 2e-13:
                break
        else:
            raise ArithmeticError("Logistic majorization failed to converge")
        err = float(np.abs(z.T@(expit(z@coef)-y)/len(y) + ridge*coef).max())
        assert err < 5e-13
        solutions.append((valid @ coef, coef, err, iteration + 1))
    return mean, scale, solutions


def training():
    spec = read(OUT/"protocol.json")
    assert sha(OUT/"PLAN.md") == spec["plan"]
    states, x, _, _ = archive(38)
    labels = states.state_odor.eq("A").to_numpy(dtype=int)
    groups = pd.read_csv(base(48)/"training_folds.csv")
    assert groups.block.tolist() == list(range(1, TRAIN+1))
    donor_drives = ["recipient_drive_sha", "donor_drive_sha"]
    assert pd.read_csv(base(38)/"block_manifest.csv")[donor_drives].equals(groups[donor_drives])
    assert np.bincount(groups.fold).tolist() == [1024]*6
    folds = groups.fold.to_numpy()[states.block.to_numpy()-1]
    with np.load(OUT/"training_features.npz") as features:
        archive_rows = features["archive_row"]
        loc = states.index.get_indexer(archive_rows)
        assert sorted(loc) == list(range(len(x)))
        assert np.array_equal(x[loc], features["all_signed"])
        assert np.array_equal(labels[loc], features["donor_A"])
        assert np.array_equal(folds[loc], features["fold"])
        roster = pd.read_csv(base(38)/"targets.csv")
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
         block_folds=6, groups_separate=True, features_absolute=True, all_held_out_calls_exact=True,
         max_abs_oof_logit_error=discrepancy, max_independent_gradient=max(grad, fits[0][2]),
         max_majorization_iterations=max(iterations,fits[0][3]), penalty=best,
         training_balanced=float(correct.max()/(2*len(x))), raw_source=sha(base(44)/"raw_audit.json"),
         reader=sha(model), lock=sha(OUT/"training_lock.json")))


def test_data():
    assert read(OUT/"training_lock.json")["reader"] == sha(OUT/"logistic_reader.npz")
    train = pd.read_csv(base(38)/"block_manifest.csv")
    drivecols = ["recipient_drive_sha", "donor_drive_sha"]
    streams = set(train[drivecols].to_numpy().ravel())
    assert len(streams) == 2*TRAIN
    oldtest = set()
    for earlier in (34, 35):
        oldtest.update(pd.read_csv(base(earlier)/"block_manifest.csv")[drivecols].to_numpy().ravel())
    assert len(oldtest) == 4*N and not oldtest.intersection(streams)
    release.P40 = base(40)
    network = release.anatomy()
    native.setup(network)
    assert np.count_nonzero(network[-1]) == 1929
    samples = []
    for pilot in PILOTS:
        frame, x, s, mb = archive(pilot)
        manifest = pd.read_csv(base(pilot)/"block_manifest.csv")
        new = set(manifest[drivecols].to_numpy().ravel())
        assert len(new) == 2*N and not new.intersection(streams | oldtest)
        streams.update(new)
        assert np.array_equal(s @ network[-1], mb)
        # One prespecified block in each consecutive group of 48 in each cohort.
        # Test all 12 physical states in those blocks directly from raw events.
        for row in manifest.iloc[::48].itertuples(index=False):
            j = slice(12*(row.block-1), 12*row.block)
            raw = native.native_block((pilot,row.block,row.recipient_sha,row.transfer_sha,row.donor_sha))
            for historical, reconstructed in zip((x,s,mb),raw):
                assert np.array_equal(historical[j],reconstructed)
        local = frame[KEY+["state_odor"]].copy()
        local.insert(0, "pilot", pilot)
        local["input_row"] = frame.index
        samples.append((local, x, s, mb))
    submitted = pd.read_csv(OUT/"presentations.csv.gz", float_precision="round_trip")
    allframes = pd.concat([q[0] for q in samples], ignore_index=True)
    assert allframes.equals(submitted[allframes.columns])
    x, s, mb = (np.concatenate([q[i] for q in samples]) for i in (1,2,3))
    with np.load(OUT/"test_features.npz") as feat:
        for k in ["pilot",*PHYS,"input_row"]:
            assert np.array_equal(feat[k], allframes[k])
        for k,v in (("all_signed",x),("source_counts",s),("mbon_signed",mb)):
            assert np.array_equal(feat[k],v)
        for axis,name in (("source","mbons"),("target","targets")):
            roster = pd.read_csv(base(38)/f"{name}.csv")
            assert np.array_equal(feat[axis+"_indices"],roster.model_index)
            assert np.array_equal(feat[axis+"_root_ids"],roster.root_id)
    f = read(OUT/"score_check.json")
    assert sha(OUT/"presentations.csv.gz") == f["presentations"]
    assert sha(OUT/"test_features.npz") == f["features"]
    assert sha(base(50)/"thresholds.npz") == read(base(50)/"threshold_audit.json")["thresholds"]
    with np.load(base(50)/"thresholds.npz") as t, np.load(OUT/"logistic_reader.npz") as l:
        cut = [0., float(t["chemical_threshold"]), float(t["source_threshold"])]
        cw, sw = native.coefs()
        values = [x @ l["raw_coef"] + l["raw_intercept"], x @ cw, s @ sw]
    labels = np.where(submitted.state_odor == "A", 1, -1)
    predictions = []
    for name, val, th in zip(READERS, values, cut):
        np.testing.assert_allclose(submitted[name+"_score"], val, atol=1e-10, rtol=5e-13)
        c = classcode(val-th)
        assert np.array_equal(np.array(["B","tie","A"])[c+1], submitted[name+"_call"])
        assert np.array_equal(1+c*labels, 2*submitted[name+"_hit"])
        predictions.append(c.reshape(2,N,6,2))
    report = dict(training_blocks=TRAIN,distinct_training_drives=2*TRAIN,distinct_test_drives=len(streams)-2*TRAIN,
         test_pilots=list(PILOTS),test_blocks=2*N,physical_states=len(submitted),
         previous_test_and_training_drive_overlap=0,raw_sentinel_blocks_per_test_pilot=32,
         raw_sentinel_state_vectors_per_modality=768,v783_direct_edges=69223,mbon_edges=1929,
         chemical_sha=digest_vectors(x),source_counts_sha=digest_vectors(s),mbon_only_sha=digest_vectors(mb),
         all_p40_chemical_and_source_vectors_previously_recounted=sha(base(43)/"raw_audit.json"),
         p41_absolute_vectors_archive=sha(base(41)/"raw_check.json"),p41_raw_replay=sha(base(41)/"verification.json"),
         p41_raw_source=sha(base(42)/"test_raw_audit.json"),training_lock=sha(OUT/"training_lock.json"))
    save("test_raw_audit.json", report)
    return predictions


def test_intervals(calls):
    metrics = {}
    for r, c in zip(READERS, calls):
        dual = 1 + c*np.array([1,-1])
        # Integer quarters for aggregate and class metrics.
        metrics[r+"_recall_A"] = 2*dual[...,0]
        metrics[r+"_recall_B"] = 2*dual[...,1]
        metrics[r+"_ba"] = dual.sum(axis=-1)
    for r in READERS[1:]:
        metrics["logistic_minus_"+r+"_ba"] = metrics["logistic_ba"] - metrics[r+"_ba"]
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
    for i, cohort in enumerate(("40","41","all")):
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
    p = rates.loc["all","all","all","logistic_ba"]
    primary = pd.read_csv(OUT/"primary_result.csv")
    assert len(primary)==1 and primary.metric.item()=="logistic_ba" and primary.cohort.item()=="all"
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
         exact_chemical_and_source_data=sha(OUT/"test_raw_audit.json"),primary_lower_above_chance=passed,
         all_frozen_legacy_thresholds_match=True,decision=sha(OUT/"decision.json"),auditor=sha(Path(__file__))))
    print("All absolute inputs, 110592 classifications, 126 confusion rows and 231 clustered intervals verified.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["training","test"])
    stage=parser.parse_args().stage
    training() if stage=="training" else test()
