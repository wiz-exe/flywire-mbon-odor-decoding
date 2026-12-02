"""Fit an individual-state donor classifier on the full late Pilot 38 chemical inputs."""
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit

from analyze_pilot_42 import freeze, read_json, save_npz, sha
from analyze_pilot_44 import DURATIONS
from check_pilot_42 import digest_vectors
from fit_pilot_46 import FOLD_SEED, GRID, TOL, TRAIN_BLOCKS
from fit_pilot_48 import KEYS, PAIRS, RESULTS
from run_pilot_39 import CONDITIONS, WINDOWS


OUT,P38,P39,P47,P48,P50 = (RESULTS/f"pilot_{p}" for p in (51,38,39,47,48,50))
GRADIENT_TOL = 5e-14


def training_data():
    raw = read_json(P39/"raw_check.json")
    original = read_json(P38/"protocol.json")
    p50 = read_json(P50/"training_lock.json")
    assert raw["inputs"]==sha(P39/"signed_inputs.npz") and raw["protocol"]==sha(P39/"protocol.json")
    assert original["materialization"]==783 and original["windows_steps"][1]==[5000,6250] and original["delay_steps"]==18
    assert original["blocks"]==TRAIN_BLOCKS and raw["mbon_signed_vectors_exact"]==36*TRAIN_BLOCKS
    table = pd.read_csv(P39/"trials.csv.gz",usecols=[*KEYS,"state_odor"])
    order = pd.MultiIndex.from_product([range(1,TRAIN_BLOCKS+1),DURATIONS,list("AB"),CONDITIONS,WINDOWS],names=KEYS)
    assert pd.MultiIndex.from_frame(table[KEYS]).equals(order)
    donors = table.loc[(table.test_window=="late") & table.condition.isin(("donor_same","donor_opposite"))].copy()
    donors["archive_row"] = donors.index
    assert np.array_equal(donors.state_odor,np.where(donors.condition=="donor_same",donors.input_odor,
                                                    donors.input_odor.map({"A":"B","B":"A"})))
    assert donors.groupby(["input_odor","duration_ms","state_odor"]).size().eq(TRAIN_BLOCKS).all()
    assert p50["training_files"]["training_states.csv.gz"]==sha(P50/"training_states.csv.gz")
    prior = pd.read_csv(P50/"training_states.csv.gz",usecols=[*KEYS,"state_odor","archive_row","chemical_score"])
    for key in (*KEYS,"state_odor","archive_row"):
        np.testing.assert_array_equal(prior[key],donors[key])
    assert p50["physical_donor_map"]==sha(P47/"training_pairs_index.csv.gz")
    physical = pd.read_csv(P47/"training_pairs_index.csv.gz")
    for odor in "AB":
        selected = donors.loc[donors.state_odor==odor]
        assert physical[PAIRS].equals(selected[PAIRS].reset_index(drop=True))
        np.testing.assert_array_equal(physical[f"donor_{odor}_trial_row"],selected.archive_row)
    roster = pd.read_csv(P38/"targets.csv")
    assert roster.model_index.is_unique and roster.root_id.is_unique and len(roster)==96
    with np.load(P39/"signed_inputs.npz") as vectors,np.load(P48/"input_reader.npz") as control:
        np.testing.assert_array_equal(vectors["target_indices"],roster.model_index)
        np.testing.assert_array_equal(control["target_indices"],roster.model_index)
        np.testing.assert_array_equal(control["target_root_ids"],roster.root_id)
        assert control["mV_per_unit"].item()==vectors["mV_per_unit"].item()==original["lif_params"]["w_syn"]
        full = vectors["all_signed"]
        assert full.shape==(len(table),len(roster)) and np.issubdtype(full.dtype,np.signedinteger)
        x = full[donors.index]
        np.testing.assert_allclose(x@control["raw_coef"],prior.chemical_score,atol=1e-10,rtol=2e-14)
    assert x.shape==(12*TRAIN_BLOCKS,96)
    return x,donors.reset_index(drop=True),roster


def standardize(x):
    center = x.mean(axis=0)
    scale = x.std(axis=0,ddof=0)
    scale[scale==0]=1.
    design = np.empty((len(x),x.shape[1]+1))
    np.subtract(x,center,out=design[:,:-1])
    design[:,:-1] /= scale
    design[:,-1] = 1.
    return design,center,scale


def logistic_fit(design, y, penalty, start=None):
    """Minimize the strictly convex objective by damped Newton iteration."""
    donor_a = y.astype(bool)
    weights = np.where(donor_a,.5/donor_a.sum(),.5/(~donor_a).sum())
    sign = 2.*donor_a-1.
    coef = np.zeros(design.shape[1]) if start is None else start.copy()
    def objective(logit,params):
        return weights@np.logaddexp(0.,-sign*logit)+.5*penalty*(params[:-1]@params[:-1])

    for it in range(60):
        logit = design@coef
        value = objective(logit,coef)
        # Use expit(-y*z) to retain precision in the correctly classified tails.
        gradient = design.T@(-weights*sign*expit(-sign*logit))
        gradient[:-1] += penalty*coef[:-1]
        norm = float(np.max(abs(gradient)))
        if norm<=GRADIENT_TOL:
            return coef,dict(iterations=it,objective=float(value),max_abs_gradient=norm)
        # The intercept (last column) is unpenalized, including in the Hessian.
        curvature = weights*expit(logit)*expit(-logit)
        hessian = design.T@(curvature[:,None]*design)
        hessian.flat[::hessian.shape[0]+1] += np.r_[np.full(len(coef)-1,penalty),0.]
        direction = cho_solve(cho_factor(hessian,check_finite=False),gradient,check_finite=False)
        progress = float(gradient@direction)
        assert np.isfinite(progress) and progress>0
        step = 1.
        dlogit = design@direction
        for _ in range(48):
            trial = coef-step*direction
            trial_loss = objective(logit-step*dlogit,trial)
            roundoff = 8*np.finfo(float).eps*max(1.,abs(value))
            if trial_loss<=value-1e-4*step*progress+roundoff:
                coef = trial
                break
            step *= .5
        else:
            raise RuntimeError(f"Logistic line search failed for penalty {penalty:g}, gradient {norm:g}")
    raise RuntimeError(f"Logistic fit did not converge for penalty {penalty:g}, gradient {norm:g}")


def fit():
    spec = read_json(OUT/"protocol.json")
    assert spec["plan"]==sha(OUT/"PLAN.md") and spec["fold_seed"]==FOLD_SEED and spec["folds"]==6
    assert spec["training_blocks"]==TRAIN_BLOCKS and spec["training_presentations"]==12*TRAIN_BLOCKS
    assert spec["threshold_tolerance"]==TOL and spec["logit_cutoff"]==0 and spec["probability_cutoff"]==.5
    np.testing.assert_allclose(spec["penalties"],GRID,atol=0,rtol=2e-15)
    training_sources = {key:value for key,value in spec["source_files"].items()
                        if key.startswith(("pilot_38/","pilot_39/","pilot_47/training_","pilot_48/training_",
                                         "pilot_48/input_reader","pilot_50/training_"))}
    assert all(sha(RESULTS/key)==digest for key,digest in training_sources.items())
    p48 = read_json(P48/"training_lock.json")
    fold_sha = p48["training_files"]["training_folds.csv"]
    assert fold_sha==sha(P48/"training_folds.csv") and p48["reader"]==sha(P48/"input_reader.npz")
    marker = OUT/"training_lock.json"
    if marker.exists():
        lock=read_json(marker)
        assert lock["reader"]==sha(OUT/"logistic_reader.npz") and lock["protocol"]==sha(OUT/"protocol.json")
        assert lock["fit_code"]==sha(Path(__file__)) and lock["fold_source"]==fold_sha
        assert all(sha(OUT/name)==digest for name,digest in lock["training_files"].items())
        return
    assert not (OUT/"score_check.json").exists() and not (OUT/"trials.csv.gz").exists()
    x,states,roster = training_data()
    y = states.state_odor.eq("A").to_numpy()
    copyfile(P48/"training_folds.csv",OUT/"training_folds.csv")
    groups = pd.read_csv(OUT/"training_folds.csv")
    manifest = pd.read_csv(P38/"block_manifest.csv")
    cols = ["block","recipient_drive_sha","donor_drive_sha"]
    assert groups[cols].equals(manifest[cols]) and np.array_equal(groups.block,np.arange(1,TRAIN_BLOCKS+1))
    fold = groups.fold.to_numpy()[states.block.to_numpy()-1]
    assert np.all(pd.crosstab(fold,y).to_numpy()==len(y)//12)
    cv = np.empty((len(y),len(GRID)))
    opt,centers,scales,params = [],[],[],[]
    for part in range(6):
        held = fold==part
        design,center,scale = standardize(x[~held])
        held_x = (x[held]-center)/scale
        centers.append(center)
        scales.append(scale)
        start = None
        fold_params = []
        for j,penalty in enumerate(GRID):
            coef,info = logistic_fit(design,y[~held],penalty,start)
            start = coef
            fold_params.append(coef)
            cv[held,j] = held_x@coef[:-1]+coef[-1]
            opt.append(dict(fit=f"fold_{part}",penalty=penalty,rows=len(design),**info))
        params.append(np.stack(fold_params))
        print(f"Grouped training fold {part+1}/6 complete",flush=True)
    high,low = cv>TOL,cv < -TOL
    tied = ~(high|low)
    a_correct,b_correct = high[y].sum(axis=0),low[~y].sum(axis=0)
    a_ties,b_ties = tied[y].sum(axis=0),tied[~y].sum(axis=0)
    acc_a,acc_b = (a_correct+.5*a_ties)/y.sum(),(b_correct+.5*b_ties)/(~y).sum()
    metric = (acc_a+acc_b)/2
    best = int(np.argmax(2*(a_correct+b_correct)+a_ties+b_ties))  # classes are exactly balanced; grid descends.
    assert best==int(metric.argmax())
    pd.DataFrame(dict(penalty=GRID,retain_A=acc_a,retain_B=acc_b,balanced=metric,
                 correct_A=a_correct,correct_B=b_correct,tied_A=a_ties,tied_B=b_ties,
                 chosen=np.arange(len(GRID))==best)).to_csv(OUT/"training_cv.csv",index=False)
    design,center,scale = standardize(x)
    coef,info = logistic_fit(design,y,GRID[best])
    opt.append(dict(fit="full",penalty=GRID[best],rows=len(design),**info))
    slope,bias = coef[:-1],float(coef[-1])
    raw = slope/scale
    offset = bias-center@raw
    np.testing.assert_allclose(design@coef,x@raw+offset,rtol=2e-10,atol=2e-10)
    idx,ids = roster.model_index.to_numpy(),roster.root_id.to_numpy()
    save_npz(OUT/"logistic_reader.npz",dict(center=center,scale=scale,coef=slope,intercept=bias,
             raw_coef=raw,raw_intercept=offset,tolerance=TOL,penalty=GRID[best],target_indices=idx,target_root_ids=ids))
    save_npz(OUT/"training_features.npz",dict(all_signed=x,donor_A=y.astype(np.int8),archive_row=states.archive_row.to_numpy(),
             block=states.block.to_numpy(),duration_ms=states.duration_ms.to_numpy(),input_odor=states.input_odor.to_numpy(dtype="U1"),
             condition=states.condition.to_numpy(dtype="U15"),fold=fold,target_indices=idx,target_root_ids=ids))
    save_npz(OUT/"training_scores.npz",dict(fold=fold,penalties=GRID,oof_logits=cv,
             fold_centers=np.stack(centers),fold_scales=np.stack(scales),fold_coef_and_intercept=np.stack(params)))
    pd.DataFrame(opt).to_csv(OUT/"optimization.csv",index=False)
    roster[["root_id","model_index","cell_type","side"]].assign(feature_mean=center,feature_sd=scale,
                 scaled_coef=slope,raw_coef=raw).to_csv(OUT/"logistic_weights.csv",index=False)
    outputs = ("training_folds.csv","training_features.npz","training_scores.npz","training_cv.csv","optimization.csv","logistic_weights.csv")
    freeze(marker,dict(protocol=sha(OUT/"protocol.json"),plan=spec["plan"],fit_code=sha(Path(__file__)),source_files=training_sources,
           reader=sha(OUT/"logistic_reader.npz"),training_files={name:sha(OUT/name) for name in outputs},fold_source=fold_sha,
           training_blocks=TRAIN_BLOCKS,training_states=len(y),donor_A=int(y.sum()),donor_B=int((~y).sum()),penalty=float(GRID[best]),
           oof_balanced=float(metric[best]),logit_threshold=0.,logit_tolerance=TOL,positive_class="physical donor A",
           intercept_penalized=False,max_abs_gradient=max(row["max_abs_gradient"] for row in opt),gradient_tolerance=GRADIENT_TOL,
           feature_digest=digest_vectors(x),optimizer="exact Hessian, damped Newton, Cholesky linear solve"))
    print(f"Frozen logistic reader, penalty {GRID[best]:g}, OOF balanced accuracy {metric[best]:.6f}",flush=True)


if __name__=="__main__":
    fit()
