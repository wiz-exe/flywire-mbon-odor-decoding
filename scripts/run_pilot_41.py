"""Train a mixed-input decoder using natural historical blocks, then acquire fresh paired blocks."""
import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
from analyze_pilot_24 import decisions
import run_pilot_40 as previous

P40=previous.OUT
OUT=P40.parent/"pilot_41"
N,RECIPIENT,DONOR,BOOT,FOLD_SEED=1536,2027010201,2027010202,2027010203,2027010204
f,base=previous.f,previous.base
GRID=10.**np.arange(1,-6,-1)
TOL=1e-10


def path(block,role):
    return OUT/role/f"block_{block:03}.npz"


def training_data():
    p=f.old.read_json(P40/"protocol.json")
    checks=f.old.read_json(P40/"verification.json")
    assert checks["training_mean_exact"] and checks["protocol"]==f.sha(P40/"protocol.json")
    assert p["materialization"]==783 and p["training_windows"]==9216 and p["delay_steps"]==18
    oldlock=f.old.read_json(P40/"training_lock.json")
    assert f.sha(P40/"training_lock.json")==p["training_lock"] and oldlock["runner"]==f.sha(Path(previous.__file__))
    assert oldlock["training_manifest"]==f.sha(base.previous.OUT/"training_manifest.csv")
    for key,name in (("mean_sha","frozen_mean.npz"),("training_inputs","training_other_inputs.npz"),
                     ("training_identity","training_identity.csv")):
        assert f.sha(P40/name)==p[key]
    files={**oldlock["controls"],"frozen_mean.npz":p["mean_sha"]}
    for name,h in files.items():
        assert f.sha(P40/name)==h
        if not (OUT/name).exists():
            copyfile(P40/name,OUT/name)
        assert f.sha(OUT/name)==h
    arrivals=previous.P38/"training_arrivals.npz"
    origin=f.old.read_json(previous.P38/"protocol.json")
    assert f.sha(arrivals)==origin["training_arrivals"]
    identity=pd.read_csv(P40/"training_identity.csv")
    train=previous.TRAIN
    assert np.array_equal(identity[["pilot","block","seed"]],train[["pilot","block","seed"]])
    assert np.array_equal(identity.original_sha,train.sha256)
    with np.load(P40/"training_other_inputs.npz") as bg,np.load(arrivals) as a,np.load(OUT/"recovery_reader.npz") as decoder:
        assert np.array_equal(bg["pilot"],train.pilot) and np.array_equal(bg["block"],train.block)
        assert bg["duration_ms"].tolist()==[125,250,375] and bg["odor"].tolist()==["A","B"] and bg["window"].tolist()==["early","late"]
        assert np.array_equal(bg["target_indices"],decoder["target_indices"]) and np.array_equal(a["source_indices"],decoder["source_indices"])
        counts=a["counts"].reshape(-1,96)
        features=bg["signed_inputs"].reshape(-1,96)+counts.astype(np.int32)@decoder["signed_weights"].astype(np.int32)
        total=counts.sum(axis=1)
        labels=decisions(counts@decoder["source_directions"][:,0]/np.maximum(total,1),total==0,TOL)
        target=decoder["target_indices"]
    assert features.shape==(9216,96) and np.all(labels!=0)
    lock=dict(parent_protocol=f.sha(P40/"protocol.json"),historical_manifest=oldlock["training_manifest"],
              original_inputs=p["training_inputs"],arrivals=origin["training_arrivals"],controls=files,
              plan=f.sha(OUT/"PLAN.md"),source_check=f.sha(P40/"verification.json"),trainer=f.sha(Path(__file__)))
    f.old.freeze(OUT/"training_lock.json",lock)
    return features,labels,target


def fit_model(x,y,penalty):
    center=x.mean(axis=0)
    scale=x.std(axis=0)
    scale[scale==0]=1.
    z=(x-center)/scale
    weights=np.where(y==1,.5/(y==1).sum(),.5/(y==-1).sum())
    xbar=weights@z
    ybar=weights@y
    z=z-xbar
    gram=z.T@(weights[:,None]*z)
    coef=np.linalg.solve(gram+penalty*np.eye(z.shape[1]),z.T@(weights*(y-ybar)))
    intercept=ybar-xbar@coef
    return center,scale,coef,intercept


def apply_model(x,model):
    center,scale,coef,intercept=model
    scores=((x-center)/scale)@coef+intercept
    return scores,decisions(scores,~np.any(x,axis=1),TOL)


def fit():
    x,y,target=training_data()
    dst=OUT/"protocol.json"
    if dst.exists():
        s=f.old.read_json(dst)
        assert s["learned_reader"]==f.sha(OUT/"mixed_reader.npz") and s["training_lock"]==f.sha(OUT/"training_lock.json")
        return
    assert not path(1,"recipient").parent.exists() and not path(1,"donor").parent.exists()
    for file in OUT.parent.glob("pilot_*/protocol.json"):
        p=f.old.read_json(file)
        assert not {p.get(k) for k in ("seed","donor_seed","bootstrap_seed","fold_seed")}.intersection((RECIPIENT,DONOR,BOOT,FOLD_SEED))
    train=previous.TRAIN[["pilot","block","seed"]].copy()
    rng=np.random.default_rng(FOLD_SEED)
    folds=np.full(len(train),-1)
    for pilot in (27,28):
        ix=np.flatnonzero(train.pilot==pilot)
        folds[rng.permutation(ix)]=np.arange(len(ix))%6
    assert (pd.crosstab(train.pilot,folds).to_numpy()==64).all()
    train["fold"]=folds
    train.to_csv(OUT/"training_folds.csv",index=False)
    fold=np.repeat(folds,12)
    scores=np.empty((len(y),len(GRID)))
    calls=np.empty_like(scores,dtype=np.int8)
    for group in range(6):
        held=fold==group
        for j,lmbda in enumerate(GRID):
            model=fit_model(x[~held],y[~held],lmbda)
            scores[held,j],calls[held,j]=apply_model(x[held],model)
    sensitivity=(calls[y==1]==1).mean(axis=0)
    specificity=(calls[y==-1]==-1).mean(axis=0)
    metric=(sensitivity+specificity)/2
    best=int(np.argmax(metric))
    pd.DataFrame(dict(penalty=GRID,retain_A=sensitivity,retain_B=specificity,balanced=metric,
                      chosen=np.arange(len(GRID))==best)).to_csv(OUT/"training_cv.csv",index=False)
    center,scale,coef,bias=fit_model(x,y,GRID[best])
    base.native.save_npz(OUT/"mixed_reader.npz",dict(target_indices=target,center=center,scale=scale,coef=coef,
                                                     intercept=bias,penalty=GRID[best],tolerance=TOL))
    base.native.save_npz(OUT/"training_features.npz",dict(all_signed=x,source_call=y,fold=fold,cv_scores=scores,penalties=GRID,
                                                           target_indices=target))
    roster=pd.read_csv(OUT/"targets.csv")[["root_id","model_index","cell_type","side"]]
    assert np.array_equal(roster.model_index,target)
    roster.assign(feature_mean=center,feature_sd=scale,scaled_coef=coef,raw_coef=coef/scale).to_csv(OUT/"mixed_weights.csv",index=False)
    parent=f.old.read_json(P40/"protocol.json")
    p=dict(pilot=41,parent=40,materialization=783,blocks=N,seed=RECIPIENT,donor_seed=DONOR,bootstrap_seed=BOOT,
           fold_seed=FOLD_SEED,bootstrap_draws=10000,decision_tolerance=TOL,training_lock=f.sha(OUT/"training_lock.json"),
           training_folds=f.sha(OUT/"training_folds.csv"),training_cv=f.sha(OUT/"training_cv.csv"),
           historical_features=f.sha(OUT/"training_features.npz"),learned_reader=f.sha(OUT/"mixed_reader.npz"),
           training_blocks=len(train),training_windows=len(y),penalty=float(GRID[best]),reader=parent["reader"],
           correction=parent["correction"],mean_sha=parent["mean_sha"],lif_params=parent["lif_params"],
           windows_steps=parent["windows_steps"],delay_steps=parent["delay_steps"],plan=f.sha(OUT/"PLAN.md"),
           primary="both fitted-reader balanced agreement 97.5 percent lower bounds exceed 0.5",
           tracking="both donor calls correct conditional on opposing A/B source calls")
    f.old.freeze(dst,p)
    print("Frozen weighted ridge, penalty",GRID[best],"out-of-fold balanced agreement",metric[best],flush=True)


def record(job):
    base.OUT=OUT
    base.record(*job)


def check_frozen():
    p=f.old.read_json(OUT/"protocol.json")
    assert p["learned_reader"]==f.sha(OUT/"mixed_reader.npz") and p["plan"]==f.sha(OUT/"PLAN.md")
    assert f.old.read_json(OUT/"training_lock.json")["trainer"]==f.sha(Path(__file__))


def run(workers):
    fit()
    previous.OUT,previous.N,previous.RECIPIENT,previous.DONOR=OUT,N,RECIPIENT,DONOR
    previous.training_lock,previous.record=check_frozen,record
    previous.run("test",workers)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=12)
    run(cli.parse_args().workers)

