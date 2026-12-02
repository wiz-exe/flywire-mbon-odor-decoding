"""Train, freeze and evaluate the prespecified Pilot 92 stage 4 models."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fit_pilot_47 import ridge_from_groups


ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "pilot_92/stage_4"
OLD = R / "pilot_46"
TRAIN = R / "pilot_55"
REGIMES = [(0,375),(2,500),(2,375),(5,500),(5,375),(8,500),(8,375)]
PENALTIES = (10., .1, .001)
TOL = 1e-10


def sha(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save_lock(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


def check_lock(path):
    out = read(path)
    for name, saved in out["files"].items():
        if sha(ROOT/name) != saved:
            raise ValueError(f"Frozen file changed: {name}")
    return out


def file_hashes(paths):
    return {path.relative_to(ROOT).as_posix():sha(path) for path in paths}


def credit(gap):
    return (gap > TOL).astype(float) + .5*(np.abs(gap)<=TOL)


def transform(bins, candidate):
    if candidate == "presence":
        return (bins > 0).astype(np.int8)
    if candidate != "counts":
        raise ValueError(candidate)
    return bins.astype(np.int16)


def verify_data_files(pilot, files):
    lock = read(pilot / "training_lock.json")
    for name in files:
        assert sha(pilot/name) == lock["training_files"][name]
    return lock


def train():
    lock_file = OUT/"temporal_frozen.json"
    if lock_file.exists():
        check_lock(lock_file)
        return
    paths = [OUT/"PLAN.md", Path(__file__).resolve(), TRAIN/"training_bins.npz", TRAIN/"training_index.csv.gz",
             OLD/"training_folds.csv",OLD/"donor_reader.npz",OLD/"training_contrasts.npz"]
    verify_data_files(TRAIN,["training_bins.npz","training_index.csv.gz"])
    old = verify_data_files(OLD,["training_folds.csv","training_contrasts.npz"])
    assert old["reader"] == sha(OLD/"donor_reader.npz")
    with np.load(OLD/"donor_reader.npz") as base:
        roots = base["target_root_ids"]
    keys = ["block","duration_ms","input_odor","state_odor"]
    index = pd.read_csv(TRAIN/"training_index.csv.gz")
    order = pd.MultiIndex.from_product([range(1,6145),(125,250,375),list("AB"),list("AB")],names=keys)
    assert pd.MultiIndex.from_frame(index[keys]).equals(order)
    with np.load(TRAIN/"training_bins.npz") as b:
        for key in keys:
            np.testing.assert_array_equal(b[key],index[key])
        np.testing.assert_array_equal(b["target_root_ids"],roots)
        np.testing.assert_array_equal(b["bin_edges_ms"],np.arange(500,626,25))
        bins = b["counts"].reshape(36864,2,5,96)
    folds = pd.read_csv(OLD/"training_folds.csv").set_index("block").fold
    fold = np.repeat(folds.loc[np.arange(1,6145)].to_numpy(),6)
    assert np.bincount(fold).tolist() == [6144]*6
    cv = []
    models = {}
    for candidate in ("counts","presence"):
        x = transform(bins[:,0],candidate) - transform(bins[:,1],candidate)
        if candidate == "counts":
            with np.load(OLD/"training_contrasts.npz") as f:
                np.testing.assert_array_equal(x.sum(axis=1),f["delta"])
        x = x.reshape(len(x),-1)
        sizes = np.bincount(fold)
        gram = []
        sums = []
        for part in range(6):
            values = x[fold==part].astype(float)
            gram.append(values.T@values)
            sums.append(values.sum(axis=0))
        gram, sums = np.stack(gram), np.stack(sums)
        total = np.zeros(len(PENALTIES))
        for part in range(6):
            use = np.arange(6)!=part
            scale, coefs = ridge_from_groups(gram[use],sums[use],sizes[use],PENALTIES)
            scores = (x[fold==part]/scale)@coefs
            totals = credit(scores).sum(axis=0)
            total += totals
            cv.extend(dict(transform=candidate,fold=str(part),penalty=p,correct_credit=c,
                           pairs=int(sizes[part]),rate=c/sizes[part]) for p,c in zip(PENALTIES,totals))
        scale, coefs = ridge_from_groups(gram,sums,sizes,PENALTIES)
        for i,p in enumerate(PENALTIES):
            cv.append(dict(transform=candidate,fold="all_oof",penalty=p,correct_credit=total[i],
                           pairs=len(x),rate=total[i]/len(x)))
            models[candidate,p] = (total[i],scale,coefs[:,i])
    selected = max(models,key=lambda k:(models[k][0],k[0]=="counts",k[1]))
    hit,scale,coef = models[selected]
    np.savez_compressed(OUT/"temporal_weights.npz",raw_coef=coef/scale,coef=coef,scale=scale,
                        target_root_ids=roots,bin_edges_ms=np.arange(500,626,25))
    pd.DataFrame(cv).to_csv(OUT/"temporal_training_cv.csv",index=False)
    save_lock(lock_file,dict(candidate=selected[0],penalty=selected[1],oof_rate=hit/36864,training_pilot=38,
            blocks=6144,pairs=36864,folds=6,unit="whole blocks",feature_order="time bin then target",
            files=file_hashes(paths+[OUT/"temporal_weights.npz",OUT/"temporal_training_cv.csv"])))


def load_replays(role, count):
    files = sorted((OUT/role).glob("block_*.npz"))
    expected = [OUT/role/f"block_{i:04d}.npz" for i in range(1,count+1)]
    if files != expected:
        raise ValueError(f"Incomplete {role} blocks: got {len(files)}, expected {count}")
    arrays, sources = [],[]
    with np.load(OLD/"donor_reader.npz") as base:
        axis = base["target_indices"]
    for block,path in enumerate(files,1):
        with np.load(path) as a:
            b = a["bins"]
            assert b.shape==(7,3,2,2,5,96) and np.issubdtype(b.dtype,np.integer) and b.min()>=0
            assert int(a["block"])==block
            np.testing.assert_array_equal(a["regimes"],REGIMES)
            np.testing.assert_array_equal(a["target_indices"],axis)
            assert a["source_counts"].shape==(3,2,2,96)
            arrays.append(b)
            sources.append(a["source_counts"])
    return np.stack(arrays),np.stack(sources),files


def evaluate_common(bins, candidate):
    with np.load(OLD/"donor_reader.npz") as base, np.load(OUT/"temporal_weights.npz") as temporal:
        np.testing.assert_array_equal(base["target_root_ids"],temporal["target_root_ids"])
        summed = bins.sum(axis=-2,dtype=np.int32)
        total = (summed[:,:,:,:,0]-summed[:,:,:,:,1])@base["raw_coef"]
        a,b = transform(bins[:,:,:,:,0],candidate), transform(bins[:,:,:,:,1],candidate)
        difference = (a-b).reshape(*a.shape[:-2],480)
        time = difference@temporal["raw_coef"]
    return np.stack([total,time],axis=-1), summed[:,:,:,:,0]-summed[:,:,:,:,1]


def freeze():
    path = OUT/"frozen.json"
    if path.exists():
        check_lock(path)
        return
    temp = check_lock(OUT/"temporal_frozen.json")
    bins,_,files = load_replays("calibration",192)
    gaps,whole = evaluate_common(bins,temp["candidate"])
    credits = credit(gaps)
    gains = (credits-credits[:,:1]).sum(axis=(0,2,3))
    choice = max(((r,k) for r in range(1,7) for k in range(2)),
                 key=lambda rk:(gains[rk],-REGIMES[rk[0]][0],REGIMES[rk[0]][1],-rk[1]))
    r,k = choice
    weights,cal = [],[]
    for i,(dose,onset) in enumerate(REGIMES):
        m = whole[:,i].reshape(-1,96).astype(float)
        scale,coef = ridge_from_groups((m.T@m)[None],m.sum(axis=0)[None],np.array([len(m)]),[10.])
        weights.append(coef[:,0]/scale)
        for j,name in enumerate(("total","temporal")):
            cal.append(dict(regime=i,dose_mV=dose,onset_ms=onset,reader=name,rate=credits[:,i,:,:,j].mean(),
                            gain=gains[i,j]/(192*6),selected=(i,j)==choice))
    np.savez_compressed(OUT/"regime_weights.npz",raw_coef=np.array(weights),penalty=10.)
    pd.DataFrame(cal).to_csv(OUT/"calibration_selection.csv",index=False)
    lock_files = [OUT/"PLAN.md",Path(__file__).resolve(),OUT/"temporal_frozen.json",
                  OUT/"calibration_selection.csv",OUT/"regime_weights.npz"]
    save_lock(path,dict(regime=r,reader=k,reader_name=["total","temporal"][k],dose_mV=REGIMES[r][0],
              onset_ms=REGIMES[r][1],regimes=REGIMES,calibration_blocks=192,test_blocks=384,
              bootstrap_seed=2027039203,bootstrap_draws=10000,success="each paired CI lower bound > 0",
              files=file_hashes(lock_files+files)))


def evaluate():
    frozen = check_lock(OUT/"frozen.json")
    temp = check_lock(OUT/"temporal_frozen.json")
    bins,source,files = load_replays("test",384)
    gaps,whole = evaluate_common(bins,temp["candidate"])
    with np.load(OUT/"regime_weights.npz") as w:
        retrained = np.einsum("brdoi,ri->brdo",whole,w["raw_coef"])
    gaps = np.concatenate([gaps,retrained[...,None]],axis=-1)
    credits = credit(gaps)
    stats = {}
    r,k = frozen["regime"],frozen["reader"]
    stats["primary_temporal_minus_total_zero"] = credits[:,0,:,:,1]-credits[:,0,:,:,0]
    stats["primary_selected_tonic_minus_zero"] = credits[:,r,:,:,k]-credits[:,0,:,:,k]
    src = R/"pilot_49"
    assert read(src/"training_lock.json")["reader"]==sha(src/"source_reader.npz")
    with np.load(src/"source_reader.npz") as decoder:
        source_gaps=(source[:,:,:,0].astype(float)-source[:,:,:,1])@decoder["raw_coef"]
    stats["source_control_rate"] = credit(source_gaps)
    for i,(dose,onset) in enumerate(REGIMES):
        for j,name in enumerate(("total","temporal","regime_trained")):
            tag = f"{name}_{dose}mV_{onset}ms"
            stats[tag+"_rate"] = credits[:,i,:,:,j]
            if i:
                stats[tag+"_minus_zero"] = credits[:,i,:,:,j]-credits[:,0,:,:,j]
        stats[f"mean_spikes_Hz_{dose}mV_{onset}ms"] = bins[:,i].sum(axis=-2).mean(axis=(-1,-2))/.125
    # The two donor arms have already been paired. Preserve all six physical conditions in each draw.
    names = list(stats)
    per_pair = np.stack(list(stats.values()),axis=-1)
    per_block = per_pair.mean(axis=(1,2))
    data = pd.DataFrame(per_block,columns=names)
    data.insert(0,"block",np.arange(1,385))
    data.to_csv(OUT/"test_block_metrics.csv.gz",index=False)
    np.savez_compressed(OUT/"test_pair_scores.npz",gaps=gaps,credits=credits,source_gaps=source_gaps,durations_ms=[125,250,375],
                        input_odors=["A","B"],donor_order=["A","B"],regimes=REGIMES,
                        readers=["total","temporal","regime_trained"])
    gen = np.random.default_rng(frozen["bootstrap_seed"])
    boots = np.empty((10000,len(names)))
    for start in range(0,10000,100):
        draws = gen.integers(0,len(data),size=(100,len(data)))
        boots[start:start+100] = per_block[draws].mean(axis=1)
    low,high = np.quantile(boots,[.025,.975],axis=0)
    summary = pd.DataFrame(dict(metric=names,estimate=per_block.mean(axis=0),lo95=low,hi95=high))
    summary.to_csv(OUT/"test_summary.csv",index=False)
    cond = pd.MultiIndex.from_product([[125,250,375],["A","B"]],names=["duration_ms","input_odor"])
    pd.DataFrame(per_pair.mean(axis=0).reshape(6,-1),index=cond,columns=names).to_csv(OUT/"test_conditions.csv")
    save_lock(OUT/"test_decision.json",dict(primary=summary.iloc[:2].assign(criterion_met=low[:2]>0).to_dict("records"),
              test_blocks=384,pairs=2304,presentations=4608,files=file_hashes(files+[OUT/"frozen.json",
              OUT/"test_summary.csv",OUT/"test_block_metrics.csv.gz",OUT/"test_pair_scores.npz",OUT/"test_conditions.csv"])))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("train","freeze","evaluate"))
    args=parser.parse_args()
    {"train":train,"freeze":freeze,"evaluate":evaluate}[args.action]()
