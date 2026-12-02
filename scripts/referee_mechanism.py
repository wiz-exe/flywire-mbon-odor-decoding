"""Describe the Pilot 89 source/target spikes and event-resolved chemical input fractions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/pilot_89"
OUT = ROOT / "results/pilot_92/stage_3"
COND = [(d, o) for d in (125, 250, 375) for o in "AB"]
UNIT = ("exc_events", "inh_events", "exc_abs_synapses", "inh_abs_synapses")
DRAWS = 10000
SEED = 2027022203


def init(props):
    global PROPS
    PROPS = props


def background(job):
    block, digest = job
    path = BASE / "raw" / f"block_{block:04}.npz"
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Archived block {block} changed")
    sums = []
    with np.load(BytesIO(data)) as raw:
        for duration, odor in COND:
            k = f"{duration}_{odor}"
            time = raw[f"recipient_step_{k}"]
            cells = raw[f"recipient_cell_{k}"][np.searchsorted(time, 4982):np.searchsorted(time, 6232)]
            sums.append([p[cells].sum() for p in PROPS])
    return np.asarray(sums)


def run(workers):
    manifest = pd.read_csv(BASE / "block_manifest.csv")
    spec = json.loads((BASE / "extraction.json").read_bytes())
    for path, field in [(BASE / "block_manifest.csv", "manifest"), (BASE / "test_features.npz", "features")]:
        assert sha256(path.read_bytes()).hexdigest() == spec[field]
    cells_dir = ROOT / "results/pilot_36"
    lock = json.loads((cells_dir / "anatomy_lock.json").read_bytes())
    for name in ("mbons.csv", "targets.csv", "target_inputs.csv.gz"):
        assert sha256((cells_dir / name).read_bytes()).hexdigest() == lock["files"][name]
    edge = pd.read_csv(cells_dir / "target_inputs.csv.gz")
    edge_syn = edge.signed_synapses.to_numpy()
    n_cells = json.loads((ROOT / "results/pilot_23/anatomy.json").read_bytes())["network_cells"] if (ROOT / "results/pilot_23/anatomy.json").exists() else 150000
    n_cells = max(n_cells, int(edge.pre.max())+1)
    props = [np.zeros(n_cells, np.int64) for _ in UNIT]
    for i, positive in enumerate([True, False]):
        selected = edge_syn > 0 if positive else edge_syn < 0
        np.add.at(props[i], edge.pre[selected], 1)
        np.add.at(props[2+i], edge.pre[selected], abs(edge_syn[selected]))
    entries = []
    rates = []
    silence = []
    with np.load(BASE / "test_features.npz") as z:
        for key, values in [("block", np.repeat(manifest.block,12)), ("state_odor",np.tile(["A","B"],36864)),
                            ("input_odor",np.tile(np.repeat(["A","B"],2),18432)), ("duration_ms",np.tile(np.repeat([125,250,375],4),6144))]:
            np.testing.assert_array_equal(z[key], values)
        for pop, file, feat in [("source","mbons.csv","source_counts"),("target","targets.csv","target_counts")]:
            meta = pd.read_csv(cells_dir/file)
            np.testing.assert_array_equal(z[f"{pop}_root_ids"],meta.root_id)
            counts = z[feat]
            assert counts.shape == (73728,96)
            silent = (counts==0).reshape(6144,6,2,96).sum(axis=(2,3))
            silence.append(silent)
            for slot,r in enumerate(meta.itertuples()):
                values = counts[:,slot]
                quart = np.percentile(values,[25,50,75])
                entries.append(dict(population=pop,root_id=r.root_id,model_index=r.model_index,cell_type=r.cell_type,side=r.side,
                                    presentations=len(values),spikes=values.sum(),mean_count=values.mean(),mean_hz=8*values.mean(),
                                    q25_count=quart[0],median_count=quart[1],q75_count=quart[2],q25_hz=8*quart[0],median_hz=8*quart[1],q75_hz=8*quart[2],
                                    max_count=values.max(),max_hz=8*values.max(),silent_presentations=(values==0).sum(),fraction_silent=(values==0).mean()))
                for k,num in enumerate(np.bincount(values)):
                    if num:
                        rates.append(dict(population=pop,root_id=r.root_id,count=k,hz=8*k,presentations=num))
        src = z["source_indices"]
        signed = z["all_signed"].astype(np.int64).sum(axis=1).reshape(6144,6,2)
        mb_signed = z["mbon_signed"].astype(np.int64).sum(axis=1).reshape(6144,6,2)
        mb = (z["source_counts"].astype(np.int64) @ np.array(props)[:,src].T).reshape(6144,6,2,4)
    pd.DataFrame(entries).to_csv(OUT/"cell_rates.csv",index=False)
    pd.DataFrame(rates).to_csv(OUT/"cell_histograms.csv.gz",index=False)
    for p in props:
        p[src] = 0
    assert manifest.block.tolist()==list(range(1,6145))
    jobs = list(zip(manifest.block,manifest.raw_sha256))
    with ProcessPoolExecutor(workers,initializer=init,initargs=(props,)) as pool:
        back = np.stack(list(pool.map(background,jobs,chunksize=12)))
    total = mb+back[:,:,None,:]
    np.testing.assert_array_equal(mb[...,2]-mb[...,3],mb_signed)
    np.testing.assert_array_equal(total[...,2]-total[...,3],signed)
    np.savez_compressed(OUT/"input_blocks.npz",block=manifest.block.to_numpy(),duration=[d for d,_ in COND],
        recipient=[o for _,o in COND],donor=["A","B"],units=UNIT,mbon=mb,total=total,source_silent=silence[0],target_silent=silence[1])
    num = np.concatenate([np.stack(silence,axis=-1),mb.sum(axis=2)],axis=2)
    den = np.concatenate([np.full((6144,6,2),192),total.sum(axis=2)],axis=2)
    def ratios(weights):
        v = (weights @ num.reshape(6144,-1)).reshape(-1,6,6)
        c = (weights @ den.reshape(6144,-1)).reshape(-1,6,6)
        val = np.divide(v,c,where=c>0,out=np.full_like(v,np.nan,dtype=float))
        return np.mean(val,axis=1)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(0,DRAWS,40):
        sample = rng.integers(6144,size=(40,6144))
        w = np.vstack([np.bincount(x,minlength=6144) for x in sample]).astype(float)
        boot.extend(ratios(w))
    point = ratios(np.ones((1,6144)))[0]
    lo,hi = np.percentile(boot,[2.5,97.5],axis=0)
    summary=pd.DataFrame(dict(metric=["source_cell_presentation_silent","target_cell_presentation_silent"]+["mbon_fraction_"+k for k in UNIT],
        numerator=num.sum(axis=(0,1)),denominator=den.sum(axis=(0,1)),estimate=point,lo95=lo,hi95=hi))
    summary.to_csv(OUT/"population_summary.csv",index=False)
    print(summary.to_string(index=False))
    tab=pd.DataFrame(entries)
    for pop,df in tab.groupby("population"):
        print(pop,"completely silent:",int((df.spikes==0).sum()),"cell mean HZ quartiles:",np.percentile(df.mean_hz,[25,50,75]))
    print("Verified aggregate signed input totals for all 73728 presentations",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    run(parser.parse_args().workers)
