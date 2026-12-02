"""Fit predefined context and latency probes on Pilot 38, freeze, then score Pilot 92."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from pilot93_archive import OUT, R, STAGE, CONDS, TARGET, sha, save, summary
from fit_pilot_46 import symmetric_ridge
from referee_models import credit


def extract(args):
    path, checksum = args
    assert sha(path) == checksum, path
    counts = np.empty((6, 2, 96), np.int16)
    fine = np.empty((6, 2, 192))
    with np.load(path) as z:
        for ci,(duration, odor) in enumerate(CONDS):
            for si,state in enumerate("AB"):
                codes = z[f"target_{duration}_{odor}_{state}"]
                assert np.all(np.diff(codes) > 0) and np.all((codes >= 0) & (codes < 2500*96))
                late = codes[codes.searchsorted(1250*96):]
                cells = late % 96
                counts[ci,si] = np.bincount(cells, minlength=96)
                first = np.full(96, 1250)
                np.minimum.at(first,cells,late//96 - 1250)
                silent = first == 1250
                fine[ci,si] = np.r_[np.where(silent,0,first)*.1,silent]
    return counts,fine


def read_blocks(files):
    with ThreadPoolExecutor(max_workers=6) as pool:
        n,lat = zip(*pool.map(extract,files))
    return np.stack(n),np.stack(lat)


def fit(x):
    s,w = symmetric_ridge(x,[10.])
    return s, w[:,0]/s


def run(refit=False):
    p38 = R/'pilot_38'
    manifest = pd.read_csv(p38/'block_manifest.csv')
    np.testing.assert_array_equal(manifest.block, np.arange(1,6145))
    weight_path = OUT/'reader_new_weights.npz'
    lock = OUT/'training_lock.json'
    config = dict(plan=sha(OUT/'PLAN.md'), train_manifest=sha(p38/'block_manifest.csv'),
                  training_blocks=6144, penalty=10, latency='first emission minus 500 ms; silent=0 plus separate indicator',
                  training_contrasts=sha(R/'pilot_46/training_contrasts.npz'), tolerance=1e-10)
    if lock.exists():
        assert json.loads(lock.read_bytes()) == dict(config,weights=sha(weight_path))
    if refit or not lock.exists():
        counts,lat = read_blocks([(p38/'transfer'/f'block_{row.block:03d}.npz',row.transfer_sha)
                                 for row in manifest.itertuples()])
        delta = counts[:,:,0]-counts[:,:,1]
        with np.load(R/'pilot_46/training_contrasts.npz') as z:
            np.testing.assert_array_equal(z['target_indices'],TARGET.model_index)
            np.testing.assert_array_equal(delta.reshape(-1,96),z['delta'])
        sc, pooled = fit(delta.reshape(-1,96))
        with np.load(R/'pilot_46/donor_reader.npz') as z:
            np.testing.assert_allclose(pooled,z['raw_coef'],rtol=0,atol=1e-13)
        csc,cond = map(np.stack,zip(*(fit(delta[:,i]) for i in range(6))))
        fsc,fine = fit((lat[:,:,0]-lat[:,:,1]).reshape(-1,192))
        arrays=dict(ids=TARGET.root_id,pooled=pooled,pooled_scale=sc,context=cond,
                    context_scale=csc,fine=fine,fine_scale=fsc)
        if lock.exists():
            with np.load(weight_path) as frozen:
                for label,value in arrays.items():
                    if label=="ids":
                        np.testing.assert_array_equal(frozen[label],value)
                    else:
                        np.testing.assert_allclose(frozen[label],value,rtol=1e-13,atol=1e-13)
        else:
            np.savez_compressed(weight_path,**arrays)
            lock.write_text(json.dumps(dict(config,weights=sha(weight_path)),indent=2)+'\n',encoding='utf-8')
    with np.load(weight_path) as z:
        pooled,cond,fine=[z[k] for k in ('pooled','context','fine')]
    seed=pd.read_csv(STAGE/'test_seeds.csv')
    for cols in [('recipient_seed','donor_seed'),('recipient_drive_sha','donor_drive_sha')]:
        assert set(manifest[list(cols)].to_numpy().ravel()).isdisjoint(seed[list(cols)].to_numpy().ravel())
    test = pd.read_csv(STAGE/'test_manifest.csv')
    np.testing.assert_array_equal(test.block,np.arange(1,385))
    files=[]; confirm=[]
    for row in test.itertuples():
        name=f'block_{row.block:04d}.npz'
        path=STAGE/'test'/name
        assert sha(path)==row.sha256
        with np.load(path) as z:
            files.append((STAGE/'native_test'/name,z['raw_sha256'].item()))
            np.testing.assert_array_equal(z['target_indices'],TARGET.model_index)
            assert z['recipient_drive_sha'].item()==seed.recipient_drive_sha[row.block-1]
            assert z['donor_drive_sha'].item()==seed.donor_drive_sha[row.block-1]
            confirm.append(z['bins'][0].sum(-2).reshape(6,2,96))
    counts,lat = read_blocks(files)
    np.testing.assert_array_equal(counts,np.stack(confirm))
    delta=counts[:,:,0]-counts[:,:,1]
    values=[delta@pooled,np.einsum('bci,ci->bc',delta,cond),(lat[:,:,0]-lat[:,:,1])@fine]
    labels=['pooled_count','context_count','latency_silence']
    hits=np.stack([credit(x) for x in values],axis=-1)
    frame=pd.DataFrame([(b,d,o) for b in range(1,385) for d,o in CONDS],columns=['block','duration_ms','recipient'])
    for i,label in enumerate(labels):
        frame[label+'_score_AminusB']=values[i].ravel()
        frame[label+'_credit']=hits[:,:,i].ravel()
    save('timing_pairs.csv.gz',frame)
    stat=np.concatenate([hits,hits[:,:,1:]-hits[:,:,[0]]],axis=2)
    labels += ['context_minus_pooled','latency_minus_pooled']
    tables=[summary(labels,stat.mean(1)).assign(condition='all',pairs=2304)]
    for i,(d,o) in enumerate(CONDS):
        tables.append(summary(labels,stat[:,i]).assign(condition=f'{d}_{o}',pairs=384))
    save('timing_context.csv',pd.concat(tables))
    ref=pd.read_csv(STAGE/'test_summary.csv').set_index('metric')
    np.testing.assert_allclose(stat.mean((0,1))[0],ref.loc['total_0mV_375ms_rate','estimate'])
    print('Training freeze and held-out event audit passed', flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--refit',action='store_true')
    run(parser.parse_args().refit)
