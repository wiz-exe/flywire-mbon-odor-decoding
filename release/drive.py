"""Recalculate the Figure 4 rates and intervals with the frozen count and temporal readers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
from paths import R,BUILD,read,sha
import referee_experiment as experiment
from referee_models import evaluate_common,credit

P=R/'pilot_92/stage_4'


def raw_block(args):
    path,b=args
    with np.load(P/'test'/path.name) as expected,np.load(path) as z:
        assert sha(path)==expected['raw_sha256'].item()
        assert expected['block'].item()==b
        rec={k[10:]:z[k] for k in z.files if k.startswith('recipient_')}
        log={k:z[k] for k in z.files if k.startswith(('source_','target_')) and k.rsplit('_',1)[-1] in ('A','B')}
        bins,src=experiment.run_targets(rec,log)
        np.testing.assert_array_equal(bins,expected['bins'])
        np.testing.assert_array_equal(src,expected['source_counts'])
    return b


def main(args):
    freeze=read(P/'frozen.json')
    manifest=pd.read_csv(P/'test_manifest.csv')
    assert manifest.block.tolist()==list(range(1,385))
    allbins=[]
    for row in manifest.itertuples():
        path=P/'test'/f'block_{row.block:04d}.npz'
        assert sha(path)==row.sha256
        with np.load(path) as file:
            assert file['block'].item()==row.block
            allbins.append(file['bins'])
    if args.native_dir:
        with ProcessPoolExecutor(args.workers,initializer=experiment.native.replay.setup) as pool:
            assert list(pool.map(raw_block,[(args.native_dir/f'block_{b:04d}.npz',b) for b in manifest.block]))==manifest.block.tolist()
    bins=np.stack(allbins)
    gaps,_=evaluate_common(bins,'presence')
    credits=credit(gaps)
    r=freeze['regime']
    diffs=np.stack([(credits[:,0,:,:,1]-credits[:,0,:,:,0]).mean((1,2)),(credits[:,r,:,:,0]-credits[:,0,:,:,0]).mean((1,2))],axis=1)
    rates=8*bins.sum(axis=-2).mean(axis=(2,3,4,5))[:,[0,r]]
    x=np.column_stack([diffs,rates,rates[:,1]-rates[:,0]])
    draws=np.random.default_rng(freeze['bootstrap_seed']).integers(384,size=(10000,384))
    lo,hi=np.quantile(x[draws].mean(1),[.025,.975],axis=0)
    checked=np.column_stack([x.mean(0),lo,hi])
    ref=pd.read_csv(P/'test_summary.csv').set_index('metric')
    rows=ref.loc[['primary_temporal_minus_total_zero','primary_selected_tonic_minus_zero','mean_spikes_Hz_0mV_375ms','mean_spikes_Hz_5mV_500ms'],['estimate','lo95','hi95']].to_numpy()
    rate_change=pd.read_csv(P/'firing_change.csv')[['estimate','lo95','hi95']].to_numpy()
    np.testing.assert_allclose(checked,np.vstack([rows,rate_change]),atol=1e-11,rtol=0)
    np.testing.assert_allclose(checked[:2],pd.read_csv(R/'pilot_93/p92_primary_controls.csv')[['estimate','lo95','hi95']],atol=1e-13)
    result=dict(blocks=384,pairs=2304,bootstrap_draws=10000,raw_native_blocks_replayed=384 if args.native_dir else 0,
        temporal_minus_total_pp=(100*checked[0]).tolist(),tonic_minus_zero_pp=(100*checked[1]).tolist(),
        zero_hz=checked[2].tolist(),drive_hz=checked[3].tolist(),change_hz=checked[4].tolist())
    BUILD.mkdir(exist_ok=True)
    (BUILD/('drive_raw.json' if args.native_dir else 'drive.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--native-dir',type=Path);ap.add_argument('--workers',type=int,default=6)
    main(ap.parse_args())
