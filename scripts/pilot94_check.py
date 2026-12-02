"""Check archived outputs with direct block sampling, optionally repeat Pilot 38 training."""
import argparse
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from pilot94_common import OUT,N,read,write_json,sha
import pilot94_fit as fit


def refit():
    with TemporaryDirectory(prefix='flygwt-pilot94-') as directory:
        tmp=Path(directory)
        for name in ('PLAN.md','protocol.json'):
            copy2(OUT/name,tmp/name)
        fit.OUT=tmp
        try:
            fit.run()
        finally:
            fit.OUT=OUT
        for f in ('frozen_readers.npz','oof_scores.npz'):
            with np.load(OUT/f) as orig,np.load(tmp/f) as new:
                assert set(orig.files)==set(new.files)
                for key in orig.files:
                    np.testing.assert_array_equal(orig[key],new[key])
        for f in ('optimizer.csv','training_cv.csv','loss_curves.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(OUT/f),pd.read_csv(tmp/f))
        print('Independent training reproduced all frozen arrays, OOF scores and optimization records.',flush=True)


def check():
    result=read(OUT/'comparison.json')
    lock=read(OUT/'training_lock.json')
    assert result['training_lock']==sha(OUT/'training_lock.json') and lock['frozen_utc']<result['evaluated_utc']
    for name,digest in lock['products'].items():
        assert sha(OUT/name)==digest
    pair=pd.read_csv(OUT/'reader_pairs.csv.gz')
    assert len(pair)==36864 and not pair.duplicated(['block','duration_ms','recipient']).any()
    credit=pair[['ridge_credit','MLP_credit']].to_numpy().reshape(N,6,2)
    rates=credit.mean(1)
    hist=pd.read_csv(OUT/'histogram.csv').set_index('group')
    blocks=pd.read_csv(OUT/'histogram_by_block.csv.gz')
    assert blocks['all'].sum()==3538944 and blocks.changed.sum()==1057469
    j=np.stack([blocks.abs_1,blocks.changed],axis=1)
    bts=[]
    for seed,arr in [(9401,j),(9402,rates)]:
        rng=np.random.default_rng(seed)
        sums=[]
        for _ in range(100):
            ix=rng.integers(N,size=(100,N))
            sums.append(arr[ix].sum(1))
        bts.append(np.concatenate(sums))
    h,r=bts
    np.testing.assert_allclose(np.quantile(h[:,0]/h[:,1],[.025,.975]),hist.loc['abs_1',['share_changed_lo95','share_changed_hi95']])
    np.testing.assert_allclose(np.quantile(100*(r[:,1]-r[:,0])/N,[.025,.975]),[result['lo95_pp'],result['hi95_pp']],rtol=1e-11)
    summary=pd.read_csv(OUT/'reader_results.csv')
    for i in range(2):
        np.testing.assert_allclose(np.quantile(r[:,i]/N,[.025,.975]),summary.loc[i,['lo95','hi95']].to_numpy(float))
    assert hist.loc[hist.abs_delta.notna(),'count'].sum()==3538944
    assert len(pd.read_csv(OUT/'reader_blocks.csv.gz'))==N
    write_json(OUT/'checks.json',dict(blocks=N,physical_pair_keys=len(pair),bootstrap_direct_index_draws_per_endpoint=10000,
        raw_training_audit=sha(OUT/'raw_train_audit.json'),raw_test_audit=sha(OUT/'raw_test_audit.json'),
        training_lock=sha(OUT/'training_lock.json'),reader_comparison=sha(OUT/'comparison.json'),histogram=sha(OUT/'histogram.csv'),
        historical_ridge_wins=result['historical_wins']))
    print('Paired estimates, direct-index bootstrap intervals and archive products verified.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--refit',action='store_true')
    args=parser.parse_args()
    if args.refit:
        refit()
    check()
