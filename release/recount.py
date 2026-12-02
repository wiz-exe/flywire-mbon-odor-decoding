"""Recompute source spikes, target spikes and signed input from the archived events."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from paths import R,BUILD,sha,read
from check_pilot_35 import edge_sums
from pilot_90_statistics import _rank_bounds
from pilot94_common import hits
from pilot94_fit import score_odd

P=R/'pilot_89'
CONDS=[(d,o) for d in (125,250,375) for o in 'AB']


def initialize():
    global mb,tgt,marked,mat,edge_data
    mb,tgt=[pd.read_csv(R/'pilot_34'/f).model_index.to_numpy() for f in ('mbons.csv','targets.csv')]
    edges=pd.read_csv(R/'pilot_34/target_inputs.csv.gz')
    size=read(R/'pilot_23/anatomy.json')['network_cells']
    marked=np.zeros(size,bool);marked[mb]=True
    idx=np.searchsorted(tgt,edges.post)
    np.testing.assert_array_equal(tgt[idx],edges.post)
    sparse=csr_matrix((edges.signed_synapses.to_numpy(np.int64),(edges.pre,idx)),shape=(size,96))
    mat=sparse[mb].toarray()
    edge_data=(sparse.indptr,sparse.indices,sparse.data)


def recount(args):
    f,digest=args
    assert sha(f)==digest
    counts=np.empty((6,2,3,96),np.int32)
    with np.load(f) as z:
        np.testing.assert_array_equal(z['target_indices'],tgt)
        np.testing.assert_array_equal(z['source_indices'],mb)
        for i,(d,o) in enumerate(CONDS):
            key=f'{d}_{o}';t=z['recipient_step_'+key];n=z['recipient_cell_'+key]
            eligible=(t>=4982)&(t<6232)&~marked[n]
            bg=edge_sums(t[eligible],n[eligible],*edge_data)[1]
            for k,s in enumerate('AB'):
                for j,(pop,lo,hi) in enumerate([('source',1232,2482),('target',1250,2500)]):
                    v=z[f'{pop}_{key}_{s}']
                    v=v[(v>=lo*96)&(v<hi*96)]
                    counts[i,k,j]=np.bincount(v%96,minlength=96)
                counts[i,k,2]=bg+counts[i,k,0]@mat
        for j,field in enumerate(['source_counts','target_counts','all_signed']):
            np.testing.assert_array_equal(counts[:,:,j],z[field].reshape(6,2,96))
    return counts


def main(args):
    manifest=pd.read_csv(P/'block_manifest.csv')
    if not args.all: manifest=manifest.iloc[:1]
    files=[(args.raw_dir/f'block_{b:04d}.npz',h) for b,h in zip(manifest.block,manifest.raw_sha256)]
    with ProcessPoolExecutor(args.workers,initializer=initialize) as pool:
        data=np.stack(list(pool.map(recount,files,chunksize=8)))
    src,spike,chem=(data[:,:,:,i,:] for i in range(3))
    with np.load(R/'pilot_93/cell_differences.npz') as z:
        delta=spike[:,:,0]-spike[:,:,1]
        np.testing.assert_array_equal(delta,z['count_A_minus_B'][:len(data)])
        np.testing.assert_array_equal(chem[:,:,0]-chem[:,:,1],z['input_A_minus_B'][:len(data)])
    scores={}
    for k,p,f,x in [('source',49,'source_reader',src),('chemical',51,'logistic_reader',chem),('spike',53,'logistic_reader',spike),('pair_chem',48,'input_reader',chem),('pair_spike',46,'donor_reader',spike)]:
        with np.load(R/f'pilot_{p}'/(f+'.npz')) as w:
            ids=pd.read_csv(R/'pilot_34'/('mbons.csv' if k=='source' else 'targets.csv')).root_id
            np.testing.assert_array_equal(w[('source' if k=='source' else 'target')+'_root_ids'],ids)
            scores[k]=x@w['raw_coef']+(w['raw_intercept'].item() if 'raw_intercept' in w else 0.)
    def rank(s):return hits(s[:,:,0]-s[:,:,1])
    def single(s,cut=0):
        return (hits(s[:,:,0]-cut)+hits(cut-s[:,:,1])).mean()/2
    with np.load(R/'pilot_50/thresholds.npz') as th: cut=th['source_threshold'].item()
    with np.load(R/'pilot_94/frozen_readers.npz') as w: neural=hits(score_odd(delta.reshape(-1,96)/w['scale'],dict(w))).mean()
    stats=dict(blocks=len(data),cell_counts_exact=int(spike.size),verified_signed_input_vectors=int(chem.size/96),
       changed_cells=int((delta!=0).sum()),one_spike=int((abs(delta)==1).sum()),MLP_rate=neural,
       source_single=single(scores['source'],cut),chemical_single=single(scores['chemical']),target_single=single(scores['spike']),
       chemical_minus_spike_pp=100*(single(scores['chemical'])-single(scores['spike'])),
       chemical_wins=int(rank(scores['pair_chem']).sum()),spike_wins=int(rank(scores['pair_spike']).sum()))
    if args.all:
        for key in ['chemical','pair_chem']:
            s=scores[key]; same=rank(s).sum(); cross=0.
            for i in range(6):
                a,b=s[:,i,:].T
                low,hi=_rank_bounds(a,np.sort(b),1e-10)
                cross+=((low+hi)*.5).sum()
            diff=(cross-same)/(6*len(data)*(len(data)-1))
            stats[key+'_pairing_gain_pp']=100*(same/(6*len(data))-diff)
        expected=pd.read_csv(R/'pilot_90/summary.csv').query("duration_ms=='all' and metric=='pairing_gain'").set_index('reader')
        for key,reader in [('chemical','pilot51'),('pair_chem','pilot48')]:
            np.testing.assert_allclose(stats[key+'_pairing_gain_pp'],100*expected.loc[reader,'estimate'],atol=1e-10)
        assert (stats['chemical_wins'],stats['spike_wins'])==(22763,18491)
        np.testing.assert_allclose(stats['chemical_minus_spike_pp'],100*pd.read_csv(P/'primary_result.csv').estimate.item())
        np.testing.assert_allclose(stats['MLP_rate'],pd.read_csv(R/'pilot_94/reader_results.csv').query("reader=='MLP'").rate.item())
        assert (stats['changed_cells'],stats['one_spike'])==(1057469,827020)
    BUILD.mkdir(exist_ok=True)
    (BUILD/('raw_full.json' if args.all else 'raw_sample.json')).write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--raw-dir',type=Path,default=P/'raw')
    cli.add_argument('--all',action='store_true')
    cli.add_argument('--workers',type=int,default=6)
    main(cli.parse_args())
