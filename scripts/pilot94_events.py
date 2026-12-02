"""Audit physical inputs and individual donor spike totals in the two source archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import numpy as np
import pandas as pd
from pilot94_common import OUT,TR,TE,P93,HIST,ROOT,R,N,CONDS,sha,read,write_json
from run_pilot_06 import make_groups

TARGET=pd.read_csv(TR/'targets.csv')
SOURCE=pd.read_csv(TR/'mbons.csv')
CELL_FILE=R/'pilot_06/cell_ids.csv'
assert sha(CELL_FILE)==read(R/'pilot_06/protocol.json')['ids_sha256']
groups=make_groups(pd.read_csv(CELL_FILE))
ALLOWED={o:np.r_[groups[o+'_left'],groups[o+'_right']] for o in 'AB'}


def check_stream(raw,prefix,expected):
    digest=hashlib.sha256()
    for odor in 'AB':
        t=raw[f'{prefix}drive_{odor}_t']
        cells=raw[f'{prefix}drive_{odor}_n']
        # The native stimulus concatenates the two antenna streams in side order.
        assert len(t)==len(cells)>0 and np.all((t>=0)&(t<3750)) and np.isin(cells,ALLOWED[odor]).all()
        for arr in (t,cells):
            digest.update(np.ascontiguousarray(arr))
    assert digest.hexdigest()==expected


def count(raw):
    n=np.empty((6,2,96),np.int16)
    for j,(dur,rec) in enumerate(CONDS):
        for i,s in enumerate('AB'):
            codes=raw[f'target_{dur}_{rec}_{s}']
            assert np.issubdtype(codes.dtype,np.integer) and np.all(np.diff(codes)>0)
            assert np.all((codes>=0)&(codes<2500*96))
            late=codes[codes.searchsorted(1250*96):]
            n[j,i]=np.bincount(late%96,minlength=96)
    return n


def train_block(row):
    name=f'block_{row.block:03d}.npz'
    for role in ('recipient','donor'):
        path=TR/role/name
        assert sha(path)==getattr(row,role+'_sha')
        with np.load(path) as raw:
            np.testing.assert_array_equal(raw['seed'],[getattr(row,role+'_seed'),row.block])
            np.testing.assert_array_equal(raw['targets'],np.r_[SOURCE.model_index,TARGET.model_index])
            check_stream(raw,'',getattr(row,role+'_drive_sha'))
    path=TR/'transfer'/name
    assert sha(path)==row.transfer_sha
    with np.load(path) as raw:
        assert raw['donor_sha'].item()==row.donor_sha and raw['recipient_sha'].item()==row.recipient_sha
        return count(raw)


def test_block(row):
    path=TE/'raw'/f'block_{row.block:04d}.npz'
    assert sha(path)==row.raw_sha256
    with np.load(path) as raw:
        np.testing.assert_array_equal(raw['seeds'],[row.recipient_seed,row.donor_seed,row.block])
        np.testing.assert_array_equal(raw['target_indices'],TARGET.model_index)
        np.testing.assert_array_equal(raw['source_indices'],SOURCE.model_index)
        for role in ('recipient','donor'):
            check_stream(raw,role+'_',getattr(row,role+'_drive_sha'))
            assert raw[role+'_drive_sha'].item()==getattr(row,role+'_drive_sha')
        return count(raw)


def run(mode):
    train=mode=='train'
    manifest=pd.read_csv((TR if train else TE)/'block_manifest.csv')
    np.testing.assert_array_equal(manifest.block,np.arange(1,N+1))
    if train:
        with np.load(HIST/'training_contrasts.npz') as z:
            delta=z['delta'].reshape(N,6,96)
        original=pd.read_csv(R/'pilot_44/trials.csv.gz',usecols=['block','duration_ms','input_odor','state_odor','condition','test_window'])
        with np.load(R/'pilot_44/target_counts.npz') as z:
            np.testing.assert_array_equal(z['target_root_ids'],TARGET.root_id)
            totals=z['target_counts']
        keep=original[(original.test_window=='late') & original.condition.isin(['donor_same','donor_opposite'])]
        ref=np.stack([totals[keep[keep.state_odor==state].index] for state in 'AB'],axis=1).reshape(N,6,2,96)
    else:
        lock=read(OUT/'training_lock.json')
        assert sha(OUT/'frozen_readers.npz')==lock['products']['frozen_readers.npz']
        with np.load(TE/'test_features.npz') as z:
            np.testing.assert_array_equal(z['target_root_ids'],TARGET.root_id)
            np.testing.assert_array_equal(z['target_indices'],TARGET.model_index)
            np.testing.assert_array_equal(z['block'],np.repeat(np.arange(1,N+1),12))
            np.testing.assert_array_equal(z['duration_ms'],np.tile(np.repeat([125,250,375],4),N))
            np.testing.assert_array_equal(z['input_odor'],np.tile(['A','A','B','B'],N*3))
            np.testing.assert_array_equal(z['state_odor'],np.tile(['A','B'],N*6))
            ref=z['target_counts'].reshape(N,6,2,96)
        with np.load(P93/'cell_differences.npz') as z:
            assert set(z.files)=={'count_A_minus_B','input_A_minus_B','arrival_A_minus_B','source_root_ids',
                                 'target_root_ids','block','duration_ms','recipient'}
            for key in ('count_A_minus_B','input_A_minus_B','arrival_A_minus_B'):
                assert z[key].shape==(N,6,96)
            for key,v in [('target_root_ids',TARGET.root_id),('source_root_ids',SOURCE.root_id),('block',manifest.block),
                          ('duration_ms',[d for d,o in CONDS]),('recipient',[o for d,o in CONDS])]:
                np.testing.assert_array_equal(z[key],v)
            delta=z['count_A_minus_B']
            assert delta.dtype==np.int16
    with ThreadPoolExecutor(5) as pool:
        for b,n in enumerate(pool.map(train_block if train else test_block,manifest.itertuples(index=False))):
            np.testing.assert_array_equal(n,ref[b])
            np.testing.assert_array_equal(n[:,0]-n[:,1],delta[b])
    write_json(OUT/f'raw_{mode}_audit.json',dict(cohort=38 if train else 89,blocks=N,verified_physical_drive_hashes=N*2,
        verified_input_odor_streams=N*4,exact_target_counts=N*6*2*96,exact_signed_cell_pairs=N*6*96,
        window_steps=[5000,6250],schema='block x (125A,125B,250A,250B,375A,375B) x 96 targets',
        target_roster_sha256=sha(TR/'targets.csv'),orn_roster_sha256=sha(CELL_FILE),
        manifest=sha((TR if train else TE)/'block_manifest.csv'),signed_feature='target emissions donor A minus donor B'))
    print(mode,'raw archive and external drives verified',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['train','test'])
    run(ap.parse_args().mode)
