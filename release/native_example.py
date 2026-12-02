"""Reacquire the native v783 histories and check all trajectories of the distributed block."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
import argparse
import json
import numpy as np
import pandas as pd
from paths import R,BUILD,sha,read
import simulate_pilot_89 as native
from flygwt import config


def reproduce():
    spec=read(R/'pilot_89/protocol.json')
    src=native.acquire(1,spec['recipient_seed'],False)
    donor=native.acquire(1,spec['donor_seed'],True)
    emitted,features=native.emit(src,donor)
    block=R/'pilot_89/raw/block_0001.npz'
    assert sha(block)==pd.read_csv(R/'pilot_89/block_manifest.csv',nrows=1).iloc[0].raw_sha256
    with np.load(block) as z:
        for role,data in [('recipient',src),('donor',donor)]:
            assert native.drive_hash(data)==z[role+'_drive_sha'].item()
            for field,x in data.items():np.testing.assert_array_equal(x,z[f'{role}_{field}'])
        for field,x in {**emitted,**features}.items():np.testing.assert_array_equal(x,z[field])
    return dict(block=1,recipient_conditions=6,physical_presentations=12,own_controls=6,exact_event_arrays=len(emitted),
                exact_feature_arrays=len(features),recipient_state_and_input_arrays=len(src),donor_state_and_input_arrays=len(donor),
                source_archive_sha256=sha(block))


def main():
    spec=read(R/'pilot_89/protocol.json')
    for name in ['Connectivity_783.parquet','Completeness_783.csv']:
        assert sha(config.data_dir()/'shiu'/name)==spec['source_sha256'][name]['sha256']
    source,target,sroots,troots,matrix=native.anatomy()
    ids,net=native.recording.f.p16.p9.read_model()
    np.testing.assert_array_equal(ids[source],sroots);np.testing.assert_array_equal(ids[target],troots)
    groups=native.recording.f.p6.make_groups(pd.read_csv(R/'pilot_06/cell_ids.csv'))
    with TemporaryDirectory() as tmp:
        for name in ['indptr','indices','weights']:np.save(Path(tmp)/(name+'.npy'),getattr(net,name))
        with ProcessPoolExecutor(1,initializer=native.initialize,initargs=(tmp,groups,(source,target,sroots,troots),matrix)) as pool:
            result=pool.submit(reproduce).result()
    BUILD.mkdir(exist_ok=True)
    (BUILD/'native_block.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
