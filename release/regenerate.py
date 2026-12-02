"""Regenerate Pilot 89 raw blocks into a separate build directory with the original engine."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from paths import R,BUILD,sha,read
from native_example import native,config


def initialize(folder,groups,axes,matrix,out):
    native.initialize(folder,groups,axes,matrix)
    native.OUT=out


def main(args):
    original=R/'pilot_89'
    spec=read(original/'protocol.json')
    for name in ('Connectivity_783.parquet','Completeness_783.csv'):
        if sha(config.data_dir()/'shiu'/name)!=spec['source_sha256'][name]['sha256']:
            raise ValueError(f'Upstream checksum mismatch: {name}')
    table=pd.read_csv(original/'block_manifest.csv').iloc[:args.blocks]
    out=args.output.resolve()
    if out==original.resolve() or R.resolve() in out.parents:
        raise ValueError('Choose a separate output directory outside results/.')
    (out/'raw').mkdir(parents=True,exist_ok=True)
    ph,runner=sha(original/'protocol.json'),sha(Path(native.__file__))
    assert runner==read(original/'extraction.json')['code']
    src,tgt,sroots,troots,matrix=native.anatomy()
    ids,net=native.recording.f.p16.p9.read_model()
    np.testing.assert_array_equal(ids[src],sroots);np.testing.assert_array_equal(ids[tgt],troots)
    groups=native.recording.f.p6.make_groups(pd.read_csv(R/'pilot_06/cell_ids.csv'))
    jobs=[]
    for row in table.itertuples():
        path=out/'raw'/f'block_{row.block:04d}.npz'
        if path.exists() and sha(path)!=row.raw_sha256:
            raise ValueError(f'Existing block has a different checksum: {path}')
        jobs.append((row.block,row.recipient_seed,row.donor_seed,ph,runner,row.recipient_drive_sha,row.donor_drive_sha))
    with TemporaryDirectory() as folder:
        for k in ('indptr','indices','weights'):np.save(Path(folder)/(k+'.npy'),getattr(net,k))
        with ProcessPoolExecutor(args.workers,initializer=initialize,initargs=(folder,groups,(src,tgt,sroots,troots),matrix,out)) as pool:
            for i,b in enumerate(pool.map(native.simulate,jobs)):
                file=out/'raw'/f'block_{b:04d}.npz'
                if sha(file)!=table.iloc[i].raw_sha256:
                    raise ValueError(f'Block {b} differs from the frozen raw-file hash; inspect software versions and arrays.')
    (out/'verification.json').write_text(json.dumps(dict(verified_frozen_block_hashes=len(table),original_manifest=sha(original/'block_manifest.csv')),indent=2)+'\n')
    print(f'{len(table)} regenerated native block(s) matched the frozen SHA-256 manifest.')

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--blocks',type=int,default=1)
    cli.add_argument('--workers',type=int,choices=range(1,33),default=6)
    cli.add_argument('--output',type=Path,default=BUILD/'regenerated')
    args=cli.parse_args()
    if not 1<=args.blocks<=6144:cli.error('--blocks must be in [1,6144]')
    main(args)
