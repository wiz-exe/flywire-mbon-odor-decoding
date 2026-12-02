"""Independent all-block emission recount and descriptive 25-ms occupancy in Pilot 89."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from pilot93_archive import OUT,P89,CONDS,TARGET,sha,save


def extract(row):
    block,checksum=row
    path=P89/'raw'/f'block_{block:04}.npz'
    assert sha(path)==checksum
    bins=np.empty((6,2,5,96),np.int16)
    with np.load(path) as z:
        for j,(d,o) in enumerate(CONDS):
            for k,s in enumerate('AB'):
                code=z[f'target_{d}_{o}_{s}']
                assert np.all(np.diff(code)>0) and np.all((code>=0)&(code<2500*96))
                late=code[code.searchsorted(1250*96):]
                slots=(late//96-1250)//250*96 + late%96
                bins[j,k]=np.bincount(slots,minlength=480).reshape(5,96)
    return bins


def main():
    manifest=pd.read_csv(P89/'block_manifest.csv')
    np.testing.assert_array_equal(manifest.block,np.arange(1,6145))
    lock=json.loads((P89/'extraction.json').read_bytes())
    assert sha(P89/'block_manifest.csv')==lock['manifest'] and sha(P89/'test_features.npz')==lock['features']
    with np.load(P89/'test_features.npz') as z:
        ref=z['target_counts'].reshape(6144,6,2,96)
        np.testing.assert_array_equal(z['target_root_ids'],TARGET.root_id)
    joint=np.zeros((6,5,96,4),np.int64)
    n=0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for b,bins in enumerate(pool.map(extract,manifest[['block','raw_sha256']].itertuples(index=False,name=None))):
            counts=bins.sum(axis=2)
            np.testing.assert_array_equal(counts,ref[b])
            n+=(counts[:,0]!=counts[:,1]).sum()
            state=(bins[:,0]>0).astype(int)*2+(bins[:,1]>0)
            for code in range(4):
                joint[:,:,:,code]+=state==code
    assert n==pd.read_csv(OUT/'primary.csv').numerator.iloc[0]
    tabs=[]
    for k,arr in enumerate([*joint,joint.sum(0)]):
        d,o=CONDS[k] if k<6 else ('all','all')
        for step,unit in enumerate(arr):
            z,b,a,both=unit.T
            denom=z+b+a+both
            tabs.append(TARGET[['root_id','cell_type','side']].assign(duration_ms=d,recipient=o,
              bin_start_ms=500+25*step,pairs=denom,A_zero=z+b,A_one=a+both,B_zero=z+a,B_one=b+both,
              both_zero=z,only_A=a,only_B=b,both_one=both,both_one_rate=both/denom,changed_rate=(a+b)/denom))
    save('p89_occupancy.csv.gz',pd.concat(tabs))
    (OUT/'event_check.json').write_text(json.dumps(dict(blocks=6144,presentations=73728,individual_target_counts_exact=ref.size,
        cell_pairs=ref.size//2,unequal_counts=int(n),raw_manifest=lock['manifest'],addendum=sha(OUT/'OLAY_DENETIMI.md')),indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
