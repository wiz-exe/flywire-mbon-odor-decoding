"""Pre-analysis files, cohort keys and shared definitions for the two archive controls."""
from pathlib import Path
from datetime import datetime, timezone
import importlib.metadata as md
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
OUT=R/'pilot_94'
TR=R/'pilot_38'
HIST=R/'pilot_46'
TE=R/'pilot_89'
P93=R/'pilot_93'
CONDS=[(d,o) for d in (125,250,375) for o in 'AB']
N=6144
TOL=1e-10
FOLD_SEED=2027010604


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def hits(score):
    return (score>TOL).astype(float)+0.5*(np.abs(score)<=TOL)


def seeds():
    cols=['block','recipient_seed','donor_seed','recipient_drive_sha','donor_drive_sha']
    frames=[pd.read_csv(p/'block_manifest.csv',usecols=cols) for p in (TR,TE)]
    folds=pd.read_csv(HIST/'training_folds.csv')
    original=np.empty(N,dtype=int)
    original[np.random.default_rng(FOLD_SEED).permutation(N)]=np.arange(N)%6
    np.testing.assert_array_equal(original,folds.fold)
    pd.testing.assert_frame_equal(frames[0][['block','recipient_drive_sha','donor_drive_sha']],folds.drop(columns='fold'))
    ref=pd.read_csv(TE/'seeds.csv')[cols]
    pd.testing.assert_frame_equal(ref,frames[1])
    for df in frames:
        np.testing.assert_array_equal(df.block,np.arange(1,N+1))
        assert pd.unique(df[['recipient_drive_sha','donor_drive_sha']].values.ravel()).size==2*N
    for fields in (['recipient_seed','donor_seed'],['recipient_drive_sha','donor_drive_sha']):
        assert set(frames[0][fields].values.ravel()).isdisjoint(frames[1][fields].values.ravel())
    return pd.concat([frames[0].assign(cohort=38,fold=original),frames[1].assign(cohort=89,fold=-1)],ignore_index=True)


def setup():
    paths=['scripts/fit_pilot_46.py','scripts/fit_pilot_47.py','scripts/run_pilot_41.py',
           'scripts/pilot93_archive.py','scripts/pilot93_p89_events.py','scripts/simulate_pilot_89.py','scripts/replay_pilot_34.py',
           'results/pilot_93/YONTEM.md','results/pilot_93/cell_differences.npz','results/pilot_93/event_check.json',
           'results/pilot_46/protocol.json','results/pilot_46/training_lock.json','results/pilot_46/donor_reader.npz',
           'results/pilot_89/extraction.json','results/pilot_89/seed_audit.json','results/pilot_89/drive_independence.json',
           'results/pilot_89/seeds.csv','results/pilot_89/block_manifest.csv','results/pilot_89/test_features.npz',
           'results/pilot_89/raw_check.json','results/pilot_38/drive_check.json']
    hist=read(HIST/'training_lock.json')
    paths += ['results/'+p for p in hist['source_files']]
    paths += ['results/pilot_46/'+p for p in hist['training_files']]
    rows=[dict(path=p,bytes=(ROOT/p).stat().st_size,sha256=sha(ROOT/p)) for p in sorted(set(paths))]
    dig={r['path']:r['sha256'] for r in rows}
    for name,h in hist['source_files'].items():
        assert dig['results/'+name]==h
    for name,h in hist['training_files'].items():
        assert dig['results/pilot_46/'+name]==h
    assert hist['reader']==dig['results/pilot_46/donor_reader.npz'] and hist['fit_code']==dig['scripts/fit_pilot_46.py']
    ex=read(TE/'extraction.json')
    assert dig['results/pilot_89/block_manifest.csv']==ex['manifest'] and dig['results/pilot_89/test_features.npz']==ex['features']
    assert ex['target_emission_steps']==[5000,6250] and ex['dt_ms']==.1
    versions={k:md.version(k) for k in ['numpy','scipy','scikit-learn','pandas','matplotlib','joblib','threadpoolctl']}
    assert versions['scikit-learn']=='1.8.0'
    out=OUT/'protocol.json'
    cohort=seeds()
    if out.exists():
        spec=read(out)
        assert sha(OUT/'PLAN.md')==spec['plan'] and sha(OUT/'cohort_seeds.csv')==spec['cohort_seeds']
        assert sha(OUT/'source_files.csv')==spec['sources']
        pd.testing.assert_frame_equal(pd.DataFrame(rows),pd.read_csv(OUT/'source_files.csv'))
        pd.testing.assert_frame_equal(cohort.reset_index(drop=True),pd.read_csv(OUT/'cohort_seeds.csv'))
        return
    assert not (OUT/'training_lock.json').exists()
    pd.DataFrame(rows).to_csv(OUT/'source_files.csv',index=False)
    cohort.to_csv(OUT/'cohort_seeds.csv',index=False)
    write_json(out,dict(created_utc=datetime.now(timezone.utc).isoformat(),plan=sha(OUT/'PLAN.md'),
              sources=sha(OUT/'source_files.csv'),cohort_seeds=sha(OUT/'cohort_seeds.csv'),versions=versions,python=sys.version,
              train=38,test=89,fold_seed=FOLD_SEED,mlp_seed=9301,histogram_seed=9401,reader_seed=9402,
              bootstrap_draws=10000,blocks_per_cohort=N,physical_pairs_per_cohort=6*N,tolerance=TOL))


if __name__=='__main__':
    setup()
