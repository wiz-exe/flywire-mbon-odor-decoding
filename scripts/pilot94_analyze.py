"""Histogram of integer contrasts and a paired evaluation of two frozen rankings."""
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pilot94_common import OUT,N,TOL,CONDS,HIST,P93,TR,read,write_json,sha,hits
from pilot94_fit import score_odd


def draws(block_totals,seed):
    """Sum the same sampled blocks for all columns, retaining each block's complete payload."""
    assert block_totals.shape[0]==N
    rng=np.random.default_rng(seed)
    totals=np.asarray(block_totals,dtype=np.float64)
    out=[]
    for _ in range(100):
        index=rng.integers(N,size=(100,N))
        mult=np.bincount((index+N*np.arange(100)[:,None]).ravel(),minlength=100*N).reshape(100,N)
        out.append(mult@totals)
    return np.concatenate(out)


def interval(x):
    return np.quantile(x,[.025,.975])


def histogram(delta):
    ab=np.abs(delta)
    maximum=int(ab.max())
    labels=[f'abs_{k}' for k in range(maximum+1)]+['plus_1','minus_1','abs_ge_2']
    block=np.stack([(ab==k).sum((1,2)) for k in range(maximum+1)]+[
        (delta==1).sum((1,2)),(delta==-1).sum((1,2)),(ab>=2).sum((1,2))],axis=1)
    base=block[:,:maximum+1].sum(1)
    assert np.all(base==6*96) and base.sum()==3538944 and block[:,0].sum()==2481475
    changed=base-block[:,0]
    assert changed.sum()==1057469 and np.all(block[:,1]+block[:,-1]==changed)
    frame=pd.DataFrame(block,columns=labels)
    frame.insert(0,'block',np.arange(1,N+1))
    frame['all']=base
    frame['changed']=changed
    frame.to_csv(OUT/'histogram_by_block.csv.gz',index=False)
    boot=draws(np.column_stack([block,base,changed]),9401)
    rows=[]
    for i,group in enumerate(labels):
        n=int(block[:,i].sum())
        row=dict(group=group,count=n,all_pairs=int(base.sum()),changed_pairs=int(changed.sum()),
            share_all=n/base.sum(),share_all_lo95=interval(boot[:,i]/boot[:,-2])[0],share_all_hi95=interval(boot[:,i]/boot[:,-2])[1])
        if i!=0:
            lo,hi=interval(boot[:,i]/boot[:,-1])
            row.update(share_changed=n/changed.sum(),share_changed_lo95=lo,share_changed_hi95=hi)
        if i<=maximum:
            row['abs_delta']=i
            row['positive']=int((delta==i).sum()) if i else 0
            row['negative']=int((delta==-i).sum()) if i else 0
        rows.append(row)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'histogram.csv',index=False)
    vals=table.iloc[:maximum+1]
    fig,ax=plt.subplots(figsize=(7.8,4.4),layout='constrained')
    ax.bar(vals.abs_delta,vals['count'],width=.66,color=['#8999A5','#006E70']+['#355878']*(maximum-1))
    ax.set(yscale='log',ylim=(.7,vals['count'].max()*5),xticks=range(maximum+1),
           xlabel='İki donör arasındaki mutlak ateşleme sayısı farkı  |Δ|',
           ylabel='Hücre–çifti sayısı (logaritmik ölçek)')
    for k,v in enumerate(vals['count']):
        if v>0: ax.annotate(f'{int(v):,}'.replace(',','.'),(k,v),xytext=(0,5),textcoords='offset points',ha='center',fontsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.18)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'histogram.png',dpi=190)
    plt.close(fig)


def evaluate(delta):
    wpath=OUT/'frozen_readers.npz'
    lock=read(OUT/'training_lock.json')
    assert sha(wpath)==lock['products']['frozen_readers.npz']
    assert sha(HIST/'donor_reader.npz')==read(HIST/'training_lock.json')['reader']
    x=delta.reshape(-1,96)
    target=pd.read_csv(TR/'targets.csv')
    with np.load(HIST/'donor_reader.npz') as old:
        np.testing.assert_array_equal(old['target_root_ids'],target.root_id)
        hist_score=x@old['raw_coef']
    historical=hits(hist_score)
    assert (historical==1).sum()==18491 and (historical==.5).sum()==0
    with np.load(wpath) as z:
        np.testing.assert_array_equal(z['target_root_ids'],target.root_id)
        np.testing.assert_array_equal(z['target_indices'],target.model_index)
        ridge=x@z['ridge_raw_coef']
        np.testing.assert_array_equal(hits(ridge),historical)
        neural=score_odd(x/z['scale'],dict(z))
    scores={'ridge':ridge,'MLP':neural}
    pairs=pd.DataFrame([(b,d,o) for b in range(1,N+1) for d,o in CONDS],columns=['block','duration_ms','recipient'])
    pairs['historical_ridge_score']=hist_score
    blocks=pd.DataFrame(dict(block=np.arange(1,N+1),physical_pairs=6))
    values=[]; rows=[]
    for key,score in scores.items():
        pairs[key+'_score']=score
        hit=hits(score).reshape(N,6)
        pairs[key+'_credit']=hit.ravel()
        for kind,val in [('wins',hit==1),('ties',hit==.5),('losses',hit==0),('credit',hit)]:
            blocks[key+'_'+kind]=val.sum(1)
        values.extend([hit.sum(1),(hit==.5).sum(1)])
    blocks['MLP_minus_ridge_credit']=blocks.MLP_credit-blocks.ridge_credit
    blocks['MLP_minus_ridge_pp']=100*blocks.MLP_minus_ridge_credit/6
    values.append(blocks.MLP_minus_ridge_credit)
    boot=draws(np.column_stack(values),9402)
    denominator=len(pairs)
    for j,key in enumerate(scores):
        low,high=interval(boot[:,2*j]/denominator)
        tlo,thi=interval(boot[:,2*j+1])
        credit=blocks[key+'_credit'].sum()
        rows.append(dict(reader=key,pairs=denominator,wins=int(blocks[key+'_wins'].sum()),ties=int(blocks[key+'_ties'].sum()),
                         losses=int(blocks[key+'_losses'].sum()),credit=credit,rate=credit/denominator,lo95=low,hi95=high,
                         above_chance=bool(low>.5),ties_lo95=tlo,ties_hi95=thi))
    diff=100*blocks.MLP_minus_ridge_credit.sum()/denominator
    lo,hi=interval(100*boot[:,-1]/denominator)
    histogram_counts=pd.read_csv(OUT/'histogram.csv').set_index('group')['count']
    assert histogram_counts['abs_1']==histogram_counts['plus_1']+histogram_counts['minus_1']
    pd.DataFrame(rows).to_csv(OUT/'reader_results.csv',index=False)
    pairs.to_csv(OUT/'reader_pairs.csv.gz',index=False)
    blocks.to_csv(OUT/'reader_blocks.csv.gz',index=False)
    conditions=pairs.groupby(['duration_ms','recipient']).agg(pairs=('block','size'),MLP=('MLP_credit','mean'),ridge=('ridge_credit','mean')).reset_index()
    conditions['difference_pp']=100*(conditions.MLP-conditions.ridge)
    np.testing.assert_allclose(conditions.difference_pp.mean(),diff,atol=1e-13)
    conditions.to_csv(OUT/'reader_conditions.csv',index=False)
    write_json(OUT/'comparison.json',dict(evaluated_utc=datetime.now(timezone.utc).isoformat(),training_lock=sha(OUT/'training_lock.json'),
            difference_pp=diff,lo95_pp=lo,hi95_pp=hi,superiority=bool(lo>0),historical_wins=18491,
            ridge_decisions_matching_historical=denominator,ridge_max_abs_score_difference=float(abs(ridge-hist_score).max()),
            max_antisymmetry_error=0.,zero_contrast_score=0.,physical_pairs=denominator,blocks=N))


if __name__=='__main__':
    for role in ['train','test']:
        assert read(OUT/f'raw_{role}_audit.json')['exact_signed_cell_pairs']==3538944
    with np.load(P93/'cell_differences.npz') as z:
        delta=z['count_A_minus_B']
    histogram(delta)
    evaluate(delta)
