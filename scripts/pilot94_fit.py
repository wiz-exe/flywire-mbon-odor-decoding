"""Group-cross-validate on Pilot 38 and freeze the two readers before Pilot 89 evaluation."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from fit_pilot_46 import symmetric_ridge,training_data
from pilot94_common import OUT,HIST,R,N,TOL,CONDS,read,write_json,sha,hits

ALPHAS=(.001,.1,10.)
RIDGE=tuple(read(HIST/'protocol.json')['penalties'])


def train_data():
    with np.load(HIST/'training_contrasts.npz') as z:
        return z['delta'].astype(np.float64)


def net_predict(x,weights):
    return (np.tanh(x@weights['w0']+weights['b0'])@weights['w1']+weights['b1']).ravel()


def odd(x,weights):
    score=(net_predict(x,weights)-net_predict(-x,weights))*.5
    return score


def mlp(x,y,alpha):
    model=MLPRegressor(hidden_layer_sizes=(16,),activation='tanh',solver='adam',loss='squared_error',
            alpha=alpha,batch_size=200,learning_rate_init=.001,max_iter=300,random_state=9301,shuffle=True,
            early_stopping=False,n_iter_no_change=10,tol=1e-4,beta_1=.9,beta_2=.999,epsilon=1e-8)
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter('always')
        model.fit(x,y)
    assert model.out_activation_=='identity'
    w=dict(w0=model.coefs_[0],w1=model.coefs_[1],b0=model.intercepts_[0],b1=model.intercepts_[1])
    np.testing.assert_allclose(net_predict(x[:64],w),model.predict(x[:64]),atol=1e-14)
    status=dict(epochs=model.n_iter_,training_loss=model.loss_,best_loss=model.best_loss_,
          converged=not any(issubclass(a.category,ConvergenceWarning) for a in log),
          warnings=' | '.join(str(a.message) for a in log))
    return w, status, model.loss_curve_


def score_odd(x,w):
    h=odd(x,w)
    np.testing.assert_array_equal(odd(-x,w),-h)
    np.testing.assert_array_equal(odd(np.zeros((1,x.shape[1])),w),[0.])
    assert np.isfinite(h).all()
    return h


def fold_run(fold):
    with threadpool_limits(1):
        x=train_data()
        idx=np.repeat(pd.read_csv(HIST/'training_folds.csv').fold.to_numpy(),6)==fold
        assert idx.sum()==6144
        tr,va=x[~idx],x[idx]
        scale,coef=symmetric_ridge(tr,RIDGE)
        rms=np.sqrt((tr*tr).mean(0))
        np.testing.assert_array_equal(scale,np.where(rms==0,1,rms))
        z=tr/scale
        va=va/scale
        rscore=va@coef
        design=np.concatenate((z,-z))
        y=np.repeat([1.,-1.],len(z))
        scores=[];logs=[];curves=[]
        for a in ALPHAS:
            w,log,curve=mlp(design,y,a)
            scores.append(score_odd(va,w))
            logs.append(dict(fold=fold,alpha=a,**log))
            curves.extend(dict(fold=fold,alpha=a,epoch=i,loss=float(v)) for i,v in enumerate(curve,1))
        return fold,idx,rscore,np.column_stack(scores),logs,curves,scale


def run():
    lock=OUT/'training_lock.json'
    if lock.exists():
        spec=read(lock)
        assert sha(OUT/'protocol.json')==spec['protocol']
        for name,digest in spec['products'].items():
            assert sha(OUT/name)==digest,name
        assert sha(Path(__file__))==spec['training_code']
        return
    assert not (OUT/'reader_results.csv').exists()
    assert read(OUT/'protocol.json')['plan']==sha(OUT/'PLAN.md')
    x=train_data()
    orig,index,roster=training_data()
    np.testing.assert_array_equal(orig,x)
    with np.load(HIST/'training_contrasts.npz') as z:
        np.testing.assert_array_equal(z['target_indices'],roster.model_index)
        for key in ['block','duration_ms','input_odor']:
            np.testing.assert_array_equal(z[key],index[key])
    with np.load(HIST/'donor_reader.npz') as z:
        np.testing.assert_array_equal(z['target_root_ids'],roster.root_id)
    folds=pd.read_csv(HIST/'training_folds.csv').fold.to_numpy()
    ridge=np.empty((len(x),len(RIDGE)))
    neural=np.empty((len(x),len(ALPHAS)))
    logs=[];curves=[];scales=np.empty((6,96))
    with ProcessPoolExecutor(6) as pool:
        for future in as_completed([pool.submit(fold_run,int(k)) for k in range(6)]):
            k,idx,r,n,log,curve,scale=future.result()
            ridge[idx]=r
            neural[idx]=n
            logs.extend(log);curves.extend(curve);scales[k]=scale
            print(f'Training fold {k+1}/6 finished',flush=True)
    with np.load(HIST/'training_scores.npz') as z:
        np.testing.assert_array_equal(folds.repeat(6),z['fold'])
        np.testing.assert_array_equal(hits(ridge),hits(z['oof_scores']))
        np.testing.assert_allclose(ridge,z['oof_scores'],rtol=1e-10,atol=1e-12)
    rows=[];selected={}
    for model,grid,scores in [('ridge',RIDGE,ridge),('MLP',ALPHAS,neural)]:
        cv=hits(scores)
        win=max(range(len(grid)),key=lambda i:(cv[:,i].sum(),grid[i]))
        selected[model]=float(grid[win])
        for i,a in enumerate(grid):
            for k in [-1,*range(6)]:
                val=cv[:,i] if k==-1 else cv[folds.repeat(6)==k,i]
                rows.append(dict(model=model,penalty=a,fold=k,physical_pairs=len(val),wins=int((val==1).sum()),
                       ties=int((val==.5).sum()),credit=val.sum(),rate=val.mean(),selected=i==win))
    pd.DataFrame(rows).to_csv(OUT/'training_cv.csv',index=False)
    np.savez_compressed(OUT/'oof_scores.npz',block=index.block,duration_ms=index.duration_ms,odor=index.input_odor.to_numpy('U1'),
                fold=folds.repeat(6),ridge=ridge,mlp=neural,ridge_penalties=RIDGE,mlp_penalties=ALPHAS,fold_scales=scales)
    with threadpool_limits(1):
        scale,co=symmetric_ridge(x,[selected['ridge']])
        coef=co[:,0]
        xx=x/scale
        w,log,curve=mlp(np.concatenate((xx,-xx)),np.repeat([1.,-1.],len(x)),selected['MLP'])
        score_odd(xx,w)
    with np.load(HIST/'donor_reader.npz') as z:
        assert selected['ridge']==z['penalty'].item()
        np.testing.assert_array_equal(scale,z['scale'])
        np.testing.assert_allclose(coef/scale,z['raw_coef'],atol=1e-14,rtol=1e-12)
    logs.append(dict(fold=-1,alpha=selected['MLP'],**log))
    curves.extend(dict(fold=-1,alpha=selected['MLP'],epoch=i,loss=float(v)) for i,v in enumerate(curve,1))
    pd.DataFrame(logs).sort_values(['fold','alpha']).to_csv(OUT/'optimizer.csv',index=False)
    pd.DataFrame(curves).sort_values(['fold','alpha','epoch']).to_csv(OUT/'loss_curves.csv',index=False)
    np.savez_compressed(OUT/'frozen_readers.npz',target_root_ids=roster.root_id,target_indices=roster.model_index,scale=scale,
            ridge_coef=coef,ridge_raw_coef=coef/scale,ridge_penalty=selected['ridge'],mlp_penalty=selected['MLP'],**w)
    files=['frozen_readers.npz','training_cv.csv','oof_scores.npz','optimizer.csv','loss_curves.csv']
    write_json(lock,dict(frozen_utc=datetime.now(timezone.utc).isoformat(),training_code=sha(Path(__file__)),
            protocol=sha(OUT/'protocol.json'),train_pilot=38,blocks=N,physical_pairs=len(x),mirrored_rows=2*len(x),
            params=MLPRegressor(hidden_layer_sizes=(16,),activation='tanh',loss='squared_error',solver='adam',
                     batch_size=200,alpha=selected['MLP'],random_state=9301,max_iter=300).get_params(),
            selected=selected,products={name:sha(OUT/name) for name in files}))


if __name__=='__main__':
    run()
