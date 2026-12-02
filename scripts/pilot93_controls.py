"""Archived tonic transitions, reader verification, feature occupancy and training audit."""
import json
import numpy as np
import pandas as pd
from pilot93_archive import OUT,R,STAGE,TARGET,quiet,save,sha,summary,CONDS
from referee_models import REGIMES,credit
from fit_pilot_46 import symmetric_ridge


def load_bins(role,ids):
    manifest=pd.read_csv(STAGE/f"{role}_manifest.csv")
    assert manifest.block.tolist()==list(range(1,(384 if role=="test" else 192)+1))
    arrays=[]
    for row in manifest.itertuples():
        path=STAGE/role/f"block_{row.block:04d}.npz"
        assert sha(path)==row.sha256
        with np.load(path) as z:
            np.testing.assert_array_equal(z["regimes"],REGIMES)
            np.testing.assert_array_equal(z["target_indices"],TARGET.model_index)
            assert int(z["block"])==row.block
            arrays.append(z["bins"][ids].reshape(len(ids),6,2,5,96))
    return np.stack(arrays)


def run():
    old=pd.read_csv(STAGE/"test_summary.csv").set_index("metric")
    regs=[0,3]
    assert [REGIMES[j] for j in regs]==[(0,375),(5,500)]
    metrics=[f"{name}_{dose}_{kind}" for name in ("regime_trained","total","temporal")
             for dose,kind in (("0mV_375ms","rate"),("5mV_500ms","rate"),("5mV_500ms","minus_zero"))]
    save("reader_archived.csv",old.loc[metrics].reset_index())
    bins=load_bins("test",regs)
    counts=bins.sum(axis=-2,dtype=np.int32)
    with np.load(STAGE/"regime_weights.npz") as z:
        weights=z["raw_coef"][regs]
    with np.load(R/"pilot_46/donor_reader.npz") as z:
        pooled=z["raw_coef"]
        frozen_scale=z["scale"]
    with np.load(STAGE/"temporal_weights.npz") as z:
        presence=z["raw_coef"].reshape(5,96)
        temporal_scale=z["scale"].reshape(5,96)
    assert json.loads((STAGE/"temporal_frozen.json").read_bytes())["candidate"]=="presence"
    scores=dict(regime_trained=np.einsum("brcdi,ri->brcd",counts,weights),total=counts@pooled,
                temporal=np.einsum("brcdki,ki->brcd",bins>0,presence))
    h={k:credit(v[:,:,:,0]-v[:,:,:,1]).mean(2) for k,v in scores.items()}
    primary_names=["primary_temporal_minus_total_zero","primary_selected_tonic_minus_zero"]
    primary=summary(primary_names,np.stack([h["temporal"][:,0]-h["total"][:,0],
                                           h["total"][:,1]-h["total"][:,0]],axis=1),2027039203)
    np.testing.assert_allclose(primary[["estimate","lo95","hi95"]],old.loc[primary_names],atol=3e-14,rtol=0)
    save("p92_primary_controls.csv",primary.assign(pairs=2304))
    verified=[]
    for name,score in scores.items():
        hits=credit(score[:,:,:,0]-score[:,:,:,1]).mean(2)
        labels=[m for m in metrics if m.startswith(name+"_")]
        new=summary(labels,np.column_stack([hits[:,0],hits[:,1],hits[:,1]-hits[:,0]]),2027039203)
        np.testing.assert_allclose(new[["estimate","lo95","hi95"]],old.loc[labels],atol=3e-14,rtol=0)
        verified.append(new)
    save("reader_recount.csv",pd.concat(verified))
    zero,tonic=counts[:,0],counts[:,1]
    names=["silent_to_active","active_to_silent","silent_both","active_both"]
    masks=[(zero==0)&(tonic>0),(zero>0)&(tonic==0),(zero==0)&(tonic==0),(zero>0)&(tonic>0)]
    assert np.all(np.sum(masks,axis=0)==1)
    gain=(tonic-zero)*8
    stats=[]; by=[]
    for name,mask in zip(names,masks):
        hz=gain*mask
        stats.append(summary([name+"_fraction",name+"_Hz_contribution"],
                    np.column_stack([mask.mean((1,2,3)),hz.mean((1,2,3))])).assign(
                    n=int(mask.sum()),cell_presentations=mask.size,group=name))
        by.append(TARGET[["root_id","cell_type","side"]].assign(group=name,cell_presentations=4608,
               n=mask.sum((0,1,2)),hz_contribution_per_cell=hz.mean((0,1,2)),
               hz_contribution_to_population=hz.mean((0,1,2))/96))
    save("tonic_transitions.csv",pd.concat(stats)); save("tonic_transitions_by_cell.csv",pd.concat(by))
    step=tonic-zero
    cell=TARGET[["root_id","cell_type","side"]].assign(test_presentations=4608,p89_silent=quiet(),
            unchanged=(step==0).sum((0,1,2)),increased=(step>0).sum((0,1,2)),decreased=(step<0).sum((0,1,2)),
            mean_Hz_zero=8*zero.mean((0,1,2)),mean_Hz_5mV=8*tonic.mean((0,1,2)))
    ci=summary(list(TARGET.root_id),gain.mean((1,2)))
    cell[["mean_Hz_change","lo95","hi95"]]=ci[["estimate","lo95","hi95"]].to_numpy()
    save("tonic_cell_hz.csv",cell)
    # Pool only positive presentations within each regime. Recalculate both ratios per draw.
    def rates(x):
        r0=x[:,0]/x[:,1]; r1=x[:,2]/x[:,3]
        return np.column_stack([r0,r1,r1-r0])
    rate=summary(["zero_positive_Hz","5mV_positive_Hz","paired_change_positive_conditional_Hz"],
       np.column_stack([zero.mean((1,2,3))*8,(zero>0).mean((1,2,3)),tonic.mean((1,2,3))*8,(tonic>0).mean((1,2,3))]),statistic=rates)
    save("conditional_hz.csv",rate.assign(positive_zero=int((zero>0).sum()),positive_5mV=int((tonic>0).sum()),total=zero.size))
    np.testing.assert_allclose(gain.mean(),pd.read_csv(STAGE/"firing_change.csv").estimate.item())
    occ=[]
    for ri,reg in enumerate(regs):
        a,b=bins[:,ri,:,0]>0,bins[:,ri,:,1]>0
        for k in range(5):
            a1,b1=a[:,:,k],b[:,:,k]
            vals=[((a1==x)&(b1==y)).sum((0,1)) for x,y in [(False,False),(False,True),(True,False),(True,True)]]
            tab=TARGET[["root_id","cell_type","side"]].assign(dose_mV=REGIMES[reg][0],bin_start_ms=500+25*k,
                   pairs=2304,A_zero=2304-a1.sum((0,1)),A_one=a1.sum((0,1)),B_zero=2304-b1.sum((0,1)),B_one=b1.sum((0,1)),
                   both_zero=vals[0],only_B=vals[1],only_A=vals[2],both_one=vals[3],both_one_rate=vals[3]/2304,changed_rate=(vals[1]+vals[2])/2304)
            occ.append(tab)
    save("occupancy.csv",pd.concat(occ))
    train_file=R/"pilot_55/training_bins.npz"
    assert sha(train_file)==json.loads((R/"pilot_55/training_lock.json").read_bytes())["training_files"]["training_bins.npz"]
    with np.load(train_file) as z:
        np.testing.assert_array_equal(z["target_root_ids"],TARGET.root_id)
        train=z["counts"].reshape(36864,2,5,96)
    tot=train.sum(2)
    diff=tot[:,0]-tot[:,1]
    scale,w=symmetric_ridge(diff,[10.])
    np.testing.assert_allclose(scale,frozen_scale);np.testing.assert_allclose(w[:,0]/scale,pooled,atol=1e-13)
    data=[]; q=quiet()
    def record(label,k,present,saved_scale,raw):
        dx=present[:,0].astype(float)-present[:,1]
        rms=np.sqrt((dx*dx).mean(0))
        sc=np.where(rms==0,1,rms)
        np.testing.assert_allclose(saved_scale,sc)
        assert np.all(raw[rms==0]==0)
        data.append(TARGET[["root_id","cell_type","side"]].assign(reader=label,bin_start_ms=k,p89_silent=q,
            training_pairs=len(dx),individual_variance=present.reshape(-1,96).var(0),delta_variance=dx.var(0),
            unadjusted_rms=rms,scale=sc,coef_scaled=raw*sc,coef_per_raw_unit=raw))
    record("P46_count",500,tot,scale,pooled)
    for k in range(5):
        record("P92_temporal",500+k*25,train[:,:,k]>0,temporal_scale[k],presence[k])
    cal=load_bins("calibration",regs).sum(-2)
    for j,reg in enumerate(regs):
        x=cal[:,j].reshape(-1,2,96)
        sc,w=symmetric_ridge(x[:,0]-x[:,1],[10.])
        np.testing.assert_allclose(w[:,0]/sc,weights[j],atol=1e-12)
        record("regime_"+str(REGIMES[reg][0])+"mV",500,x,sc,weights[j])
    save("target_training_features.csv",pd.concat(data))


if __name__=="__main__":
    run()
