"""Replay the predeclared diagnostic subset with cell-resolved state instrumentation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

import replay_pilot_34 as replay
from fit_pilot_34 import codes

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"results/pilot_89"
OUT=ROOT/"results/pilot_92/stage_3"
BLOCKS=np.arange(1,6145,384)
CONDS=[(d,o) for d in (125,250,375) for o in "AB"]
START,STOP,DELAY=3750,6250,18
NT=STOP-START
NS=96


@njit(cache=True)
def trace(v0,g0,r0,offsets,events,post,weights,em,es,coupling,rest,threshold,reset,ref):
    """Rows 0..2500 are boundaries; pre records the voltage used for each threshold check."""
    nt=len(offsets)-1
    n=len(v0)
    v=np.empty((nt+1,n)); g=np.empty_like(v); remaining=np.empty((nt+1,n),np.int16)
    pre=np.empty((nt,n)); fired=np.zeros((nt,n),np.bool_)
    end=r0.copy()
    v[0],g[0],remaining[0]=v0,g0,np.maximum(0,r0)
    for t in range(nt):
        for i in range(n):
            vol,cond=v[t,i],g[t,i]
            if t>=end[i]:
                vol=rest+(vol-rest)*em+coupling*cond
                cond*=es
            pre[t,i]=vol
            if t>=end[i] and vol>threshold:
                vol,cond,end[i]=reset,0.,t+ref
                fired[t,i]=True
            v[t+1,i],g[t+1,i]=vol,cond
            remaining[t+1,i]=max(0,end[i]-t-1)
        for j in range(offsets[t],offsets[t+1]):
            e=events[j]
            if t>=end[post[e]]:
                g[t+1,post[e]]+=weights[e]
    return v,g,remaining,pre,fired


def first(mask):
    return np.where(mask.any(axis=0),mask.argmax(axis=0),-1)


def absolute_time(index):
    return np.where(index>=0,375.+.1*index,np.nan)


def transit(spike_difference):
    # Unmatched emissions remain in flight until their arrival step has completed.
    prefix=np.concatenate([np.zeros((1,NS),np.int32),np.cumsum(spike_difference,axis=0)],axis=0)
    return prefix-prefix[np.maximum(np.arange(NT+1)-DELAY,0)]


def measure(block,cond,pop,runs,profiles,different_arrivals):
    a,b=runs
    dur,odor=cond
    va,ga,ra,prea,sa=a
    vb,gb,rb,preb,sb=b
    mismatch=sa!=sb
    flight=transit(mismatch)
    same=(va==vb)&(ga==gb)&(ra==rb)
    clean=same & (flight==0)
    onset=first(mismatch)
    indices=np.arange(NT)[:,None]
    first_after=indices>onset
    after=(onset>=0)&first_after
    entry=first(same)
    left=same[:-1] & ~same[1:]
    if np.any(left & ~different_arrivals):
        raise ValueError(f"Equal local {pop} states separated under identical step inputs")
    future_different=np.maximum.accumulate(different_arrivals[::-1],axis=0)[::-1]
    ma=np.sum(sa,axis=0); mb=np.sum(sb,axis=0)
    profile={"mean_abs_dv_mV":np.abs(va-vb).mean(axis=1),"mean_abs_dg_mV":np.abs(ga-gb).mean(axis=1),
             "mean_abs_refractory_difference_ms":np.abs(ra-rb).mean(axis=1)*.1,"different_spikes":np.r_[mismatch.sum(axis=1),0],
             "outgoing_unmatched_spikes_in_flight":flight.sum(axis=1),"fraction_equal_state":same.mean(axis=1),
             "fraction_refractory_A":(ra>0).mean(axis=1),"fraction_refractory_B":(rb>0).mean(axis=1)}
    if pop not in profiles: profiles[pop]={k:np.zeros_like(val,dtype=float) for k,val in profile.items()}
    for k,val in profile.items(): profiles[pop][k]+=val
    rows=pd.DataFrame(dict(block=block,duration_ms=dur,recipient=odor,population=pop,slot=np.arange(NS),
          spikes_A=ma,spikes_B=mb,first_unmatched_spike_ms=absolute_time(onset),unmatched_emissions=mismatch.sum(axis=0),
          simultaneous_resets=(sa&sb).sum(axis=0),subsequent_resets_A=(after&sa).sum(axis=0),
          subsequent_resets_B=(after&sb).sum(axis=0),first_reset_A_after_divergence_ms=absolute_time(first(after&sa)),
          first_reset_B_after_divergence_ms=absolute_time(first(after&sb)),
          first_equal_state_ms=absolute_time(entry),first_fully_equal_including_outgoing_ms=absolute_time(first(clean)),
          departures_from_equal_state=left.sum(axis=0),departures_with_different_arrivals=(left&different_arrivals).sum(axis=0),
          departures_with_identical_future_arrivals=(left&~future_different).sum(axis=0),
          steps_with_different_incoming_events=different_arrivals.sum(axis=0),departures_with_equal_state_and_no_outgoing_difference=(clean[:-1]&~same[1:]).sum(axis=0),
          unmatched_spike_time_in_flight_ms=flight.sum(axis=0)*.1,end_unmatched_in_flight=flight[-1],
          identical_initial_state=same[0],identical_final_state=same[-1],identical_late_spike_count=sa[1250:].sum(axis=0)==sb[1250:].sum(axis=0),
          different_late_spike_times=mismatch[1250:].any(axis=0)))
    for label,r,pre,sp in (("A",ra,prea,sa),("B",rb,preb,sb)):
        sl=slice(1250,2500)
        opened=r[sl]==0
        rows["late_spikes_"+label]=sp[sl].sum(axis=0)
        rows["late_refractory_fraction_"+label]=1-opened.mean(axis=0)
        rows["late_max_open_prethreshold_mV_"+label]=np.max(pre[sl],axis=0,where=opened,initial=-np.inf)
        rows["late_min_distance_to_threshold_mV_"+label]=-45-rows["late_max_open_prethreshold_mV_"+label]
        for field in ("late_max_open_prethreshold_mV_","late_min_distance_to_threshold_mV_"):
            rows.loc[~opened.any(axis=0),field+label]=np.nan
    if pop=="source" and np.any(left):
        raise ValueError("A locally equal MBON state diverged under the same input stream")
    return rows


def main():
    replay.OUT=ROOT/"results/pilot_34"
    replay.setup()
    param=replay.f.PARAM
    rows=[]; profiles={}; checks=[]; example={}
    connectivity=pd.read_csv(replay.OUT/"target_inputs.csv.gz")
    mb_links=connectivity[connectivity.from_mbon]
    connected=np.zeros((NS,NS),np.uint8)
    connected[np.searchsorted(replay.MB,mb_links.pre),np.searchsorted(replay.TARGET,mb_links.post)]=1
    manifest=pd.read_csv(BASE/"block_manifest.csv").set_index("block")
    for block in BLOCKS:
        raw=BASE/"raw"/f"block_{block:04}.npz"
        assert hashlib.sha256(raw.read_bytes()).hexdigest()==manifest.loc[block,"raw_sha256"]
        with np.load(raw) as z:
            for cond in CONDS:
                dur,odor=cond
                k=f"{dur}_{odor}"
                t=z["recipient_step_"+k]; n=z["recipient_cell_"+k]
                eligible=t<STOP-DELAY
                fixed=eligible & ((t<START)|(~replay.MB_MASK[n]))
                fixed_t,fixed_n=t[fixed],n[fixed]
                mb_arr=replay.kernel.arrival_edges(t,n,replay.MB_INPUT[0],DELAY,START,STOP)
                expected=[codes(t,n,roster) for roster in (replay.MB,replay.TARGET)]
                stored={}
                for donor in ["own","A","B"]:
                    src_key="recipient" if donor=="own" else "donor"
                    suffix=k if donor=="own" else f"{dur}_{donor}"
                    arr=mb_arr
                    for pop,adj in (("source",replay.MB_INPUT),("target",replay.TARGET_INPUT)):
                        role=src_key if pop=="source" else "recipient"
                        key=suffix if pop=="source" else k
                        sel=slice(0,96) if pop=="source" else slice(96,None)
                        vgr=[z[f"{role}_{c}_{key}"][sel] for c in "vgr"]
                        tr=trace(*vgr,*arr,*adj[1:],*replay.COEFS,param.v0,param.v_th,param.v_rst,22)
                        spike=np.flatnonzero(tr[4]).astype(np.int32)
                        np.testing.assert_array_equal(spike,z[f"{pop}_{k}_{donor}"])
                        if donor=="own":
                            np.testing.assert_array_equal(spike,expected[int(pop=="target")])
                        else:
                            stored[pop,donor]=tr
                            if block==1 and cond==(125,"A"):
                                for c,values in zip(("v_mV","g_mV","remaining_steps","voltage_before_threshold_mV","spiked"),tr):
                                    example[f"{pop}_{donor}_{c}"]=values
                        if pop=="source":
                            tt,nn=replay.splice(fixed_t,fixed_n,spike)
                            if donor=="own":
                                np.testing.assert_array_equal(tt,t[eligible])
                                np.testing.assert_array_equal(nn,n[eligible])
                            arr=replay.kernel.arrival_edges(tt,nn,replay.TARGET_INPUT[0],DELAY,START,STOP)
                        checks.append((block,dur,odor,donor,pop,len(spike)))
                shared=np.zeros((NT,NS),bool)
                target_diff=shared.copy()
                changed=stored["source","A"][4] != stored["source","B"][4]
                target_diff[DELAY:]=(changed[:-DELAY].astype(np.uint8) @ connected)>0
                for pop,ids in (("source",replay.MB),("target",replay.TARGET)):
                    frame=measure(block,cond,pop,(stored[pop,"A"],stored[pop,"B"]),profiles,shared if pop=="source" else target_diff)
                    frame["model_index"]=ids
                    rows.append(frame)
    data=pd.concat(rows,ignore_index=True)
    data.to_csv(OUT/"dynamics_cell_pairs.csv.gz",index=False)
    series=[]
    for pop,measures in profiles.items():
        series.append(pd.DataFrame(dict(population=pop,time_ms=375+np.arange(NT+1)*.1,**{k:v/(len(BLOCKS)*6) for k,v in measures.items()})))
    pd.concat(series).to_csv(OUT/"dynamics_timeseries.csv.gz",index=False)
    np.savez_compressed(OUT/"dynamics_example.npz",**example,source_indices=replay.MB,target_indices=replay.TARGET)
    pd.DataFrame(checks,columns=["block","duration","recipient","donor","population","verified_spikes"]).to_csv(OUT/"dynamics_replay_checks.csv",index=False)
    results={}
    estimates=[]
    rng=np.random.default_rng(2027022203)
    samples=rng.integers(16,size=(10000,16))
    for pop,df in data.groupby("population"):
        diff=df.first_unmatched_spike_ms.notna()
        dist=df[["late_min_distance_to_threshold_mV_"+s for s in "AB"]].to_numpy().ravel()
        rec=dict(cell_pairs=int(len(df)),first_diff_ms_min=float(df.first_unmatched_spike_ms.min()),first_diff_ms_median=float(df.first_unmatched_spike_ms.median()),
          diverged_cells=int(diff.sum()),identical_initial=int(df.identical_initial_state.sum()),identical_final=int(df.identical_final_state.sum()),
          ever_equal=int(df.first_equal_state_ms.notna().sum()),subsequent_departures=int(df.departures_from_equal_state.sum()),
          departures_explained_by_different_incoming_events=int(df.departures_with_different_arrivals.sum()),
          departures_with_identical_future=int(df.departures_with_identical_future_arrivals.sum()),
          subsequent_departures_after_clean=int(df.departures_with_equal_state_and_no_outgoing_difference.sum()),
          same_late_count=int(df.identical_late_spike_count.sum()),
          same_late_count_different_timing=int((df.identical_late_spike_count&df.different_late_spike_times).sum()),
          late_dist_to_threshold_mV_quartiles=np.nanpercentile(dist,[25,50,75]).tolist(),
          comparing_spike_trains_where_either_donor_fired_late=int(((df.late_spikes_A+df.late_spikes_B)>0).sum()),
          number_simultaneous_resets=int(df.simultaneous_resets.sum()),outgoing_unmatched_at_end=int(df.end_unmatched_in_flight.sum()))
        results[pop]=rec
        metrics={"at_least_one_unmatched_spike":diff,"identical_final_state":df.identical_final_state,"unchanged_late_count_with_timing_change":df.identical_late_spike_count & df.different_late_spike_times,
                 "at_least_one_late_timing_change":df.different_late_spike_times,"late_refractory_fraction":(df.late_refractory_fraction_A+df.late_refractory_fraction_B)/2}
        for name,m in metrics.items():
            x=m.groupby(df.block).mean().to_numpy()
            lo,hi=np.percentile(x[samples].mean(axis=1),[2.5,97.5])
            estimates.append(dict(population=pop,metric=name,estimate=x.mean(),lo95=lo,hi95=hi))
    results["blocks"]=BLOCKS.tolist()
    results["own_recipient_conditions"]=int(len(BLOCKS)*6)
    results["verified_replays"]=len(checks)
    (OUT/"dynamics_summary.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    pd.DataFrame(estimates).to_csv(OUT/"dynamics_intervals.csv",index=False)
    print(json.dumps(results,indent=2),flush=True)


if __name__=="__main__":
    main()
