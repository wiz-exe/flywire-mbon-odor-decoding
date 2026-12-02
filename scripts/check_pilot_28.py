"""Independently reconstruct both roles, the three replays, and the block estimands."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from flygwt import lif
import check_pilot_26 as audit
from run_pilot_28 import OUT, N, RECIPIENT, DONOR, BOOT, ROLES, f, anatomy, native, previous, path


def interval(block_values,draws):
    return [block_values.mean(),*np.percentile(block_values[draws].mean(axis=1),[2.5,97.5])]


def previous_result():
    base=previous.OUT
    with np.load(base/"weights.npz") as z:
        mean,coef=z["MBON_mean"],z["MBON_coef"]
    target=pd.read_csv(base/"targets.csv").model_index.to_numpy()
    delta=[]
    n_spikes=0
    for b in range(1,previous.N+1):
        with np.load(previous.path(b)) as z:
            raw=dict(z)
        calls=[]
        with np.load(previous.path(b,"own")) as own,np.load(previous.path(b,"other")) as other:
            for d,odor,t,n in audit.presentations(raw):
                key=f"{d}_{odor}"
                take=(t>=3750)&(t<5000)&np.isin(n,target)
                codes=(t[take]-3750)*96+np.searchsorted(target,n[take])
                assert np.array_equal(codes,own["events_"+key])
                n_spikes+=len(codes)
                row=[]
                for ev in (codes,other["events_"+key]):
                    x=np.bincount(ev%96,minlength=96)/max(1,len(ev))
                    score=(x-mean)@coef
                    row.append(0 if not len(ev) or abs(score)<=1e-10 else int(np.sign(score)))
                calls.append(row)
        a,bb=np.array(calls).reshape(3,2,2).transpose(1,0,2)
        excess=(((a==1)&(bb==-1)).astype(int)-((a==-1)&(bb==1)))/2
        delta.append((excess[:,0]-excess[:,1]).mean())
    draws=np.random.default_rng(previous.BOOT).integers(previous.N,size=(10000,previous.N))
    expected=interval(np.array(delta),draws)
    old=pd.read_csv(base/"primary_result.csv").iloc[0]
    assert np.allclose(expected,[old.adjusted_gain,old.adjusted_lo95,old.adjusted_hi95],atol=1e-13,rtol=0)
    (OUT/"pilot27_raw_check.json").write_text(json.dumps(dict(blocks=len(delta),native_spikes=n_spikes,
                  gain=expected[0],lo95=expected[1],hi95=expected[2]),indent=2),encoding="utf8")


def continuous():
    groups=f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    spec=f.old.read_json(OUT/"protocol.json")
    zero=np.concatenate([groups[r] for r in spec["refractory_zero"]])
    _,net=f.p16.p9.read_model()
    keep=np.zeros(net.n,bool)
    keep[np.r_[pd.read_csv(anatomy/"sources.csv").model_index,pd.read_csv(anatomy/"readout_cells.csv").model_index,
               [groups[m].item() for m in f.p16.MOTORS]]]=True
    rows=[]
    for role in ROLES:
        with np.load(path(1,role)) as z:
            raw=dict(z)
        for d,odor,t,n in audit.presentations(raw):
            times,cells=raw["drive_"+odor+"_t"],raw["drive_"+odor+"_n"]
            take=times<10*d
            ms=750+d if role=="recipient" else 625
            trace=lif.simulate_with_input_spikes(net,f.PARAM,ms,cells[take],times[take]+2500,
                                                 f.PARAM.w_syn*f.PARAM.f_poi,zero_refractory=zero)
            valid=keep[trace.neuron]
            assert np.array_equal(trace.step[valid]-2500,t) and np.array_equal(trace.neuron[valid],n)
            rows.append(dict(block=1,role=role,duration_ms=d,odor=odor,matching_events=len(n)))
    pd.DataFrame(rows).to_csv(OUT/"continuous_native_check.csv",index=False)


def verify_statistics(pred):
    # Array axes are independent block, duration, recipient odor, condition.
    a,b=pred[:,:,0],pred[:,:,1]
    correct=(a==1)&(b==-1)
    reverse=(a==-1)&(b==1)
    outcomes={"adjusted":(correct.astype(int)-reverse)/2,"correct":correct.astype(int),
              "correct_A":(a==1).astype(int),"correct_B":(b==-1).astype(int)}
    pairs=pd.read_csv(OUT/"pair_outcomes.csv").set_index(["block","duration_ms","condition"]).sort_index()
    estimates=pd.read_csv(OUT/"paired_effects.csv",dtype={"scope":str}).set_index(["scope","contrast"])
    perf=pd.read_csv(OUT/"performance.csv",dtype={"scope":str}).set_index(["scope","condition"])
    draws=np.random.default_rng(BOOT).integers(0,N,(10000,N))
    names=("recipient_own","donor_same","donor_opposite")
    for j,name in enumerate(names):
        by_pair=pairs.xs(name,level="condition")
        for k,values in outcomes.items():
            assert np.array_equal(by_pair[k].to_numpy(),values[:,:,j].ravel())
    for scope,ds in [("all",[0,1,2]),("125",[0]),("250",[1]),("375",[2])]:
        for j,name in enumerate(names):
            s=perf.loc[scope,name]
            assert np.allclose(interval(outcomes["adjusted"][:,ds,j].mean(axis=1),draws),s[["adjusted","lo95","hi95"]],atol=1e-13,rtol=0)
        for left,right in ((1,2),(0,1)):
            stored=estimates.loc[scope,names[left]+"_minus_"+names[right]]
            for k,values in outcomes.items():
                x=(values[:,ds,left]-values[:,ds,right]).mean(axis=1)
                assert np.allclose(interval(x,draws),stored[[k+"_"+s for s in ("gain","lo95","hi95")]],rtol=0,atol=1e-13)
    q=pd.read_csv(OUT/"primary_result.csv").iloc[0]
    assert (q.scope,q.contrast)==("all","donor_same_minus_donor_opposite")
    assert np.allclose(q[["adjusted_gain","adjusted_lo95","adjusted_hi95"]].to_numpy(float),
                       estimates.loc[(q.scope,q.contrast),["adjusted_gain","adjusted_lo95","adjusted_hi95"]])
    assert bool(q.gain_supported)==(q.adjusted_lo95>0)


def verify():
    spec=f.old.read_json(OUT/"protocol.json")
    gate=f.old.read_json(OUT/"identity_gate.json")
    assert gate["protocol"]==f.sha(OUT/"protocol.json") and gate["table_sha"]==f.sha(OUT/"identity_check.csv")
    for file,k in ((OUT/"PLAN.md","plan_sha256"),(OUT/"targets.csv","targets_sha256"),(OUT/"weights.npz","weights_sha256"),
                   (Path(native.__file__),"native_runner_sha256"),(Path(previous.__file__),"parent_runner_sha256")):
        assert f.sha(file)==spec[k]
    assert f.sha(previous.OUT/"weights.npz")==spec["weights_sha256"]
    target,release=audit.matrix_from_release()
    m=release.tocoo()
    adjacency=sparse.csr_matrix((m.data,(m.row,m.col%96)),shape=(m.shape[0],96))
    assert release.nnz==adjacency.nnz==79588
    groups=f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    coeffs=lif._coefficients(f.PARAM)
    manifest=pd.read_csv(OUT/"block_manifest.csv").set_index("block")
    assert np.array_equal(manifest.index,np.arange(1,N+1))
    for role,seed in ROLES.items():
        assert manifest[role+"_seed"].eq(seed).all() and np.array_equal(manifest[role+"_block"],manifest.index)
    with np.load(OUT/"weights.npz") as z:
        mean,coef=z["MBON_mean"],z["MBON_coef"]
    with np.load(OUT/"responses.npz") as z:
        counts,scores,calls=z["counts"],z["scores"],z["calls"]
        assert np.array_equal(z["target_indices"],np.flatnonzero(target>=0))
    table=pd.read_csv(OUT/"trials.csv").set_index(["block","duration_ms","input_odor","condition"])
    assert table.index.is_unique and len(table)==18*N
    idx=pd.Series(np.arange(len(table)),index=table.index)
    predictions=np.zeros((N,3,2,3),np.int8)
    errors=[]; event_totals=np.zeros(3,np.int64)
    max_score=0.
    distinct=set()
    for b,row in manifest.iterrows():
        for role in ("recipient","donor","own","transfer"):
            assert f.sha(path(b,role))==row[role+"_sha"]
        states,stimuli,native_events={},{},{}
        for role,seed in ROLES.items():
            with np.load(path(b,role)) as z:
                raw=dict(z)
            assert raw["seed"].tolist()==[seed,b] and str(raw["stamp"])==gate["protocol"]
            audit.SEED=seed
            audit.verify_drives(raw,b,groups)
            digest=sha256(raw["drive_A_t"])
            digest.update(raw["drive_A_n"])
            assert digest.digest() not in distinct
            distinct.add(digest.digest())
            for d,odor,t,n in audit.presentations(raw):
                key=f"{d}_{odor}"
                offered=audit.dense_arrivals(t,n,adjacency)
                _,v,g,r=audit.independent_trace(offered[:3750],np.full(96,-52.),np.zeros(96),np.zeros(96,np.int64),*coeffs)
                dv,dg=np.max(abs(v-raw["v_"+key])),np.max(abs(g-raw["g_"+key]))
                assert max(dv,dg)<1e-9 and np.array_equal(r,raw["r_"+key])
                errors.append(dict(block=b,role=role,duration_ms=d,odor=odor,max_voltage_error=dv,max_synaptic_error=dg))
                states[role,d,odor]=(v,g,r)
                if role=="recipient":
                    stimuli[d,odor]=offered[3750:].copy()
                    sel=(t>=3750)&(t<5000)&(target[n]>=0)
                    native_events[d,odor]=(t[sel]-3750)*96+target[n[sel]]
                else:
                    assert np.all(t<3750)
        with np.load(path(b,"own")) as own,np.load(path(b,"transfer")) as both:
            assert str(both["gate"])==f.sha(OUT/"identity_gate.json")
            for (d,odor),stim in stimuli.items():
                key=f"{d}_{odor}"
                assert str(own["input_sha_"+key])==str(both["input_sha_"+key])
                other="B" if odor=="A" else "A"
                cases=(("recipient_own","recipient",odor),("donor_same","donor",odor),("donor_opposite","donor",other))
                for j,(label,role,state_odor) in enumerate(cases):
                    fired,_,_,_=audit.independent_trace(stim,*states[role,d,state_odor],*coeffs)
                    ev=np.flatnonzero(fired)
                    saved=own["events_"+key] if j==0 else both["events_"+key+"_"+state_odor]
                    assert np.array_equal(ev,saved)
                    if j==0:
                        assert np.array_equal(ev,native_events[d,odor])
                    k=(b,d,odor,label)
                    i=idx.at[k]
                    assert (table.at[k,"state_source"],table.at[k,"state_odor"])==(role,state_odor)
                    ncell=fired.sum(axis=0)
                    assert np.array_equal(ncell,counts[i]) and table.at[k,"spikes"]==len(ev)
                    value=ncell@coef/max(1,len(ev))-mean@coef
                    max_score=max(max_score,abs(value-scores[i]))
                    signal=0 if len(ev)==0 or abs(value)<=1e-10 else int(np.sign(value))
                    assert calls[i]==signal and table.at[k,"call"]==("B","tie","A")[signal+1]
                    predictions[b-1,(125,250,375).index(d),("A","B").index(odor),j]=signal
                    event_totals[j]+=len(ev)
    assert len(distinct)==N*2 and len(errors)==12*N and max_score<1e-12 and event_totals[0]==gate["matched_spikes"]
    verify_statistics(predictions)
    errors=pd.DataFrame(errors)
    errors.to_csv(OUT/"state_checks.csv",index=False)
    continuous=pd.read_csv(OUT/"continuous_native_check.csv")
    assert len(continuous)==12
    result=dict(blocks=N,distinct_role_drives=len(distinct),no_role_stream_reused=True,edges=adjacency.nnz,
                independent_boundary_states=len(errors),max_voltage_error_mV=errors.max_voltage_error.max(),
                max_synaptic_error_mV=errors.max_synaptic_error.max(),all_refractory_states_exact=True,
                verified_replays=len(table),native_recipient_events=int(event_totals[0]),same_donor_events=int(event_totals[1]),
                opposite_donor_events=int(event_totals[2]),max_score_error=float(max_score),paired_intervals_verified=True,
                continuous_events=int(continuous.matching_events.sum()))
    (OUT/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("previous","continuous","verify"))
    mode=cli.parse_args().mode
    {"previous":previous_result,"continuous":continuous,"verify":verify}[mode]()
