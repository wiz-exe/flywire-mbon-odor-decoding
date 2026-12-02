"""Independent full-network, source-to-target, event-log and paired-statistics checks."""
import argparse
from itertools import permutations
import json
import numpy as np
import pandas as pd
from numba import njit
from scipy import sparse
from flygwt import lif
from check_pilot_23 import matrix_from_release
from check_pilot_25 import presentations
from run_pilot_26 import OUT, ANATOMY, N, SEED, BOOT, path, f


def native():
    spec = f.old.read_json(OUT/"protocol.json")
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    zero = np.concatenate([groups[x] for x in spec["refractory_zero"]])
    _,net = f.p16.p9.read_model()
    recorded = np.zeros(net.n, bool)
    recorded[np.r_[pd.read_csv(ANATOMY/"sources.csv").model_index,
                   pd.read_csv(ANATOMY/"readout_cells.csv").model_index,[groups[x].item() for x in f.p16.MOTORS]]] = True
    with np.load(path(1)) as z:
        raw = dict(z)
    rows = []
    for d,odor,t,n in presentations(raw):
        steps,cells = raw["drive_"+odor+"_t"],raw["drive_"+odor+"_n"]
        use = steps<d*10
        trace = lif.simulate_with_input_spikes(net,f.PARAM,750+d,cells[use],steps[use]+2500,
                                               f.PARAM.w_syn*f.PARAM.f_poi,zero_refractory=zero)
        keep = recorded[trace.neuron]
        assert np.array_equal(trace.step[keep]-2500,t) and np.array_equal(trace.neuron[keep],n)
        rows.append(dict(block=1,duration_ms=d,reference=odor,matched=len(n),full_spikes=len(trace.step)))
    pd.DataFrame(rows).to_csv(OUT/"continuous_native_check.csv",index=False)


@njit(cache=True)
def independent_trace(offered,v_start,g_start,r_start,em,es,coupling):
    # Resolve each target independently. All simultaneous signed deliveries are aggregated before integration.
    v,g,r = v_start.copy(),g_start.copy(),r_start.copy()
    fired = np.zeros(offered.shape,np.bool_)
    for m in range(len(v)):
        for s in range(len(offered)):
            if s < r[m]:
                continue
            voltage = -52. + (v[m]+52.)*em + g[m]*coupling
            if voltage > -45.:
                fired[s,m] = True
                v[m],g[m],r[m] = -52.,0.,s+22
            else:
                v[m],g[m] = voltage,g[m]*es+offered[s,m]
    return fired,v,g,np.maximum(0,r-len(offered))


@njit(cache=True)
def count_log(ptr,events,parent):
    hist = np.zeros((len(parent),96),np.int32)
    for j in range(1,len(parent)):
        hist[j] = hist[parent[j]]
        for k in range(ptr[j],ptr[j+1]):
            hist[j,events[k]%96] += 1
    return hist


def decode_path(ptr,events,nodes):
    return np.concatenate([events[ptr[j]:ptr[j+1]].astype(np.int32)+250*96*i for i,j in enumerate(nodes)])


def dense_arrivals(t,n,target_matrix):
    arrival = t+18
    use = (arrival>=0)&(arrival<5000)
    trains = sparse.coo_matrix((np.ones(use.sum(),np.int32),(arrival[use],n[use])),
                               shape=(5000,target_matrix.shape[0])).tocsr()
    return (trains@target_matrix).toarray()*.275


def verify_drives(raw,b,groups):
    rng = np.random.default_rng(np.random.SeedSequence([SEED,b,1]))
    times,ranks = np.nonzero(rng.random((5000,33))[1250:]<.005)
    for odor in ("A","B"):
        t,n = raw["drive_"+odor+"_t"], raw["drive_"+odor+"_n"]
        assert len(t) == len(times)*2
        for side in f.p6.SIDES:
            population = groups[odor+"_"+side]
            take = np.isin(n,population)
            observed = t[take].astype(np.int64)*200000+n[take]
            expected = times*200000+population[ranks]
            assert np.array_equal(np.sort(observed),np.sort(expected))


def verify():
    target,matrix = matrix_from_release()
    weights = matrix.tocoo()
    combined = sparse.csr_matrix((weights.data,(weights.row,weights.col%96)),shape=(matrix.shape[0],96))
    assert combined.nnz == matrix.nnz == 79588
    groups = f.p6.make_groups(pd.read_csv(f.p6.OUT/"cell_ids.csv"))
    orders = np.array(list(permutations(range(5))))
    with np.load(OUT/"orders.npz") as z:
        parent,slot,depth,leaves = [z[k] for k in ("parent","input_bin","depth","leaves")]
        assert np.array_equal(z["orders"],orders+1)
    chains = []
    for order,leaf in zip(orders,leaves):
        nodes = [leaf]
        while parent[nodes[0]] > 0:
            nodes.insert(0,parent[nodes[0]])
        assert parent[nodes[0]] == 0 and np.array_equal(depth[nodes],np.arange(1,6))
        assert np.array_equal(slot[nodes],order+1)
        chains.append(nodes)
    assert len(set(np.ravel(chains))) == 325 and len(parent)==326
    spec = f.old.read_json(OUT/"protocol.json")
    gate = f.old.read_json(OUT/"identity_gate.json")
    stamp = f.sha(OUT/"protocol.json")
    assert spec["plan_sha256"] == f.sha(OUT/"PLAN.md") and spec["weights_sha256"] == f.sha(OUT/"weights.npz")
    assert gate["raw_manifest_sha256"] == f.sha(OUT/"identity_check.csv") and gate["protocol"] == stamp
    assert spec["weights_sha256"] == f.sha(OUT.parent/"pilot_25"/"weights.npz")
    with np.load(OUT/"responses.npz") as z:
        assert np.array_equal(orders+1,z["orders"])
        archive,scores,calls = z["counts"],z["scores"],z["calls"]
    with np.load(OUT/"weights.npz") as w:
        mean,coef = w["MBON_mean"],w["MBON_coef"]
    trials = pd.read_csv(OUT/"trials.csv")
    manifest = pd.read_csv(OUT/"raw_manifest.csv").set_index("block")
    identity = pd.read_csv(OUT/"identity_check.csv").set_index(["block","duration_ms","reference"])
    idx,spikes,independent_orders,max_score_error,worst_voltage,worst_g = 0,0,0,0.,0.,0.
    sampled = (1,192,384)
    states = []
    for b in range(1,N+1):
        record = manifest.loc[b]
        assert record.raw_sha256 == f.sha(path(b)) and record.orders_sha256 == f.sha(path(b,"orders"))
        with np.load(path(b)) as z:
            raw = dict(z)
        assert raw["seed"].tolist()==[SEED,b] and str(raw["stamp"])==stamp
        verify_drives(raw,b,groups)
        with np.load(path(b,"orders")) as logs:
            assert str(logs["gate"])==f.sha(OUT/"identity_gate.json")
            for d,odor,t,n in presentations(raw):
                key = f"{d}_{odor}"
                row = trials.iloc[idx]
                assert (row.block,row.duration_ms,row.reference) == (b,d,odor)
                ptr,ev = logs["ptr_"+key],logs["events_"+key]
                assert len(ptr)==327 and ptr[0]==ptr[1]==0 and ptr[-1]==len(ev) and ev.max()<24000
                counts = count_log(ptr,ev,parent)[leaves]
                assert np.array_equal(counts,archive[idx]) and np.array_equal(counts,logs["counts_"+key])
                sel = (t>=3750)&(t<5000)&(target[n]>=0)
                original = (t[sel]-3750)*96+target[n[sel]]
                assert np.array_equal(original,decode_path(ptr,ev,chains[0]))
                assert len(original)==identity.loc[(b,d,odor)].spikes
                spikes += len(original)
                totals = counts.sum(axis=1)
                pred = (counts/np.maximum(totals,1)[:,None])@coef-mean@coef
                code = np.where((abs(pred)<=1e-10)|(totals==0),0,np.sign(pred))
                assert np.array_equal(code,calls[idx])
                max_score_error = max(max_score_error,np.max(abs(pred-scores[idx])))
                if b in sampled:
                    offered = dense_arrivals(t,n,combined)
                    coeffs = lif._coefficients(f.PARAM)
                    _,v,g,r = independent_trace(offered[:3750],np.full(96,-52.),np.zeros(96),np.zeros(96,np.int64),*coeffs)
                    dv,dg = np.max(abs(v-raw["v_"+key])),np.max(abs(g-raw["g_"+key]))
                    assert max(dv,dg)<1e-9 and np.array_equal(r,raw["r_"+key])
                    worst_voltage,worst_g = max(worst_voltage,dv), max(worst_g,dg)
                    states.append(dict(block=b,duration_ms=d,reference=odor,max_abs_v_mV=dv,max_abs_g_mV=dg,exact_r=True))
                    bins = offered[3750:].reshape(5,250,96)
                    for order,nodes in zip(orders,chains):
                        fired,_,_,_ = independent_trace(bins[order].reshape(1250,96),v,g,r,*coeffs)
                        assert np.array_equal(np.flatnonzero(fired),decode_path(ptr,ev,nodes))
                        independent_orders += 1
                idx += 1
    assert idx==6*N and max_score_error<1e-12 and spikes==gate["matched_spikes"]
    pd.DataFrame(states).to_csv(OUT/"independent_state_check.csv",index=False)
    # Integer counts over 119 equally weighted decisions, preserving each block and duration.
    grid = calls.reshape(N,3,2,120)
    good = (grid[:,:,0]==1)&(grid[:,:,1]==-1)
    reverse = (grid[:,:,0]==-1)&(grid[:,:,1]==1)
    signed = good.astype(int)-reverse.astype(int)
    delta = (119*signed[:,:,0]-signed[:,:,1:].sum(axis=2))/238
    raw_delta = (119*good[:,:,0]-good[:,:,1:].sum(axis=2))/119
    estimates = pd.read_csv(OUT/"paired_effects.csv",dtype={"scope":str}).set_index("scope")
    pairs = pd.read_csv(OUT/"pairs.csv").sort_values(["block","duration_ms"])
    assert np.allclose(delta.ravel(),pairs.difference,atol=1e-14,rtol=0)
    draws = np.random.default_rng(BOOT).integers(0,N,(10000,N))
    for scope,cols in (("all",[0,1,2]),("125",[0]),("250",[1]),("375",[2])):
        for data,label in ((delta,"adjusted"),(raw_delta,"raw")):
            x = data[:,cols].mean(axis=1)
            expected = estimates.loc[scope, [label+"_"+s for s in ("gain","lo95","hi95")]]
            assert np.allclose([x.mean(),*np.percentile(x[draws].mean(axis=1),[2.5,97.5])],expected.astype(float),
                               atol=1e-13,rtol=0)
    primary = pd.read_csv(OUT/"primary_result.csv").iloc[0]
    assert primary.scope=="all" and bool(primary.gain_supported)==(estimates.loc["all"].adjusted_lo95>0)
    native = pd.read_csv(OUT/"continuous_native_check.csv")
    assert len(native)==6
    report = dict(blocks=N,presentations=idx,targets=96,edges=matrix.nnz,native_identity_events=spikes,
                  independent_open_loop_blocks=list(sampled),reconstructed_boundary_states=len(states),
                  max_voltage_error_mV=worst_voltage,max_synaptic_error_mV=worst_g,
                  independent_cell_time_replays=independent_orders,all_order_scores_checked=calls.size,
                  all_permutation_event_logs_counted=True,max_score_error=float(max_score_error),
                  all_drives_matched=True,all_paired_intervals_verified=True,native_continuous_events=int(native.matched.sum()))
    (OUT/"verification.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("native","verify"))
    if cli.parse_args().mode=="native":
        native()
    else:
        verify()
