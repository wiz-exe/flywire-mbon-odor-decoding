"""Run the prespecified v783 memory-free steering and motor calibration queue."""
import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from flygwt import config, io, lif
import pilot_05_state as engine
import run_pilot_02 as p2

OUT=p2.ROOT/"results/pilot_06"
P5=p2.ROOT/"results/pilot_05"
BIN=2500
DT=.1
SIDES=("left","right")
ODORS=("A","B")
READOUTS=[f"{r}_{s}" for r in ("pn_A","pn_B","turn","feed","walk","DNa03") for s in SIDES]
PHASES=("orientation_cal","orientation","motor_cal","motor","localization","transfer","water")
SEEDS={phase:2026112801+i for i,phase in enumerate(PHASES)}
EMPTY=(np.empty(0,np.int32),np.empty(0,np.int32))
FOLDER=OUT/"raw"
sha=p2.pilot1.sha256


def make_groups(cells):
    good=cells[cells.selected]
    groups={role:g.model_index.to_numpy(np.int32) for role,g in good.groupby("role")}
    for role in (*ODORS,"LC9","water"):
        side_cells=[good[(good.role==role)&(good.side==s)].sort_values("root_id") for s in SIDES]
        n=33 if role in ODORS else min(map(len,side_cells))
        for s,g in zip(SIDES,side_cells):
            assert len(g)>=n and n>0
            groups[f"{role}_{s}"]=g.model_index.to_numpy(np.int32)[:n]
    for role in READOUTS:
        assert groups[role].size==1
    assert len(groups["sugar"])==21 and not set(groups["sugar"])&set(groups["water"])
    return groups


def audit_edges(net,groups):
    pairs=[(input_role,target_role) for input_role,target_role in
           [("A","pn_A"),("B","pn_B"),("pn_A","turn"),("pn_B","turn"),("DNa03","turn"),
            ("LC9","walk"),("walk","turn")]]
    rows=[]
    for src,dst in pairs:
        for s in SIDES:
            for side in SIDES:
                pre=groups[f"{src}_{s}"]
                post=groups[f"{dst}_{side}"]
                vals=[]
                for i in pre:
                    start,end=net.indptr[i:i+2]
                    vals.extend(net.weights[start:end][np.isin(net.indices[start:end],post)]/lif.LIFParams().w_syn)
                n=np.rint(vals).astype(int)
                rows.append(dict(source=src,source_side=s,n_source=len(pre),target=dst,target_side=side,
                    n_target=len(post),connected_pairs=len(n),positive_synapses=int(n[n>0].sum()),
                    negative_synapses=int(-n[n<0].sum()),signed_sum=int(n.sum())))
    pd.DataFrame(rows).to_csv(OUT/"direct_connections.csv",index=False)


def prepare():
    parent=json.loads((P5/"protocol.json").read_text(encoding="utf-8"))
    data=config.data_dir()
    assert parent["materialization"]==783 and parent["lif_params"]==asdict(lif.LIFParams())
    assert parent["source_sha256"]==p2.pilot1.inputs(data,p2.P1/"sources") and parent["lif_sha256"]==sha(Path(lif.__file__))
    assert parent["continuation_sha256"]==sha(Path(engine.__file__)) and parent["cell_ids_sha256"]==sha(P5/"cell_ids.csv")
    ids,src,dst,w=lif.read_shiu_files(data/"shiu/Connectivity_783.parquet",data/"shiu/Completeness_783.csv")
    ann=pd.read_csv(data/"Supplemental_file1_neuron_annotations.tsv",sep="\t",dtype=str,keep_default_na=False)
    old=pd.read_csv(P5/"cell_ids.csv",dtype={"root_id":str,"supervoxel_id":str})
    old=old[old.selected]
    ann["role"]=ann.root_id.map(old.set_index("root_id").role)
    ann.loc[ann.cell_type.eq("LC9") & ann.super_class.eq("visual_projection"),"role"]="LC9"
    ann.loc[(ann.cell_type=="LB3a") & (ann.cell_class=="gustatory") & (ann.cell_sub_class=="water") &
            (ann.nerve=="MxLbN"),"role"]="water"
    sel=ann.cell_type.eq("DNa03")
    ann.loc[sel,"role"]="DNa03_"+ann.loc[sel,"side"]
    cells=ann[ann.role.notna()].copy().sort_values(["role","side","root_id"])
    cells["model_index"]=pd.Index(ids).get_indexer(cells.root_id.astype("int64"))
    cells["selected"]=(cells.model_index>=0)&cells.root_id.astype("int64").isin(io.load_root_ids(data/"proofread_root_ids_783.npy"))
    assert cells[cells.root_id.isin(old.root_id)].selected.all()
    check=cells.set_index("root_id").loc[old.root_id]
    for col in ("role","side","supervoxel_id","model_index"):
        assert np.array_equal(check[col],old[col])
    cols=["role","root_id","supervoxel_id","cell_type","cell_sub_class","super_class","nerve","side","model_index","selected"]
    cells=cells[cols]
    groups=make_groups(cells)
    cells["unilateral_source"]=cells.model_index.isin(np.concatenate([groups[f"{r}_{s}"] for r in (*ODORS,"LC9") for s in SIDES]))
    csv_bytes=cells.to_csv(index=False,lineterminator="\n").encode()
    spec={k:parent[k] for k in ("materialization","annotation_release","source_sha256","lif_sha256","lif_params")}
    spec.update(seeds=SEEDS,n_calibration=8,n_validation=24,pulse_ms=[0,250],windows_ms=[[-250,0],[0,50],[0,250],[250,500]],
                plan_sha256=sha(OUT/"PLAN.md"),runner_sha256=sha(Path(__file__)),
                continuation_sha256=sha(Path(engine.__file__)),parent_protocol_sha256=sha(P5/"protocol.json"),
                ids_sha256=hashlib.sha256(csv_bytes).hexdigest(),nerve_refractory_zero=["A","B","X","Y","sugar","water","LC9"],
                baseline="resting state, 0 mV tonic drive, no background events",turn_primary_hz=50,sugar_hz=100,
                rate_units="nominal external Hz per cell", n_neurons=len(ids),n_connections=len(src),
                source_order="ascending numeric root id within side; first 33 per odor per side; common minimum for unilateral LC9")
    dest=OUT/"protocol.json"
    if dest.exists() and json.loads(dest.read_text(encoding="utf-8"))!=spec:
        raise ValueError("Protocol differs from archived run")
    (OUT/"cell_ids.csv").write_bytes(csv_bytes)
    p2.save_json(dest,spec)
    net=lif.build_network(src,dst,w,len(ids),lif.LIFParams())
    audit_edges(net,groups)
    return net,groups,sha(dest)


def setup(storage,groups):
    global PREP, LOOKUP, KEYS
    p2.worker_setup(storage,groups)
    PREP=lif._prepare(p2.NETWORK,lif.LIFParams(),6500,np.concatenate([groups[r] for r in ("A","B","X","Y","sugar","water","LC9")]),None,0.)
    KEYS={r:groups[r].item() for r in READOUTS}
    LOOKUP=np.zeros(p2.NETWORK.n,bool)
    LOOKUP[list(KEYS.values())]=True


def draw(seed,block,stream,group,rate,length=BIN):
    values=np.random.default_rng(np.random.SeedSequence([seed,block,stream])).random((length,len(group)))
    return p2.drive_events(values,rate,group)


def combine(*events):
    return tuple(np.concatenate([event[k] for event in events]) for k in (0,1))


def conditions(phase,lc_rate):
    pairs=[]
    if phase in ("orientation_cal","orientation"):
        for odor in ODORS:
            for hz in ([50] if phase=="orientation_cal" else [25,50,100]):
                pairs.extend((odor,side,hz) for side in SIDES)
            pairs.append((odor,"bilateral",50))
    elif phase in ("motor_cal","motor"):
        pairs.append(("sugar","all",100))
        doses=[25,50,100,200] if phase=="motor_cal" else sorted({100,lc_rate})
        pairs.extend(("LC9","all",hz) for hz in doses)
    elif phase=="localization":
        for role in ("pn_A","pn_B","DNa03","turn","LC9"):
            pairs.extend((role,side,lc_rate if role=="LC9" else 100) for side in SIDES)
        pairs.append(("walk","bilateral",100))
    elif phase=="transfer":
        pairs.extend((odor,"bilateral",50) for odor in ODORS)
        pairs.extend([("LC9","all",lc_rate),("sugar","all",100)])
    elif phase=="water":
        pairs.extend([("water","all",100),("sugar","all",100)])
    else:
        raise ValueError(phase)
    return [("sham","none",0),*pairs]


def stimulus(seed,b,role,side,rate,groups):
    if role=="sham":
        return EMPTY
    if side=="all":
        return draw(seed,b,11,groups[role],rate)
    if side=="bilateral":
        return combine(*(draw(seed,b,11,groups[f"{role}_{s}"],rate) for s in SIDES))
    return draw(seed,b,11,groups[f"{role}_{side}"],rate)


def observe(state,length,events):
    end,steps,neurons=engine.advance(state,PREP,length,events)
    mask=LOOKUP[neurons]
    s,n=steps[mask],neurons[mask]
    return end,{r:s[n==i].tolist() for r,i in KEYS.items()}


def history_inputs(seed,b,groups):
    target=ODORS[(b-1)%2]
    last=ODORS[((b-1)//2)%2]
    sample=combine(draw(seed,b,21,groups[target],50,20000),draw(seed,b,22,groups["sugar"],100,20000))
    recent=draw(seed,b,23,groups[last],50)
    return target,last,combine(sample,(recent[0]+20000,recent[1]))


def run_block(job):
    phase,b,lc_rate,stamp=job
    seed=SEEDS[phase]
    result=dict(phase=phase,block=b,seed=[seed,b],protocol_sha256=stamp,histories={},runs=[])
    for history in (["rest","task"] if phase=="transfer" else ["rest"]):
        state=engine.initial(PREP)
        meta={}
        if history=="task":
            target,last,events=history_inputs(seed,b,p2.GROUPS)
            meta.update(target=target,last=last,events_sha256=p2.digest(events),n_events=len(events[0]))
            state,_,_=engine.advance(state,PREP,40000,events)
        state,meta["pre_spikes"]=observe(state,BIN,EMPTY)
        result["histories"][history]=meta
        for role,side,hz in conditions(phase,lc_rate):
            events=stimulus(seed,b,role,side,hz,p2.GROUPS)
            _,spikes=observe(state,2*BIN,events)
            result["runs"].append(dict(history=history,role=role,side=side,hz=hz,spikes=spikes,n_events=len(events[0]),
                                       events_sha256=p2.digest(events)))
    dest=FOLDER/phase/f"block_{b:02}.json"
    p2.save_json(dest,result)
    return b


def pulse_counts(run):
    return {r:sum(t<BIN for t in run["spikes"][r]) for r in READOUTS}


def motor(count):
    feed=(count["feed_left"]+count["feed_right"])>0
    walk=(count["walk_left"]+count["walk_right"])>0
    return { (True,False):"feed",(False,True):"walk",(True,True):"both",(False,False):"none"}[feed,walk]


def records(phase):
    return [json.loads(path.read_text()) for path in sorted((FOLDER/phase).glob("block_*.json"))]


def table(phase):
    rows=[]
    for block in records(phase):
        for run in block["runs"]:
            c=pulse_counts(run)
            rows.append(dict(block=block["block"],history=run["history"],role=run["role"],side=run["side"],hz=run["hz"],
                             turn=c["turn_left"]-c["turn_right"],action=motor(c),**c))
    return pd.DataFrame(rows)


def t_bounds(values):
    a=np.asarray(values,dtype=float)
    mean=float(a.mean())
    margin=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
    return [mean,mean-margin,mean+margin]


def pn_calibration():
    tab=table("orientation_cal")
    out={}
    for odor in ODORS:
        g=tab[(tab.role==odor)&tab.side.isin(SIDES)].copy()
        g["d"]=g[f"pn_{odor}_left"]-g[f"pn_{odor}_right"]
        means=g.groupby("side").d.mean()
        out[odor]=dict(left_mean=means.left,right_mean=means.right,midpoint=(means.left+means.right)/2,
                       slope_sign=int(np.sign(means.left-means.right)))
    return out


def steering_gate():
    tab=table("orientation")
    out={}
    for odor in ODORS:
        g=tab[(tab.role==odor)&(tab.hz==50)&tab.side.isin(SIDES)].pivot(index="block",columns="side",values="turn")
        successes=int(((g.left>0)&(g.right<0)).sum())
        ci=t_bounds(2*(g.left-g.right))  # counts / (2 * 0.25 s)
        out[odor]=dict(both_correct=successes,n=len(g),effect_hz_ci=ci,passed=bool(successes>=18 and ci[1]>0))
    return out


def lc_selection():
    tab=table("motor_cal")
    hits=tab[tab.role=="LC9"].groupby("hz").action.apply(lambda v:int((v=="walk").sum()))
    eligible=hits[hits>=7]
    return dict(hits={str(k):int(v) for k,v in hits.items()},hz=int(eligible.index.min()) if len(eligible) else 100,
                calibrated=bool(len(eligible)))


def motor_gate(phase,lc_rate):
    tab=table(phase)
    targets=[("sugar","all",100,"feed"),("LC9","all",lc_rate,"walk")]
    if phase=="transfer":
        targets += [(r,"bilateral",50,"feed") for r in ODORS]
    if phase=="water":
        targets=[("water","all",100,"feed"),("sugar","all",100,"feed")]
    out={}
    for hist,g in tab.groupby("history"):
        sham=g[g.role=="sham"].set_index("block").action
        for role,side,hz,action in targets:
            z=g[(g.role==role)&(g.hz==hz)&(g.side==side)].set_index("block").action
            diff=(z==action).astype(int)-(sham==action).astype(int)
            hits=int((z==action).sum())
            out[f"{hist}_{role}"]=dict(hits=hits,n=len(z),desired=action,sham_hits=int((sham==action).sum()),
                    paired_delta_ci=t_bounds(diff),passed=bool(hits>=18 and t_bounds(diff)[1]>0))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    net,groups,stamp=prepare()
    state=dict(protocol_sha256=stamp,completed=[],skipped={},gates={})
    with tempfile.TemporaryDirectory(prefix="fly06_") as storage:
        for name in ("indptr","indices","weights"):
            np.save(Path(storage)/(name+".npy"),getattr(net,name))
        del net
        with ProcessPoolExecutor(args.workers,initializer=setup,initargs=(storage,groups)) as pool:
            rate=100
            for phase in PHASES:
                if phase=="localization" and all(v["passed"] for v in state["gates"]["orientation"].values()):
                    state["skipped"][phase]="Both odor steering criteria passed"
                    continue
                if phase=="water":
                    transfer=state["gates"]["transfer"]
                    if not state["gates"]["motor"]["rest_sugar"]["passed"] or all(transfer[f"task_{r}"]["passed"] for r in ODORS):
                        state["skipped"][phase]="Water follow-up gate was not met"
                        continue
                dest=FOLDER/phase
                dest.mkdir(parents=True,exist_ok=True)
                n=8 if phase.endswith("_cal") else 24
                todo=[]
                for b in range(1,n+1):
                    path=dest/f"block_{b:02}.json"
                    if path.exists():
                        r=json.loads(path.read_text())
                        required={(history,role,side,hz) for role,side,hz in conditions(phase,rate)
                                  for history in (["rest","task"] if phase=="transfer" else ["rest"])}
                        keys=[(z["history"],z["role"],z["side"],z["hz"]) for z in r["runs"]]
                        if r["protocol_sha256"]!=stamp or r["seed"]!=[SEEDS[phase],b] or set(keys)!=required or len(keys)!=len(required):
                            raise ValueError(f"Incompatible record {path}")
                    else:
                        todo.append((phase,b,rate,stamp))
                state["active"]=phase
                p2.save_json(OUT/"queue_state.json",state)
                for f in as_completed([pool.submit(run_block,job) for job in todo]):
                    f.result()
                if phase=="orientation_cal":
                    state["gates"][phase]=pn_calibration()
                    p2.save_json(OUT/"frozen_pn.json",state["gates"][phase])
                elif phase=="orientation":
                    state["gates"][phase]=steering_gate()
                elif phase=="motor_cal":
                    state["gates"][phase]=lc_selection()
                    rate=state["gates"][phase]["hz"]
                    p2.save_json(OUT/"frozen_lc9.json",state["gates"][phase])
                elif phase in ("motor","transfer","water"):
                    state["gates"][phase]=motor_gate(phase,rate)
                state["completed"].append(phase)
                print(phase,"completed:",n,"blocks",state["gates"].get(phase,""),flush=True)
    state["active"]=None
    p2.save_json(OUT/"queue_state.json",state)


if __name__=="__main__":
    main()
