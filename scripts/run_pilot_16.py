"""Run intact v783 reference/probe decisions with history-matched motor controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import run_pilot_06 as p6
import run_pilot_07 as p7
import run_pilot_09 as p9
from flygwt import config,lif

OUT=p6.p2.ROOT/"results/pilot_16"
P15=OUT.parent/"pilot_15"
P4=OUT.parent/"pilot_04b"
SEED,N,BIN=2026121001,96,p6.BIN
REFS=("A","B","blank")
PROBES=("A","B","sugar","LC9","blank")
MOTORS=("feed_left","feed_right","walk_left","walk_right")
PNS=("pn_A_left","pn_A_right","pn_B_left","pn_B_right")
ROLES=MOTORS+PNS
SCHEDULE=[(ref,probe) for ref in REFS for probe in PROBES]


def path_for(b):
    return OUT/"raw"/f"block_{b:03}.npz"


def event_train(b,phase,label,groups):
    if label=="blank":
        return p6.EMPTY
    if label in ("A","B"):
        stream=1 if phase=="reference" else 2
        return p6.combine(*(p6.draw(SEED,b,stream,groups[label+"_"+s],50) for s in p6.SIDES))
    assert phase=="probe" and label in ("sugar","LC9")
    return p6.draw(SEED,b,3 if label=="sugar" else 4,groups[label],100)


def design():
    protocol=p7.read_json(p6.OUT/"protocol.json")
    prev=p7.read_json(P15/"protocol.json")
    params=lif.LIFParams()
    assert protocol["materialization"]==prev["materialization"]==783
    assert protocol["lif_params"]==prev["model"]==asdict(params)
    assert p7.sha(Path(lif.__file__))==protocol["lif_sha256"]==prev["lif_sha256"]
    assert p7.sha(Path(p6.engine.__file__))==protocol["continuation_sha256"]
    assert p7.sha(Path(p6.__file__))==protocol["runner_sha256"]
    assert p7.sha(p6.OUT/"cell_ids.csv")==protocol["ids_sha256"]==prev["orn_roster_sha256"]
    assert p6.p2.pilot1.inputs(config.data_dir(),p6.p2.P1/"sources")==protocol["source_sha256"]
    cells=pd.read_csv(p6.OUT/"cell_ids.csv",dtype={"root_id":str,"supervoxel_id":str})
    groups=p6.make_groups(cells)
    ids,net=p9.read_model()
    good=cells[cells.selected].set_index("model_index")
    assert np.array_equal(ids[good.index],good.root_id.astype("int64"))
    rootlist=pd.read_csv(P4/"cell_ids.csv",dtype={"root_id":str})
    for odor in ("A","B"):
        old=set(rootlist[rootlist.role==f"pn_{odor}"].root_id)
        assert old==set(good.loc[[groups[f"pn_{odor}_{s}"].item() for s in p6.SIDES],"root_id"])
    assert p7.read_json(P4/"frozen_threshold.json")["threshold"]==22.625
    assert len(groups["sugar"])==21 and len(groups["LC9"])==179
    selected_groups={f"{o}_{s}":groups[f"{o}_{s}"] for o in ("A","B") for s in p6.SIDES}
    selected_groups.update({role:groups[role] for role in ("sugar","LC9",*ROLES)})
    roster=pd.concat([good.loc[v].reset_index().assign(pilot_role=k) for k,v in selected_groups.items()],ignore_index=True)
    roster.to_csv(OUT/"cell_ids.csv",index=False)
    motor_indices=[int(groups[r].item()) for r in MOTORS]
    pos=np.flatnonzero(np.isin(net.indices,motor_indices))
    pre=np.searchsorted(net.indptr,pos,side="right")-1
    post=net.indices[pos]
    aff=pd.DataFrame(dict(pre=pre,post=post,pre_root=ids[pre],post_root=ids[post],
                          weight_mV=net.weights[pos],csr_index=pos))
    aff["role"]=[MOTORS[motor_indices.index(i)] for i in post]
    aff.to_csv(OUT/"motor_afferents.csv",index=False)
    recorded=np.unique(np.r_[pre,[groups[r].item() for r in ROLES]])
    spec=dict(materialization=783,annotation=protocol["annotation_release"],lif_params=asdict(params),
              lif_sha256=protocol["lif_sha256"],source_sha256=protocol["source_sha256"],intact_network=True,
              seed=SEED,blocks=N,streams={"reference":1,"odor_probe":2,"sugar":3,"LC9":4},
              windows_ms={"rest":[-500,-250],"reference":[-250,0],"probe":[0,250],"post":[250,500]},
              bilateral_odor_Hz=50,sugar_LC9_Hz=100,odor_cells_per_antenna=33,sugar_cells=21,LC9_cells=179,
              refractory_zero=protocol["nerve_refractory_zero"],reference_order=list(REFS),
              trials=[list(k) for k in SCHEDULE],motor_roles=list(MOTORS),motor_indices=motor_indices,
              sensory_threshold=22.625,recorded_cells=len(recorded),afferent_edges=len(pos),
              plan_sha256=p7.sha(OUT/"PLAN.md"),runner_sha256=p7.sha(Path(__file__)),
              engine_sha256=protocol["continuation_sha256"],reader06_sha256=protocol["runner_sha256"],
              pilot06_sha256=p7.sha(p6.OUT/"protocol.json"),pilot15_sha256=p7.sha(P15/"protocol.json"),
              pn_threshold_sha256=p7.sha(P4/"frozen_threshold.json"),
              files={n:p7.sha(OUT/n) for n in ["cell_ids.csv","motor_afferents.csv"]})
    p7.freeze(OUT/"protocol.json",spec)
    return net,(groups,recorded,np.array(motor_indices))


def setup(folder,groups,recorded,motors):
    global KEEP,MOTOR
    p6.setup(folder,groups)
    KEEP=np.zeros(len(p6.PREP.rest),bool)
    KEEP[recorded]=True
    MOTOR=motors


def simulate(job):
    b,stamp=job
    rest=p6.engine.initial(p6.PREP)
    assert p6.PREP.params.bg_rate==0 and np.all(p6.PREP.rest==p6.PREP.params.v0)
    raw={k:[] for phase in ("ref","probe") for kind in ("input","spike") for k in
         [f"{phase}_{kind}_step",f"{phase}_{kind}_neuron",f"{phase}_{kind}_id"]}
    cp=[]
    def append(phase,kind,i,t,n):
        prefix=phase+"_"+kind
        raw[prefix+"_step"].append(t)
        raw[prefix+"_neuron"].append(n)
        raw[prefix+"_id"].append(np.full(len(t),i,np.int16))
    for j,ref in enumerate(REFS):
        rt,rn=event_train(b,"reference",ref,p6.p2.GROUPS)
        branch,s,n=p6.engine.advance(rest,p6.PREP,BIN,(rt,rn))
        k=KEEP[n]
        append("ref","input",j,rt-BIN,rn)
        append("ref","spike",j,s[k]-BIN,n[k])
        for probe in PROBES:
            i=SCHEDULE.index((ref,probe))
            pt,pn=event_train(b,"probe",probe,p6.p2.GROUPS)
            end,s,n=p6.engine.advance(branch,p6.PREP,2*BIN,(pt,pn))
            k=KEEP[n]
            append("probe","input",i,pt,pn)
            append("probe","spike",i,s[k],n[k])
            cp.append([[st.voltage[MOTOR],st.conductance[MOTOR]] for st in (branch,end)])
    path=path_for(b)
    with path.with_suffix(".tmp").open("wb") as handle:
        np.savez_compressed(handle,**{k:np.concatenate(v) for k,v in raw.items()},
                            stamp=stamp,seed=[SEED,b],motor_checkpoints=np.array(cp))
    path.with_suffix(".tmp").replace(path)
    return b


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=8)
    workers=ap.parse_args().workers
    net,init=design()
    path_for(1).parent.mkdir(parents=True,exist_ok=True)
    stamp=p7.sha(OUT/"protocol.json")
    todo=[]
    for b in range(1,N+1):
        path=path_for(b)
        if path.exists():
            with np.load(path) as data:
                assert str(data["stamp"])==stamp and data["seed"].tolist()==[SEED,b]
        else:
            todo.append((b,stamp))
    if todo:
        with tempfile.TemporaryDirectory(prefix="fly16_") as folder:
            for key in ("indptr","indices","weights"):
                np.save(Path(folder)/(key+".npy"),getattr(net,key))
            del net
            with ProcessPoolExecutor(workers,initializer=setup,initargs=(folder,*init)) as pool:
                for i,f in enumerate(as_completed([pool.submit(simulate,job) for job in todo]),1):
                    f.result()
                    if i%12==0:
                        print("Completed",i,"of",len(todo),flush=True)


if __name__=="__main__":
    main()
