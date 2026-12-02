"""Freeze the anatomy-only projection and recover arrival counts from Pilot 36 event logs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import check_pilot_35 as release
import run_pilot_36 as previous
from check_pilot_25 import presentations

OLD=previous.OUT
OUT=OLD.parent/"pilot_37"
N,BOOT=previous.N,previous.BOOT
LEFT,MID,RIGHT,DELAY=3750,5000,6250,18
f=previous.f


def freeze():
    spec=f.old.read_json(OLD/"protocol.json")
    assert spec["materialization"]==783 and spec["blocks"]==6144 and spec["delay_steps"]==DELAY
    assert spec["windows_steps"]==[[LEFT,MID],[MID,RIGHT]] and spec["bootstrap_seed"]==BOOT
    hashes=dict(spec["controls"],**{"input_reader.npz":spec["reader"]})
    for name in ("mbons.csv","targets.csv","mbon_to_targets.csv","mbon_reader.npz","input_reader.npz"):
        assert f.sha(OLD/name)==hashes[name]==f.sha(previous.OLD/name)
    release.OUT=OLD
    mb,target,(ptr,cols,values)=release.release_matrix()
    W=np.zeros((96,96),np.int64)
    W[np.repeat(np.arange(96),np.diff(ptr)),cols]=values
    edges=pd.read_csv(OLD/"mbon_to_targets.csv")
    assert len(edges)==np.count_nonzero(W)==1929
    with np.load(OLD/"mbon_reader.npz") as z:
        assert np.array_equal(z["target_indices"],mb)
        beta,mu=z["MBON_coef"],z["MBON_mean"]
    with np.load(OLD/"input_reader.npz") as z:
        assert np.array_equal(z["target_indices"],target)
    offset=float(mu@beta)
    directions=np.column_stack([beta-offset,np.ones(96)])
    cutoff=96*np.finfo(np.float64).eps
    weights,_,rank,singular=np.linalg.lstsq(W,directions,rcond=cutoff)
    projected=W@weights
    residual=directions-projected
    relative=np.linalg.norm(residual,axis=0)/np.linalg.norm(directions,axis=0)
    lock=OUT/"protocol.json"
    if not lock.exists():
        np.savez_compressed(OUT/"recovery_reader.npz",signed_weights=W,source_indices=mb,target_indices=target,
                            source_coef=beta,source_mean=mu,source_offset=offset,decision_weights=weights[:,0],
                            total_weights=weights[:,1],source_directions=directions,projected_directions=projected)
        src=pd.read_csv(OLD/"mbons.csv").copy()
        dst=pd.read_csv(OLD/"targets.csv").copy()
        for j,key in enumerate(("decision","total")):
            src[key+"_direction"],src[key+"_projected"],src[key+"_residual"]=directions[:,j],projected[:,j],residual[:,j]
            dst[key+"_weight"]=weights[:,j]
        src.to_csv(OUT/"source_directions.csv",index=False)
        dst.to_csv(OUT/"target_weights.csv",index=False)
        pd.DataFrame(dict(component=np.arange(1,97),singular_value=singular,retained=singular>singular[0]*cutoff)).to_csv(OUT/"singular_values.csv",index=False)
    with np.load(OUT/"recovery_reader.npz") as z:
        np.testing.assert_array_equal(z["signed_weights"],W)
        np.testing.assert_allclose(np.column_stack([z["decision_weights"],z["total_weights"]]),weights,atol=1e-11,rtol=1e-11)
    info=dict(pilot=37,parent=36,materialization=783,blocks=N,bootstrap_seed=BOOT,bootstrap_draws=10000,
              windows_steps=spec["windows_steps"],delay_steps=DELAY,threshold=0,tie_tolerance=spec["tie_tolerance"],
              matrix_unit="signed synapse",mV_per_unit=spec["lif_params"]["w_syn"],edges=len(edges),matrix_shape=list(W.shape),
              rank=int(rank),relative_cutoff=cutoff,absolute_cutoff=float(cutoff*singular[0]),
              retained_condition_number=float(singular[0]/singular[rank-1]),
              direction_order=["centered_decision","total_count"],relative_residual_norm=relative.tolist(),
              residual_norm=np.linalg.norm(residual,axis=0).tolist(),source_norm=np.linalg.norm(directions,axis=0).tolist(),
              direction_squared_norm_fraction_represented=(1-relative**2).tolist(),parent_protocol=f.sha(OLD/"protocol.json"),
              inputs={k:hashes[k] for k in ("mbons.csv","targets.csv","mbon_to_targets.csv","mbon_reader.npz","input_reader.npz")},
              projection=f.sha(OUT/"recovery_reader.npz"),plan=f.sha(OUT/"PLAN.md"),runner=f.sha(Path(__file__)),
              exploratory=True,new_blocks=0)
    f.old.freeze(lock,info)
    print("Frozen anatomy-only reader, matrix rank",rank,"relative residuals",relative,flush=True)
    return mb


def setup_worker(source_ids,gate):
    global MB,GATE
    MB,GATE=source_ids,gate


def count_windows(events,cuts):
    bounds=np.searchsorted(events,cuts)
    return np.stack([np.bincount(events[a:b]%96,minlength=96) for a,b in zip(bounds[:-1],bounds[1:])])


def recover_block(job):
    b,rec_hash,donor_hash,own_hash,tr_hash=job
    rec,own,tr=[previous.path(b,r) for r in ("recipient","own","transfer")]
    assert [f.sha(p) for p in (rec,own,tr)]==[rec_hash,own_hash,tr_hash]
    arrival=np.empty((3,2,3,2,96),np.int16)
    emission=np.empty_like(arrival)
    cuts=np.array([0,MID-LEFT,RIGHT-LEFT])*96
    with np.load(rec) as raw,np.load(own) as native,np.load(tr) as transfer:
        assert raw["seed"].tolist()==[previous.RECIPIENT,b] and np.array_equal(raw["targets"][:96],MB)
        assert str(transfer["gate"])==GATE and str(transfer["donor_sha"])==donor_hash
        assert str(native["recipient_sha"])==rec_hash==str(transfer["recipient_sha"])
        # Cache reference epochs shared by the three odor durations.
        epochs={k:raw[k] for k in raw.files if k.startswith(("ref_","blank_"))}
        for index,(d,o,t,n) in enumerate(presentations(epochs)):
            di,oi=divmod(index,2)
            take=(t>=LEFT-DELAY)&(t<RIGHT)&np.isin(n,MB)
            source=(t[take]-LEFT)*96+np.searchsorted(MB,n[take])
            pending=source[source<0]
            key=f"{d}_{o}"
            assert str(native["fixed_"+key])==str(transfer["fixed_"+key])
            logs=[native["mbon_"+key],transfer[f"mbon_{key}_{o}"],transfer[f"mbon_{key}_{'BA'[oi]}"]]
            assert np.array_equal(source[source>=0],logs[0])
            for ci,log in enumerate(logs):
                all_events=np.r_[pending,log]
                arrival[di,oi,ci]=count_windows(all_events,cuts-DELAY*96)
                emission[di,oi,ci]=count_windows(log,cuts)
    return arrival.reshape(36,96),emission.reshape(36,96)


def run(workers):
    mb=freeze()
    manifest=pd.read_csv(OLD/"block_manifest.csv")
    assert manifest.block.tolist()==list(range(1,N+1))
    gate=f.old.read_json(OLD/"identity_gate.json")
    assert gate["all_exact"] and gate["blocks"]==N and gate["protocol"]==f.sha(OLD/"protocol.json")
    with np.load(OLD/"responses.npz") as z,np.load(OUT/"recovery_reader.npz") as coeff:
        saved,signed=z["mbon"],z["signed_input"]
        W=coeff["signed_weights"]
        assert np.array_equal(z["mbon_indices"],mb) and np.array_equal(z["target_indices"],coeff["target_indices"])
    collected=np.empty_like(saved)
    jobs=manifest[["block","recipient_sha","donor_sha","own_sha","transfer_sha"]].itertuples(index=False,name=None)
    with ProcessPoolExecutor(workers,initializer=setup_worker,initargs=(mb,f.sha(OLD/"identity_gate.json"))) as pool:
        for i,(arriving,emitted) in enumerate(pool.map(recover_block,jobs,chunksize=4)):
            sel=slice(i*36,(i+1)*36)
            assert np.array_equal(emitted,saved[sel]) and np.array_equal(arriving@W,signed[sel]),i+1
            collected[sel]=arriving
            if (i+1)%1024==0:
                print("Raw blocks verified",i+1,N,flush=True)
    np.savez_compressed(OUT/"arrival_counts.npz",counts=collected,source_indices=mb)
    f.old.freeze(OUT/"raw_check.json",dict(blocks=N,recipient_own_transfer_hashes_matched=3*N,
                 aligned_vectors=len(saved),emission_vectors_matched=len(saved),signed_vectors_exact=len(saved),
                 reader=f.sha(OUT/"recovery_reader.npz"),arrival_archive=f.sha(OUT/"arrival_counts.npz"),
                 source_responses=f.sha(OLD/"responses.npz"),source_manifest=f.sha(OLD/"block_manifest.csv")))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=8)
    run(cli.parse_args().workers)
