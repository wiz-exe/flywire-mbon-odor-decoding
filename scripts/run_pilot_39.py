"""Reconstruct the two signed arrival sums from Pilot 38 replay events."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from check_pilot_25 import presentations
from check_pilot_35 import edge_sums
import run_pilot_38 as prior

OLD, N, BOOT, f = prior.OUT, prior.N, prior.BOOT, prior.f
OUT = OLD.parent/"pilot_39"
WINDOWS = ("early", "late")
CONDITIONS = ("recipient_own", "donor_same", "donor_opposite")


def freeze():
    spec = f.old.read_json(OLD/"protocol.json")
    raw = f.old.read_json(OLD/"raw_check.json")
    gate = f.old.read_json(OLD/"identity_gate.json")
    verified = f.old.read_json(OLD/"verification.json")
    assert spec["materialization"]==783 and spec["windows_steps"]==[[3750,5000],[5000,6250]]
    assert spec["delay_steps"]==18 and spec["blocks"]==N and spec["bootstrap_seed"]==BOOT
    assert gate["all_exact"] and gate["blocks"]==N and verified["reader_decisions_reproduced"]==N*36*4
    assert spec["native_acquisition"]==f.sha(Path(prior.acq.__file__))
    checks = dict(spec["controls"])
    checks.update({"protocol.json":raw["protocol"],"recovery_reader.npz":spec["projection"],"fixed_correction.npz":spec["correction"],
                   "arrival_counts.npz":raw["arrival_archive"],"responses.npz":raw["responses"],"block_manifest.csv":raw["manifest"],
                   "identity_gate.json":raw["identity_gate"],"identity_check.csv":gate["checks"],"anatomy_lock.json":spec["anatomy"]})
    for file,sha in checks.items():
        assert f.sha(OLD/file)==sha, file
    for name in ("verification.json","trials.csv.gz","gains.csv","correction_effects.csv"):
        checks[name]=f.sha(OLD/name)
    e = pd.read_csv(OLD/"target_inputs.csv.gz")
    mb,targets = [pd.read_csv(OLD/n).model_index.to_numpy() for n in ("mbons.csv","targets.csv")]
    assert np.array_equal(e.from_mbon, e.pre.isin(mb)) and set(targets)==set(e.post)
    assert len(mb)==len(targets)==96 and not set(mb).intersection(targets)
    assert len(e)==69223 and not e.duplicated(["pre","post"]).any() and e.from_mbon.sum()==1929
    assert np.allclose(e.signed_synapses*spec["lif_params"]["w_syn"],e.weight_mV)
    info = dict(pilot=39,parent_pilot=38,blocks=N,new_blocks=0,materialization=783,windows_steps=spec["windows_steps"],
                delay_steps=18,decision_tolerance=spec["tie_tolerance"],seed=BOOT,bootstrap_draws=10000,
                target_count=len(targets),mbon_count=len(mb),direct_presynaptic_cells=e.pre.nunique(),
                direct_edges=len(e),selected_mbon_edges=int(e.from_mbon.sum()),other_edges=int((~e.from_mbon).sum()),
                numerator_offset=spec["numerator_offset"],total_offset=spec["total_offset"],sources=checks,
                contrast="all direct minus selected MBON",primary="both all-input balanced agreement lower limits > 0.5",
                primary_coverage=.975,plan=f.sha(OUT/"PLAN.md"),extraction=f.sha(Path(__file__)))
    f.old.freeze(OUT/"protocol.json",info)
    return info


def setup(stamp,gate):
    global MB, TARGETS, MB_MASK, PTR, POST, WEIGHT, STAMP, GATE
    STAMP, GATE = stamp,gate
    MB,TARGETS = [pd.read_csv(OLD/n).model_index.to_numpy() for n in ("mbons.csv","targets.csv")]
    edges = pd.read_csv(OLD/"target_inputs.csv.gz")
    size = f.old.read_json(prior.acq.parent.previous.p29.anatomy/"anatomy.json")["network_cells"]
    mat = csr_matrix((edges.signed_synapses.to_numpy(np.int64),(edges.pre,np.searchsorted(TARGETS,edges.post))),shape=(size,96))
    PTR,POST,WEIGHT = mat.indptr,mat.indices,mat.data
    MB_MASK = np.zeros(size,bool)
    MB_MASK[MB]=True


def extract(job):
    b,rsha,dsha,osha,tsha = job
    files = [prior.path(b,k) for k in ("recipient","own","transfer")]
    assert [f.sha(p) for p in files]==[rsha,osha,tsha]
    totals = np.empty((3,2,3,2,96),np.int32)
    isolated = np.empty_like(totals)
    with np.load(files[0]) as raw, np.load(files[1]) as own, np.load(files[2]) as transfer:
        assert str(raw["stamp"])==STAMP and raw["seed"].tolist()==[prior.RECIPIENT,b]
        assert np.array_equal(raw["targets"],np.r_[MB,TARGETS])
        assert str(own["recipient_sha"])==str(transfer["recipient_sha"])==rsha and str(transfer["donor_sha"])==dsha
        assert str(own["protocol"])==str(transfer["protocol"])==STAMP and str(transfer["gate"])==GATE
        epochs={k:raw[k] for k in raw.files if k.startswith(("ref_","blank_"))}
        for d,o,t,n in presentations(epochs):
            di,oi = (125,250,375).index(d),"AB".index(o)
            key = f"{d}_{o}"
            assert str(own["fixed_"+key])==str(transfer["fixed_"+key])
            window = (t>=3732)&(t<6232)
            t,n = t[window],n[window]
            pending = (t<3750)&MB_MASK[n]
            fixed = (t<3750)|(~MB_MASK[n])
            fixed_sum = edge_sums(t[fixed],n[fixed],PTR,POST,WEIGHT)
            carry = edge_sums(t[pending],n[pending],PTR,POST,WEIGHT)
            events = (own["mbon_"+key],transfer[f"mbon_{key}_{o}"],transfer[f"mbon_{key}_{'BA'[oi]}"])
            for ci,event in enumerate(events):
                delivered = edge_sums(3750+event//96,MB[event%96],PTR,POST,WEIGHT)
                total,mbon = fixed_sum+delivered,carry+delivered
                assert max(np.abs(total).max(),np.abs(mbon).max()) < 2**31
                totals[di,oi,ci],isolated[di,oi,ci] = total,mbon
            assert np.array_equal(totals[di,oi,0],edge_sums(t,n,PTR,POST,WEIGHT))
    return totals.reshape(36,96),isolated.reshape(36,96)


def run(workers):
    lock=freeze()
    manifest=pd.read_csv(OLD/"block_manifest.csv")
    assert manifest.block.tolist()==list(range(1,N+1))
    whole=np.empty((N*36,96),np.int32)
    with np.load(OLD/"responses.npz") as old:
        isolated,targets=old["signed_input"],old["target_indices"]
    cols=["block","recipient_sha","donor_sha","own_sha","transfer_sha"]
    initargs=(lock["sources"]["protocol.json"],lock["sources"]["identity_gate.json"])
    with ProcessPoolExecutor(workers,initializer=setup,initargs=initargs) as pool:
        for i,(combined,selected) in enumerate(pool.map(extract,manifest[cols].itertuples(index=False,name=None),chunksize=4)):
            selection=slice(36*i,36*(i+1))
            whole[selection]=combined
            assert np.array_equal(isolated[selection],selected),i+1
            if (i+1)%1024==0:
                print("Reconstructed blocks",i+1,flush=True)
    prior.acq.parent.native.save_npz(OUT/"signed_inputs.npz",dict(all_signed=whole,mbon_signed=isolated,
                                  target_indices=targets,mV_per_unit=f.PARAM.w_syn))
    f.old.freeze(OUT/"raw_check.json",dict(blocks=N,files_checked=3*N,own_direct_sums_checked=12*N,
                 mbon_signed_vectors_exact=36*N,inputs=f.sha(OUT/"signed_inputs.npz"),protocol=f.sha(OUT/"protocol.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    run(parser.parse_args().workers)

