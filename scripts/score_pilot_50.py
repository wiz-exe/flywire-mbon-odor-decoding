"""Recover absolute signed late inputs, including recipient background, before applying frozen thresholds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from flygwt import config
from analyze_pilot_42 import GZIP, freeze, read_json, save_npz, sha
from check_pilot_35 import edge_sums
from extract_pilot_42 import DURATIONS, LEFT, MID, RIGHT, SIZE, locked, roster
from replay_pilot_34 import digest
from run_pilot_39 import CONDITIONS
from score_pilot_44 import raw_archive
from score_pilot_46 import BLOCK_COLS, DELAY, KEYS, N, RESULTS, TOL, check_streams, late_codes

OUT, P34, P35, P46, P48, P49 = [RESULTS/f"pilot_{i}" for i in (50,34,35,46,48,49)]
PILOTS = (34,35)
READERS = ("chemical","source")
PRESENTATION = ["pilot","block","duration_ms","input_odor","state_odor"]


def prepare_worker(folder, stamp, gate, source, targets, cells, weights):
    global FOLDER, STAMP, GATE, ROSTER, SOURCE, SLOTS, EDGES, SELECTED
    FOLDER, STAMP, GATE = folder, stamp, gate
    SOURCE, ROSTER = source, np.r_[source,targets]
    SLOTS = np.full(cells, -1, dtype=np.int32)
    SLOTS[source] = np.arange(SIZE)
    EDGES = weights.indptr, weights.indices, weights.data
    SELECTED = weights[source].toarray()


def read_block(job):
    block, rseed, dseed, rsha, dsha, osha, tsha, rdrive, ddrive = job
    name = f"block_{block:03}.npz"
    background = np.empty((3,2,SIZE), np.int32)
    arrivals = np.empty((3,2,3,SIZE), np.int16)  # own, physical A, physical B
    native_total = np.empty_like(background)
    with (raw_archive(FOLDER/"recipient"/name,rsha) as raw, raw_archive(FOLDER/"donor"/name,dsha) as donor,
          raw_archive(FOLDER/"own"/name,osha) as own, raw_archive(FOLDER/"transfer"/name,tsha) as transfer):
        assert raw["stamp"].item()==donor["stamp"].item()==own["protocol"].item()==transfer["protocol"].item()==STAMP
        assert own["recipient_sha"].item()==transfer["recipient_sha"].item()==rsha
        assert transfer["donor_sha"].item()==dsha and transfer["gate"].item()==GATE
        for data, seed, expected in ((raw,rseed,rdrive),(donor,dseed,ddrive)):
            np.testing.assert_array_equal(data["targets"],ROSTER)
            assert data["seed"].tolist()==[seed,block]
            assert digest(*(data[f"drive_{o}_{suffix}"] for o in "AB" for suffix in ("t","n")))==expected
        for di,duration in enumerate(DURATIONS):
            for oi,odor in enumerate("AB"):
                key = f"{duration}_{odor}"
                assert own["fixed_"+key].item()==transfer["fixed_"+key].item()
                # The entire late emission window is in the blank epoch of each duration.
                times = raw["blank_"+key+"_t"].astype(np.int32)+10*duration
                keep = (times>=MID-DELAY)&(times<RIGHT-DELAY)
                times, cells = times[keep], raw["blank_"+key+"_n"][keep]
                slots = SLOTS[cells]
                bg = edge_sums(times[slots<0],cells[slots<0],*EDGES)[1]
                total = edge_sums(times,cells,*EDGES)[1]
                assert np.abs(bg).max()<2**31 and np.abs(total).max()<2**31
                background[di,oi],native_total[di,oi] = bg,total
                native_codes = np.sort((times[slots>=0]-LEFT)*SIZE+slots[slots>=0])
                for k,(archive,suffix) in enumerate(((own,key),(transfer,key+"_A"),(transfer,key+"_B"))):
                    packed = archive["mbon_"+suffix]
                    assert np.all(packed[1:]>packed[:-1]) and np.all((packed>=0)&(packed<(RIGHT-LEFT)*SIZE))
                    selected = late_codes(packed,DELAY)
                    counts = np.bincount(selected%SIZE,minlength=SIZE)
                    assert counts.max()<2**15
                    arrivals[di,oi,k] = counts
                    if k==0:
                        np.testing.assert_array_equal(selected,native_codes)
                        np.testing.assert_array_equal(total,bg+counts@SELECTED)
    return background,arrivals,native_total


def anatomy():
    source,target,target_roots,ncells = roster()
    source_roots = pd.read_csv(P34/"mbons.csv").root_id.to_numpy()
    for folder in (P34,P35):
        protocol = read_json(folder/"protocol.json")
        assert protocol["materialization"]==783 and protocol["delay_steps"]==DELAY
        locked(folder/"anatomy_lock.json",protocol["anatomy"])
        files = read_json(folder/"anatomy_lock.json")["files"]
        for name in ("mbons.csv","targets.csv","target_inputs.csv.gz","mbon_to_targets.csv"):
            locked(folder/name,files[name])
            assert files[name]==read_json(P34/"anatomy_lock.json")["files"][name]
    edge = pd.read_csv(P34/"target_inputs.csv.gz")
    assert not edge.duplicated(["pre","post"]).any() and len(edge)==69223 and edge.from_mbon.sum()==1929
    assert np.array_equal(edge.from_mbon,edge.pre.isin(source)) and np.all(edge.signed_synapses!=0)
    np.testing.assert_array_equal(target,np.sort(edge.post.unique()))
    ids = pd.read_csv(config.data_dir()/"shiu"/"Completeness_783.csv",usecols=[0],dtype=np.int64).iloc[:,0].to_numpy()
    np.testing.assert_array_equal(ids[edge.pre],edge.pre_root_id)
    np.testing.assert_array_equal(ids[edge.post],edge.post_root_id)
    np.testing.assert_allclose(edge.signed_synapses*.275,edge.weight_mV,atol=1e-12,rtol=0)
    matrix = csr_matrix((edge.signed_synapses.to_numpy(np.int64),(edge.pre,np.searchsorted(target,edge.post))),
                        shape=(ncells,SIZE))
    return source,target,source_roots,target_roots,matrix


def run(workers):
    spec,training = read_json(OUT/"protocol.json"),read_json(OUT/"training_lock.json")
    locked(OUT/"PLAN.md",spec["plan"])
    locked(OUT/"protocol.json",training["protocol"])
    assert training["plan"]==spec["plan"] and spec["test_pilots"]==list(PILOTS)
    assert spec["windows_steps"]==[[MID,RIGHT]] and spec["source_delay_steps"]==DELAY
    assert spec["blocks_per_pilot"]==N and spec["threshold_tolerance"]==spec["difference_tolerance"]==TOL
    for name,h in spec["source_files"].items():
        locked(RESULTS/name,h)
    for name,h in training["training_files"].items():
        locked(OUT/name,h)
    assert all(spec["source_files"].get(name)==h for name,h in training["source_files"].items())
    threshold_file = OUT/"thresholds.npz"
    locked(threshold_file,training["thresholds"])
    models = (P48/"input_reader.npz",P49/"source_reader.npz")
    for r,f in zip(READERS,models):
        locked(f,training[r+"_reader"])
        locked(f,read_json(f.parent/"training_lock.json")["reader"])
    with np.load(threshold_file) as z:
        th = {r:z[r+"_threshold"].item() for r in READERS}
        assert z["tolerance"].item()==TOL and all(np.isfinite(list(th.values())))
    source,target,source_roots,target_roots,weights = anatomy()
    with np.load(models[0]) as chemical, np.load(models[1]) as direct:
        for z,key,ix,roots in ((chemical,"target",target,target_roots),(direct,"source",source,source_roots)):
            np.testing.assert_array_equal(z[key+"_indices"],ix)
            np.testing.assert_array_equal(z[key+"_root_ids"],roots)
            assert z["tolerance"].item()==TOL and z["intercept"].item()==0
        cb,sb = chemical["raw_coef"],direct["raw_coef"]
        assert chemical["mV_per_unit"].item()==.275
    archive = read_json(P46/"score_check.json")
    locked(P46/"trials.csv.gz",archive["trials"])
    locked(P46/"test_counts.npz",archive["counts"])
    legacy = pd.read_csv(P46/"trials.csv.gz",usecols=["pilot",*KEYS,"state_odor"])
    with np.load(P46/"test_counts.npz") as z:
        np.testing.assert_array_equal(z["source_indices"],source)
        p46_counts = z["source_counts"]
    tables = [pd.read_csv(folder/"block_manifest.csv") for folder in (P34,P35)]
    independence = check_streams(tables)
    mbon_weights=weights[source].toarray()
    frames, all_signed, source_counts, isolated = [],[],[],[]
    for pilot,folder,table in zip(PILOTS,(P34,P35),tables):
        stamp,gate = sha(folder/"protocol.json"),read_json(folder/"identity_gate.json")
        assert gate["all_exact"] and gate["blocks"]==N and gate["protocol"]==stamp
        locked(folder/"identity_check.csv",gate["checks"])
        locked(folder/"block_manifest.csv",read_json(RESULTS/"pilot_36"/"history"/"sources.json")[f"pilot{pilot}"])
        np.testing.assert_array_equal(table.block,np.arange(1,N+1))
        signed = np.empty((N,3,2,2,SIZE),np.int32)
        aligned = np.empty((N,3,2,3,SIZE),np.int16)
        args = folder,stamp,sha(folder/"identity_gate.json"),source,target,weights.shape[0],weights
        with ProcessPoolExecutor(workers,initializer=prepare_worker,initargs=args) as pool:
            jobs = table[BLOCK_COLS].itertuples(index=False,name=None)
            for i,(bg,arr,native) in enumerate(pool.map(read_block,jobs,chunksize=6)):
                aligned[i] = arr
                component=arr@mbon_weights
                full=bg[:,:,None,:]+component
                assert np.abs(full).max()<2**31
                np.testing.assert_array_equal(native,full[:,:,0])
                signed[i]=full[:,:,1:]
                if (i+1)%512==0:
                    print(f"Pilot {pilot} absolute inputs {i+1}/{N}",flush=True)
        local = legacy[legacy.pilot==pilot].copy()
        prior = pd.read_csv(folder/"trials.csv",usecols=[*KEYS,"state_odor"])
        prior = prior[prior.test_window=="late"]
        compare_cols=[*KEYS,"state_odor"]
        assert prior[compare_cols].reset_index(drop=True).equals(local[compare_cols].reset_index(drop=True))
        expected = pd.MultiIndex.from_product([range(1,N+1),DURATIONS,list("AB"),CONDITIONS,["late"]],names=KEYS)
        assert expected.equals(pd.MultiIndex.from_frame(local[KEYS]))
        flip = (local.condition=="donor_opposite")
        np.testing.assert_array_equal(local.state_odor,np.where(flip,local.input_odor.map({"A":"B","B":"A"}),local.input_odor))
        old_order = aligned.copy()
        old_order[:,:,1,1:] = aligned[:,:,1,1:][:,:,::-1,:]
        np.testing.assert_array_equal(old_order.reshape(-1,SIZE),p46_counts[local.index])
        if pilot==35:
            with np.load(folder/"responses.npz") as z:
                np.testing.assert_array_equal(old_order.reshape(-1,SIZE)@mbon_weights,z["signed_input"][prior.index])
        eligible=local[local.condition!="recipient_own"].sort_values(PRESENTATION)
        assert len(eligible)==N*12
        np.testing.assert_array_equal(eligible.state_odor,np.tile(list("AB"),N*6))
        eligible["pilot46_row"]=eligible.index
        frames.append(eligible)
        aa=aligned[:,:,:,1:].reshape(-1,SIZE)
        ss=signed.reshape(-1,SIZE)
        iso=aa@mbon_weights
        np.testing.assert_array_equal((ss-iso)[::2],(ss-iso)[1::2])
        np.testing.assert_array_equal(aa,p46_counts[eligible.index])
        source_counts.append(aa)
        all_signed.append(ss)
        isolated.append(iso.astype(np.int32))
    frame = pd.concat(frames,ignore_index=True)
    arr,all_s,mb_s=map(np.concatenate,(source_counts,all_signed,isolated))
    features=OUT/"test_features.npz"
    keys={k:frame[k].to_numpy(dtype="U1" if k.endswith("odor") else int) for k in PRESENTATION}
    save_npz(features,dict(all_signed=all_s,mbon_signed=mb_s,source_counts=arr,source_indices=source,target_indices=target,
                          source_root_ids=source_roots,target_root_ids=target_roots,**keys))
    for reader,features_array,coef in (("chemical",all_s,cb),("source",arr,sb)):
        score=features_array@coef
        assert np.isfinite(score).all()
        margin=score-th[reader]
        pred=np.where(margin>TOL,"A",np.where(margin< -TOL,"B","tie"))
        frame[reader+"_score"],frame[reader+"_call"]=score,pred
        frame[reader+"_hit"]=np.where(pred=="tie",.5,pred==frame.state_odor)
    path=OUT/"presentations.csv.gz"
    frame.to_csv(path,index=False,compression=GZIP)
    freeze(OUT/"score_check.json",dict(protocol=sha(OUT/"protocol.json"),plan=spec["plan"],training_lock=sha(OUT/"training_lock.json"),
           code=sha(Path(__file__)),thresholds=sha(threshold_file),chemical_reader=sha(models[0]),source_reader=sha(models[1]),
           features=sha(features),presentations=sha(path),readers_thresholds=th,tolerance=TOL,independence=independence,
           tested_presentations=len(frame),fixed_recipient_pairs=len(frame)//2,anatomical_edges=weights.nnz,
           selected_mbon_edges=int(np.count_nonzero(mbon_weights)),background_nonzero_vectors=int(np.any(all_s[::2]!=mb_s[::2],axis=1).sum()),
           raw_archive_hashes=2*N*4,p46_aligned_source_vectors_including_own=2*N*18,own_native_absolute_sums=2*N*6,
           pilot35_archived_mbon_signed_verified=N*18,matched_background=bool(np.array_equal((all_s-mb_s)[::2],(all_s-mb_s)[1::2]))))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=6)
    run(cli.parse_args().workers)
