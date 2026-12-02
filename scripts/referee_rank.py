"""Paired donor rankings in the Pilot 89 archive, without refitting any reader."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "pilot_92/stage_2"
P38, P46, P48, P49, P89, P91 = [RESULTS / f"pilot_{i}" for i in (38, 46, 48, 49, 89, 91)]
N, SEED, DRAWS, TOL = 6144, 2027022202, 10000, 1e-10
KEYS = ["block", "duration_ms", "input_odor", "state_odor"]
ARMS = ["source", "chemical", "target_spikes", "projected"]
CONTRASTS = [("source", "chemical"), ("chemical", "target_spikes"), ("source", "target_spikes")]


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hit(x):
    assert np.isfinite(x).all()
    return np.where(x > TOL, 1., np.where(x < -TOL, 0., .5))


def integer_delta(x):
    assert x.shape == (12*N, 96) and np.issubdtype(x.dtype, np.integer)
    return np.subtract(x[::2], x[1::2], dtype=np.int64)


def paired():
    paths = {}
    for base, filename, expected in (
        (P89, "presentations.csv.gz", read_json(P89/"decision.json")["files"]["presentations.csv.gz"]),
        (P89, "test_features.npz", read_json(P89/"extraction.json")["features"]),
        (P91, "donor_pairs.csv.gz", read_json(P91/"decision.json")["files"]["donor_pairs.csv.gz"]),
        (P38, "mbon_to_targets.csv", read_json(P49/"training_lock.json")["source_files"]["pilot_38/mbon_to_targets.csv"]),
    ):
        file = base / filename
        paths[str(file.relative_to(RESULTS))] = sha(file)
        assert sha(file) == expected
    extraction = read_json(P89/"extraction.json")
    assert extraction["materialization"] == 783 and extraction["source_emission_steps"] == [4982,6232]
    assert extraction["target_emission_steps"] == [5000,6250] and extraction["source_delay_steps"] == 18
    presentations = pd.read_csv(P89/"presentations.csv.gz", float_precision="round_trip")
    wanted = pd.MultiIndex.from_product([range(1,N+1), (125,250,375), list("AB"), list("AB")], names=KEYS)
    assert wanted.equals(pd.MultiIndex.from_frame(presentations[KEYS]))
    assert presentations.pilot.eq(89).all() and presentations.test_window.eq("late").all()
    assert presentations.condition.eq(np.where(presentations.input_odor == presentations.state_odor, "donor_same", "donor_opposite")).all()
    pairs = presentations.iloc[::2][KEYS[:-1]].reset_index(drop=True).copy()
    prior = pd.read_csv(P91/"donor_pairs.csv.gz", float_precision="round_trip")
    pd.testing.assert_frame_equal(pairs,prior[KEYS[:-1]])
    errors = {}
    with np.load(P89/"test_features.npz",allow_pickle=False) as f:
        for field in KEYS:
            np.testing.assert_array_equal(f[field], presentations[field])
        weights = {}
        for arm,base,file,axis in (("source", P49, "source_reader.npz","source"), ("chemical",P48,"input_reader.npz","target"),
                                   ("target_spikes",P46,"donor_reader.npz","target")):
            path = base / file
            paths[str(path.relative_to(RESULTS))] = sha(path)
            assert sha(path) == read_json(base/"training_lock.json")["reader"]
            if arm == "source":
                assert sha(path) == read_json(P89/"score_check.json")["test_reader_checks"]["source"]["reader_sha256"]
            else:
                assert sha(path) == read_json(P91/"score_audit.json")["readers_sha256"][arm]
            with np.load(path, allow_pickle=False) as reader:
                for suffix in ["indices","root_ids"]:
                    np.testing.assert_array_equal(reader[axis+"_"+suffix], f[axis+"_"+suffix])
                weights[arm] = reader["raw_coef"]
                np.testing.assert_array_equal(weights[arm], reader["coef"]/reader["scale"])
                assert reader["intercept"].item() == 0 and reader["tolerance"].item() == TOL
        matrix = np.zeros((96,96),dtype=np.int64)
        edges = pd.read_csv(P38/"mbon_to_targets.csv")
        for axis,idx,root in (("source","pre","pre_root_id"),("target","post","post_root_id")):
            indices = pd.Index(f[axis+"_indices"]).get_indexer(edges[idx])
            assert (indices >= 0).all()
            np.testing.assert_array_equal(f[axis+"_root_ids"][indices], edges[root])
            edges["axis_"+idx] = indices
        assert np.allclose(edges.signed_synapses * .275, edges.weight_mV)
        np.add.at(matrix, (edges.axis_pre,edges.axis_post),edges.signed_synapses)
        assert np.count_nonzero(matrix) == 1929
        sx, chem, spikes = f["source_counts"],f["all_signed"],f["target_counts"]
        source_delta, direct = integer_delta(sx), integer_delta(chem)
        np.testing.assert_array_equal(source_delta @ matrix, direct)
        np.testing.assert_array_equal(integer_delta(f["mbon_signed"]), direct)
        archived = presentations.source_score.to_numpy()
        regenerated = sx @ weights["source"]
        errors["archived_source_max_absolute_score_error"] = float(np.max(np.abs(archived-regenerated)))
        np.testing.assert_allclose(archived, regenerated, atol=2e-14,rtol=2e-14)
        delta = {"source":archived[::2]-archived[1::2], "chemical":direct@weights["chemical"],
                 "target_spikes":integer_delta(spikes)@weights["target_spikes"]}
        np.testing.assert_array_equal(hit(delta["source"]), hit(source_delta@weights["source"]))
        projected = matrix@weights["chemical"]
        delta["projected"] = source_delta@projected
        np.testing.assert_allclose(delta["projected"],delta["chemical"],rtol=3e-13,atol=3e-11)
        np.testing.assert_array_equal(hit(delta["projected"]),hit(delta["chemical"]))
        pd.DataFrame(dict(root_id=f["source_root_ids"], index=f["source_indices"], independent=weights["source"],
                          projected_chemical=projected)).to_csv(OUT/"source_weights.csv",index=False)
    pairs["source_A"],pairs["source_B"]=archived[::2],archived[1::2]
    for arm, values in delta.items():
        pairs[arm+"_delta"], pairs[arm+"_hit"] = values, hit(values)
        if arm in ("chemical","target_spikes"):
            np.testing.assert_allclose(values,prior[arm+"_delta"],rtol=1e-13,atol=1e-11)
            np.testing.assert_array_equal(pairs[arm+"_hit"],prior[arm+"_hit"])
    for arm,count in (("chemical",22763),("target_spikes",18491)):
        assert pairs[arm+"_hit"].eq(1).sum()==count and pairs[arm+"_hit"].eq(.5).sum()==0
    agreement=[]
    for arm in ["source","projected"]:
        ca, cb = pairs[arm+"_hit"], pairs.chemical_hit
        agreement.append(dict(source_coefficients=arm, pairs=len(pairs),
            wins=int(ca.eq(1).sum()),ties=int(ca.eq(.5).sum()), mismatched_rankings=int(ca.ne(cb).sum()),
            source_only_correct=int((ca.eq(1)&cb.eq(0)).sum()),chemical_only_correct=int((ca.eq(0)&cb.eq(1)).sum()),
            max_abs_score_difference_vs_direct=float(np.max(abs(delta[arm]-delta["chemical"])))))
    pd.DataFrame(agreement).to_csv(OUT/"projection_audit.csv",index=False)
    pairs.to_csv(OUT/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    return pairs,dict(inputs=paths, **errors, blocks=N, pairs=len(pairs), integer_projections_exact=len(pairs)*96,
                      seed=SEED, draws=DRAWS, plan=sha(OUT/"PLAN.md"), script=sha(Path(__file__)))


def summarize(pairs):
    data = {arm:pairs[arm+"_hit"].to_numpy().reshape(N,6) for arm in ARMS}
    for first,second in CONTRASTS:
        data[first+"_minus_"+second]=data[first]-data[second]
    metrics=list(data)
    samples=np.stack(list(data.values()),axis=-1)
    blocks=pd.DataFrame(samples.mean(axis=1),columns=metrics)
    blocks.insert(0,"block",np.arange(1,N+1))
    blocks.to_csv(OUT/"blocks.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    rng=np.random.default_rng(SEED)
    draws=np.empty((DRAWS,7,len(metrics)))
    for first in range(0,DRAWS,50):
        take=rng.integers(0,N,size=(50,N))
        counts=np.bincount((take+N*np.arange(50)[:,None]).ravel(),minlength=50*N).reshape(50,N)
        rates=(counts@samples.reshape(N,-1)/N).reshape(50,6,-1)
        draws[first:first+50,:6]=rates
        draws[first:first+50,6]=rates.mean(axis=1)
    bounds=np.quantile(draws,[.025,.975],axis=0)
    rows=[]
    for i,(duration,odor) in enumerate([(d,o) for d in (125,250,375) for o in "AB"]+[("all","all")]):
        for j,metric in enumerate(metrics):
            v=data[metric].ravel() if i==6 else data[metric][:,i]
            row=dict(metric=metric,duration_ms=duration,input_odor=odor,pairs=len(v),estimate=v.mean(),
                     lo95=bounds[0,i,j],hi95=bounds[1,i,j],blocks=N)
            if metric in ARMS:
                row.update(wins=int(np.sum(v==1)),ties=int(np.sum(v==.5)),losses=int(np.sum(v==0)))
            rows.append(row)
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"summary.csv",index=False)
    return result.query("metric=='source_minus_chemical' and input_odor=='all'").iloc[0]


if __name__=="__main__":
    pairs, audit=paired()
    row=summarize(pairs)
    audit["primary"]={k:float(row[k]) for k in ("estimate","lo95","hi95")}
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
    print(row.to_string(),flush=True)
