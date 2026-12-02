"""Independently regenerate olfactory streams and the paired Figure 2 endpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "pilot_89"
N = 6144
PRIOR_MANIFESTS = (34, 35, 36, 38, 40, 41)
ROLES = ("recipient", "donor")


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def antennas():
    cells = pd.read_csv(RESULTS / "pilot_07/orn_inputs.csv")
    groups = {}
    for key, group in cells.groupby(["odor", "side"]):
        ids = group.sort_values("rank").model_index.to_numpy(dtype="<i4")
        assert len(ids) == len(np.unique(ids)) == 33
        groups[key] = ids
    return groups


def drive_digest(seed, block, groups):
    # The same random rank fires in the A/B and bilateral templates. Only cell IDs differ.
    draws = np.random.default_rng([int(seed), int(block), 1]).random((5000, 33))
    step, rank = np.nonzero(draws[1250:] < .005)
    both_times = np.tile(step, 2).astype("<i4")
    digest = hashlib.sha256()
    for odor in "AB":
        cells = np.concatenate([groups[odor, side][rank] for side in ("left", "right")])
        digest.update(both_times)
        digest.update(np.ascontiguousarray(cells, dtype="<i4"))
    return digest.hexdigest()


def audit_drives():
    spec = read_json(OUT / "protocol.json")
    groups = antennas()
    # Verify the independent implementation on a historical native receipt before use.
    old36 = pd.read_csv(RESULTS / "pilot_36/block_manifest.csv").iloc[0]
    for role in ROLES:
        assert drive_digest(old36[role + "_seed"], 1, groups) == old36[role + "_drive_sha"]
    registry = RESULTS / "pilot_34/historical_drives.csv"
    historical = set(pd.read_csv(registry).drive_sha)
    hashes = {str(registry.relative_to(RESULTS)): sha(registry)}
    columns = [role + "_drive_sha" for role in ROLES]
    for pilot in PRIOR_MANIFESTS:
        file = RESULTS / f"pilot_{pilot}/block_manifest.csv"
        historical.update(pd.read_csv(file, usecols=columns).to_numpy().ravel())
        hashes[str(file.relative_to(RESULTS))] = sha(file)
    new = pd.DataFrame({"block": np.arange(1, N + 1)})
    for role in ROLES:
        master = spec.get(role + "_seed", spec.get("seed") if role == "recipient" else None)
        assert isinstance(master, int)
        new[role + "_drive_sha"] = [drive_digest(master, block, groups) for block in new.block]
    current = set(new[columns].to_numpy().ravel())
    assert len(current) == 2 * N and not current.intersection(historical)
    file = OUT / "seeds.csv"
    pd.testing.assert_frame_equal(new, pd.read_csv(file)[["block", *columns]])
    summary = dict(new_streams=len(current), historical_streams=len(historical), overlap=0,
                   native_reference_block_matched=True, hashes=hashes, seeds_sha256=sha(file),
                   protocol_sha256=sha(OUT / "protocol.json"))
    (OUT / "drive_independence.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(f"Verified {len(current):,} independent streams against {len(historical):,} archived streams.", flush=True)


def audit_outcome():
    spec = read_json(OUT / "protocol.json")
    independence = read_json(OUT / "drive_independence.json")
    expected = OUT / "seeds.csv"
    assert sha(expected) == independence["seeds_sha256"]
    assert sha(OUT / "protocol.json") == independence["protocol_sha256"]
    columns = ["block", "recipient_drive_sha", "donor_drive_sha"]
    native = pd.read_csv(OUT / "block_manifest.csv")
    pd.testing.assert_frame_equal(native[columns].sort_values("block").reset_index(drop=True), pd.read_csv(expected)[columns])
    data = pd.read_csv(OUT / "presentations.csv.gz")
    keys = ["block", "duration_ms", "input_odor", "state_odor"]
    expected_index = pd.MultiIndex.from_product([range(1, N + 1), (125, 250, 375), tuple("AB"), tuple("AB")], names=keys)
    assert pd.MultiIndex.from_frame(data[keys]).equals(expected_index)
    true_a = data.state_odor.eq("A").to_numpy()
    credit, correct_by_odor = {}, {}
    with np.load(OUT / "test_features.npz", allow_pickle=False) as features:
        for field in keys:
            np.testing.assert_array_equal(features[field], data[field])
        target = pd.read_csv(RESULTS / "pilot_36/targets.csv")
        source = pd.read_csv(RESULTS / "pilot_36/mbons.csv")
        for prefix, roster in (("target", target), ("source", source)):
            np.testing.assert_array_equal(features[prefix + "_indices"], roster.model_index)
            np.testing.assert_array_equal(features[prefix + "_root_ids"], roster.root_id)
        for name, reader_pilot, variable in (("spike", 53, "target_counts"), ("chemical", 51, "all_signed"), ("source", 49, "source_counts")):
            is_source = name == "source"
            prefix = "source" if is_source else "target"
            filename = "source_reader.npz" if is_source else "logistic_reader.npz"
            values = features[variable]
            assert values.shape == (N * 12, 96) and np.issubdtype(values.dtype, np.integer)
            with np.load(RESULTS / f"pilot_{reader_pilot}" / filename, allow_pickle=False) as model:
                np.testing.assert_array_equal(model[prefix + "_indices"], features[prefix + "_indices"])
                np.testing.assert_array_equal(model[prefix + "_root_ids"], features[prefix + "_root_ids"])
                tolerance = float(model["tolerance"])
                assert tolerance == 1e-10
                if is_source:
                    with np.load(RESULTS / "pilot_50/thresholds.npz") as cuts:
                        cutoff = float(cuts["source_threshold"])
                    scores = values @ (model["coef"] / model["scale"])
                else:
                    cutoff = 0.
                    scores = values @ model["raw_coef"] + model["raw_intercept"]
            assert np.isfinite(scores).all()
            calls = np.where(scores > cutoff + tolerance, "A", np.where(scores < cutoff - tolerance, "B", "tie"))
            np.testing.assert_array_equal(calls, data[name + "_call"])
            hit = np.where(calls == "tie", .5, calls == data.state_odor)
            np.testing.assert_array_equal(hit, data[name + "_hit"])
            credit[name] = hit.reshape(N, 12)
            correct_by_odor[name] = {odor: float(hit[mask].mean()) for odor, mask in (("A", true_a), ("B", ~true_a))}

    # Use direct resampling of paired block sums. The A and B class sizes are equal in every block.
    diff = (credit["chemical"] - credit["spike"]).sum(axis=1)
    rng = np.random.default_rng(spec["bootstrap_seed"])
    means = []
    for _ in range(500):
        draws = rng.integers(N, size=(20, N))
        means.extend(diff[draws].sum(axis=1) / (N * 12))
    lower, upper = np.quantile(means, [.025, .975])
    point = diff.sum() / (12 * N)
    result = pd.read_csv(OUT / "primary_result.csv")
    assert len(result) == 1
    np.testing.assert_allclose([point, lower, upper], result[["estimate", "lo", "hi"]].iloc[0], atol=2e-14, rtol=0)
    summary = dict(manifest_sha256=sha(OUT / "block_manifest.csv"), independent_drives_matched=2*N,
                   presentations_checked=N*12, reader_decisions_checked=N*36, class_recall=correct_by_odor,
                   point=float(point), lower=float(lower), upper=float(upper), confirmed=bool(lower > 0),
                   audit_code_sha256=sha(Path(__file__)), primary_result_sha256=sha(OUT / "primary_result.csv"))
    (OUT / "independent_check.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("drives", "outcome"))
    args = cli.parse_args()
    (audit_drives if args.stage == "drives" else audit_outcome)()
