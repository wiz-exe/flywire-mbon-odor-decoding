"""Recompute the Pilot 47/55 five-bin controls without writing to either archive."""
import hashlib
import json
from pathlib import Path

import pandas as pd

import check_pilot_47 as p47
import check_pilot_55 as p55


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pilot_92/stage_4/historical"


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    votes, metrics, error = p47.all_scores()
    checked, passed47 = p47.check_intervals(votes,metrics)
    calls = p55.predictions()
    passed55 = p55.metrics(calls)
    rows=[]
    hashes={}
    for pilot, folder, filename, metric, names in (
        (47,p47.OUT,"rates.csv","measure",["chrono","total","permuted_mean","chrono_minus_total","chrono_minus_permuted_mean"]),
        (55,p55.OUT,"test_rates.csv","metric",["temporal_ba","total_ba","permuted_ba","temporal_minus_total_ba","temporal_minus_permuted_ba"])
    ):
        data=pd.read_csv(folder/filename,dtype={"duration_ms":str})
        pooled=data.loc[data.input_odor.eq("all") & data.duration_ms.eq("all")]
        if pilot==55:
            pooled=pooled.loc[pooled.cohort.eq("all")]
        pooled=pooled.set_index(metric)
        for label in names:
            row=pooled.loc[label]
            rows.append(dict(pilot=pilot,metric=label,eligible=int(row.eligible),estimate=row.estimate,
                             lo95=row.lo,hi95=row.hi,bootstrap_draws=10000))
        for file in (filename,"test_bins.npz","decision.json","training_lock.json","primary_result.csv"):
            hashes[f"pilot_{pilot}/{file}"]=sha(folder/file)
    pd.DataFrame(rows).to_csv(OUT/"summary.csv",index=False)
    audit=dict(pilot47_scores=36_864*120,pilot47_intervals=checked,pilot47_permutation_intervals=120,
               pilot47_max_absolute_score_error=error,pilot47_primary_lower_positive=passed47,
               pilot55_scores=36_864*120,pilot55_intervals=231,pilot55_primary_lower_positive=passed55,
               known_inputs=hashes,plan=sha(OUT/"PLAN.md"),script=sha(Path(__file__)),
               original_check_scripts={str(p):sha(ROOT/f"scripts/check_pilot_{p}.py") for p in (47,55)})
    (OUT/"checks.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
