"""Rescore both Figure 2C cohorts and repeat the original whole-block bootstrap."""
import numpy as np
import pandas as pd
from paths import R, BUILD, read
import analyze_pilot_89 as original


def main():
    reference = pd.read_csv(R / "pilot_89/comparison.csv").set_index("pilot")
    axes = original.model_axes()
    results = []
    for pilot, cohort in [(54, 36), (89, 89)]:
        folder = R / f"pilot_{pilot}"
        table, _ = original.get_scores(folder, cohort, axes)
        saved = pd.read_csv(folder / "presentations.csv.gz")
        assert table[original.PRESENTATION].equals(saved[original.PRESENTATION])
        for reader in original.READERS:
            np.testing.assert_array_equal(table[reader + "_call"], saved[reader + "_call"])
        spec = read(folder / "protocol.json")
        result, _, _, _ = original.stats(table, pilot, spec["bootstrap_seed"], spec["bootstrap_draws"])
        for key, value in reference.loc[pilot].items():
            np.testing.assert_allclose(result[key], value, rtol=0, atol=2e-12)
        results.append(result)
    BUILD.mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(BUILD / "single_presentation.csv", index=False)
    print("All Figure 2C decisions, balanced accuracies and paired intervals verified for both cohorts.")


if __name__ == "__main__":
    main()
