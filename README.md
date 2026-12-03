# Odor decoding after open-loop MBON state transfer in the FlyWire connectome

Mehmet Çınar Özcan · [ORCID 0009-0006-0482-7867](https://orcid.org/0009-0006-0482-7867)

Can the identity of an earlier donor odor still be read from the inputs and spikes of downstream neurons? This repository accompanies the Turkish manuscript on open-loop state transfer in the *Drosophila* FlyWire v783 model. It contains the frozen readers, the data behind Figures 1–4 and Supplementary Figure 1, and the code for scoring and replay. [Numerical verification](validation/REPORT.md) · [Data sources and archive sizes](DATA_SOURCES.md) · [Figures extracted from the paper](manuscript/reference) · [Figures redrawn from data](manuscript/reproduced)

## Supplementary data for the final manuscript

The two archives are available as [v1.1.0 release assets](https://github.com/wiz-exe/flywire-mbon-odor-decoding/releases/tag/v1.1.0).

| File | Contents | Size in bytes |
|---|---|---:|
| [Ek_Veri_1.zip](https://github.com/wiz-exe/flywire-mbon-odor-decoding/releases/download/v1.1.0/Ek_Veri_1.zip) | Reproducibility code and protocols, compact counts and states, reader coefficients, results tables, audits and Figure 3 plotting files. | 8,428,264 |
| [Ek_Veri_2.zip](https://github.com/wiz-exe/flywire-mbon-odor-decoding/releases/download/v1.1.0/Ek_Veri_2.zip) | Only the 96 raw recipient blocks of the four-donor control, one numbered file per block. The per-block manifest is in the first archive. | 195,024,029 |

Download both ZIPs and [SHA256SUMS.txt](https://github.com/wiz-exe/flywire-mbon-odor-decoding/releases/download/v1.1.0/SHA256SUMS.txt) to the same directory. On Linux, run `sha256sum -c SHA256SUMS.txt`. On macOS, use `shasum -a 256 -c SHA256SUMS.txt`. On Windows, run this PowerShell check from that directory.

```powershell
foreach ($line in Get-Content -LiteralPath SHA256SUMS.txt) {
    $hash, $file = $line -split '  ', 2
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash -ne $hash) {
        throw "SHA-256 mismatch for $file"
    }
    Write-Output "OK  $file"
}
```

The [v1.0.0 software DOI](https://doi.org/10.5281/zenodo.24769889) identifies the original code release. The [supplementary data DOI](https://doi.org/10.5281/zenodo.24775663) identifies the two data archives and their checksum list.

## What counts as evidence of donor identity?

A recipient and an independent donor first undergo whole-brain simulations. At 375 ms the replay uses the state of 96 donor mushroom body output neurons (MBONs) with the recipient's recorded inputs. Changing donor A to donor B leaves the physical recipient history and the non-MBON input to the downstream targets matched. The late readout window is [500, 625) ms. An 18-step transmission delay places the corresponding MBON emission window at [498.2, 623.2) ms. The three readouts use MBON arrivals, signed direct chemical input to 96 targets, and those targets' emitted spikes. The comparison describes this open-loop replay.

**Within-recipient ranking.** One physical pair contains the A and B donor arms of the same recipient block, odor and duration. The reader earns one point when its A score exceeds its B score, half a point for a tie within 10⁻¹⁰, and zero otherwise. The different-block control keeps recipient odor and duration fixed and compares A and B from different independent blocks. Both ranking measures use the same continuous scores for a given reader.

**Single-presentation balanced accuracy.** A frozen threshold assigns each presentation to A or B. The outcome averages recall for each odor, giving half credit to ties at the threshold. A block contributes two donor arms for each of six physical conditions (recipient A/B at 125, 250 or 375 ms). The analysis gives the conditions equal weight. Paired percentile intervals use 10,000 draws of complete recipient/donor blocks, keeping all arms, conditions and readers together. Pilots 89–91 share one confirmation cohort. The chemical reader's 22,763 within-recipient wins were known before Pilot 91 assessed the target-spike comparison.

## Reproduce the figures from a clean checkout

Run from the repository root with 64-bit CPython 3.14.3. The checks used Windows and the package versions in [requirements.txt](requirements.txt). On PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python release/check_inventory.py
python release/check_figure_files.py . --sha256
python release/figures.py
python release/verify.py
python release/single_presentation.py
python release/drive.py
```

On a POSIX shell, create the environment with `python3.14 -m venv .venv`, activate it with `source .venv/bin/activate`, and use `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. The remaining Python commands are the same. The verification used the recorded installed environment. Installing the pinned packages into a new environment depends on the availability of wheels for your platform.

The figure command writes PNG/PDF for Figures 1–4 and the original PNG for S1 to `build/figures/`. The verifier compares the numbers at the corrected paper’s printed precision, writing `build/paper_comparison.csv`. To verify either the original or the corrected Word copy, run `python release/verify.py --manuscript "path/to/manuscript.docx"` after drawing the figures. The verifier identifies the edition by hash and checks its embedded images. The corrected [Figure 2 artwork](manuscript/corrected/figure_2.png) records the pairing gain of +11.745 percentage points in B and the single-presentation difference of +0.445 points in C.

| Scientific question | Figure inputs relative to the repository root | Production and rendering |
|---|---|---|
| How is donor state transferred? (Fig. 1) | `results/pilot_89/protocol.json`, `results/pilot_34/{mbons,targets}.csv` | `scripts/simulate_pilot_89.py` and the replay modules define the experiment. `release/figures.py` draws its schematic. |
| Does matched ranking differ from single-presentation identification? (Fig. 2) | `results/pilot_91/{donor_pairs.csv.gz,comparison.csv}`, `results/pilot_90/summary.csv`, `results/pilot_89/{comparison,reader_results,primary_result}.csv` and historical Pilot 48/54 results | `scripts/analyze_pilot_89.py`, `analyze_pilot_90.py`, `analyze_pilot_91.py` and `build_manuscript_figure_2.py` under `scripts/`. The release reproduces the original English analysis figure and renders the Turkish panels. |
| When do target counts or spike times differ? (Fig. 3) | `results/pilot_93/{cell_differences.npz,primary.csv,dense_target_pairs.csv.gz}` | `scripts/pilot93_archive.py` and the event audit under `scripts/`. `release/figures.py` counts the four classes in the 16-block subset and checks the full-cohort numerator. |
| Do timing or tonic drive improve the spike readout? (Fig. 4) | `results/pilot_92/stage_4/{test_summary.csv,firing_change.csv,frozen.json,test/}`, `results/pilot_93/p92_primary_controls.csv` | `scripts/referee_experiment.py` and `plot_referee_experiment.py`. `release/drive.py` rescores the 384 held-out blocks and repeats the block bootstrap. |
| How many count changes involve one spike? (Fig. S1) | `results/pilot_93/cell_differences.npz`, `results/pilot_94/{histogram.csv,reader_results.csv,comparison.json}` | The original `histogram` function in `scripts/pilot94_analyze.py` runs directly on all 3,538,944 signed cell-pair differences. |

Ordered FlyWire root IDs are in `results/pilot_34/mbons.csv` and `targets.csv` in the same directory. Target ranking, all direct target edges and the MBON subset are provided with the anatomical lock. [Reader inventory](release/readers.tsv) lists the weight and threshold files. Pilot 38 supplies training blocks, with the historical six block folds and derived training features in the reader directories. Pilot 54 evaluates Pilot 36 data, and Pilot 89 uses fresh seeds. Stage 4 contains separate calibration and test manifests. [Appendix 1 map](release/figure_files.tsv) lists the 18 starting files, and [local code dependencies](release/code_dependencies.tsv) traces the research scripts.

## Recalculate from spikes or run the v783 model

The following command recounts the distributed raw block, reconstructs the signed chemical input from actual source arrivals and target-edge weights, and checks the ordered cell identities and the archived features.

```console
python release/recount.py
```

To repeat the full raw checks with the separately held archives, supply directories containing the numbered block files. The second command replays target spiking under all seven dose/onset regimes, verifies each block against the frozen bin data, and calculates the two paired intervals.

```console
python release/recount.py --all --raw-dir "/archive/results/pilot_89/raw"
python release/drive.py --native-dir "/archive/results/pilot_92/stage_4/native_test"
```

To run the original network, fetch the pinned Shiu model files listed in [DATA_SOURCES.md](DATA_SOURCES.md), and point `FLYGWT_DATA_DIR` to the folder containing `shiu/`. With those inputs, the first command checks the states, event arrays, replay controls and feature arrays of the distributed block. The second command regenerates the entire native block file and checks its SHA-256 against the original manifest.

```powershell
$env:FLYGWT_DATA_DIR = 'D:\datasets\flywire'
python release/native_example.py
python release/regenerate.py --blocks 1 --workers 1 --output build/regenerated
```

For the complete 6,144-block cohort, use the following commands. Allow at least 15.1 GB for the raw output alone, plus space for temporary simulation files. The release check regenerated block 1 from scratch and recounted all 6,144 previously simulated blocks.

```console
python release/regenerate.py --blocks 6144 --workers 12 --output build/regenerated
python release/recount.py --all --raw-dir build/regenerated/raw
```

Project code, reader weights, figures and results © 2026 Mehmet Çınar Özcan are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please credit the author, link to the license, and identify modifications. Cite the deposited code with [CITATION.cff](CITATION.cff). Third-party materials retain the terms and attributions in [DATA_SOURCES.md](DATA_SOURCES.md).
