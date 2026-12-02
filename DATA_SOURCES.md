# Data, attribution and access

## Connectome and cell annotations

This release preserves the v783 cell order, signed edge subsets and reader coefficients used for the manuscript. The original research inventory records the following sources and terms. The pinned download URLs, byte sizes and SHA-256 for all seven upstream inputs (159,248,647 bytes in total) are in [upstream_files.tsv](release/upstream_files.tsv).

| Source | Use in this study | Attribution and recorded terms |
|---|---|---|
| FlyWire Consortium, FAFB materialization 783.0 | Proofread neuron root IDs, matched to the model and annotation releases | The original data record specifies Creative Commons Attribution 4.0 International. [FlyWire v783 data](https://zenodo.org/records/10676866) |
| Shiu et al., whole-brain model, commit `91bdd1e7dcf193f3e7ca5a8933497fcef63b7960` | Signed v783 weights and mapping between root IDs and model indices. The release provides the local project's simulation implementation. | The pinned upstream software repository records the MIT license. Cite both the model and the underlying connectome. Obtain the original inputs from the pinned source. [Model code and data](https://github.com/philshiu/Drosophila_brain_model/tree/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960) · [Model paper](https://doi.org/10.1038/s41586-024-07763-9) |
| FlyWire cell-type annotations, v3.2.0 | Names, cell sides, source and target selection | The project records CC BY 4.0 for this version's Zenodo archive. [Annotation release](https://doi.org/10.5281/zenodo.23037340) |
| Annotations v1.1.0, Shiu example notebook and historical sugar example | Historical provenance from the original network validation. None of these three files is needed to redraw the paper or to execute the one-block native test. | Release-specific terms for the old annotation table could not be confirmed from the local records. Follow the corresponding upstream source for each file. [Older annotation release](https://github.com/flyconnectome/flywire_annotations/tree/v1.1.0) |

To run the native v783 model, place `Connectivity_783.parquet` (100,804,642 bytes) and `Completeness_783.csv` (3,327,347 bytes) in `$FLYGWT_DATA_DIR/shiu/`. The native entry points verify both SHA-256 hashes before use. The other five upstream files document how the model was validated and annotated.

## Derived data distributed with the release

The release contains the ordered 96 MBON and 96 downstream target IDs, v783 types, candidate target ranking, signed selected connectivity, frozen readers and thresholds, training and test definitions, original per-block and per-pair results, both Figure 2C feature matrices, and Figure 3/S1 count differences. Regression readers include their scaling and raw-count coefficients. The two odor identities and all six physical conditions are preserved within every test block. The downstream analysis also includes the timing subset, drive calibration (192 blocks), held-out dose/onset tests (384 blocks), and the paired nonlinear readout control. See [reader files](release/readers.tsv), [the Appendix 1 map](release/figure_files.tsv) and [the tracked file inventory](release/files.tsv).

## Large simulation archives

These are project-generated data, distinct from the upstream connectome. The paths below are relative to the original research archive. A public download address or DOI for those archives has not been recorded. Readers with the original archive can point the commands in the README directly to it. The Pilot 89 cohort can alternatively be generated using the supplied code, upstream files and seeds.

| Cohort or data product | Size (decimal GB) | Availability |
|---|---:|---|
| Pilots 34, 35, 40 and 41 | 7.866, 7.866, 7.866 and 7.865 | Original recipient, donor, own-state and transfer trees. Block manifests are included. |
| Pilots 36 and 38 | 31.461 and 31.462 | Historical test and training simulation trees. Block manifests and the derived features needed for the paper's historical readouts are included. |
| Pilot 89 full raw events | 15.059 | 6,144 blocks with original seeds and hashes. Block 1 (2,448,469 bytes) is included. Use `release/regenerate.py` for additional blocks. |
| Stage 4 raw native test | 0.941 | 384 held-out blocks. [Direct raw-block hashes](release/native_test_manifest.tsv) come from the independently archived test bins. |
| Stage 4 calibration and test bins | 0.021 | All 192 calibration files and all 384 test files are included. The seven donor-readout conditions here are seven dose/onset combinations spanning four distinct amplitudes. |

The [simulation archive inventory](release/simulation_archives.tsv) gives exact counts and byte sizes. The listed trees total 110,406,386,551 bytes. Of those, 23,802,295 bytes are in this checkout and 110,382,584,256 bytes remain external. Those numbers cover the listed trees only. They exclude code, weights, figure products and derived scoring tables.

## Sharing status

The archived rights review, environment record and original 1,026-file inventory were checked in the source project. [Audit record](release/source_inventory_audit.json) records their checksums, the file inventory result and the implementation hash checks. The project-generated code, weights and computed results are assembled for release. Mehmet Çınar Özcan licenses the original project code, weights, figures and derived results under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The manuscript figures embedded in the supplied Word file are preserved in [reference](manuscript/reference) for provenance. Its original file hash and the embedded image hashes are listed in [provenance.json](manuscript/reference/provenance.json). The upstream licenses above apply to the corresponding source materials.
