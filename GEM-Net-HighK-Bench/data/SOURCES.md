# Benchmark data

| Benchmark file used by the configurations | Records | Inputs |
| --- | ---: | --- |
| highk_bench.json | 4,253 candidate records | Periodic structures, band gaps, Fermi levels, and available Born effective charges. Elastic tensor fields are available for the relevant baseline and coverage analyses. |
| mp_petousis.json | 1,056 candidate records | Periodic structures and band gaps |
| highk_bench_band_gap_only.json | 4,247 fixed-split records | Periodic structures and band gaps for the within-HighK feature-restriction comparison |

Each prepared JSON is a list of material records. The key jid is the material identifier, target is the scalar dielectric constant, and atoms stores the periodic structure. Keep the original record order and use the IDs in splits/ to identify the evaluated samples. The HighK-Bench candidate file may include records outside the fixed split.

HighK-Bench is based principally on JARVIS-DFT. The manuscript also identifies the Materials Project, OQMD, and published studies as upstream sources. HighK-Bench identifiers in the prepared file are JARVIS IDs. The local prepared file does not store per-record provenance. MP Petousis follows the dielectric benchmark of Petousis et al.

- JARVIS-DFT: https://doi.org/10.1038/s41524-020-00440-1
- Materials Project: https://www.materialsproject.org/
- OQMD: https://www.oqmd.org/
- MP Petousis source paper and data pointers: https://doi.org/10.1038/sdata.2016.134

The prepared JSON files and reference target columns are pending provenance and redistribution review. Place authorized copies at the filenames above. The released material-ID splits, model predictions, and aggregate metrics are independently accessible. Upstream source links document the data origin, while the exact merged benchmark may require separate access.
