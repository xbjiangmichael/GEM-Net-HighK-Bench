# GEM-Net

GEM-Net predicts scalar dielectric constants of inorganic crystals using periodic crystal graphs, electronic descriptors, and a learnable physics-informed baseline. The main model uses concatenation and compact projection. Cross-attention appears as a fusion control.

## Repository contents

| Path | Contents |
| --- | --- |
| models/ and the root Python files | GEM-Net model, graph construction, electronic feature processing, and training implementation |
| configs/ | Recorded settings for the matched GEM-Net and ALIGNN 2.0 runs, and validation selections for XGBoost |
| splits/ | Material IDs in the fixed train, validation, and test splits |
| predictions/ | Model predictions on the original dielectric scale, indexed by material ID |
| results/metrics.csv | Recomputed regression errors, signed bias, Spearman rank correlation, Top-K overlap, and range-specific errors |
| normalization/ | Recorded electronic-feature normalization arrays for the available GEM-Net runs |
| data/SOURCES.md | Benchmark provenance and input file format |
| tools/verify_results.py | CPU-only verification using the Python standard library |

HighK-Bench uses 3,399/424/424 train/validation/test samples. MP Petousis uses 844/105/105. The original candidate pools contain 4,253 and 1,056 records, respectively. The results report fixed-split comparisons with one run per listed configuration.

## Verify the released results

From the repository root, run:

    python tools/verify_results.py

This checks the fixed splits and all prediction IDs. To recompute the metrics, supply the corresponding local benchmark JSON files. For metrics only, a CSV with id and target columns also works.

    python tools/verify_results.py --highk data/highk_bench.json --petousis data/mp_petousis.json

Top-K is the overlap of the predicted and true top K. Ties are ordered by ascending material ID. Signed bias is mean prediction minus mean target. Test CSVs retain the model outputs. The benchmark JSON and test labels require a separate download or access arrangement.

## Training source and recorded settings

The recorded environment used Python 3.10, PyTorch 2.7.0 with CUDA 12.8, PyTorch Geometric 2.8.0.post1, and Pydantic 1.10.26. See ENVIRONMENT.md for versions and installation notes. The configurations in configs/ point to the benchmark filenames in data/SOURCES.md. The training loader uses the order of the records and the fixed seed to reproduce the saved split, so preserve the input record order.

After installing the environment and placing the exact benchmark JSON under data/, the configuration can be passed to the GEM-Net training entry point. For example, from the repository root:

    python -c "import json; from train import train_dgl; train_dgl(json.load(open('configs/highk_bench/gemnet.json', encoding='utf-8')), test_only=False, use_save=False)"

This command starts training and writes to runs/. Compare the newly written ids_train_val_test.json with the matching JSON under splits/. Both main configurations have been checked against saved predictions and splits. Fresh end-to-end training from this package has yet to be verified. The structure-only joint ablation settings are under configs/archived/. Its historical configuration has zero electronic inputs, which the current snapshot rejects during configuration validation. Its archived predictions and metrics remain available.

Recorded ALIGNN and XGBoost configuration files describe their respective baseline environments and are intended for their upstream workflows. Matformer and CGCNN predictions have been checked against the fixed test pools. Matching training configuration artifacts for those two baselines are unavailable in this package.

## Data and attribution

See data/SOURCES.md for original sources, benchmark schema, and the data release status. Matformer and ALIGNN attribution and upstream license notices are in THIRD_PARTY_NOTICES.md.
