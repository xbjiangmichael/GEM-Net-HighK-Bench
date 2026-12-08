# Training environment recorded locally

| Dependency | Recorded version |
| --- | --- |
| Python | 3.10.20 |
| torch | 2.7.0+cu128 |
| torch-geometric | 2.8.0.post1 |
| torch-scatter | 2.1.2+pt27cu128 |
| torch-sparse | 0.6.18+pt27cu128 |
| pydantic | 1.10.26 |
| pytorch-ignite | 0.5.5 |
| jarvis-tools | 2026.6.12 |
| numpy | 2.0.1 |
| pandas | 2.3.3 |
| scipy | 1.15.3 |
| scikit-learn | 1.7.2 |
| sympy | 1.14.0 |
| matplotlib | 3.10.9 |
| tqdm | 4.69.1 |
| tensorboard | 2.21.0 |

Install torch and the PyG native extensions from wheel sets that match the operating system, Python version, torch build and CUDA runtime. The version table is a snapshot of the available local environment. For offline metrics verification, Python 3.10 or newer is sufficient. XGBoost and ALIGNN use separate upstream environments. The XGBoost validation settings and version are recorded in the per-run selection JSON.
