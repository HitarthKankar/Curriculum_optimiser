# Towards an Optimiser That Learns Its Own Curriculum

Nonlinear Optimization course project (Hitarth Kankar, Dwij Mehta).

Models often lean on an easy signal (a shortcut) and fail on the cases where that signal is missing or
misleading. This repo tests an optimiser that trains on the data as it comes, with no hand-made
masking or curriculum: it reweighs the gradients of different parts of each batch, refits the weights
after every epoch, and judges itself by how well the model does in every setting.

**Results so far:** see [EXPERIMENTS_SUMMARY.md](EXPERIMENTS_SUMMARY.md).

## Setup

```bash
pip install -r requirements.txt
bash download_data.sh            # add --physionet to also fetch PhysioNet 2012 (step 1 only)
```

A GPU is optional; every script runs on CPU (slower) unless `--gpu N` is given.

## Data

The datasets are public but not stored in this repo (MovieLens's terms do not allow redistributing
it). `download_data.sh` fetches them into `data/`:

| Dataset | Source | Used in |
|---|---|---|
| MNIST (Colored MNIST is built from it) | [torchvision mirror](https://ossci-datasets.s3.amazonaws.com/mnist/) | steps 1–3, 6–7 |
| MovieLens-1M | [grouplens.org/datasets/movielens/1m](https://grouplens.org/datasets/movielens/1m/) | steps 1–3, 6–7 |
| Beijing multi-site air quality | [UCI dataset 501](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) | steps 4, 6–7 |
| PhysioNet Challenge 2012 | [physionet.org/content/challenge-2012](https://physionet.org/content/challenge-2012/1.0.0/) | step 1 only (dropped) |

The synthetic task is generated in code.

## Reproducing each step

Step numbers follow [EXPERIMENTS_SUMMARY.md](EXPERIMENTS_SUMMARY.md). Every command takes
`--seeds` (default 5) and `--gpu N` (default CPU), and overwrites its results file.

| Step | Command | Writes |
|---|---|---|
| 1. Does the dataset have the problem? | `python quick_check.py cmnist\|movielens\|physionet` | `results/{dataset}.json` |
| 2. Reweighing only | `python reweigh.py cmnist\|movielens` | `results/reweigh_{dataset}.json` |
| 3–5. Combined optimiser | `python combo.py cmnist\|movielens\|beijing\|synthetic` | `results/combo_{dataset}.json` |
| 6. Grid of fixed mixes | `python combo.py {dataset} --grid` | `results/grid_{dataset}.json` |
| 7. Setting importance | `python combo.py {dataset} --importance 0.2 0.8` | `results/importance_{dataset}.json` |

The adaptive method is `combo_val_match` in [combo.py](combo.py) (`refit_q` refits the mix).
The grid is the slowest step: several hours for all four datasets on shared GPUs.

Step 0 (the two-view projection rule on DRB) lives in a separate repository and is not included here.
