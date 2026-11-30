# Experiments so far: an optimiser that learns its own curriculum

Nonlinear Optimization course project (Hitarth Kankar, Dwij Mehta). Summary as of 2026-11-17.
All results are averages over 5 seeds unless noted.

## Goal

An optimiser that trains on the data as it comes, with no hand-made masking or curriculum. It reweighs
the gradients of different parts of each batch, the weights can change across epochs, and the
validation score measures how well the model does in every setting.

## Terms

- **Easy signal**: the shortcut the model can lean on, e.g. colour in Colored MNIST or the
  neighbouring station's reading in Beijing.
- **Hard cases**: examples where the easy signal is missing or misleading.
- **Two settings**: every dataset is scored separately on easy-signal cases and on hard cases.
- **Three-part loss**: the combined optimiser trains on easy cases, hard cases, and the whole batch
  with the easy signal hidden. The **mix** is the share of weight on each part (easy / hard / hidden).

## Protocol

Adam; the epoch with the best validation score (averaged over settings) is kept and scored on a
separate test split; 5 seeds. Accuracy for Colored MNIST (higher is better), error (RMSE) for the rest
(lower is better).

---

## 0. Original idea on DRB (before the pivot)

- **Tried:** the two-view projection rule from the proposal, on a synthetic task in `drb-peer-distill`.
  Each step uses one gradient with the signal shown and one with it hidden.
- **Result:** it fixed the shortcut. But a fixed weight equal to its average weight gave the same
  numbers, and it costs 2 gradients per step.
- **Then:** new information said the DRB data is not suited to a curriculum, so we moved to new
  datasets. Nothing was run at full scale on DRB.

## 1. Does each candidate dataset actually have the problem? ([quick_check.py](quick_check.py))

| Dataset | Ordinary training | Signal hidden / never shown | Verdict |
|---|---|---|---|
| Colored MNIST, 15% wrong colour (accuracy) | 0.97 right colour / 0.10 wrong colour | 0.72 / 0.71 | Clear failure, kept |
| MovieLens-1M (error) | 0.91 known movies / 1.65 new movies | about 1.02 on new movies | Clear failure, kept |
| PhysioNet 2012 (ICU deaths, missing lab tests) | as good as or better than alternatives in every group | — | No failure, dropped |

CarbonGlobe was also looked at and judged unsuitable.

## 2. Reweighing only, nothing hidden ([reweigh.py](reweigh.py))

- **Tried:** fixed extra weight on hard cases (0.5 / 0.8 / 0.95), Group DRO, a rule that weights
  whichever setting does worse on validation, and a gradient-alignment rule.
- **Colored MNIST:** fixed 50/50, Group DRO and the worse-on-validation rule all reached about
  0.72 / 0.71. That equals never showing colour at all (0.73 / 0.73). Hiding colour at random failed
  (0.96 / 0.13). The alignment rule was unstable and swung to one extreme.
- **MovieLens:** every reweighing method failed, with 1.22–1.25 error on new movies against 1.02 for
  hiding. The hard cases (rare movies) are only 0.6% of the data, too few to learn from.
- **Takeaway:** reweighing works when there are enough hard cases, and hiding works when the signal
  goes missing. Neither works everywhere.

## 3. Combined optimiser: three-part loss with automatic refit ([combo.py](combo.py))

- **Method:** the three-part loss. After each epoch, the mix is refit (non-negative least squares) so
  the combined training gradient matches the validation gradient across settings. It costs about 2×
  ordinary training.
- **Colored MNIST:** 0.72 / 0.72, with the mix settling near 0.20 / 0.30 / 0.50.
- **MovieLens:** 0.91 / 1.01, with the mix near 0.56 / 0.02 / 0.42. It learned by itself that the
  rare-movie cases are useless here.
- **Takeaway:** the first method that worked on both datasets.

## 4. Added Beijing air quality

- **Setup:** predict PM2.5; the hard case is the neighbouring station's sensor being down (2% of
  training).
- **Result:** ordinary training gets 0.35 / 0.66, combined 0.35 / 0.65, hiding 0.35 / 0.63. Ordinary
  training fails only weakly here, and the combined optimiser is slightly behind hiding.

## 5. Synthetic sweep: signal missing vs misleading, 0.5%–25% hard cases

- **Missing signal:** combined 0.37, the same as hiding (0.37) and better than equal thirds (0.40).
- **Misleading signal:** combined ties equal thirds. At 10–25% hard cases, every method, including
  ordinary training, lands within 0.02 of the others.
- **Takeaway:** the best fixed recipe changes from case to case. The combined optimiser is at or near
  the best everywhere without being told which case it is in.

## 6. Fair baseline: 10 fixed mixes, best picked on validation

| Dataset (average over both settings) | Ordinary | Combined (1 run) | Best of 10 fixed mixes |
|---|---|---|---|
| Colored MNIST 15% (accuracy ↑) | 0.54 | **0.72** | 0.72 |
| MovieLens (error ↓) | 1.17 | **0.96** | 0.96 |
| Beijing (error ↓) | 0.50 | 0.50 | **0.49** |
| Synthetic, missing 2% (error ↓) | 0.42 | **0.37** | 0.37 |
| Synthetic, misleading 2% (error ↓) | 0.59 | 0.54 | **0.53** |

- **Result:** the combined optimiser ties on 3 datasets and trails by 0.012–0.025 on Beijing and the
  misleading cases.
- **Single fixed mix everywhere:** the best one (0.25 / 0.25 / 0.5) has a worst gap of 0.030, against
  0.025 for the adaptive version.
- **Decision:** fixed mixes are not acceptable as the method; the weights must adapt to each dataset
  within one run. The grid is a reference only.

## 7. Setting importance as the one input ("option 2")

- **Change:** we say how much each setting counts, and the optimiser finds the mix itself.

Worst gap to the best fixed mix picked in hindsight:

| Hard cases count for | Adaptive | Best single fixed mix |
|---|---|---|
| 20% | 0.012 | 0.044 |
| 50% | 0.025 | 0.030 |
| 80% | 0.026 | 0.029 |

- The best fixed mix changes with the importance, while the adaptive version just takes the number.
- **Issue 1:** on Colored MNIST, any unequal weight makes it give up one setting entirely by reading
  colour backwards (97% / 10%).
- **Issue 2:** on Beijing, it trusts the sensor-down training cases too much, and the gap grows to
  0.016 at 80%.

---

## What we can claim now

- One three-part loss with automatic refitting handles all four datasets in a single run, staying
  within 0.026 of the best mix picked in hindsight.
- Ordinary training fails badly on three of them.
- It does this without knowing which kind of problem the data has.

## What we can't claim yet

- That adapting clearly beats one well-chosen fixed mix. The margin over the best single mix is small
  (0.025 vs 0.030 at equal importance).

## Still open

1. **Decision needed:** should importance be a weight, which lets a setting fail as on Colored MNIST,
   or a minimum score each setting must reach?
2. **Fix:** stop the optimiser over-trusting hard training cases. This is the remaining gap on Beijing
   and the misleading cases.
3. **Not done yet:** shrinking the validation set (1/10, 1/100), and adding datasets whose best mixes
   differ sharply, so a single fixed mix clearly fails.

## Files

| File | What it is |
|---|---|
| [quick_check.py](quick_check.py) | Step 1: does each dataset show the problem |
| [reweigh.py](reweigh.py) | Step 2: reweighing only, nothing hidden |
| [combo.py](combo.py) | Steps 3–7: combined optimiser, Beijing and synthetic tasks, `--grid`, `--importance` |
| [results/](results/) | `{dataset}.json` (step 1), `reweigh_*.json` (2), `combo_*.json` (3–5), `grid_*.json` (6), `importance_*.json` (7) |
