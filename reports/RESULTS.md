# uni-dl — Training Run Results

Run date: 2026-04-21
Device: CPU (macOS arm64)
Python: 3.11
Tests: 82/82 pass (`python3.11 -m pytest -q`)

All three labs were executed end-to-end. Lab 2 and Lab 3 were run with
time-bounded, reduced-scale configurations on CPU so that the full
pipeline (data → model → train → evaluate → checkpoint → report) still
produces real, reproducible artifacts.

---

## Lab 1 — News Classification (AG News, 4 classes)

- Full dataset: 120 000 rows (train 84 000 / val 18 000 / test 18 000)
- 2 hyperparameter candidates × up to 3 epochs each
- Runtime: **127 s**

| Metric | Value |
|---|---|
| Best candidate | #0 (emb=128, hidden=128, dropout=0.2, lr=1e-3, batch=64) |
| Best epoch | 3 |
| Validation accuracy | **0.9075** |
| Test accuracy | **0.9122** |
| Test loss | 0.2593 |

Artifacts:
- `models/lab1_best_model.pt`
- `reports/lab1_metrics.json` (full per-epoch history)

---

## Lab 2 — Image Recognition (MNIST-PNG, 10 classes)

- Stratified subsample: 4 000 train / 800 test (400 & 80 per class)
- Two models trained and compared: Linear baseline vs. ResNet-18
- 3 epochs, batch=32, lr=1e-3, 244×244 ImageNet normalization
- Runtime: **~20 min**

| Model | Final Train Acc | Final Test Acc |
|---|---|---|
| LinearImageClassifier | 0.5225 | 0.5313 |
| ResNet-18 (from scratch) | 0.9725 | **0.9400** |

Best model: **ResNet-18**.

Artifacts:
- `models/lab2_linear_best.pt`
- `models/lab2_resnet_best.pt`
- `reports/lab2_metrics.json`
- `reports/lab2_predictions.png` (batch prediction visualization)

---

## Lab 3 — Hyperparameter Optimization (GridSearch vs. Optuna)

- Stratified subsample of AG News (1 500 rows / class → 4 200 train / 900 val / 900 test)
- Search space: 36 combinations (`lr × optimizer × activation × batch_size`)
- Trial epochs: 2 · Final-retrain epochs: 3
- Runtime: **96.5 s**

| Algorithm | Best Params | Val Acc | Final Test Acc | Time (s) |
|---|---|---|---|---|
| GridSearch | `{activation:ReLU, batch_size:32, lr:0.01, optimizer:Adam}` | 0.8457 | **0.8444** | 45.35 |
| Optuna | `{activation:ReLU, batch_size:32, lr:0.01, optimizer:Adam}` | 0.8457 | **0.8444** | 45.39 |

- Validation winner: **tie**
- Test winner: **tie**
- Runtime winner: **GridSearch** (by 0.04 s)

Both searches converged to the same optimum on this corpus. Optuna
hit the best configuration at trial #28 out of 36.

Artifacts:
- `models/lab3_best_grid.pt`
- `models/lab3_best_optuna.pt`
- `reports/lab3_grid_results.json`
- `reports/lab3_optuna_results.json`
- `reports/lab3_comparison.json`
- `reports/lab3_summary.md`

---

## How to reproduce

```bash
python3.11 -m venv .venv && source .venv/bin/activate
python3.11 -m pip install -r requirements.txt
python3.11 -m pip install "torch==2.3.0" "torchvision==0.18.0" "torchtext==0.18.0" "numpy<2"

python3.11 -m pytest -q
PYTHONPATH=src python3.11 scripts/run_lab1.py
PYTHONPATH=src python3.11 scripts/run_lab2.py
PYTHONPATH=src python3.11 scripts/run_lab3.py
```
