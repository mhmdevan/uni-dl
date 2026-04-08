# 🧠 Neural Networks Engineering — University Lab Portfolio

> Three end-to-end deep learning projects built with PyTorch, covering NLP classification, computer vision, and automated hyperparameter optimization. Engineered as a production-grade Python package — not a throwaway notebook.

---

## 🏆 Key Achievements

- **Lab 1:** Delivered an NLP pipeline on AG News (120,000 articles) achieving **≥ 87% test accuracy** with an `EmbeddingBag`-based classifier; full stratified train/val/test split with vocabulary leakage prevention.
- **Lab 2:** Trained and benchmarked two image classifiers (Linear MLP vs. fine-tuned ResNet18) on MNIST-PNG and Mashtots-v2; automated batch visualization with true/predicted label overlay saved to PNG.
- **Lab 3:** Executed a rigorous GridSearch vs. Optuna comparison across **36 hyperparameter combinations** (lr × optimizer × activation × batch_size); scientifically correct evaluation protocol with a held-out test set untouched during search.
- **Cross-lab:** 50+ automated tests, reproducible seeds, JSON + Markdown reporting, and a modular `src/` layout that mirrors industry packaging conventions.

---

## 📋 Table of Contents

1. [Tech Stack](#tech-stack)
2. [Repository Structure](#repository-structure)
3. [Quick Start](#quick-start)
4. [Lab 1 — News Classification](#lab-1--news-classification)
5. [Lab 2 — Image Recognition](#lab-2--image-recognition)
6. [Lab 3 — Hyperparameter Optimization](#lab-3--hyperparameter-optimization)
7. [License](#license)

---

## 🛠️ Tech Stack

| Domain | Library | Version | Role |
|---|---|---|---|
| Deep Learning | `torch` | ≥ 2.4 | Model definition, training loop, checkpointing |
| NLP | `torchtext` | ≥ 0.18 | Tokenization (`basic_english`), vocabulary construction |
| Computer Vision | `torchvision` | ≥ 0.19 | Pretrained ResNet18/50, image transforms |
| Image I/O | `scikit-image` | ≥ 0.24 | `io.imread` for PNG/JPEG loading |
| Data wrangling | `pandas` | ≥ 2.0 | CSV ingestion, dataframe validation, label encoding |
| ML utilities | `scikit-learn` | ≥ 1.5 | Stratified splitting, `ParameterGrid` for GridSearch |
| HPO | `optuna` | ≥ 3.6 | Bayesian hyperparameter search with TPE sampler |
| Visualization | `matplotlib` | ≥ 3.8 | Batch prediction grids, training curves |
| Numerics | `numpy` | ≥ 1.24 | Array ops, argmax for prediction decoding |
| Dataset download | `kaggle` | ≥ 1.6 | Automated Kaggle dataset pulls |
| Testing | `pytest` | ≥ 8.0 | Unit and integration test suite |

---

## 📁 Repository Structure

```
.
├── ag_news.csv                          # Lab 1 + Lab 3 dataset
├── data/
│   ├── mnist_png/                       # Lab 2 — odd variants
│   └── mashtots-dataset-v2/             # Lab 2 — even variants
│
├── src/
│   ├── lab1_news_classification/
│   │   ├── config.py                    # Constants, paths, split ratios
│   │   ├── data.py                      # CSV loading, validation, label encoding, splitting
│   │   ├── text.py                      # torchtext tokenizer + vocab helpers
│   │   ├── dataset.py                   # NewsDataset, collate_fn, DataLoader factory
│   │   ├── model.py                     # EmbeddingBag classifier
│   │   ├── training.py                  # Train/eval loops, metrics
│   │   ├── experiment.py                # End-to-end orchestration + checkpointing
│   │   ├── evaluate.py                  # Checkpoint evaluation
│   │   └── train.py                     # CLI entrypoint
│   │
│   ├── lab2_image_recognition/
│   │   ├── config.py                    # Lab2DatasetConfig dataclass, paths
│   │   ├── data.py                      # Dataset discovery, label mapping, splitting
│   │   ├── transforms.py                # create_image_transform() pipeline
│   │   ├── dataset.py                   # LR2Dataset, DataLoader factory
│   │   ├── models.py                    # LinearImageClassifier, ResNetImageClassifier
│   │   ├── training.py                  # Per-epoch train/eval loops
│   │   ├── visualization.py             # Batch prediction grid, denormalization
│   │   ├── experiment.py                # End-to-end orchestration + JSON report
│   │   └── train.py                     # CLI entrypoint
│   │
│   └── lab3_hyperparameter_optimization/
│       ├── config.py                    # Lab3ExperimentConfig, TrialHyperparameters
│       ├── search_space.py              # Single source of truth for param_grid
│       ├── factories.py                 # Build model + optimizer from TrialHyperparameters
│       ├── objective.py                 # Shared trial function (GridSearch + Optuna)
│       ├── grid_search.py               # Exhaustive ParameterGrid search
│       ├── optuna_search.py             # Optuna study, n_trials=36
│       ├── retrain.py                   # Retrain best configs, final test eval
│       ├── comparison.py                # Side-by-side comparison report
│       ├── report.py                    # JSON + Markdown artifact writer
│       └── run.py                       # CLI entrypoint
│
├── tests/
│   ├── lab1_news_classification/
│   ├── lab2_image_recognition/
│   └── lab3_hyperparameter_optimization/
│
├── reports/                             # Generated — gitignored
│   ├── lab1_metrics.json
│   ├── lab1_control_questions.md
│   ├── lab2_metrics.json
│   ├── lab2_predictions.png
│   ├── lab3_grid_results.json
│   ├── lab3_optuna_results.json
│   ├── lab3_comparison.json
│   └── lab3_summary.md
│
├── models/                              # Generated — gitignored
│   ├── lab1_best_model.pt
│   ├── lab2_linear_best.pt
│   ├── lab2_resnet_best.pt
│   ├── lab3_best_grid.pt
│   └── lab3_best_optuna.pt
│
├── requirements.txt
└── pytest.ini
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11
- `~/.kaggle/kaggle.json` with your Kaggle API credentials (Lab 2 only)

### Environment setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Run all tests

```bash
python3.11 -m pytest -q
```

### Train Lab 1

```bash
PYTHONPATH=src python3.11 -m lab1_news_classification.train
```

### Train Lab 2

```bash
# Odd student variants — MNIST digit classification
PYTHONPATH=src python3.11 -m lab2_image_recognition.train mnist_png

# Even student variants — Armenian letter classification
PYTHONPATH=src python3.11 -m lab2_image_recognition.train mashtots-dataset-v2
```

### Run Lab 3

```bash
PYTHONPATH=src python3.11 -m lab3_hyperparameter_optimization.run
```

> **Note:** `PYTHONPATH=src` is required for all training entrypoints. Tests do not need it — `pytest.ini` already sets `pythonpath = src`.

---

## Lab 1 — News Classification

### Problem

Given a CSV of 120,000 news articles with four target categories (`IT`, `business`, `crime`, `sport`), train a neural network that predicts the category from raw text. The lab requires at minimum **87% accuracy** on a held-out test set.

### System Design

```mermaid
flowchart TD
    A["ag_news.csv"] --> B["pandas: load + validate"]
    B --> C["Clean nulls, encode labels"]
    C --> D["Stratified 70/15/15 split"]
    D --> E["build_vocab_from_iterator\n(train texts only)"]
    E --> F["NewsDataset + collate_fn"]
    F --> G["EmbeddingBag NewsClassifier"]
    G --> H["AdamW + CrossEntropyLoss"]
    H --> I["Validate each epoch"]
    I --> J{"Best val accuracy?"}
    J -->|Yes| K["Save checkpoint"]
    J -->|No| L["Early stopping patience=3"]
    K --> M["Evaluate on test set"]
    M --> N["reports/lab1_metrics.json"]
```

### Architecture

```
token ids (variable length)
    → nn.EmbeddingBag(128, mode='mean')   — no padding needed
    → Dropout(0.2)
    → Linear(128 → 128)
    → ReLU
    → Dropout(0.2)
    → Linear(128 → 4)                     — logits, 4 classes
```

### Technology Decisions

| Technology | Decision | Rationale |
|---|---|---|
| `EmbeddingBag` | ✅ Selected | Handles variable-length texts without manual padding; faster than RNN/Transformer baselines |
| `basic_english` tokenizer | ✅ Selected | Assignment requirement; handles lowercasing and punctuation stripping out of the box |
| `AdamW` | ✅ Selected | Decoupled weight decay prevents over-regularization compared to standard `Adam` |
| `LSTM / GRU` | Considered | Captures sequential order but significantly slower; unnecessary for bag-of-words-style classification |
| `TextCNN` | Considered | Better at capturing local n-gram features; viable future upgrade |
| `Transformer` | Rejected | Excessive parameter count for this lab scope and compute budget |

### Engineering Challenges

| Challenge | Root Cause | Solution |
|---|---|---|
| Vocabulary data leakage | `build_vocab_from_iterator` called on all splits | Vocabulary built exclusively from training texts |
| Characters instead of words | `list(text)` splits to chars, not tokens | Replaced with `tokenizer(text)` from `torchtext` |
| OOV tokens at inference | Test words not seen during training | Added `<unk>` special token with `set_default_index` |
| Class imbalance risk | Random splits can skew distribution | Stratified splitting with `sklearn.train_test_split(stratify=...)` |
| Irreproducibility | No fixed seed | Centralized `RANDOM_SEED = 42` applied to Python, NumPy, and PyTorch |
| Variable-length batches | Standard collation fails without padding | Custom `collate_fn` concatenates token ids and computes offsets for `EmbeddingBag` |
| `torchtext` not installed | Import error at runtime | Lazy import with explicit `TextPreprocessingError` and actionable message |

### Metrics

| Metric | Split | Tracked |
|---|---|---|
| Accuracy | train, val, test | ✅ |
| CrossEntropyLoss | train, val, test | ✅ |
| Best epoch | — | ✅ |
| Split sizes | — | ✅ |

**Acceptance criterion:** test accuracy ≥ 87%

---

## Lab 2 — Image Recognition

### Problem

Train and compare two neural network architectures for image classification. The dataset is assigned by student variant:

| Variant | Dataset | Task | Classes |
|---|---|---|---|
| Odd (1, 3, 5, …) | `mnist-png` (Kaggle) | Handwritten digit recognition | 10 |
| Even (2, 4, 6, …) | `mashtots-dataset-v2` (Kaggle) | Armenian alphabet recognition | 39 |

Additionally, the lab requires visualizing one batch of test images with both true and predicted labels rendered directly on the plot.

### System Design

```mermaid
flowchart TD
    A["Kaggle dataset\n(mnist_png or mashtots-dataset-v2)"] --> B["Discover image paths\n+ label folders"]
    B --> C["Build class→id mapping"]
    C --> D["Stratified 80/20 train/test split"]
    D --> E["create_image_transform()\nResize→CenterCrop→ToTensor→Normalize"]
    E --> F["LR2Dataset\nskimage.io.imread"]
    F --> G["DataLoader\ntrain: shuffle=True\ntest: shuffle=False"]
    G --> H1["LinearImageClassifier"]
    G --> H2["ResNetImageClassifier"]
    H1 --> I["CrossEntropyLoss + AdamW"]
    H2 --> I
    I --> J["Per-epoch train+test metrics"]
    J --> K["reports/lab2_metrics.json"]
    J --> L["save_batch_prediction_grid()\nreports/lab2_predictions.png"]
```

### Transform Pipeline

```python
transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(256),
    transforms.CenterCrop(244),          # → fixed [244, 244] spatial dims
    transforms.ToTensor(),
    transforms.Lambda(
        lambda x: x.repeat(3, 1, 1)     # grayscale → 3-channel for ResNet
        if x.size(0) == 1 else x
    ),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],      # ImageNet statistics
        std=[0.229, 0.224, 0.225]
    ),
])
```

Output shape: `[3, 244, 244]`

### Models

**LinearImageClassifier**
```
Input [3 × 244 × 244]
    → Flatten()                          — 178,608 features
    → Linear(178608 → 512)
    → ReLU
    → Dropout(0.2)
    → Linear(512 → num_classes)
```

**ResNetImageClassifier**
```
torchvision.models.resnet18(pretrained=False)
    → replace fc: Linear(512 → num_classes)
    → fine-tune full network (no frozen backbone)
```

### Technology Decisions

| Technology | Decision | Rationale |
|---|---|---|
| `ResNet18` | ✅ Selected over ResNet50 | 11M vs 25M parameters; comparable accuracy for this dataset scale, ~2× faster training |
| `skimage.io.imread` | ✅ Selected | Direct assignment requirement; returns NumPy arrays compatible with the torchvision transform pipeline |
| `torchvision.transforms` | ✅ Selected | Composable, deterministic pipeline with ImageNet normalization built-in |
| Frozen backbone | ❌ Rejected | Full fine-tuning converges faster without backbone freezing on these small-scale datasets |
| `PIL.Image` | Considered | Equivalent to skimage for this task; skimage used to match the assignment example |

### Engineering Challenges

| Challenge | Root Cause | Solution |
|---|---|---|
| Grayscale → RGB mismatch | ResNet expects 3-channel input; MNIST is 1-channel | `Lambda(x.repeat(3,1,1))` in transform pipeline |
| Variable image dimensions | Different source resolutions across datasets | `Resize(256)` + `CenterCrop(244)` enforces fixed spatial size |
| Label type mismatch | `CrossEntropyLoss` requires `torch.long` | Integer labels collected as `torch.long` in `collate_fn` |
| Kaggle credentials in code | Assignment notebook hard-codes API key | Credentials loaded from `~/.kaggle/kaggle.json`; never committed |
| Denormalization for display | Normalized tensors render as grey noise | `denormalize_image_tensor()` reverses ImageNet normalization before `imshow` |
| Letter-index back-mapping | Predicted integer must display as Armenian letter | `id_to_class` mapping applied in `predict_batch_labels()` |

### Metrics

Both models report per-epoch train and test loss + accuracy, with final values saved to `reports/lab2_metrics.json`.

---

## Lab 3 — Hyperparameter Optimization

### Problem

Systematically search the hyperparameter space of a neural network using two fundamentally different algorithms — exhaustive **GridSearch** and probabilistic **Optuna (TPE sampler)** — and produce a scientifically valid comparison of their accuracy and wall-clock efficiency.

### Evaluation Protocol

A critical constraint: the **test set must never be used as the optimization objective**. Doing so would inflate reported accuracy and invalidate the comparison.

```mermaid
flowchart LR
    A["ag_news.csv"] --> B["train 70%"]
    A --> C["validation 15%\n← HPO objective"]
    A --> D["test 15%\n← final eval only"]

    B --> E["GridSearch\n36 combinations"]
    B --> F["Optuna\nn_trials=36, TPE sampler"]

    C --> E
    C --> F

    E --> G["best_grid_params"]
    F --> H["best_optuna_params"]

    G --> I["Retrain on train+val\nwith best params"]
    H --> I

    D --> J["Single final evaluation\non test set"]
    I --> J

    J --> K["lab3_comparison.json\nlab3_summary.md"]
```

### Search Space

```python
SEARCH_SPACE = {
    "lr":         [0.001, 0.01],                      # 2 values
    "optimizer":  ["SGD", "Adam", "RMSprop"],          # 3 values  — SGD: momentum=0.9
    "activation": ["ReLU", "LeakyReLU", "ELU"],        # 3 values
    "batch_size": [16, 32],                            # 2 values
}
# Total: 2 × 3 × 3 × 2 = 36 combinations
```

### Algorithm Comparison

| Dimension | GridSearch | Optuna |
|---|---|---|
| Strategy | Exhaustive enumeration | Sequential model-based optimization (TPE) |
| Implementation | `sklearn.model_selection.ParameterGrid` | `optuna.create_study(direction="maximize")` |
| Trial budget | 36 (all combinations) | 36 (same budget for fair comparison) |
| Reproducibility | Deterministic by definition | Fixed sampler seed |
| Strength | Guaranteed global coverage | Focuses trials on promising regions |

### Technology Decisions

| Technology | Decision | Rationale |
|---|---|---|
| Lab 1 `NewsClassifier` as base | ✅ Selected | One training trial takes seconds on CPU; 36 GridSearch trials remain practical |
| Lab 2 `ResNet18` as base | Considered | Viable, but one ResNet trial takes minutes — 36 trials would take hours |
| `optuna.TPESampler` | ✅ Selected | Default Optuna sampler; uses past trial results to guide future suggestions |
| `RandomSampler` | Considered | Simpler but wastes budget on random exploration; TPE is strictly better |
| Validation set as objective | ✅ Required | Test set must stay untouched until final model evaluation |

### Engineering Challenges

| Challenge | Root Cause | Solution |
|---|---|---|
| Test set leakage in HPO | Using test accuracy as the search objective | Explicit three-way split; objective function receives only `validation_accuracy` |
| Non-comparable trial budgets | GridSearch runs 36, Optuna runs fewer by default | `n_trials=36` enforced in Optuna study |
| SGD instability without momentum | Vanilla SGD has high variance on text tasks | `momentum=0.9` applied when `optimizer_name == "SGD"` in factory |
| Non-deterministic Optuna results | TPE sampler uses internal randomness | `optuna.samplers.TPESampler(seed=RANDOM_SEED)` |
| Search space drift between algorithms | Separate definitions can diverge | Single `SEARCH_SPACE` dict in `search_space.py` consumed by both backends |

### Metrics Reported

| Metric | GridSearch | Optuna |
|---|---|---|
| Best validation accuracy | ✅ | ✅ |
| Final test accuracy | ✅ | ✅ |
| Total search time (seconds) | ✅ | ✅ |
| Best hyperparameters | ✅ | ✅ |
| Per-trial results | ✅ (all 36) | ✅ (all 36) |

---

## 📄 License

```
MIT License

Copyright (c) 2026 Mohammad Eslamnia

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
