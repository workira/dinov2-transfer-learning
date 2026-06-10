# DINOv2 Transfer Learning for Colorectal Cancer Histology Classification

Benchmark study comparing **DINOv2**, **Swin Transformer**, and **ResNet-50** as feature extractors for few-shot colorectal cancer tissue classification. Features are extracted once and frozen; multiple classifiers (SVM, Random Forest, LightGBM, CatBoost, Ensemble) are trained on subsets of varying size (1%, 10%, 50%, 100%) to evaluate data efficiency.

---

## Datasets

| Dataset | Split | Images | Classes |
|---------|-------|--------|---------|
| [NCT-CRC-HE-100K](https://zenodo.org/record/1214456) | Train | 100,000 | 9 |
| [CRC-VAL-HE-7K](https://zenodo.org/record/1214456) | Test | 7,180 | 9 |

Classes: `ADI · BACK · DEB · LYM · MUC · MUS · NORM · STR · TUM`

Download and place them under `data/`:
```
data/
├── NCT-CRC-HE-100K/   # train
└── CRC-VAL-HE-7K/     # test
```

---

## Method

```
Raw images
    │
    ▼
[Backbone — frozen]
  ResNet-50  (dim=2048)
  Swin-Base  (dim=1024)
  DINOv2-Base(dim=768 )
    │
    ▼  L2-normalize
Embeddings (.pt)
    │
    ├─ SVM (SGD)
    ├─ Random Forest
    ├─ LightGBM
    ├─ CatBoost
    └─ Soft-Voting Ensemble
    │
    ▼
Accuracy + F1-macro on CRC-VAL-HE-7K
```

**Training augmentation** — the train split is expanded 4× via 0°/90°/180°/270° rotations before feature extraction, improving rotation invariance without increasing inference cost.

**Data splits** — each ratio is stratified-sampled from the 100K training set, then split 90/10 into train/val. The held-out CRC-VAL-HE-7K set is used exclusively for final evaluation.

---

## Project Structure

```
.
├── config.py                    # All paths, hyperparameters, device
├── requirements.txt
├── .gitignore
├── data/                        # Datasets (not committed — see .gitignore)
├── scripts/
│   ├── extract_features.py      # Step 1: backbone inference → .pt files
│   ├── run_experiments.py       # Step 2: classifier training + evaluation
│   └── analyze_results.py       # Step 3: Markdown report + figures
└── src/
    ├── data/
    │   ├── dataset.py           # RotationExpandedDataset, build_dataloader()
    │   └── statistics.py        # Class distribution reporting
    ├── models/
    │   └── backbone.py          # build_backbone() factory
    ├── features/
    │   └── extractor.py         # extract_features(), verify_output()
    ├── training/
    │   ├── classifiers.py       # Per-classifier train functions + ensemble
    │   └── experiment.py        # run_experiment() end-to-end pipeline
    └── analysis/
        ├── results.py           # Result aggregation + Markdown report
        └── visualization.py    # 6 DINOv2 vs ResNet-50 comparison figures
```

---

## Setup

```bash
# 1. Clone
git clone <repo-url>
cd dinov2-transfer-learning

# 2. Create virtualenv (optional but recommended)
python -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **GPU recommended.** The extraction step runs on CUDA → MPS → CPU in that order of preference.

---

## Running the Pipeline

### Step 1 — Extract features

```bash
python scripts/extract_features.py
```

Saves `.pt` files under `data/NCT-CRC-HE-100K-splits/features/`.

```
features/
├── test/
│   ├── resnet50.pt
│   ├── swin_transformer.pt
│   └── dinov2.pt
├── 001pct/
│   ├── train/  ...
│   └── val/    ...
├── 010pct/ ...
├── 050pct/ ...
└── 100pct/ ...
```

| Option | Default | Description |
|--------|---------|-------------|
| `--backbones` | all 3 | Space-separated subset: `resnet50 swin_transformer dinov2` |
| `--splits` | all 4 | Space-separated subset: `001pct 010pct 050pct 100pct` |
| `--overwrite` | off | Re-extract even if `.pt` file already exists |
| `--skip-test` | off | Skip test-set extraction (CRC-VAL-HE-7K) |

```bash
# DINOv2 only, two splits
python scripts/extract_features.py --backbones dinov2 --splits 001pct 010pct

# Force re-extraction
python scripts/extract_features.py --overwrite

# Skip test set
python scripts/extract_features.py --skip-test
```

### Step 2 — Train classifiers

```bash
python scripts/run_experiments.py
```

Results saved under `data/results/<split>/<backbone>/<model>/`:
- `model.pkl` — fitted classifier
- `params.json` — best hyperparameters
- `metrics.json` — full classification report
- `confusion_matrix.png`
- `summary.csv` — accuracy + F1-macro for all models in one split/backbone pair

| Option | Default | Description |
|--------|---------|-------------|
| `--backbones` | all 3 | Space-separated subset: `resnet50 swin_transformer dinov2` |
| `--splits` | all 4 | Space-separated subset: `001pct 010pct 050pct 100pct` |

```bash
# DINOv2 only, two splits
python scripts/run_experiments.py --backbones dinov2 --splits 001pct 010pct
```

### Step 3 — Analyse results

```bash
python scripts/analyze_results.py
```

Produces:
- `data/results/results_analysis.md` — full Markdown report
- 6 comparison figures (accuracy/F1 line charts, heatmaps, bar charts)

| Option | Default | Description |
|--------|---------|-------------|
| `--no-plots` | off | Generate Markdown report only, skip figures |
| `--results-dir` | `data/results` | Path to results directory |

```bash
python scripts/analyze_results.py --no-plots
```

---

## Key Results

DINOv2 outperforms ResNet-50 across **all classifiers**, **all data splits**, and **both metrics**:

| Split | Best model | Backbone | Accuracy | F1-macro |
|-------|-----------|----------|----------|----------|
| 1%    | Ensemble  | DINOv2   | 0.9125   | 0.8857   |
| 10%   | Ensemble  | DINOv2   | 0.9391   | 0.9156   |
| 50%   | Ensemble  | DINOv2   | 0.9481   | 0.9261   |
| 100%  | Ensemble  | DINOv2   | 0.9510   | 0.9295   |

Average accuracy improvement of DINOv2 over ResNet-50: **~+3–5 pp** across all splits and classifiers.

---

## Configuration

Edit `config.py` to change paths or hyperparameters:

```python
DATASET_ROOT      = Path("data/NCT-CRC-HE-100K")
TEST_DATASET_ROOT = Path("data/CRC-VAL-HE-7K")
BATCH_SIZE        = 64      # increase on strong GPU
NUM_WORKERS       = 0       # set >0 if multiprocessing is stable
BACKBONES         = ["resnet50", "swin_transformer", "dinov2"]
SPLIT_RATIOS      = {"001pct": 0.01, "010pct": 0.10, "050pct": 0.50, "100pct": 1.00}
SEED              = 42
```

---

## Citation

If you use this code, please cite the datasets:

```bibtex
@dataset{kather2018nct,
  author    = {Kather, Jakob Nikolas and others},
  title     = {100,000 histological patches from CRC},
  year      = {2018},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.1214456}
}
```
