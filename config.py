"""
Central configuration for DINOv2 Transfer Learning experiments.
All paths, hyperparameters, and experiment settings live here.
"""
from pathlib import Path
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATASET_ROOT = Path("data/NCT-CRC-HE-100K")
TEST_DATASET_ROOT = Path("data/CRC-VAL-HE-7K")
OUTPUT_ROOT = Path("data/NCT-CRC-HE-100K-splits")
FEATURES_ROOT = OUTPUT_ROOT / "features"
RESULTS_ROOT = Path("data/results")

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
DEVICE = (
    torch.device("cuda") if torch.cuda.is_available() else
    torch.device("mps") if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else
    torch.device("cpu")
)

# ---------------------------------------------------------------------------
# Feature extraction hyperparameters
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224
BATCH_SIZE = 64      # Increase to 128/256 on strong GPU
NUM_WORKERS = 0      # Keep 0 to avoid multiprocessing issues
PIN_MEMORY = torch.cuda.is_available()

# ---------------------------------------------------------------------------
# Experiment settings
# ---------------------------------------------------------------------------
BACKBONES = ["resnet50", "swin_transformer", "dinov2"]

SPLIT_RATIOS = {
    "001pct": 0.01,
    "010pct": 0.10,
    "050pct": 0.50,
    "100pct": 1.00,
}

SEED = 42
