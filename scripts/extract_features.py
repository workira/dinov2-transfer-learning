"""
Step 1 — Feature Extraction

Extracts L2-normalised embeddings for all (split, backbone) combinations
and saves them as .pt files under data/NCT-CRC-HE-100K-splits/features/.

Usage:
    python scripts/extract_features.py
    python scripts/extract_features.py --backbone dinov2 --splits 001pct 010pct
    python scripts/extract_features.py --overwrite
"""
import argparse
import sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATASET_ROOT, BACKBONES, SPLIT_RATIOS, SEED
from src.features.extractor import extract_features, verify_output
from src.features.extractor import FEATURES_ROOT


def parse_args():
    parser = argparse.ArgumentParser(description="Extract backbone features")
    parser.add_argument(
        "--backbones", nargs="+", default=BACKBONES,
        choices=["resnet50", "swin_transformer", "dinov2"],
        help="Backbones to extract (default: all)",
    )
    parser.add_argument(
        "--splits", nargs="+", default=list(SPLIT_RATIOS.keys()),
        help="Split names to process (default: all)",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Re-extract even if .pt file already exists",
    )
    parser.add_argument(
        "--skip-test", action="store_true",
        help="Skip test-set extraction",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not DATASET_ROOT.exists():
        print(f"ERROR: Train dataset not found at {DATASET_ROOT}")
        sys.exit(1)

    full_dataset = ImageFolder(str(DATASET_ROOT))
    all_indices = np.arange(len(full_dataset))
    all_labels  = np.array([lbl for _, lbl in full_dataset.samples])

    # ------------------------------------------------------------------
    # Train + Val splits
    # ------------------------------------------------------------------
    print("=" * 60)
    print("STEP 1: EXTRACTING TRAIN / VAL FEATURES")
    print("=" * 60)

    for split_name in args.splits:
        ratio = SPLIT_RATIOS[split_name]
        if ratio < 1.0:
            subset_idx, _ = train_test_split(
                all_indices, train_size=ratio,
                stratify=all_labels, random_state=SEED,
            )
        else:
            subset_idx = all_indices

        subset_labels = all_labels[subset_idx]
        train_idx, val_idx = train_test_split(
            subset_idx, test_size=0.1,
            stratify=subset_labels, random_state=SEED,
        )
        print(
            f"\n[{split_name}] train={len(train_idx)} → {len(train_idx) * 4} (aug) | "
            f"val={len(val_idx)}"
        )

        for bb in args.backbones:
            extract_features("train", bb, train_idx, split_name, args.overwrite)
            extract_features("val",   bb, val_idx,   split_name, args.overwrite)

    # ------------------------------------------------------------------
    # Test set
    # ------------------------------------------------------------------
    if not args.skip_test:
        print("\n" + "=" * 60)
        print("STEP 2: EXTRACTING TEST FEATURES (CRC-VAL-HE-7K)")
        print("=" * 60)
        for bb in args.backbones:
            extract_features("test", bb, split_name="test", overwrite=args.overwrite)

    # ------------------------------------------------------------------
    # Sanity check
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SANITY CHECK")
    print("=" * 60)
    for split_name in args.splits:
        for bb in args.backbones:
            verify_output(FEATURES_ROOT / split_name / "train" / f"{bb}.pt")
            verify_output(FEATURES_ROOT / split_name / "val"   / f"{bb}.pt")
    for bb in args.backbones:
        verify_output(FEATURES_ROOT / "test" / f"{bb}.pt", expected_count=7180)

    print("\nFeature extraction complete.")


if __name__ == "__main__":
    main()
