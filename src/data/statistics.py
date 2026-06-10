"""
Dataset statistics utilities.
"""
import pandas as pd
from collections import Counter
from pathlib import Path
from torchvision.datasets import ImageFolder

from config import DATASET_ROOT, TEST_DATASET_ROOT


def get_class_statistics(dataset_path: Path, dataset_name: str = "Dataset") -> pd.DataFrame:
    """
    Count images per class in an ImageFolder-structured directory.

    Returns:
        DataFrame with columns: Class, Count, Percentage
    """
    dataset = ImageFolder(str(dataset_path))
    class_counts: Counter = Counter()
    for _, label in dataset.samples:
        class_counts[dataset.classes[label]] += 1

    total = len(dataset.samples)
    rows = [
        {"Class": cls, "Count": cnt, "Percentage": f"{cnt / total * 100:.2f}%"}
        for cls, cnt in sorted(class_counts.items())
    ]
    df = pd.DataFrame(rows)

    print(f"\n{'=' * 60}")
    print(f"Dataset: {dataset_name}")
    print(f"Total images : {total:,}")
    print(f"Classes      : {len(class_counts)}")
    print(f"\n{df.to_string(index=False)}")
    print(f"{'=' * 60}\n")
    return df


def print_all_stats():
    """Print statistics for both train and test datasets."""
    if DATASET_ROOT.exists():
        get_class_statistics(DATASET_ROOT, "Train — NCT-CRC-HE-100K")
    else:
        print(f"⚠ Train dataset not found: {DATASET_ROOT}")

    if TEST_DATASET_ROOT.exists():
        get_class_statistics(TEST_DATASET_ROOT, "Test — CRC-VAL-HE-7K")
    else:
        print(f"⚠ Test dataset not found: {TEST_DATASET_ROOT}")


if __name__ == "__main__":
    print_all_stats()
