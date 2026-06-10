"""
Feature extraction pipeline.

extract_features() runs inference on a DataLoader, L2-normalises the
embeddings, and saves a .pt file under:
    FEATURES_ROOT / {split_name} / {mode} / {backbone_name}.pt

verify_output() sanity-checks a saved .pt file.
"""
import torch
import torch.nn.functional as F
from pathlib import Path
from tqdm.auto import tqdm

from config import DEVICE, FEATURES_ROOT
from src.data.dataset import build_dataloader
from src.models.backbone import build_backbone


def extract_features(
    mode: str,
    backbone_name: str,
    indices=None,
    split_name: str = "full",
    overwrite: bool = False,
) -> None:
    """
    Extract and save L2-normalised embeddings for one (split, mode, backbone) triple.

    Args:
        mode        : "train" | "val" | "test"
        backbone_name: e.g. "resnet50", "swin_transformer", "dinov2"
        indices     : Optional array of dataset indices (for subsets)
        split_name  : Folder name under FEATURES_ROOT (e.g. "001pct")
        overwrite   : Re-extract even if output file already exists
    """
    output_dir = FEATURES_ROOT / split_name / mode
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{backbone_name}.pt"

    if output_file.exists() and not overwrite:
        print(f"[skip] {split_name}/{mode}/{backbone_name}.pt already exists")
        return

    dataloader, idx_to_class = build_dataloader(mode, indices)
    model, _ = build_backbone(backbone_name)
    model = model.to(DEVICE).eval()

    all_embeddings, all_labels, all_orig_indices, all_paths = [], [], [], []

    with torch.inference_mode():
        for images, labels, orig_indices, paths in tqdm(
            dataloader, desc=f"{split_name}/{mode}/{backbone_name}"
        ):
            images = images.to(DEVICE)
            emb = model(images)

            # Extract per-sample vector: pooler_output for Swin, CLS token for DINOv2
            if backbone_name == "swin_transformer":
                emb = getattr(emb, "pooler_output", emb.last_hidden_state[:, 0])
            elif backbone_name == "dinov2":
                if not isinstance(emb, torch.Tensor):
                    emb = getattr(emb, "last_hidden_state", emb)[:, 0]

            emb = F.normalize(emb, p=2, dim=1)

            all_embeddings.append(emb.cpu())
            all_labels.append(labels.cpu())
            all_orig_indices.extend(
                orig_indices if isinstance(orig_indices, list)
                else orig_indices.tolist()
            )
            all_paths.extend(paths)

    torch.save(
        {
            "embeddings": torch.cat(all_embeddings),
            "labels": torch.cat(all_labels),
            "original_indices": torch.tensor(all_orig_indices),
            "paths": all_paths,
            "class_names": [idx_to_class[i] for i in range(len(idx_to_class))],
            "backbone": backbone_name,
            "mode": mode,
            "split_name": split_name,
        },
        output_file,
    )
    n = len(all_labels)
    print(f"[saved] {output_file}  ({n} vectors)")


def verify_output(path: Path, expected_count: int = None) -> None:
    """Quick sanity-check on a saved .pt feature file."""
    path = Path(path)
    if not path.exists():
        print(f"[ERROR] File not found: {path}")
        return

    data = torch.load(path, map_location="cpu", weights_only=False)
    emb = data["embeddings"]
    print(f"[ok] {path.parent.name}/{path.name}  —  {emb.shape[0]} vectors × {emb.shape[1]} dims")
    if expected_count is not None:
        status = "OK" if abs(emb.shape[0] - expected_count) < 10 else "SUSPICIOUS"
        print(f"     expected ~{expected_count}  →  {status}")
