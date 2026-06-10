"""
Backbone factory for feature extraction.

Supported backbones:
- resnet50         : ResNet-50 (torchvision, IMAGENET1K_V2 weights), dim=2048
- swin_transformer : Swin-Base patch4 window7 (HuggingFace), dim=1024
- dinov2           : DINOv2-base (HuggingFace or torch.hub fallback), dim=768
"""
import torch
import torch.nn as nn
import torchvision.models as tv_models
from torchvision.models import ResNet50_Weights


def build_backbone(backbone_name: str) -> tuple[nn.Module, int]:
    """
    Instantiate a backbone in eval mode with the classification head removed.

    Args:
        backbone_name: One of "resnet50", "swin_transformer", "dinov2"

    Returns:
        (model, feature_dim)
    """
    name = backbone_name.lower()

    # ------------------------------------------------------------------
    # ResNet-50
    # ------------------------------------------------------------------
    if name == "resnet50":
        model = tv_models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        feature_dim = model.fc.in_features
        model.fc = nn.Identity()
        return model, feature_dim

    # ------------------------------------------------------------------
    # Swin Transformer Base
    # ------------------------------------------------------------------
    if name == "swin_transformer":
        from transformers import AutoModel
        model = AutoModel.from_pretrained("microsoft/swin-base-patch4-window7-224")
        assert isinstance(model, nn.Module)
        return model, 1024

    # ------------------------------------------------------------------
    # DINOv2-Base
    # ------------------------------------------------------------------
    if name == "dinov2":
        try:
            from transformers import Dinov2Model
            model = Dinov2Model.from_pretrained("facebook/dinov2-base")
        except Exception:
            print("[backbone] HuggingFace load failed — falling back to torch.hub")
            model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        assert isinstance(model, nn.Module)
        return model, 768

    raise ValueError(
        f"Unsupported backbone: {backbone_name!r}. "
        "Choose from: resnet50, swin_transformer, dinov2."
    )
