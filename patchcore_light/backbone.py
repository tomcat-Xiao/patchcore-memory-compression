from __future__ import annotations

from typing import Any

import torch
from torch import nn


class ResNetFeatureExtractor(nn.Module):
    """Torchvision ResNet feature extractor used by PatchCore."""

    def __init__(self, name: str, layers: list[str], pretrained: bool) -> None:
        super().__init__()
        try:
            from torchvision import models
        except ImportError as exc:
            raise RuntimeError(
                "torchvision is required for the ResNet baseline. "
                "Install dependencies with: python -m pip install -r requirements.txt"
            ) from exc

        if name == "wide_resnet50_2":
            constructor = models.wide_resnet50_2
            weights_enum = models.Wide_ResNet50_2_Weights
        elif name == "resnet50":
            constructor = models.resnet50
            weights_enum = models.ResNet50_Weights
        else:
            raise ValueError(f"Unsupported backbone: {name}")

        weights = weights_enum.DEFAULT if pretrained else None
        self.model = constructor(weights=weights)
        self.layers = layers

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        model = self.model
        outputs: dict[str, torch.Tensor] = {}
        x = model.conv1(inputs)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        if "layer1" in self.layers:
            outputs["layer1"] = x
        x = model.layer2(x)
        if "layer2" in self.layers:
            outputs["layer2"] = x
        x = model.layer3(x)
        if "layer3" in self.layers:
            outputs["layer3"] = x
        x = model.layer4(x)
        if "layer4" in self.layers:
            outputs["layer4"] = x
        return outputs


def build_backbone(config: dict[str, Any], device: torch.device) -> nn.Module:
    name = str(config.get("name", "wide_resnet50_2"))
    layers = [str(layer) for layer in config.get("layers", ["layer2", "layer3"])]
    pretrained = bool(config.get("pretrained", True))
    model = ResNetFeatureExtractor(name, layers, pretrained)
    model.eval().to(device)
    return model
