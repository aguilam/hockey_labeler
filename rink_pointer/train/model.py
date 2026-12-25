from typing import cast

import timm
import torch
from timm.models import FeatureInfo
from torch import nn


class Backbone(torch.nn.Module):
    model: torch.nn.Module
    strides: list
    out_channels: list
    levels_count: int
    freeze: bool

    def __init__(self, name="resnet34", pretrained=True, freeze=False) -> None:
        super().__init__()
        self.model = timm.create_model(name, features_only=True, pretrained=pretrained)
        feature_info: FeatureInfo = cast(FeatureInfo, self.model.feature_info)
        self.out_channels = feature_info.channels()[-4:]
        self.strides = feature_info.reduction()[-4:]
        self.levels_count = len(self.out_channels)
        self.freeze = freeze
        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()

    def train(self, mode: bool = True) -> "Backbone":
        super().train(mode)
        if self.freeze:
            self.model.eval()
        return self

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return self.model(x)[-4:]


class FPNNeck(torch.nn.Module):
    in_channels: list[int]
    hidden: int
    lateral: torch.nn.ModuleList
    fuse: torch.nn.ModuleList

    def __init__(self, in_channels: list[int], hidden=128):
        super().__init__()
        self.in_channels = in_channels
        self.hidden = hidden
        self.lateral = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c, hidden, kernel_size=1, bias=False),
                    nn.BatchNorm2d(hidden),
                    nn.ReLU(inplace=True),
                )
                for c in in_channels
            ]
        )
        self.fuse = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(hidden),
                    nn.ReLU(inplace=True),
                )
                for _ in range(len(in_channels) - 1)
            ]
        )

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        laterals = [lat(f) for lat, f in zip(self.lateral, feats)]
        x = laterals[-1]
        for i in range(len(laterals) - 2, -1, -1):
            up = nn.functional.interpolate(
                x, size=laterals[i].shape[-2:], mode="nearest"
            )
            x = self.fuse[i](laterals[i] + up)
        return x


class RinkHeatmapModel(torch.nn.Module):
    backbone: Backbone
    neck: FPNNeck
    heatmap_head: torch.nn.Sequential
    offset_head: torch.nn.Sequential
    class_names: list
    num_classes: int

    def __init__(
        self,
        backbone_name: str,
        class_names: list[str],
        hidden: int = 128,
        pretrained: bool = True,
        freeze: bool = False,
    ):
        super().__init__()
        self.backbone = Backbone(
            name=backbone_name, pretrained=pretrained, freeze=freeze
        )
        self.neck = FPNNeck(self.backbone.out_channels, hidden=hidden)
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        self.heatmap_head = torch.nn.Sequential(
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, self.num_classes, kernel_size=1),
        )
        self.offset_head = torch.nn.Sequential(
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 2 * self.num_classes, kernel_size=1),
        )

    def forward(self, x) -> dict[str, torch.Tensor]:
        feats = self.backbone(x)
        f = self.neck(feats)
        return {"heatmaps": self.heatmap_head(f), "offsets": self.offset_head(f)}
