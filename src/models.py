from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, ResNet34_Weights, resnet18, resnet34
from torchvision.models.resnet import BasicBlock, ResNet, conv1x1, conv3x3


BackboneName = Literal["resnet18", "resnet34"]
AttentionName = Literal["none", "se", "cbam"]


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.fc(self.pool(x))


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.shared = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        avg = self.shared(torch.mean(x, dim=(2, 3), keepdim=True))
        max_pool = self.shared(torch.amax(x, dim=(2, 3), keepdim=True))
        return self.sigmoid(avg + max_pool)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        max_pool = torch.amax(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg, max_pool], dim=1)))


class CBAMBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7) -> None:
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(spatial_kernel)

    def forward(self, x: Tensor) -> Tensor:
        x = x * self.channel(x)
        x = x * self.spatial(x)
        return x


class AttentionBasicBlock(nn.Module):
    """ResNet BasicBlock with an optional SE or CBAM block before residual addition."""

    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: type[nn.Module] | None = None,
        attention: AttentionName = "se",
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError("AttentionBasicBlock only supports groups=1 and base_width=64")
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 is not supported in AttentionBasicBlock")

        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

        if attention == "se":
            self.attention = SEBlock(planes * self.expansion)
        elif attention == "cbam":
            self.attention = CBAMBlock(planes * self.expansion)
        else:
            self.attention = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.attention(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


def build_model(
    backbone: BackboneName = "resnet18",
    num_classes: int = 102,
    pretrained: bool = True,
    attention: AttentionName = "none",
) -> nn.Module:
    if attention == "none":
        model = _build_plain_resnet(backbone, pretrained)
    else:
        model = _build_attention_resnet(backbone, pretrained, attention)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def _build_plain_resnet(backbone: BackboneName, pretrained: bool) -> nn.Module:
    if backbone == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        return resnet18(weights=weights)
    if backbone == "resnet34":
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        return resnet34(weights=weights)
    raise ValueError(f"Unsupported backbone: {backbone}")


def _build_attention_resnet(
    backbone: BackboneName,
    pretrained: bool,
    attention: AttentionName,
) -> nn.Module:
    if backbone == "resnet18":
        layers = [2, 2, 2, 2]
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        reference = resnet18(weights=weights) if pretrained else None
    elif backbone == "resnet34":
        layers = [3, 4, 6, 3]
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        reference = resnet34(weights=weights) if pretrained else None
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    def block_factory(*args, **kwargs):
        return AttentionBasicBlock(*args, **kwargs, attention=attention)

    block_factory.expansion = BasicBlock.expansion
    model = ResNet(block_factory, layers)

    if reference is not None:
        missing, unexpected = model.load_state_dict(reference.state_dict(), strict=False)
        unexpected_without_fc = [key for key in unexpected if not key.startswith("fc.")]
        if unexpected_without_fc:
            raise RuntimeError(f"Unexpected pretrained keys: {unexpected_without_fc}")
        missing_without_attention = [key for key in missing if ".attention." not in key]
        if missing_without_attention:
            raise RuntimeError(f"Unexpected missing pretrained keys: {missing_without_attention}")

    return model


def make_param_groups(
    model: nn.Module,
    lr_backbone: float,
    lr_head: float,
    weight_decay: float,
    lr_attention: float | None = None,
) -> list[dict]:
    """Use a smaller LR for pretrained backbone and a larger LR for new layers."""

    if lr_attention is None:
        lr_attention = lr_head

    backbone_params = []
    head_params = []
    attention_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("fc."):
            head_params.append(param)
        elif ".attention." in name:
            attention_params.append(param)
        else:
            backbone_params.append(param)

    groups: list[dict] = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay, "name": "backbone"})
    if attention_params:
        groups.append({"params": attention_params, "lr": lr_attention, "weight_decay": weight_decay, "name": "attention"})
    if head_params:
        groups.append({"params": head_params, "lr": lr_head, "weight_decay": weight_decay, "name": "head"})
    return groups
