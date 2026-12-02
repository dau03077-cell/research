"""ConvNeXt-T adapted to 32x32 CIFAR inputs.

Upstream ConvNeXt (Liu et al., CVPR 2022) uses a 4x4 stride-4 stem designed for
224x224 ImageNet inputs; on CIFAR-10 that collapses a 32x32 image to 8x8 before the
first block. This variant keeps the published block design (depthwise 7x7, inverted
bottleneck, LayerNorm, GELU) but uses a 3x3 stride-1 stem, as is standard for
CIFAR-scale ConvNeXt training.

Interface contract required by the continual-codeword pipeline:
  model.extract_features(x) -> [B, feature_dim]   pre-classifier feature
  model.linear(features)    -> [B, 10]            classifier head
  model.forward(x)          -> [B, 10]

LayerNorm note: ConvNeXt has no BatchNorm, so no running statistics exist to freeze.
The pipeline's frozen_bn context manager becomes a no-op on this model; that is
recorded rather than hidden.
"""
import torch
import torch.nn as nn


class Block(nn.Module):
    """ConvNeXt block: depthwise 7x7 -> LN -> 1x1 -> GELU -> 1x1 -> LayerScale -> residual."""

    def __init__(self, dim, layer_scale_init=1e-6, drop_path=0.0):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim)) if layer_scale_init > 0 else None
        self.drop_path = drop_path

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)          # [B, H, W, C] for LayerNorm/Linear
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)          # back to [B, C, H, W]
        x = residual + x
        if self.drop_path > 0 and self.training:
            keep = 1.0 - self.drop_path
            mask = torch.empty(x.size(0), 1, 1, 1, device=x.device).bernoulli_(keep) / keep
            x = x * mask
        return x


class ConvNeXtCIFAR(nn.Module):
    """ConvNeXt-T width/depth, CIFAR stem, 10-class head."""

    def __init__(self, num_classes=10, dims=(96, 192, 384, 768), depths=(3, 3, 9, 3),
                 drop_path=0.0):
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        # CIFAR stem: 3x3 stride 1 keeps 32x32, unlike the ImageNet 4x4 stride-4 stem.
        stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(1, dims[0]),      # LN over channels, keeps NCHW layout
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            self.downsample_layers.append(nn.Sequential(
                nn.GroupNorm(1, dims[i]),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            ))
        self.stages = nn.ModuleList([
            nn.Sequential(*[Block(dims[i], drop_path=drop_path) for _ in range(depths[i])])
            for i in range(4)
        ])
        self.norm = nn.GroupNorm(1, dims[-1])   # LN over channels as a 4-D op
        self.feature_dim = dims[-1]
        self.linear = nn.Linear(dims[-1], num_classes)

    def extract_features(self, x):
        """Return the pre-classifier feature vector, shape [B, feature_dim].

        Runs exactly the computation of forward() up to (not including) self.linear,
        so the classifier and the watermark path see identical features.
        """
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        x = self.norm(x)
        x = x.mean(dim=(-2, -1))                # global average pool
        return x

    def forward(self, x):
        return self.linear(self.extract_features(x))


def ConvNeXtT(num_classes=10):
    return ConvNeXtCIFAR(num_classes=num_classes)
