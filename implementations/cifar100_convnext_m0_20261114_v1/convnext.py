"""ConvNeXt-T (Liu et al., CVPR 2022) adapted to 32x32 CIFAR inputs.

Kept from the paper: depthwise 7x7 conv, channels-last LayerNorm, inverted bottleneck
(4x), GELU, LayerScale (1e-6), stochastic depth on the residual branch, separate
LayerNorm + 2x2 stride-2 downsampling layers, stage widths (96,192,384,768) and depths
(3,3,9,3), global average pool followed by LayerNorm before the head.

Changed for CIFAR: the 4x4 stride-4 patchify stem would reduce 32x32 to 8x8 before the
first block, so the stem is a 3x3 stride-1 conv. Feature maps are 32/16/8/4.

Interface used by the continual-codeword pipeline:
  extract_features(x) -> [B, 768]; linear(features) -> [B, 10]; forward(x) -> [B, 10].
The model has no BatchNorm, so the pipeline's frozen-BN context is a no-op on it.
"""
import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm2d(nn.Module):
    """LayerNorm over the channel dimension of an NCHW tensor (ConvNeXt channels_first)."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        var = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class Block(nn.Module):
    def __init__(self, dim, drop_path=0.0, layer_scale_init=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.drop_path = drop_path

    def forward(self, x):
        branch = self.dwconv(x).permute(0, 2, 3, 1)          # NHWC
        branch = self.pwconv2(self.act(self.pwconv1(self.norm(branch))))
        branch = (self.gamma * branch).permute(0, 3, 1, 2)   # NCHW
        if self.drop_path > 0 and self.training:
            keep = 1.0 - self.drop_path
            mask = x.new_empty(x.shape[0], 1, 1, 1).bernoulli_(keep) / keep
            branch = branch * mask                            # stochastic depth on the branch only
        return x + branch


class ConvNeXtCIFAR(nn.Module):
    def __init__(self, num_classes=10, dims=(96, 192, 384, 768), depths=(3, 3, 9, 3), drop_path=0.0):
        super().__init__()
        self.downsample_layers = nn.ModuleList([nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=3, stride=1, padding=1), LayerNorm2d(dims[0]))])
        for i in range(3):
            self.downsample_layers.append(nn.Sequential(
                LayerNorm2d(dims[i]), nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2)))
        rates = torch.linspace(0, drop_path, sum(depths)).tolist()
        self.stages, cursor = nn.ModuleList(), 0
        for i in range(4):
            self.stages.append(nn.Sequential(*[Block(dims[i], rates[cursor + j]) for j in range(depths[i])]))
            cursor += depths[i]
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.linear = nn.Linear(dims[-1], num_classes)
        self.feature_dim = dims[-1]
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(module.weight, std=.02)
            nn.init.zeros_(module.bias)

    def set_drop_path(self, rate):
        """Stochastic depth has no parameters; it is enabled for M0 training only."""
        blocks = [b for stage in self.stages for b in stage]
        for b, r in zip(blocks, torch.linspace(0, rate, len(blocks)).tolist()):
            b.drop_path = r

    def extract_features(self, x):
        for down, stage in zip(self.downsample_layers, self.stages):
            x = stage(down(x))
        return self.norm(x.mean(dim=(-2, -1)))

    def forward(self, x):
        return self.linear(self.extract_features(x))


def ConvNeXtT(num_classes=10):
    return ConvNeXtCIFAR(num_classes=num_classes)
