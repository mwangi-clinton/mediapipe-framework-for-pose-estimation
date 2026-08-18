"""
models/archs/cbam.py
====================
Convolutional Block Attention Module (CBAM).

Reference:
    Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018.
    https://arxiv.org/abs/1807.06521

Architecture overview:
    Input
      ├─► Channel Attention  (Avg-pool + Max-pool → shared MLP → sigmoid) → scale
      └─► Spatial Attention  (channel-wise Avg + Max → Conv → sigmoid)    → scale
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """
    Channel Attention sub-module.

    Uses both average-pooled and max-pooled global descriptors fed through a
    shared two-layer MLP to produce per-channel weights.

    Args:
        channels (int): Number of input feature channels.
        r (int): Reduction ratio for the MLP bottleneck. Default: 16.
    """

    def __init__(self, channels: int, r: int = 16):
        super().__init__()
        mid = max(channels // r, 1)
        self.shared_mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, H, W)
        Returns:
            Attention weights: (N, C, 1, 1)
        """
        B, C, _, _ = x.shape
        avg = F.adaptive_avg_pool2d(x, 1).view(B, C)   # (N, C)
        mx  = F.adaptive_max_pool2d(x, 1).view(B, C)   # (N, C)
        attn = self.sigmoid(
            self.shared_mlp(avg) + self.shared_mlp(mx)
        )                                                # (N, C)
        return attn.view(B, C, 1, 1)


class SpatialAttention(nn.Module):
    """
    Spatial Attention sub-module.

    Computes channel-wise average and max along the channel axis, concatenates
    them, and passes through a single 7×7 convolution to produce spatial weights.

    Args:
        kernel_size (int): Convolution kernel size. Must be 3 or 7. Default: 7.
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        assert kernel_size in (3, 7), "kernel_size must be 3 or 7"
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, H, W)
        Returns:
            Attention weights: (N, 1, H, W)
        """
        avg = x.mean(dim=1, keepdim=True)   # (N, 1, H, W)
        mx, _ = x.max(dim=1, keepdim=True)  # (N, 1, H, W)
        cat = torch.cat([avg, mx], dim=1)   # (N, 2, H, W)
        return self.sigmoid(self.conv(cat))  # (N, 1, H, W)


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module.

    Applies channel attention followed by spatial attention to the input feature
    map, acting as an adaptive feature recalibration mechanism.

    Args:
        channels (int): Number of input feature channels.
        r (int): Channel attention reduction ratio. Default: 16.
        spatial_kernel (int): Spatial attention convolution kernel size (3 or 7). Default: 7.

    Example::
        cbam = CBAM(channels=256, r=16)
        x = torch.randn(2, 256, 32, 32)
        out = cbam(x)   # same shape: (2, 256, 32, 32)
    """

    def __init__(self, channels: int, r: int = 16, spatial_kernel: int = 7):
        super().__init__()
        self.channel_attn  = ChannelAttention(channels, r)
        self.spatial_attn  = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input feature map (N, C, H, W)
        Returns:
            Recalibrated feature map (N, C, H, W)
        """
        x = x * self.channel_attn(x)   # channel-wise scaling
        x = x * self.spatial_attn(x)   # spatial scaling
        return x
