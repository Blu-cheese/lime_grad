from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
    )


class Ped2ConvAutoencoder(nn.Module):
    """Small 3D autoencoder for normal-only surveillance anomaly detection."""

    def __init__(self, in_channels: int = 1, base_channels: int = 16) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError("in_channels must be positive.")
        if base_channels <= 0:
            raise ValueError("base_channels must be positive.")

        channels = base_channels
        self.enc1 = _conv_block(in_channels, channels)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2))

        self.enc2 = _conv_block(channels, channels * 2)
        self.pool2 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.enc3 = _conv_block(channels * 2, channels * 4)
        self.pool3 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.bottleneck = _conv_block(channels * 4, channels * 4)

        self.dec3 = _conv_block(channels * 4, channels * 2)
        self.dec2 = _conv_block(channels * 2, channels)
        self.dec1 = _conv_block(channels, channels)
        self.output_conv = nn.Conv3d(channels, in_channels, kernel_size=1)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 5:
            raise ValueError("Expected input with shape [batch, channels, time, height, width].")

        enc1 = self.enc1(inputs)
        x = self.pool1(enc1)

        enc2 = self.enc2(x)
        x = self.pool2(enc2)

        enc3 = self.enc3(x)
        x = self.pool3(enc3)

        x = self.bottleneck(x)

        x = F.interpolate(x, size=enc3.shape[-3:], mode="trilinear", align_corners=False)
        x = self.dec3(x)

        x = F.interpolate(x, size=enc2.shape[-3:], mode="trilinear", align_corners=False)
        x = self.dec2(x)

        x = F.interpolate(x, size=enc1.shape[-3:], mode="trilinear", align_corners=False)
        x = self.dec1(x)

        return torch.sigmoid(self.output_conv(x))
