
import torch
import torch.nn as nn


class ConvBNReLU(nn.Sequential):
    """1x1 convolution followed by BatchNorm and ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )


class HorizontalStripAttention(nn.Module):
    """
    Horizontal attention from Ye et al. (2023).

    Calculates relationships between positions along the
    width dimension.
    """

    def __init__(self, channels):
        super().__init__()

        self.query = ConvBNReLU(channels, channels)
        self.key = ConvBNReLU(channels, channels)
        self.value = ConvBNReLU(channels, channels)

        self.output_projection = ConvBNReLU(
            channels, channels
        )

    def forward(self, x):

        batch, channels, height, width = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Q, K: (B, W, C*H)
        q = q.permute(0, 3, 1, 2).contiguous()
        q = q.view(batch, width, channels * height)

        k = k.permute(0, 3, 1, 2).contiguous()
        k = k.view(batch, width, channels * height)

        # Horizontal attention: (B, W, W)
        attention = torch.bmm(
            q,
            k.transpose(1, 2)
        )

        attention = torch.softmax(
            attention,
            dim=-1
        )

        # V: (B, C*H, W)
        v = v.contiguous().view(
            batch,
            channels * height,
            width
        )

        # Apply horizontal attention
        out = torch.bmm(
            v,
            attention.transpose(1, 2)
        )

        out = out.view(
            batch,
            channels,
            height,
            width
        )

        return self.output_projection(out)


class VerticalStripAttention(nn.Module):
    """
    Vertical attention from Ye et al. (2023).

    Calculates relationships between positions along the
    height dimension.
    """

    def __init__(self, channels):
        super().__init__()

        self.query = ConvBNReLU(channels, channels)
        self.key = ConvBNReLU(channels, channels)
        self.value = ConvBNReLU(channels, channels)

        self.output_projection = ConvBNReLU(
            channels, channels
        )

    def forward(self, x):

        batch, channels, height, width = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Q, K: (B, H, C*W)
        q = q.permute(0, 2, 1, 3).contiguous()
        q = q.view(batch, height, channels * width)

        k = k.permute(0, 2, 1, 3).contiguous()
        k = k.view(batch, height, channels * width)

        # Vertical attention: (B, H, H)
        attention = torch.bmm(
            q,
            k.transpose(1, 2)
        )

        attention = torch.softmax(
            attention,
            dim=-1
        )

        # V: (B, C*W, H)
        v = v.permute(
            0, 1, 3, 2
        ).contiguous()

        v = v.view(
            batch,
            channels * width,
            height
        )

        # Apply vertical attention
        out = torch.bmm(
            v,
            attention.transpose(1, 2)
        )

        out = out.view(
            batch,
            channels,
            width,
            height
        )

        out = out.permute(
            0, 1, 3, 2
        ).contiguous()

        return self.output_projection(out)


class StripAttention(nn.Module):
    """
    Horizontal + Vertical Strip Attention.

    Based on:
    Ye et al., A High-Resolution Network with Strip Attention
    for Retinal Vessel Segmentation, Sensors, 2023.

    Input:  (B, C, H, W)
    Output: (B, C, H, W)
    """

    def __init__(self, channels):
        super().__init__()

        self.horizontal_attention = (
            HorizontalStripAttention(channels)
        )

        self.vertical_attention = (
            VerticalStripAttention(channels)
        )

        # Learnable residual weights initialized to zero,
        # as described in the paper.
        self.lambda_horizontal = nn.Parameter(
            torch.zeros(1)
        )

        self.lambda_vertical = nn.Parameter(
            torch.zeros(1)
        )

    def forward(self, x):

        horizontal = self.horizontal_attention(x)
        vertical = self.vertical_attention(x)

        output = (
            x
            + self.lambda_horizontal * horizontal
            + self.lambda_vertical * vertical
        )

        return output
