
import torch
import torch.nn as nn

# Import KANLinear from the original U-KAN implementation.
from kan import KANLinear


class TubularStripAttention(nn.Module):
    """
    Proposed Tubular-Strip Attention (TSA).

    Input:
        x: [B, C, H, W]

    Output:
        out: [B, C, H, W]

    Structure:
        1. Horizontal depthwise convolution
        2. Vertical depthwise convolution
        3. Local 3x3 depthwise convolution
        4. Tubular feature fusion
        5. KAN-based attention gate
        6. Residual attention
    """

    def __init__(
        self,
        channels,
        kernel_size=3,
        grid_size=5,
        spline_order=3
    ):
        super().__init__()

        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be an odd number.")

        self.channels = channels

        # 1. Horizontal strip feature extraction
        self.horizontal_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, kernel_size),
            padding=(0, kernel_size // 2),
            groups=channels,
            bias=False
        )

        # 2. Vertical strip feature extraction
        self.vertical_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=(kernel_size, 1),
            padding=(kernel_size // 2, 0),
            groups=channels,
            bias=False
        )

        # 3. Local tubular feature extraction
        self.local_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=False
        )

        # 4. Normalize the fused 3C-dimensional feature vector
        self.norm = nn.LayerNorm(channels * 3)

        # 5. KAN-based attention gate
        self.kan_gate = KANLinear(
            in_features=channels * 3,
            out_features=channels,
            grid_size=grid_size,
            spline_order=spline_order
        )

        # 6. Convert KAN output into attention values
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(
                f"Expected input [B, {self.channels}, H, W], "
                f"but received {tuple(x.shape)}"
            )

        identity = x

        # Input: [B, C, H, W]

        # Horizontal and vertical features
        f_h = self.horizontal_conv(x)
        f_v = self.vertical_conv(x)

        # Local features
        f_local = self.local_conv(x)

        # Tubular feature fusion
        f_tubular = torch.cat(
            [
                f_h + f_v,
                torch.abs(f_h - f_v),
                f_local
            ],
            dim=1
        )

        # [B, 3C, H, W]
        B, C3, H, W = f_tubular.shape

        # Rearrange spatial positions into independent feature vectors
        # [B, 3C, H, W] -> [B*H*W, 3C]
        f_tubular = f_tubular.permute(0, 2, 3, 1).contiguous()
        f_tubular = f_tubular.view(B * H * W, C3)

        # Normalize and bound inputs to the KAN grid range [-1, 1]
        f_tubular = self.norm(f_tubular)
        f_tubular = torch.tanh(f_tubular)

        # KAN attention generation
        # [B*H*W, 3C] -> [B*H*W, C]
        attention = self.kan_gate(f_tubular)
        attention = self.sigmoid(attention)

        # Restore spatial dimensions
        # [B*H*W, C] -> [B, C, H, W]
        attention = attention.view(B, H, W, self.channels)
        attention = attention.permute(0, 3, 1, 2).contiguous()

        # Residual attention
        out = identity * attention + identity

        return out
