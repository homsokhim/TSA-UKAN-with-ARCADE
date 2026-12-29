import torch
import torch.nn as nn

from kan import KANLinear


class TubularStripAttentionAblation(nn.Module):
    """
    Configurable TSA module for component ablation experiments.

    Full TSA:
        use_pinch_gradient=True, gate_type="kan"

    Input/output:
        [B, C, H, W] -> [B, C, H, W]
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        grid_size: int = 5,
        spline_order: int = 3,
        use_pinch_gradient: bool = True,
        gate_type: str = "kan",
    ):
        super().__init__()

        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be an odd number.")
        if gate_type not in {"kan", "mlp"}:
            raise ValueError("gate_type must be either 'kan' or 'mlp'.")

        self.channels = channels
        self.use_pinch_gradient = use_pinch_gradient
        self.gate_type = gate_type

        self.horizontal_conv = nn.Conv2d(
            channels, channels,
            kernel_size=(1, kernel_size),
            padding=(0, kernel_size // 2),
            groups=channels, bias=False,
        )
        self.vertical_conv = nn.Conv2d(
            channels, channels,
            kernel_size=(kernel_size, 1),
            padding=(kernel_size // 2, 0),
            groups=channels, bias=False,
        )
        self.local_conv = nn.Conv2d(
            channels, channels,
            kernel_size=3, padding=1,
            groups=channels, bias=False,
        )

        self.norm = nn.LayerNorm(channels * 3)

        if gate_type == "kan":
            self.gate = KANLinear(
                in_features=channels * 3,
                out_features=channels,
                grid_size=grid_size,
                spline_order=spline_order,
            )
        else:
            self.gate = nn.Linear(channels * 3, channels)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(
                f"Expected input [B, {self.channels}, H, W], "
                f"but received {tuple(x.shape)}"
            )

        identity = x
        f_h = self.horizontal_conv(x)
        f_v = self.vertical_conv(x)
        f_local = self.local_conv(x)

        directional_sum = f_h + f_v
        if self.use_pinch_gradient:
            third_descriptor = torch.abs(f_h - f_v)
        else:
            # Ablation control: remove the pinch-gradient information
            # while preserving the same 3C input dimensionality.
            third_descriptor = torch.zeros_like(directional_sum)

        fused = torch.cat(
            [directional_sum, third_descriptor, f_local], dim=1
        )

        batch, channels_3, height, width = fused.shape
        fused = fused.permute(0, 2, 3, 1).contiguous()
        fused = fused.view(batch * height * width, channels_3)

        fused = torch.tanh(self.norm(fused))
        attention = self.sigmoid(self.gate(fused))

        attention = attention.view(batch, height, width, self.channels)
        attention = attention.permute(0, 3, 1, 2).contiguous()

        return identity * attention + identity
