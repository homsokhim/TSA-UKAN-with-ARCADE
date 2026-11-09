
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """
    Two convolution layers with BatchNorm and ReLU.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        base_channels=32
    ):
        super().__init__()

        # Max pooling
        self.pool = nn.MaxPool2d(kernel_size=2)

        # Encoder
        self.encoder1 = DoubleConv(
            in_channels, base_channels
        )

        self.encoder2 = DoubleConv(
            base_channels, base_channels * 2
        )

        self.encoder3 = DoubleConv(
            base_channels * 2, base_channels * 4
        )

        self.encoder4 = DoubleConv(
            base_channels * 4, base_channels * 8
        )

        # Bottleneck
        self.bottleneck = DoubleConv(
            base_channels * 8, base_channels * 16
        )

        # Decoder
        self.upconv4 = nn.ConvTranspose2d(
            base_channels * 16,
            base_channels * 8,
            kernel_size=2,
            stride=2
        )

        self.decoder4 = DoubleConv(
            base_channels * 16,
            base_channels * 8
        )

        self.upconv3 = nn.ConvTranspose2d(
            base_channels * 8,
            base_channels * 4,
            kernel_size=2,
            stride=2
        )

        self.decoder3 = DoubleConv(
            base_channels * 8,
            base_channels * 4
        )

        self.upconv2 = nn.ConvTranspose2d(
            base_channels * 4,
            base_channels * 2,
            kernel_size=2,
            stride=2
        )

        self.decoder2 = DoubleConv(
            base_channels * 4,
            base_channels * 2
        )

        self.upconv1 = nn.ConvTranspose2d(
            base_channels * 2,
            base_channels,
            kernel_size=2,
            stride=2
        )

        self.decoder1 = DoubleConv(
            base_channels * 2,
            base_channels
        )

        # Final output layer
        self.output_conv = nn.Conv2d(
            base_channels,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):

        # Encoder
        e1 = self.encoder1(x)

        e2 = self.encoder2(
            self.pool(e1)
        )

        e3 = self.encoder3(
            self.pool(e2)
        )

        e4 = self.encoder4(
            self.pool(e3)
        )

        # Bottleneck
        b = self.bottleneck(
            self.pool(e4)
        )

        # Decoder + skip connections
        d4 = self.upconv4(b)
        d4 = torch.cat([e4, d4], dim=1)
        d4 = self.decoder4(d4)

        d3 = self.upconv3(d4)
        d3 = torch.cat([e3, d3], dim=1)
        d3 = self.decoder3(d3)

        d2 = self.upconv2(d3)
        d2 = torch.cat([e2, d2], dim=1)
        d2 = self.decoder2(d2)

        d1 = self.upconv1(d2)
        d1 = torch.cat([e1, d1], dim=1)
        d1 = self.decoder1(d1)

        # Raw logits (no sigmoid here)
        output = self.output_conv(d1)

        return output
