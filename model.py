
import torch
import torch.nn as nn


# ==========================================
# DOWN BLOCK
# ==========================================

class DownBlock(nn.Module):

    def __init__(self, in_channels, out_channels, batchnorm=True):
        super().__init__()

        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=not batchnorm
            )
        ]

        if batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))

        layers.append(nn.LeakyReLU(0.2, inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


# ==========================================
# IMPROVED UP BLOCK
# ==========================================

class ImprovedUpBlock(nn.Module):

    def __init__(self, in_channels, out_channels, dropout=False):
        super().__init__()

        layers = [
            nn.Upsample(
                scale_factor=2,
                mode="bilinear",
                align_corners=False
            ),

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)
        ]

        if dropout:
            layers.append(nn.Dropout(0.5))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


# ==========================================
# IMPROVED U-NET GENERATOR
# ==========================================

class ImprovedUNetGenerator(nn.Module):

    def __init__(self):
        super().__init__()

        # Encoder

        self.down1 = DownBlock(1, 64, batchnorm=False)
        self.down2 = DownBlock(64, 128)
        self.down3 = DownBlock(128, 256)
        self.down4 = DownBlock(256, 512)
        self.down5 = DownBlock(512, 512)
        self.down6 = DownBlock(512, 512)

        # Bottleneck

        self.bottleneck = nn.Sequential(
            nn.Conv2d(
                512,
                512,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.ReLU(inplace=True)
        )

        # Decoder

        self.up1 = ImprovedUpBlock(
            512, 512, dropout=True
        )

        self.up2 = ImprovedUpBlock(
            1024, 512, dropout=True
        )

        self.up3 = ImprovedUpBlock(
            1024, 512, dropout=True
        )

        self.up4 = ImprovedUpBlock(
            1024, 256
        )

        self.up5 = ImprovedUpBlock(
            512, 128
        )

        self.up6 = ImprovedUpBlock(
            256, 64
        )

        # Final output

        self.final = nn.Sequential(
            nn.Upsample(
                scale_factor=2,
                mode="bilinear",
                align_corners=False
            ),

            nn.Conv2d(
                128,
                2,
                kernel_size=3,
                stride=1,
                padding=1
            ),

            nn.Tanh()
        )

    def forward(self, x):

        # Encoder

        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)

        # Bottleneck

        b = self.bottleneck(d6)

        # Decoder with skip connections

        u1 = self.up1(b)
        u1 = torch.cat([u1, d6], dim=1)

        u2 = self.up2(u1)
        u2 = torch.cat([u2, d5], dim=1)

        u3 = self.up3(u2)
        u3 = torch.cat([u3, d4], dim=1)

        u4 = self.up4(u3)
        u4 = torch.cat([u4, d3], dim=1)

        u5 = self.up5(u4)
        u5 = torch.cat([u5, d2], dim=1)

        u6 = self.up6(u5)
        u6 = torch.cat([u6, d1], dim=1)

        return self.final(u6)
