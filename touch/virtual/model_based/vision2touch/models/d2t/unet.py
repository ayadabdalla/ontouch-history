import torch.nn as nn
import torch

from touch.virtual.model_based.vision2touch.models.d2t.base import D2TModel


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNReLU(in_ch, out_ch),
            ConvBNReLU(out_ch, out_ch),
        )

    def forward(self, x):
        return self.block(x)


class UNet(D2TModel):
    def __init__(self, in_ch: int = 1, out_ch: int = 3, base: int = 128, bilinear: bool = True):
        super().__init__()
        self.in_conv = DoubleConv(in_ch, base)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base, base * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 2, base * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 4, base * 8))

        factor = 2 if bilinear else 1
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 8, base * 16 // factor))

        if bilinear:
            self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
            self.conv1 = DoubleConv(base * 16, base * 8 // factor)
            self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
            self.conv2 = DoubleConv(base * 8, base * 4 // factor)
            self.up3 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
            self.conv3 = DoubleConv(base * 4, base * 2 // factor)
            self.up4 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
            self.conv4 = DoubleConv(base * 2, base)
        else:
            self.up1 = nn.ConvTranspose2d(base * 16 // factor, base * 8 // factor, 2, stride=2)
            self.conv1 = DoubleConv(base * 16, base * 8 // factor)
            self.up2 = nn.ConvTranspose2d(base * 8 // factor, base * 4 // factor, 2, stride=2)
            self.conv2 = DoubleConv(base * 8, base * 4 // factor)
            self.up3 = nn.ConvTranspose2d(base * 4 // factor, base * 2 // factor, 2, stride=2)
            self.conv3 = DoubleConv(base * 4, base * 2 // factor)
            self.up4 = nn.ConvTranspose2d(base * 2 // factor, base, 2, stride=2)
            self.conv4 = DoubleConv(base * 2, base)

        self.out_conv = nn.Conv2d(base, out_ch, kernel_size=1)

    def forward(self, x):
        x1 = self.in_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5)
        x = torch.cat([x, x4], dim=1)
        x = self.conv1(x)
        x = self.up2(x)
        x = torch.cat([x, x3], dim=1)
        x = self.conv2(x)
        x = self.up3(x)
        x = torch.cat([x, x2], dim=1)
        x = self.conv3(x)
        x = self.up4(x)
        x = torch.cat([x, x1], dim=1)
        x = self.conv4(x)
        x = self.out_conv(x)
        return torch.sigmoid(x)
