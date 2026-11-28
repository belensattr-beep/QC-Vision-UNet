import torch
from torch import nn


class DoubleConv(nn.Sequential):
    def __init__(self, inputs, outputs, group_norm=False):
        layers = []
        for channels in (inputs, outputs):
            norm = nn.GroupNorm(8, outputs) if group_norm else nn.BatchNorm2d(outputs)
            layers.extend((nn.Conv2d(channels, outputs, 3, padding=1, bias=False),
                           norm, nn.ReLU(inplace=True)))
        super().__init__(*layers)


class Up(nn.Module):
    def __init__(self, inputs, outputs, group_norm):
        super().__init__()
        self.up = nn.ConvTranspose2d(inputs, outputs, 2, stride=2)
        self.conv = DoubleConv(2 * outputs, outputs, group_norm)

    def forward(self, x, skip):
        return self.conv(torch.cat((skip, self.up(x)), dim=1))


class UNet(nn.Module):
    def __init__(self, in_channels=2, base=16, group_norm=False):
        super().__init__()
        if in_channels not in (1, 2) or base not in (8, 16):
            raise ValueError("Configuración U-Net inválida")
        self.in_channels = in_channels
        widths = [base * 2**i for i in range(5)]
        self.encoder = nn.ModuleList(
            DoubleConv(a, b, group_norm)
            for a, b in zip([in_channels, *widths], widths[:4])
        )
        self.pool = nn.MaxPool2d(2)
        self.neck = nn.Sequential(DoubleConv(*widths[-2:], group_norm), nn.Dropout2d(0.2))
        self.decoder = nn.ModuleList(
            Up(a, b, group_norm) for a, b in zip(widths[:0:-1], widths[-2::-1])
        )
        self.head = nn.Conv2d(base, 3, 1)
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.in_channels or any(
            size < 16 or size % 16 for size in x.shape[-2:]
        ):
            raise ValueError("Entrada B×C×H×W con H y W múltiplos de 16")
        skips = []
        for conv in self.encoder:
            x = conv(x)
            skips.append(x)
            x = self.pool(x)
        x = self.neck(x)
        for up, skip in zip(self.decoder, reversed(skips)):
            x = up(x, skip)
        return self.head(x)

