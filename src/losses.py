import math
from torch import nn


class BCEDice(nn.Module):
    def __init__(self, pos_weight, smooth=1e-6):
        super().__init__()
        if not math.isfinite(smooth) or smooth <= 0:
            raise ValueError('smooth debe ser positivo y finito')
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight.reshape(3, 1, 1))

    def forward(self, logits, masks):
        logits = logits.float()
        probabilities = logits.sigmoid()
        dims = (0, 2, 3)
        overlap = (probabilities * masks).sum(dims)
        total = probabilities.sum(dims) + masks.sum(dims)
        dice = (2 * overlap + self.smooth) / (total + self.smooth)
        return 0.5 * (self.bce(logits, masks) + 1 - dice.mean())

