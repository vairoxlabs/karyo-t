"""Small ResNet (6.06M parameters with the detection heads): the CNN detector that Karyo-T
is distilled from. A baseline, so it uses torch's Conv2d and BatchNorm2d.
"""

import torch
from torch import nn


class BasicBlock(nn.Module):
    """relu(bn(conv(relu(bn(conv(x))))) + shortcut(x)), 3x3 convolutions."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                                          nn.BatchNorm2d(c_out))

    def forward(self, x):
        h = self.bn1(self.conv1(x)).relu()
        return (self.bn2(self.conv2(h)) + self.shortcut(x)).relu()


class ResNet(nn.Module):
    """Images (B, 3, H, W) -> features at stride 8 (see features).

    Stem: 3x3 conv, stride 2. Then len(widths) stages of two BasicBlocks; every stage after
    the first halves the resolution.
    """

    def __init__(self, widths=(88, 176, 352), seed=0):
        super().__init__()
        # nn.Conv2d has no generator argument: seed a forked global RNG instead
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 2, 1, bias=False),
                                      nn.BatchNorm2d(widths[0]), nn.ReLU())
            layers, c = [], widths[0]
            for i, w in enumerate(widths):
                layers += [BasicBlock(c, w, stride=1 if i == 0 else 2), BasicBlock(w, w)]
                c = w
            self.stages = nn.Sequential(*layers)
        self.width = c

    def features(self, x):
        """{"patches": (B, N, c)}: the final feature map, flattened row-major."""
        return {"patches": self.stages(self.stem(x)).flatten(2).transpose(1, 2)}
