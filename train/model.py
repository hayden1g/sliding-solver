"""Excess-field network: a fully convolutional net that predicts, for every cell, how many extra moves
(beyond Manhattan distance) that part of the board will cost. Prediction = MD + sum over cells.

Inputs are built so the same weights apply to any board size:
  * each tile's goal offset (dx, dy) in raw cells (scaled by a fixed constant, never by n),
  * wall distances clipped at WALL_CLIP, so interior cells look the same on 5x5 and 10x10,
  * no tile numbers.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

OFFSET_SCALE = 4.0
WALL_CLIP = 4
N_FEATURES = 12


def features(cells, n):
    """cells: (B, n*n) integer tensor (0 = blank). Returns (x (B, C, n, n) float, md (B,) float)."""
    B = cells.shape[0]
    dev = cells.device
    t = cells.long()
    idx = torch.arange(n * n, device=dev)
    r = (idx // n).expand(B, -1)
    c = (idx % n).expand(B, -1)
    tile = t > 0
    gr = torch.where(tile, (t - 1) // n, r)
    gc = torch.where(tile, (t - 1) % n, c)
    dy = (gr - r).float()
    dx = (gc - c).float()
    d = dx.abs() + dy.abs()
    md = d.sum(1)
    blank = (~tile).float()
    home = (tile & (d == 0)).float()
    in_row = (tile & (gr == r) & (gc != c)).float()  # in goal row, wrong column (linear-conflict material)
    in_col = (tile & (gc == c) & (gr != r)).float()
    walls = [r, n - 1 - r, c, n - 1 - c]
    walls = [w.clamp(max=WALL_CLIP).float() / WALL_CLIP for w in walls]
    # goal-side wall distances: does the tile need to reach an edge region?
    gwall = torch.minimum(torch.minimum(gr, n - 1 - gr), torch.minimum(gc, n - 1 - gc)).clamp(max=WALL_CLIP).float() / WALL_CLIP
    chans = [dx / OFFSET_SCALE, dy / OFFSET_SCALE, d / OFFSET_SCALE, blank, home, in_row, in_col] + walls + [gwall * tile.float()]
    x = torch.stack(chans, 1).view(B, N_FEATURES, n, n)
    return x, md


class Block(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))


class ExcessNet(nn.Module):
    def __init__(self, ch=64, blocks=8):
        super().__init__()
        self.cfg = {"ch": ch, "blocks": blocks}
        self.stem = nn.Conv2d(N_FEATURES, ch, 3, padding=1)
        self.blocks = nn.Sequential(*[Block(ch) for _ in range(blocks)])
        self.head = nn.Conv2d(ch, 1, 1)

    def forward(self, cells, n):
        """Returns (pred_distance (B,), per-cell excess (B, n, n), md (B,))."""
        x, md = features(cells, n)
        h = self.blocks(self.stem(x))
        # fp32 from here on: under autocast the convs run in fp16, but sums of ~100 cells near 500 need
        # more precision than fp16 has (its step at 512 is 0.5 moves)
        ex = F.softplus(self.head(F.relu(h)).float()).squeeze(1)
        return md.float() + ex.sum((1, 2)), ex, md


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = ExcessNet(**ck["cfg"]).to(device)
    net.load_state_dict(ck["state"])
    net.eval()
    return net
