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


class QNet(ExcessNet):
    """ExcessNet with a move head (item 33). For each of the four moves (U, D, L, R: beam_gpu.LET; the blank steps by
    beam_gpu.DR / DC) the head predicts how much the excess part of this network's own score changes when the move is
    made:   score(child) ~ score(parent) + (the move's change in Manhattan distance, +1 / -1) + q[move].
    One evaluation of a position then also gives an estimate of each child's score without evaluating the children: the
    beam's prefilter proxy "head". The head is a small MLP on what lies around the blank: the input planes in a
    (2 qraw + 1)^2 window and the trunk's features after the blocks listed in qtaps in a (2 qr + 1)^2 window (zero
    beyond the walls), standardised by fixed statistics (q_mu, q_sd; set once before the head is trained).
    forward() is ExcessNet's, unchanged, so a QNet works wherever an ExcessNet does."""

    def __init__(self, ch=64, blocks=8, q=256, qr=1, qtaps=(2, 4, 6, 8), qraw=2):
        super().__init__(ch, blocks)
        qtaps = tuple(sorted(int(t) for t in qtaps))
        if not all(1 <= t <= blocks for t in qtaps) or len(set(qtaps)) != len(qtaps):
            raise ValueError(f"qtaps must be distinct block numbers 1..{blocks}")
        self.cfg.update(q=q, qr=qr, qtaps=list(qtaps), qraw=qraw)
        self.qr, self.qtaps, self.qraw = qr, qtaps, qraw
        d = len(qtaps) * (2 * qr + 1) ** 2 * ch + ((2 * qraw + 1) ** 2 * N_FEATURES if qraw >= 0 else 0)
        self.register_buffer("q_mu", torch.zeros(d))
        self.register_buffer("q_sd", torch.ones(d))
        self.q1 = nn.Linear(d, q)
        self.q2 = nn.Linear(q, q)
        self.q3 = nn.Linear(q, 4)
        nn.init.zeros_(self.q3.weight)
        nn.init.zeros_(self.q3.bias)

    @staticmethod
    def _window(m, z, n, r):
        """m (B, C, n, n), z (B,) the blank's cell: the (2r+1)^2 window around it, (B, C * (2r+1)^2), zero off the board."""
        B, C = m.shape[:2]
        off = torch.arange(-r, r + 1, device=m.device)
        rr = (z // n)[:, None, None] + off[None, :, None]              # (B, 2r+1, 1)
        cc = (z % n)[:, None, None] + off[None, None, :]               # (B, 1, 2r+1)
        ok = ((rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)).reshape(B, 1, -1)
        idx = (rr.clamp(0, n - 1) * n + cc.clamp(0, n - 1)).reshape(B, 1, -1).expand(B, C, -1)
        return (torch.gather(m.flatten(2), 2, idx) * ok).flatten(1)

    @staticmethod
    def _window_rows(m, z, n, r):
        """_window by rows: the same values, read as (2r+1)^2 whole cells of C contiguous channels from a channels-last
        copy of m instead of C * (2r+1)^2 single elements (item 40; which is faster depends on the device)."""
        B, C = m.shape[:2]
        off = torch.arange(-r, r + 1, device=m.device)
        rr = (z // n)[:, None, None] + off[None, :, None]
        cc = (z % n)[:, None, None] + off[None, None, :]
        ok = ((rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)).reshape(B, 1, -1)
        cell = (rr.clamp(0, n - 1) * n + cc.clamp(0, n - 1)).reshape(B, -1)                 # (B, w)
        rows = m.flatten(2).transpose(1, 2).reshape(B * n * n, C)                           # one row of C per cell
        out = rows[(cell + torch.arange(B, device=m.device)[:, None] * (n * n)).reshape(-1)]
        return (out.view(B, -1, C).transpose(1, 2) * ok).flatten(1)

    takes_blank = True   # trunk_q / forward_q accept the blank's cells (z), which the beam search already knows

    def trunk_q(self, cells, n, z=None):
        """Returns (score (B,), the head's raw input (B, d)). Every row of cells must hold exactly one blank. z (B,):
        the blank's cell in each row, if the caller knows it; None finds it here, with .nonzero(), which makes the
        CPU wait for the GPU (item 40: about 2 ms per 4096 positions)."""
        x, md = features(cells, n)
        if z is None:
            z = (cells == 0).nonzero()[:, 1]
        parts = []
        h = self.stem(x)
        for i, blk in enumerate(self.blocks, 1):
            h = blk(h)
            if i in self.qtaps:
                parts.append(self._window(F.relu(h), z, n, self.qr))
        ex = F.softplus(self.head(F.relu(h)).float()).squeeze(1)
        if self.qraw >= 0:
            parts.append(self._window(x, z, n, self.qraw).to(h.dtype))
        return md.float() + ex.sum((1, 2)), torch.cat(parts, 1)

    def move_head(self, u):
        with torch.autocast(u.device.type, enabled=False):   # a small MLP: plain fp32 whatever the trunk ran in
            u = (u.float() - self.q_mu) / self.q_sd
            return self.q3(F.relu(self.q2(F.relu(self.q1(u)))))

    def forward_q(self, cells, n, z=None):
        """Returns (pred_distance (B,), q (B, 4)). z: as trunk_q."""
        s, u = self.trunk_q(cells, n, z)
        return s, self.move_head(u)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = (QNet if "q" in ck["cfg"] else ExcessNet)(**ck["cfg"]).to(device)
    net.load_state_dict(ck["state"])
    net.eval()
    return net
