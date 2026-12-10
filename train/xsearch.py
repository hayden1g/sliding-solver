"""Cross-test networks and search algorithms: our net vs DeepCubeA's, our layered beam vs DeepCubeA's weighted A*.

Since v2, every change to the net (more data, capacity, consistency, ranking loss, DeepCubeA labels) improved what it
was measured on but not search. A 2x2 settles whether the beam itself is the limit:
                    our beam (beam_gpu.py)            DeepCubeA's weighted A* (this script, astar)
  our net           measured                          ours:<checkpoints>
  DeepCubeA's net   beam_gpu.py --model dca:<fork>    measured (dph's fork, solve.py)

DeepCubeA's code and weights come from dph's fork (https://github.com/dphdmn/DeepCubeA, MIT; models for 4x4-7x7 by
Agostinelli et al.), a local checkout passed by path; nothing of it is copied or committed here. Its boards and goal
are ours (rows of tiles, 0 = blank, goal 1..n*n-1 then 0) and its move letters are tile directions like ours.

  python train/xsearch.py astar BOARDS OUT.csv --heuristic ours:a.pt[,b.pt,...] | dca:FORKDIR
         [--weight 0.8] [--batch 1000] [--blend 0] [--agg mean] [--amp] [--time-cap 120] [--first 0] [--count N]

astar runs the fork's own AStar class (batch weighted A*: pop the --batch best of weight*g + h from one open list,
expand, repeat until a goal is found). With dca:FORKDIR it should reproduce solve.py (a harness check). A board that
passes --time-cap seconds is reported unsolved. Output columns match beam_gpu (id,moves,md,md_lc,seconds,valid,solution);
every solution is replayed.

load_dca_net(fork, n, device) also lets beam_gpu.py use DeepCubeA's net: --model dca:FORKDIR, or
--model dca:PATH/model_state_dict.pt for a released checkpoint of any size (e.g. Daanbe's 8x8), built from its tensors.
"""
import argparse
import csv
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PUZZLE_DIR = {4: "puzzle15", 5: "puzzle24", 6: "puzzle35", 7: "puzzle48"}


def _fork_imports(fork):
    fork = os.path.abspath(fork)
    if fork not in sys.path:
        sys.path.insert(0, fork)
    from environments.n_puzzle import NPuzzle, NPuzzleState  # noqa: E402
    return NPuzzle, NPuzzleState


class DCANet(nn.Module):
    """DeepCubeA's ResNet as a scorer with our interface: net(cells uint8 (B, n*n), n) -> (cost-to-go,)."""

    def __init__(self, model, n):
        super().__init__()
        self.model, self.n = model, n

    def forward(self, cells, n):
        assert n == self.n, f"DeepCubeA model is for {self.n}x{self.n}, board is {n}x{n}"
        with torch.autocast(cells.device.type, enabled=False):  # keep its FC net in fp32
            out = self.model(cells.long()).float().view(-1)
        return (out.clamp(min=0),)


class SDResnet(nn.Module):
    """DeepCubeA's ResnetModel rebuilt from a state dict alone (sizes read from the tensors), so a released checkpoint
    with a different width or depth (e.g. Daanbe's 8x8: 10000/2000, six blocks) loads without running its code.
    Same parameter names as the original, loaded strictly. The first layer on a one-hot input is a sum of one weight
    column per cell, done as an embedding-bag (no 4096-wide dense input); checked against the dense form at load."""

    def __init__(self, sd):
        super().__init__()
        self.bn = "bn1.weight" in sd
        h1, self.in_dim = sd["fc1.weight"].shape
        rd = sd["fc2.weight"].shape[0]
        nb = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
        if sd["fc_out.weight"].shape[0] != 1:
            raise SystemExit("checkpoint is not a cost-to-go net (fc_out is not 1-wide)")
        self.fc1 = nn.Linear(self.in_dim, h1)
        self.fc2 = nn.Linear(h1, rd)
        if self.bn:
            self.bn1, self.bn2 = nn.BatchNorm1d(h1), nn.BatchNorm1d(rd)
        self.blocks = nn.ModuleList()
        for _ in range(nb):
            layers = [nn.Linear(rd, rd), nn.BatchNorm1d(rd), nn.Linear(rd, rd), nn.BatchNorm1d(rd)] if self.bn \
                else [nn.Linear(rd, rd), nn.Linear(rd, rd)]
            self.blocks.append(nn.ModuleList(layers))
        self.fc_out = nn.Linear(rd, 1)
        self.load_state_dict(sd, strict=True)
        self.cells = int(round(self.in_dim ** 0.5))
        self.register_buffer("emb", self.fc1.weight.detach().t().contiguous(), persistent=False)
        self.register_buffer("offs", torch.arange(self.cells) * self.cells, persistent=False)
        self.bag = True

    def first(self, x):
        if self.bag:
            return nn.functional.embedding_bag(x + self.offs, self.emb, mode="sum") + self.fc1.bias
        return self.fc1(nn.functional.one_hot(x, self.cells).float().view(-1, self.in_dim))

    def check_bag(self):
        """Use the embedding-bag first layer only if this device runs it and it matches the dense form."""
        dev = self.emb.device
        x = torch.stack([torch.randperm(self.cells, device=dev) for _ in range(8)])
        try:
            self.bag = True
            a = self.first(x)
            self.bag = False
            b = self.first(x)
            self.bag = bool((a - b).abs().max() <= 1e-3 * (1 + b.abs().max()))
        except Exception:
            self.bag = False
        return self.bag

    def forward(self, x):
        x = self.first(x.long())
        x = torch.relu(self.bn1(x) if self.bn else x)
        x = self.fc2(x)
        x = torch.relu(self.bn2(x) if self.bn else x)
        for b in self.blocks:
            r = x
            if self.bn:
                x = b[3](b[2](torch.relu(b[1](b[0](x)))))
            else:
                x = b[1](torch.relu(b[0](x)))
            x = torch.relu(x + r)
        return self.fc_out(x)


def load_dca_net(fork, n, device):
    """fork: a DeepCubeA fork checkout (its code builds the 4x4-7x7 nets), or a model_state_dict.pt file (any size;
    built from the tensors by SDResnet, none of the release's code is run)."""
    if os.path.isfile(fork):
        sd = torch.load(fork, map_location="cpu", weights_only=True)
        sd = {re.sub(r"^module\.", "", k): v for k, v in sd.items()}
        if sd["fc1.weight"].shape[1] != n ** 4:
            raise SystemExit(f"{fork}: input size {sd['fc1.weight'].shape[1]} is not a {n}x{n} one-hot board ({n ** 4})")
        model = SDResnet(sd).to(device).eval()
        model.bag = False  # dense first layer: faster than the embedding-bag on the RX 9070 XT (97k vs 82k positions/s, CLAUDE.md item 9)
        return DCANet(model, n).eval()
    if n not in PUZZLE_DIR:
        raise SystemExit(f"DeepCubeA fork has no {n}x{n} model (4x4-7x7 only); pass a model_state_dict.pt file instead")
    NPuzzle, _ = _fork_imports(fork)
    model = NPuzzle(n).get_nnet_model()
    path = os.path.join(os.path.abspath(fork), "saved_models", PUZZLE_DIR[n], "current", "model_state_dict.pt")
    sd = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict({re.sub(r"^module\.", "", k): v for k, v in sd.items()})
    return DCANet(model.to(device).eval(), n).eval()


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("astar")
    p.add_argument("boards")
    p.add_argument("out")
    p.add_argument("--heuristic", required=True, help="ours:a.pt[,b.pt,...] or dca:FORKDIR")
    p.add_argument("--fork", default=None, help="DeepCubeA fork checkout (for its A* code); default: from --heuristic, "
                                                "or $DCA_FORK")
    p.add_argument("--weight", type=float, default=0.8)
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--blend", type=float, default=0.0)
    p.add_argument("--agg", default="mean", choices=["mean", "max", "ucb"])
    p.add_argument("--amp", action="store_true")
    p.add_argument("--time-cap", type=float, default=120.0)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--device", default="auto")
    a = ap.parse_args()

    import beam_gpu as bg
    from data import read_boards_txt
    from model import load as load_model

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    n, boards = read_boards_txt(a.boards)
    ids = list(range(a.first, len(boards) if not a.count else min(len(boards), a.first + a.count)))
    kind, spec = a.heuristic.split(":", 1)
    fork = a.fork or (spec if kind == "dca" else os.environ.get("DCA_FORK"))
    if not fork:
        sys.exit("need the fork's path for its A* code: --fork or $DCA_FORK")
    NPuzzle, NPuzzleState = _fork_imports(fork)
    from search_methods.astar import AStar, get_path  # noqa: E402
    env = NPuzzle(n)
    nets = [load_dca_net(spec, n, dev)] if kind == "dca" else [load_model(m, dev) for m in spec.split(",")]
    S = bg.Searcher(n, dev, nets, "net", K=0, amp=a.amp, blend=a.blend, agg=a.agg, chunk=4096)

    def heuristic_fn(states, is_nnet_format=False):
        if is_nnet_format:  # the fork's nnet format: a list holding one (batch, n*n) tile array
            tiles = np.asarray(states[0]).reshape(-1, n * n).astype(np.uint8)
        elif len(states) == 0:
            return np.zeros(0)
        else:
            tiles = np.stack([s.tiles for s in states]).astype(np.uint8)
        out = []
        with torch.no_grad():
            for i in range(0, len(tiles), 16384):
                out.append(S.score(torch.from_numpy(tiles[i:i + 16384]).to(dev)).float().clamp(min=0).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    rows, solved, L, M = [], 0, 0, 0
    for i in ids:
        b = [int(x) for x in boards[i]]
        md = bg.manhattan(b, n)
        t0 = time.time()
        ok_time = True
        sol = ""
        if md == 0:  # already solved: the empty solution, no search
            astar = None
        else:
            astar = AStar([NPuzzleState(np.array(b, dtype=env.dtype))], env, heuristic_fn, [a.weight])
            while not min(astar.has_found_goal()):
                if time.time() - t0 > a.time_cap:  # checked before each expansion, not after
                    ok_time = False
                    break
                astar.step(heuristic_fn, a.batch)
            if ok_time:
                _, soln, _ = get_path(astar.get_goal_node_smallest_path_cost(0))
                sol = "".join(env.moves[k] for k in soln)
        secs = time.time() - t0
        valid = ok_time and bg.replay(b, n, sol)
        if ok_time and not valid:
            sys.exit(f"board {i}: solution does not replay -- move convention mismatch?")
        rows.append([i, len(sol), md, "", f"{secs:.3f}", int(valid), sol])
        solved += valid
        L += len(sol) if valid else 0
        M += md if valid else 0
        print(f"board {i}: {len(sol) if valid else 'unsolved'} moves, {secs:.1f} s", flush=True)
        del astar
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "moves", "md", "md_lc", "seconds", "valid", "solution"])
        w.writerows(rows)
    print(f"solved {solved}/{len(ids)}, moves/MD {L / max(1, M):.4f}, heuristic {a.heuristic.split(':')[0]}, "
          f"weight {a.weight}, batch {a.batch}, blend {a.blend}")


if __name__ == "__main__":
    main()
