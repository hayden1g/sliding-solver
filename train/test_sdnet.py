"""SDResnet: a DeepCubeA checkpoint rebuilt from its state dict alone matches an independent dense forward pass, with
and without batch norm, at a non-default width/depth; and beam_gpu solves with --model dca:FILE.pt (also --views 2)."""
import csv, os, subprocess, sys, tempfile
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from xsearch import SDResnet, load_dca_net
from endgame_check import path_states

def make_sd(n, h1, rd, nb, bn, g):
    sd = {}
    def lin(name, i, o):
        sd[name + ".weight"] = torch.randn(o, i, generator=g) / i ** 0.5
        sd[name + ".bias"] = torch.randn(o, generator=g) * 0.1
    def norm(name, d):
        sd[name + ".weight"] = 1 + 0.2 * torch.randn(d, generator=g)
        sd[name + ".bias"] = 0.2 * torch.randn(d, generator=g)
        sd[name + ".running_mean"] = 0.2 * torch.randn(d, generator=g)
        sd[name + ".running_var"] = 0.5 + torch.rand(d, generator=g)
        sd[name + ".num_batches_tracked"] = torch.tensor(7)
    lin("fc1", n ** 4, h1); lin("fc2", h1, rd)
    if bn: norm("bn1", h1); norm("bn2", rd)
    for b in range(nb):
        if bn:
            lin(f"blocks.{b}.0", rd, rd); norm(f"blocks.{b}.1", rd); lin(f"blocks.{b}.2", rd, rd); norm(f"blocks.{b}.3", rd)
        else:
            lin(f"blocks.{b}.0", rd, rd); lin(f"blocks.{b}.1", rd, rd)
    lin("fc_out", rd, 1)
    return sd

def ref(sd, x, n, bn):  # the original ResnetModel.forward, written out on the raw tensors
    def L(k, v): return F.linear(v, sd[k + ".weight"], sd[k + ".bias"])
    def N(k, v): return F.batch_norm(v, sd[k + ".running_mean"], sd[k + ".running_var"], sd[k + ".weight"], sd[k + ".bias"], False)
    v = F.one_hot(x.long(), n * n).float().view(-1, n ** 4)
    v = L("fc1", v); v = F.relu(N("bn1", v) if bn else v)
    v = L("fc2", v); v = F.relu(N("bn2", v) if bn else v)
    b = 0
    while f"blocks.{b}.0.weight" in sd:
        r = v
        if bn: v = N(f"blocks.{b}.3", L(f"blocks.{b}.2", F.relu(N(f"blocks.{b}.1", L(f"blocks.{b}.0", v)))))
        else: v = L(f"blocks.{b}.1", F.relu(L(f"blocks.{b}.0", v)))
        v = F.relu(v + r); b += 1
    return L("fc_out", v).view(-1)

g = torch.Generator().manual_seed(1)
for n, h1, rd, nb, bn in [(4, 70, 30, 6, True), (3, 40, 20, 2, False), (5, 64, 32, 4, True)]:
    sd = make_sd(n, h1, rd, nb, bn, g)
    x = torch.stack([torch.randperm(n * n, generator=g) for _ in range(50)])
    want = ref(sd, x, n, bn)
    m = SDResnet({("module." * 0) + k: v for k, v in sd.items()}).eval()
    with torch.no_grad():
        for bag in (True, False):
            m.bag = bag
            got = m(x).view(-1)
            assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), (n, bag, (got - want).abs().max())
    assert m.check_bag() is True
    assert len(m.blocks) == nb and m.fc1.out_features == h1
print("1. SDResnet == dense reference (bn and no-bn, bag and dense first layer): ok")

with tempfile.TemporaryDirectory() as d:
    sd = make_sd(3, 40, 20, 2, True, g)
    p = os.path.join(d, "model_state_dict.pt")
    torch.save({"module." + k: v for k, v in sd.items()}, p)  # DataParallel prefix, as in the releases
    net = load_dca_net(p, 3, "cpu")
    x = torch.stack([torch.randperm(9, generator=g) for _ in range(20)])
    with torch.no_grad():
        assert torch.allclose(net(x.to(torch.uint8), 3)[0], ref(sd, x, 3, True).clamp(min=0), atol=1e-4)
    try:
        load_dca_net(p, 4, "cpu"); raise AssertionError("wrong size accepted")
    except SystemExit:
        pass
    print("2. load from file (module. prefix), wrong board size refused: ok")
    boards = [[1, 2, 3, 4, 0, 6, 7, 5, 8], [0, 1, 3, 4, 2, 5, 7, 8, 6], [4, 1, 2, 0, 5, 3, 7, 8, 6], [1, 2, 3, 4, 5, 6, 7, 8, 0]]
    bf = os.path.join(d, "b.txt")
    open(bf, "w").write("\n".join("/".join(" ".join(map(str, b[i:i + 3])) for i in (0, 3, 6)) for b in boards) + "\n")
    for extra in ([], ["--views", "2"]):
        out = os.path.join(d, "o.csv")
        r = subprocess.run([sys.executable, os.path.join(HERE, "beam_gpu.py"), bf, out, "--model", "dca:" + p, "--W", "50",
                            "--K", "4", "--device", "cpu"] + extra, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        rows = list(csv.DictReader(open(out)))
        assert len(rows) == 4
        for row, b in zip(rows, boards):
            assert row["valid"] == "1", row
            st = path_states(b, 3, row["solution"])
            assert list(st[-1]) == [1, 2, 3, 4, 5, 6, 7, 8, 0]
    print("3. beam_gpu --model dca:FILE.pt solves and replays (plain and --views 2): ok")
print("all passed")
