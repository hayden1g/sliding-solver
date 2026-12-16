"""Could the network's forward pass be faster on this GPU? A diagnostic (item 33); nothing in the repo uses its result.

    python train/prof_net.py --model train/models/v23d.pt [--sizes 8,10] [--chunk 16384] [--device cuda] [--quick]

Times the same positions through the same weights in several ways and prints, for each, positions per second, the speed
against the beam's own way (fp16 autocast, chunks of 16384, model.ExcessNet.forward) and the largest difference in score
from it. The ways: fp32; bfloat16; channels-last memory; 3x3 convolutions written as unfold + matmul; chunks of 4096 and
65536; cudnn.benchmark = True (asks the backend to time its convolution algorithms once per shape instead of guessing);
and where the time goes (input planes, trunk, score head). A way that fails prints its error and the script goes on.
--quick: only the beam's way, before and after cudnn.benchmark. The backend's own choices also depend on environment
variables read at start (MIOpen: MIOPEN_FIND_MODE), so run the script once per setting to compare them.
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F

import model


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def timed(fn, cells, chunk, dev, reps):
    """positions per second of fn over the cells in chunks (after two warm-up chunks), and fn's scores."""
    outs = []
    with torch.no_grad():
        for i in range(0, 2 * chunk, chunk):
            fn(cells[i:i + chunk])
        sync(dev)
        t = time.perf_counter()
        for _ in range(reps):
            outs = [fn(cells[i:i + chunk]) for i in range(0, len(cells), chunk)]
        sync(dev)
        dt = time.perf_counter() - t
    return reps * len(cells) / dt, torch.cat(outs).float()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sizes", default="8,10")
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--chunks", type=int, default=4, help="chunks of positions per timing pass")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    dev = args.device
    net = model.load(args.model, dev)
    amp = dev == "cuda"
    print(f"{args.model} on {dev}; MIOPEN_FIND_MODE={os.environ.get('MIOPEN_FIND_MODE', '(unset)')}, "
          f"cudnn.benchmark={torch.backends.cudnn.benchmark}, torch {torch.__version__}")

    def auto(dtype=torch.float16, enabled=True):
        return torch.autocast("cuda", dtype=dtype, enabled=enabled and amp)

    def beam_way(c, n):
        with auto():
            return net(c, n)[0].float()

    def conv_mm(x, conv):
        B, _, h, w = x.shape
        if conv.kernel_size == (1, 1):
            cols = x.flatten(2)
        else:
            cols = F.unfold(x, conv.kernel_size, padding=conv.padding)
        out = conv.weight.flatten(1).to(cols.dtype) @ cols + conv.bias.to(cols.dtype)[None, :, None]
        return out.view(B, -1, h, w)

    def by_matmul(c, n):
        with auto():
            x, md = model.features(c, n)
            h = conv_mm(x.half() if amp else x, net.stem)
            for b in net.blocks:
                h = h + conv_mm(F.relu(conv_mm(F.relu(h), b.c1)), b.c2)
            ex = F.softplus(conv_mm(F.relu(h), net.head).float()).squeeze(1)
            return md.float() + ex.sum((1, 2))

    net_cl = model.load(args.model, dev).to(memory_format=torch.channels_last)

    def channels_last(c, n):
        with auto():
            x, md = model.features(c, n)
            h = net_cl.blocks(net_cl.stem(x.contiguous(memory_format=torch.channels_last)))
            ex = F.softplus(net_cl.head(F.relu(h)).float()).squeeze(1)
            return md.float() + ex.sum((1, 2))

    def planes_only(c, n):
        return model.features(c, n)[1]

    for n in (int(s) for s in args.sizes.split(",")):
        g = torch.Generator().manual_seed(n)
        cells = torch.stack([torch.randperm(n * n, generator=g) for _ in range(args.chunk * args.chunks)]).to(torch.uint8).to(dev)
        base_rate, base = timed(lambda c: beam_way(c, n), cells, args.chunk, dev, args.reps)
        print(f"{n}x{n}, {len(cells):,} positions x {args.reps}:")
        print(f"  {'the beam (fp16 autocast, chunk ' + str(args.chunk) + ')':<44} {base_rate:>12,.0f} positions/s   1.00x")

        def show(name, fn, chunk=args.chunk):
            try:
                rate, out = timed(fn, cells, chunk, dev, args.reps)
                diff = float((out - base).abs().max())
                print(f"  {name:<44} {rate:>12,.0f} positions/s   {rate / base_rate:.2f}x   largest score difference {diff:.4f}", flush=True)
            except Exception as e:  # a diagnostic: report and go on
                print(f"  {name:<44} failed: {type(e).__name__}: {str(e)[:160]}", flush=True)

        if not args.quick:
            show("fp32 (no autocast)", lambda c: net(c, n)[0].float())
            show("bfloat16 autocast", lambda c: _bf16(net, c, n, amp))
            show("channels-last memory", lambda c: channels_last(c, n))
            show("3x3 convolutions as unfold + matmul", lambda c: by_matmul(c, n))
            show("chunk 4096", lambda c: beam_way(c, n), 4096)
            show("chunk 65536", lambda c: beam_way(c, n), 65536)
            try:
                r_planes, _ = timed(lambda c: planes_only(c, n), cells, args.chunk, dev, args.reps)
                print(f"  input planes alone: {r_planes:,.0f} positions/s = {100 * base_rate / r_planes:.1f}% of the beam's time per position")
            except Exception as e:
                print(f"  input planes alone failed: {type(e).__name__}: {str(e)[:160]}")
        old = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = True
        show("the beam, cudnn.benchmark = True", lambda c: beam_way(c, n))
        show("the beam, cudnn.benchmark = True (again)", lambda c: beam_way(c, n))
        torch.backends.cudnn.benchmark = old
    print("done")


def _bf16(net, c, n, amp):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        return net(c, n)[0].float()


if __name__ == "__main__":
    main()
