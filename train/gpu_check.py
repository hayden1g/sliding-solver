"""GPU smoke test for the solver's network work.

Run on the Windows machine after installing AMD's PyTorch-on-Windows build:
    python train/gpu_check.py

ROCm builds of PyTorch expose the GPU through the usual torch.cuda API, so device "cuda" is the
Radeon card. The benchmark is a small fully convolutional net on 10x10 boards, the shape of the
"excess field" model we plan to train.
"""
import time

import torch
import torch.nn as nn

print("torch", torch.__version__, "| HIP", getattr(torch.version, "hip", None), "| CUDA", torch.version.cuda)
print("GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))


def make_net(ch=64, blocks=6):
    layers = [nn.Conv2d(8, ch, 3, padding=1), nn.ReLU()]
    for _ in range(blocks):
        layers += [nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU()]
    layers += [nn.Conv2d(ch, 1, 1)]  # per-cell excess contribution
    return nn.Sequential(*layers)


def bench(device, batch=4096, n=10, steps=20):
    net = make_net().to(device)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    x = torch.randn(batch, 8, n, n, device=device)
    y = torch.randn(batch, device=device)
    for _ in range(3):  # warm-up (first ROCm kernels compile/tune)
        loss = ((net(x).sum((1, 2, 3)) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(steps):
        loss = ((net(x).sum((1, 2, 3)) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t) / steps
    print(f"{device}: {batch / dt:,.0f} training boards/s (10x10, batch {batch})")
    with torch.no_grad():
        net.eval()
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(steps):
            net(x)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t) / steps
    print(f"{device}: {batch / dt:,.0f} evaluated boards/s (inference)")


bench("cpu", batch=512, steps=3)
if torch.cuda.is_available():
    bench("cuda")
