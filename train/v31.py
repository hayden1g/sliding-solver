"""Fixed v31 updates, move heads and resumable job. Use v31_dev.py to run."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

import model
import train
from v18_dev import fingerprint
from v21_dev import digest
import v24
from v25_dev import SIZES
import v28
from v28 import checkpoint
import v28_data
from v28_dev import Journal
import v31_data as pairs
from v31_data import ROOT, PARENT
from xsearch import PUZZLE_DIR

ARMS = ("v31_plain", "v31_copy", "v31_sym")
STEPS, SEED, WEIGHT = 3200, 310, .5
JOB_MINUTES = 525
PY = [sys.executable, "-B", "-u"]
PINS = {
    PARENT: "357363826d617c4271db66426fe1a557d8515dc638f42b947bcf9773156902e4",
    "v28h": "beffd2fd434d478f0267d75b0125b5f86c0a2ddc8b2f8ebfcbcc7ff35a8fc798",
    "v9": "51f3dfa84589c19fcd5898cff0d6e6676ffecf28f0ecb8ad3ef311869a081991",
    "v9s1": "eedf2c10d179246e543b2a35c8cb5b33445fb726147ef526fbf7992d85a5df0c",
    "v9s2": "116eec5c3c168d5483d6878f12d8b77b1dd6372a69555bddee15289d70315203",
    "v3": "e66c20cea73326afda027948575b93e2359dc48c5112697c5e1ffbe530e37f26",
    "v3s1": "7521bef36c1212585d57ddb4befb89228ae45292455d157a6b3f6b28fda0bbd6",
    "v3s2": "a1b8028b1675d25aef4e754506b5d7bc445e920fe54a288e0cb7ce3164f11856",
}
TEACHERS = {
    4: "88adfea63ce56f2ed69eedc65c36a75ef28f84f17cd91cfd25e6719f0c949393",
    5: "d617c888ffea93f4ece42f090d5feab096604cce82b900f92f26dc3773d55bb2",
    6: "b3cda53d082fbc0a62e6064774d50853f4812e34ab90dcc286502c7e629502e0",
    7: "2811e3ab2463d17eda38bda837c1eb5ad6a180d77f536a9c65197035fb2e1275",
    8: "b0ade7e3bd907cb1877554f649e77241c72bf2dfc747602df3edf9bab415467d",
}


def parent():
    if fingerprint(PARENT) != PINS[PARENT]:
        raise ValueError("wrong v28_joint checkpoint")
    return v28.read(PARENT)


def recipe(saved, name):
    # Apply the original allowlists to the first 16 layers and rebuild the pooled 24.
    base = saved | dict(layers=saved["layers"][:len(v24.OLD)])
    a = v28.recipe(base, PARENT, "cuda")
    if name not in ARMS or vars(a) != saved or a.layers_sub != 2*pairs.HALF:
        raise ValueError("unexpected v28_joint recipe or v31 arm")
    del a.v28_parent
    a.v31_parent, a.v31_arm = PINS[PARENT], name
    a.v31_weight = 0. if name == "v31_plain" else WEIGHT
    a.seed, a.steps, a.eval_every = SEED, STEPS, STEPS // 2
    a.out = str(checkpoint(name))
    # All arms draw the SAME six extra files. The stock logistic term is zero
    # weighted on them. Only the callback below can give them a gradient.
    a.layers += [f"{pairs.archive(n)}@0@0.5" for n in SIZES]
    return a


def fit(name):
    ck = parent()
    args = recipe(ck["args"], name)

    def extra(layer, h, t):
        if Path(layer.path) != pairs.archive(layer.n) or not args.v31_weight:
            return 0.
        return args.v31_weight * pairs.auxiliary(h, t, name)

    print(f"{PARENT} ({PINS[PARENT]}) -> {name}, seed {args.seed}", flush=True)
    train.run(args, initial_state=ck["state"], report_korf=False, extra_layer_loss=extra)


def outputs(name):
    path = checkpoint(name)
    return path, path.with_name(name + "_log.json")


def final(name, cfg, args, first):
    path, log = outputs(name)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    history = json.loads(log.read_text())
    if (ck["cfg"] != cfg or ck["args"] != args or history[-1] != ck["metrics"]
            or [m["step"] for m in history] != list(range(first, args['steps']+1, args['eval_every']))
            or any(x.dtype != torch.float32 or not torch.isfinite(x).all() for x in ck["state"].values())):
        raise ValueError(f"wrong checkpoint or log for {name}")
    return ck, history


def check_update(name):
    args = recipe(parent()["args"], name)
    ck, history = final(name, v28.CFG, vars(args), args.eval_every)
    if not all(math.isfinite(m["loss"]) for m in history):
        raise ValueError(f"nonfinite loss for {name}")
    net = model.ExcessNet(**v28.CFG).eval()
    net.load_state_dict(ck["state"])
    return net


@torch.inference_mode()
def measure(name, net):
    # Descriptive only. Use 384 evenly spaced held-out groups of
    # each size. No validation statistic enters an optimization or selection.
    results = {}
    for n in SIZES:
        with np.load(pairs.archive(n)) as z:
            held = np.flatnonzero(z["board"] % 10 == 1)
            idx = held[np.linspace(0, len(held)-1, 384, dtype=int)]
            cells, t = torch.from_numpy(z["cells"][idx]), torch.from_numpy(z["t"][idx])
        h = train.layer_scores(net, cells, n, bs=32)
        results[n] = dict(parent=pairs.diagnostics(t, t), student=pairs.diagnostics(h, t))
    print(f"{name} held-out diagnostics: {results}", flush=True)
    return results


def head_args(trunk, head):
    # Same layer files, file order, path spelling and defaults as item 38.
    layers = [v28_data.sources(n)[i] for i in (2, 3) for n in SIZES]
    layers += [v24.DATA / f"{'wls' if n < 8 else 'wl2'}_{n}x{n}.npz" for n in SIZES]
    return dict(init=checkpoint(trunk).as_posix(), out=checkpoint(head).as_posix(),
                layers=[p.as_posix() for p in layers], steps=30000, batch=2048,
                lr=.002, wd=.0001, q=256, qr=1, qtaps="2,4,6,8", qraw=2, held=.1,
                eval_every=2000, eval_count=65536, seed=0, device="cuda", amp=True)


def head_command(name):
    a = head_args(name, name+"h")
    return [*PY, "train/v27_head.py", "--init", a["init"], "--out", a["out"], "--amp",
            "--device", "cuda", "--steps", str(a["steps"]), "--batch", str(a["batch"]),
            "--layers", *a["layers"]]


def check_head(trunk, head):
    args = head_args(trunk, head)
    cfg = v28.CFG | dict(q=256, qr=1, qtaps=[2, 4, 6, 8], qraw=2)
    ck, _ = final(head, cfg, args, 0)
    model.QNet(**cfg).load_state_dict(ck["state"])
    base = torch.load(checkpoint(trunk), map_location="cpu", weights_only=False)
    if ck["base"] != fingerprint(trunk) or any(
            not torch.equal(t, ck["state"][k]) for k, t in base["state"].items()):
        raise ValueError(f"{head} does not preserve {trunk}")
    m = ck["metrics"]
    held = m["held"]
    score = round(float(np.mean([r["r2"] for r in held])), 4)
    if ([r["n"] for r in held] != list(SIZES) or any(r["moves"] <= 0 for r in held)
            or not math.isfinite(score) or score != m["r2_mean"]):
        raise ValueError(f"invalid held-out metrics for {head}")
    return score


def validate_inputs():
    torch.set_num_threads(1)
    if fingerprint("v28h") != PINS["v28h"] or check_head(PARENT, "v28h") < .60:
        raise ValueError("unexpected reference head")
    v28_data.validate()


def layer_lists():
    """One native start list per source. The six flip archives share the self lists."""
    files = {v24.DATA / k.replace("_", "_boards_").replace(".npz", ".txt"): v24.DATA / k
             for k in v24.OLD}
    for n in SIZES:
        native, _, standard, elite = v28_data.sources(n)
        files.update(zip(v28_data.source_starts(n), (native, standard, elite), strict=True))
    return files


def inputs(generator):
    code = ("v31", "v31_data", "v31_dev", "v28", "v28_data", "v28_dev", "v27_head", "v27_dev",
            "v25_dev", "v24", "v24_data", "v24_dev", "v23_dev", "v21", "v21_dev", "v19_data",
            "v19_dev", "v18_dev", "compare", "model", "train", "data", "layers", "beam_gpu", "xsearch")
    files = [generator, Path("summarize.py"), *(Path("train") / f"{k}.py" for k in code)]
    saved = parent()["args"]
    recipe(saved, ARMS[0])
    files += [Path(p.split("@")[0]) for p in saved["exact"] + saved["upper"] + saved["layers"]]
    files += list(layer_lists())
    files += [*v24.DCA.values(), outputs("v28h")[1]]
    fork = Path(saved["teacher"][4:])
    pins = {checkpoint(k): h for k, h in PINS.items()}
    for n, sub in PUZZLE_DIR.items():
        pins[fork / "saved_models" / sub / "current/model_state_dict.pt"] = TEACHERS[n]
    pins[Path(saved["teacher_file"][0].split("=", 1)[1])] = TEACHERS[8]
    hashes = digest(files + list(pins))
    if any(hashes[str(p)] != h for p, h in pins.items()):
        raise ValueError("wrong original network or teacher")
    return hashes


class Job(Journal):
    """Reuse v28's atomic save, time-reserving subprocess loop and SHA-256 receipts."""

    def __init__(self, generator):
        self.generator = generator
        self.path = ROOT / "job.json"
        self.phase = "setup"
        self.last = time.monotonic()
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
            self.verify()
        else:
            if (any(p.name != "job.tmp" for p in ROOT.glob("*"))
                    or any(p.exists() for name in ARMS for k in (name, name+"h") for p in outputs(k))):
                raise ValueError("untracked v31 files, refusing to overwrite")
            ROOT.mkdir(parents=True, exist_ok=True)
            self.state = dict(inputs=inputs(generator), done={}, seconds={}, gates={})
            self.remaining()
            self.save()

    def verify(self):
        if inputs(self.generator) != self.state["inputs"]:
            raise ValueError("changed v31 inputs, generator or code")
        if digest(map(Path, self.state["done"])) != self.state["done"]:
            raise ValueError("changed v31 output")
        self.remaining()

    def remaining(self):
        used = self.state["seconds"]
        now = time.monotonic()
        used[self.phase] = used.get(self.phase, 0) + now - self.last
        self.last = now
        left = JOB_MINUTES * 60 - sum(used.values())
        if left <= 0:
            self.save()
            raise SystemExit(f"v31 {self.phase} time limit. No pass.")
        return left


def ensure_heads(job):
    heads = {"v28": checkpoint("v28h")}
    job.phase = "pairs"
    for n in SIZES:
        path = pairs.archive(n)
        if not job.cached(path):
            job.run([*PY, "train/v31.py", "--build", str(n)])
            job.seal(path)
    job.verify()
    for name in ARMS:
        job.phase = name
        files = outputs(name)
        if not job.cached(*files):
            job.run([*PY, "train/v31.py", "--fit", name])
            net = check_update(name)
            job.state.setdefault("diagnostics", {})[name] = measure(name, net)
            job.seal(*files)
        head = name+"h"
        job.phase = head
        files = outputs(head)
        cached = job.cached(*files)
        if not cached:
            job.run(head_command(name))
        score = check_head(name, head)
        if not cached:
            job.seal(*files)
        print(f"{head}: final mean held-out R2 {score:.4f}", flush=True)
        if score < .60:
            raise SystemExit(f"No GO for {head}. Keep v28h.")
        heads[name] = files[0]
    return heads


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--probe", action="store_true", help="one-thread CPU probe only")
    group.add_argument("--fit", choices=ARMS, help="internal update worker")
    group.add_argument("--build", type=int, choices=SIZES, help="internal archive worker")
    cli = ap.parse_args()
    if cli.fit:
        fit(cli.fit)
    else:
        parent()
        if cli.probe:
            pairs.probe()
        else:
            pairs.build(cli.build)
