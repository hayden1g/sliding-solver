"""Short update of an existing net with train.py's own loop (a "fine-tune"): train.py, unchanged, started from the
weights of --init instead of a random net.

    python train/v22_ft.py --init train/models/v16s.pt <every train.py argument of the recipe> --steps 4000 --lr 2e-4 --out NEW.pt

Everything else is train.py's: the losses, the data, the warm-up (500 steps) and the cosine decay of --lr to zero over
--steps. --ch / --blocks must be those of the --init net. A --layers file given with weight 0 (FILE.npz@0) is drawn and
scored exactly like any other but adds nothing to the loss: two runs that differ only in such weights see the same
random batches, so their difference is the effect of those files (the control arm of item 23).
"""
import hashlib
import sys

import torch

import train


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--init" not in argv or argv.index("--init") + 1 >= len(argv):
        sys.exit("v22_ft.py needs --init CKPT (then train.py's arguments)")
    i = argv.index("--init")
    init = argv[i + 1]
    del argv[i:i + 2]
    if "--eval-only" in argv:
        sys.exit("v22_ft.py: use train.py for --eval-only")
    ck = torch.load(init, map_location="cpu", weights_only=False)
    make = train.ExcessNet

    def from_init(ch, blocks):
        net = make(ch, blocks)
        if net.cfg != ck["cfg"]:
            sys.exit(f"--init {init} is {ck['cfg']}, the arguments ask for {net.cfg} (pass its --ch / --blocks)")
        net.load_state_dict(ck["state"])
        print(f"init: weights of {init} (sha256 {hashlib.sha256(open(init, 'rb').read()).hexdigest()[:16]})", flush=True)
        return net

    train.ExcessNet = from_init
    old = sys.argv
    sys.argv = [old[0]] + argv
    try:
        train.main()
    finally:
        sys.argv, train.ExcessNet = old, make


if __name__ == "__main__":
    main()
