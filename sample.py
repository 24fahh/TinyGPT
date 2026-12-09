"""Generate text from a trained checkpoint.

Usage:
    python sample.py --prompt "def " --length 800
"""
import argparse
import pathlib

import torch

from model import TinyGPT

ROOT = pathlib.Path(__file__).parent

p = argparse.ArgumentParser()
p.add_argument("--prompt", default="\n")
p.add_argument("--length", type=int, default=500)
p.add_argument("--temperature", type=float, default=0.8)
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(ROOT / "checkpoint.pt", map_location=device)
chars = ckpt["chars"]
stoi = {c: i for i, c in enumerate(chars)}

# the model's size is saved with it, so sample.py always rebuilds the right shape
config = ckpt.get("config", {"block_size": ckpt.get("block", 128)})
model = TinyGPT(len(chars), **config).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

idx = torch.tensor([[stoi.get(c, 0) for c in args.prompt]], device=device)
out = model.generate(idx, args.length, temperature=args.temperature)
print("".join(chars[i] for i in out[0].tolist()))
