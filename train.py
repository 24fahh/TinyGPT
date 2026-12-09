"""Train TinyGPT on a text file, character by character.

Usage:
    python train.py                 # trains on data/input.txt (built from Python's own source code if missing)
    python train.py --steps 5000    # train longer
    python train.py --data my.txt   # train on your own text
"""
import argparse
import pathlib
import sys
import time

import torch

from model import TinyGPT

ROOT = pathlib.Path(__file__).parent


def build_default_dataset(path: pathlib.Path, max_chars=3_000_000):
    """No download needed: gather Python standard-library source files as training text."""
    lib = pathlib.Path(sys.base_prefix) / "Lib"
    parts, total = [], 0
    for f in sorted(lib.glob("*.py")):
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        parts.append(text)
        total += len(text)
        if total >= max_chars:
            break
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Built default dataset from {len(parts)} stdlib files -> {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data" / "input.txt"))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=250)
    # ---- model size ----
    p.add_argument("--width", type=int, default=256, help="numbers per character (must divide by --heads)")
    p.add_argument("--layers", type=int, default=6, help="number of transformer blocks")
    p.add_argument("--heads", type=int, default=8, help="attention 'readers' per block")
    args = p.parse_args()

    # ---- device ----
    # ROCm builds of PyTorch expose the AMD GPU through the usual torch.cuda API.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__} | device: {device}", end="")
    print(f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else " (no GPU found!)")

    # ---- data ----
    data_path = pathlib.Path(args.data)
    if not data_path.exists():
        build_default_dataset(data_path)
    text = data_path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"{len(text):,} characters, vocab size {len(chars)}")

    def get_batch(split):
        d = train_data if split == "train" else val_data
        ix = torch.randint(len(d) - args.block - 1, (args.batch,))
        x = torch.stack([d[i:i + args.block] for i in ix])
        y = torch.stack([d[i + 1:i + args.block + 1] for i in ix])  # targets = inputs shifted by one
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate_loss(iters=50):
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(iters)
            for k in range(iters):
                _, loss = model(*get_batch(split))
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    # ---- model ----
    config = dict(block_size=args.block, n_embd=args.width, n_head=args.heads, n_layer=args.layers)
    model = TinyGPT(len(chars), **config).to(device)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # ---- training loop ----
    t0 = time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0:
            l = estimate_loss()
            print(f"step {step:5d} | train loss {l['train']:.3f} | val loss {l['val']:.3f} | {time.time() - t0:.0f}s")
        x, y = get_batch("train")
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    ckpt = ROOT / "checkpoint.pt"
    torch.save({"model": model.state_dict(), "chars": chars, "config": config}, ckpt)
    print(f"Saved {ckpt}")

    # ---- sample ----
    model.eval()
    start = torch.tensor([[stoi["\n"]]], device=device)
    print("\n----- sample -----")
    print("".join(chars[i] for i in model.generate(start, 500)[0].tolist()))


if __name__ == "__main__":
    main()
