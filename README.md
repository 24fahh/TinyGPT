# TinyGPT

A small GPT-style language model written from scratch in PyTorch. It learns to write text
one character at a time, and it trains in a few minutes on a single consumer GPU.

```
def __init__(self):
    self._backupfiles = self.backupfiles()
    self._decoder = self._get_object.decode(buffer)
```
*Text written by the 4.8M-parameter model after 3½ minutes of training on Python source code.*

## How it works
- **Character-level:** the model reads text one character at a time and predicts the next one.
- **Transformer:** token and position embeddings, then stacked blocks of causal
  self-attention and a feed-forward network, with residual connections and LayerNorm.
- **Default size:** 6 layers, width 256, 8 heads, 128-character context, about 4.8M parameters.

| File | What it does |
|---|---|
| `model.py` | the model (attention, transformer block, GPT, text generation) |
| `train.py` | trains the model and saves `checkpoint.pt` |
| `sample.py` | generates text from a saved checkpoint |

## Setup
Needs Python 3.11+ and PyTorch. Any build works: CUDA, ROCm or CPU.

AMD Radeon RX 9060 XT (gfx1200) on Windows, with ROCm:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1200]==2.15.0+rocm10.2.0"
.venv\Scripts\python.exe -m pip install numpy
```
For other GPUs, use the install command from [pytorch.org](https://pytorch.org/get-started/locally/).

On Windows, Smart App Control can block the ROCm libraries (`WinError 4551`).

## Training
```powershell
.venv\Scripts\python.exe train.py
```
If no data file is given, it builds `data/input.txt` from your Python install's standard-library
source code, so no download is needed. To train on your own text:
```powershell
.venv\Scripts\python.exe train.py --data path\to\text.txt
```

| Option | Default | Meaning |
|---|---|---|
| `--steps` | 3000 | training steps |
| `--batch` | 64 | examples per step |
| `--block` | 128 | context length (characters it can see) |
| `--width` | 256 | embedding size (must divide by `--heads`) |
| `--layers` | 6 | transformer blocks |
| `--heads` | 8 | attention heads per block |
| `--lr` | 3e-4 | learning rate |

Example of a bigger model (about 14M parameters):
```powershell
.venv\Scripts\python.exe train.py --width 384 --layers 8 --heads 6 --block 256 --steps 8000
```

## Generating text
```powershell
.venv\Scripts\python.exe sample.py --prompt "def " --length 500 --temperature 0.8
```
`--temperature` controls randomness. About 0.4 is safe but repetitive, 0.8 is balanced,
and 1.3 or more becomes chaotic.

## Results (RX 9060 XT, 16 GB)
| Parameters | Peak VRAM | Time per step |
|---|---|---|
| 4.8M (default) | 1.4 GB | 73 ms |
| 14M | 5.2 GB | 274 ms |
| 85M | 8.6 GB | 554 ms |
| 200M | 9.5 GB | 607 ms |

The default model reaches a validation loss of about 1.19 after 3000 steps (about 3½ minutes).
