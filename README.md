# Faster and simpler Contrastive Predictive Coding for audio

This repository provides a minimal reimplementation of Constrastive Predictive Coding (CPC) for audio.
The main goal is to provide a simpler and faster implementation to facilitate iteration.
The original code can be found here: https://github.com/bootphon/CPC3.

## Installation

Clone this repository and install `fastcpc` via pip:
```bash
git clone https://github.com/mxmpl/fastcpc
cd fastcpc
pip install -e . # Or `uv sync`
```

## Usage

Run `python -m fastcpc` with one of two subcommands:
- `python -m fastcpc train config.toml`: train on one GPU. Relaunching the same command resumes from the last
  checkpoint, mid-epoch included. For several GPUs (DDP), launch one process per GPU, with
  `torchrun --nproc-per-node 8 -m fastcpc train config.toml` or under SLURM with
  `srun --ntasks-per-node 8 --gpus-per-task 1 python -m fastcpc train config.toml`. `batch_size` is the global batch,
  split evenly over the GPUs. Batches are made of groups of `group_size` windows (8, as CPC3) from one speaker, which
  draw their negatives among themselves; whatever the number of GPUs. Resuming needs the same number of GPUs.
- `python -m fastcpc extract model manifest output`: extract features (subdirectory `output/0` for the output of the
  convolutional encoder, and one subdirectory `output/{k}` per LSTM layer `k`) with a pretrained model (fastcpc or CPC3, local path, URL or registered name). Run this before ABX evaluation.

The training configuration is a TOML file. Only `workdir`, `train_manifest` and `val_manifest` are required. The model
architecture goes in an optional `[model]` table. See the [defaults](./src/fastcpc/config.py) and the two shipped
configurations: [configs/cpc-small.toml](./configs/cpc-small.toml) (CPC3 recipe, 256 hidden, 2-layer LSTM, batch 64)
and [configs/cpc-big.toml](./configs/cpc-big.toml) (ZeroSpeech 2021 CPC-big: 512 hidden, 4-layer LSTM, batch 512,
dropout 0.5 on the predictions). The number of options is intentionally limited to keep the code simple.

Manifests use the following format: a CSV or JSONL file with columns `fileid`, `path` and `num_samples`
(`num_frames` is also accepted). The training manifest also needs a `speaker` column.

The working directory contains:
- `config.json`: the full configuration, including the model configuration under `"model"`.
- `epoch_{n}.pt`: model weights after each epoch.
- `checkpoint.pt`: the full training state used to resume. It is overwritten every `save_interval` steps and at the
  end of each epoch.
- `train.jsonl` and `val.jsonl`: the logs, one JSON object per line.

Audio is decoded with [torchcodec](https://github.com/meta-pytorch/torchcodec), which requires FFmpeg (versions 4 to 9).
Files must be mono 16 kHz; `.wav` files are decoded faster than other formats.

On CUDA, training uses mixed precision (`precision = "auto"`: bf16 if the GPU supports it, else fp16 with gradient
scaling) and `torch.compile` (`compile = true`). Set `precision = "fp32"` and `compile = false` to train in fp32 as
CPC3 (TF32 matmuls stay enabled). There is no gradient clipping; the gradient norm is logged.
Set `profile_step = N` to profile a few training steps after step N with the torch profiler: a Chrome trace (open it
in [Perfetto](https://ui.perfetto.dev)) and a table of the most expensive operators are written to `workdir/profile`.

Training can augment the past with pitch shift + reverb, as in CPC3 (`augment_past = true`, off by default). This
runs the same libsox effects chains as CPC3 in the data loading workers, and needs the `sox-effects` package
(`pip install sox-effects`, not installed with fastcpc). The augmentation takes about 2 ms of CPU per window, so
data loading can limit training speed: use as many workers as CPU cores.

To load a pretrained model, either a fastcpc checkpoint (with its `config.json` in the same directory) or a CPC3
checkpoint (`checkpoint_{epoch}.pt`, with its `checkpoint_args.json` in the same directory), from a local path or a URL.
```python
from fastcpc import CPC

model = CPC.from_pretrained("path/or/url/to/epoch_200.pt")
```
The model is returned in eval mode (no dropout); call `model.train()` to train it further.

Pretrained models can also be loaded by name, in Python or with `python -m fastcpc extract`:
```python
model = CPC.from_pretrained("librilight-60k")
```
Run `python -m fastcpc list` to see the registered models.
Checkpoints are downloaded once and cached by torch hub.

| Name              | Description                                  |
| ----------------- | -------------------------------------------- |
| `librilight-60k`  | Libri-light baseline, trained on 60k hours   |
| `librilight-6k`   | Libri-light baseline, trained on 6k hours    |
| `librilight-600h` | Libri-light baseline, trained on 600 hours   |

These three checkpoints have no prediction network: only the encoder and the LSTM are pretrained.

A simple script to create the manifest files for training on LibriSpeech can be found in
[scripts/librispeech_manifest.py](./scripts/librispeech_manifest.py). Adapt it to your needs.

## Tests

The tests compare fastcpc against the original CPC3 code, included as a git submodule in `tests/CPC3`:
```bash
git submodule update --init
uv run pytest  # Add `-m "not slow"` to skip end-to-end training, `HYPOTHESIS_PROFILE=ci` for more examples
```
On macOS with Homebrew FFmpeg, torchcodec only finds the FFmpeg libraries with
`DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib`.
