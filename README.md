# Contrastive Predictive Coding for audio

This repository provides a minimal reimplementation of Contrastive Predictive Coding (CPC) for audio.
It provides a simple and fast implementation to facilitate iteration.
The original code can be found here: https://github.com/bootphon/CPC3.

## Installation

```bash
pip install minicpc
```

Or clone this repository:
```bash
git clone https://github.com/mxmpl/minicpc
cd minicpc
uv sync # Or `pip install -e .`
```

## Usage

### Training

Train on one GPU:

```bash
python -m minicpc train config.toml
```

Relaunching the same command resumes from the last checkpoint, mid-epoch included.

For several GPUs (DDP), launch one process per GPU, with:
- `torchrun --nproc-per-node 8 -m minicpc train config.toml`, or
- `srun --ntasks-per-node 8 --gpus-per-task 1 python -m minicpc train config.toml` under SLURM.

### Configuration and setup

The configuration is a TOML file. Only `run_dir`, `train_manifest` and `val_manifest` are required.

The model architecture goes in an optional `[model]` table. See the [defaults](./src/minicpc/config.py) and the two
shipped configurations: [configs/cpc-small.toml](./configs/cpc-small.toml)
(CPC3 recipe, 256 hidden, 2-layer LSTM, batch 64) and [configs/cpc-big.toml](./configs/cpc-big.toml)
(ZeroSpeech 2021 CPC-big: 512 hidden, 4-layer LSTM, batch 512, dropout 0.5 on the predictions).

`batch_size` is the global batch, split evenly over the GPUs. Batches are made of groups of `group_size` windows
(8, as CPC3) from one speaker, which draw their negatives among themselves, whatever the number of GPUs.
Resuming needs the same number of GPUs.

Manifests use the following format: a CSV or JSONL file with columns `fileid`, `path` and `num_samples`
(`num_frames` is also accepted). The training manifest also needs a `speaker` column.
A simple script to create the manifest files for training on LibriSpeech can be found in
[scripts/librispeech_manifest.py](./scripts/librispeech_manifest.py). Adapt it to your needs.

The run directory contains:
- `config.json`: the full configuration, including the model configuration under `"model"`.
- `epoch_{n}.pt`: model weights after each epoch.
- `checkpoint.pt`: the full training state used to resume. It is overwritten every `save_interval_steps` steps and at
  the end of each epoch.
- `train.jsonl` and `val.jsonl`: the logs, one JSON object per line.

Training can augment the past with pitch shift + reverb, as in CPC3 (`augment_past = true`, off by default).
It uses [sox-effects](https://pypi.org/project/sox-effects/), which requires libsox (e.g. `apt install libsox3` or `brew install sox`).

Audio is decoded with [torchcodec](https://github.com/meta-pytorch/torchcodec), which requires FFmpeg (versions 4 to 9).
Files must be mono 16 kHz; `.wav` files are decoded faster than other formats.

### Pretrained models

A pretrained model can be loaded from either a minicpc checkpoint (with its `config.json` in the same directory) or a CPC3
checkpoint (`checkpoint_{epoch}.pt`, with `checkpoint_args.json` in the same directory), as a local path or a URL.

```python
from minicpc import CPC

model = CPC.from_pretrained("path/or/url/to/epoch_200.pt")
```
The model is returned in eval mode (no dropout); call `model.train()` to train it further.

Pretrained models can also be loaded by name, in Python or with `python -m minicpc extract`:

```python
model = CPC.from_pretrained("librilight-60k")
```
Run `python -m minicpc list` to see the registered models.
They are downloaded once into the torch.hub cache (`~/.cache/torch/hub/minicpc`), and checked against their SHA-256.
To download them in advance (e.g. on a cluster whose compute nodes have no internet access):

```bash
python -m minicpc download librilight-60k 'stela-*'  # or '*' for all of them
```

| Name                     | Description                                                                            | Predictor |
| ------------------------ | -------------------------------------------------------------------------------------- | --------- |
| `librilight-60k`         | Libri-light baseline, trained on 60k hours                                             | No        |
| `librilight-6k`          | Libri-light baseline, trained on 6k hours                                              | No        |
| `librilight-600h`        | Libri-light baseline, trained on 600 hours                                             | No        |
| `gslm-cpc-big-6k`        | CPC big of [GSLM][gslm], 6k hours of Libri-light filtered with a CTC model             | No        |
| `zr2021-cpc-big-6k`      | CPC big of the [ZeroSpeech 2021 baseline][zr2021], same training data as above         | Yes       |
| `zr2021-cpc-small-ls100` | CPC small of the [ZeroSpeech 2021 baseline][zr2021], trained on LibriSpeech 100h       | Yes       |
| `stela-audiobooks-1024h` | CPC small of [Lavechin et al. (2024)][cognition], trained on 1,024 hours of audiobooks | Yes       |
| `stela-seedlings-1024h`  | CPC small of STELA ([BabySLM][babyslm]), 1,024 hours of child-centered long-forms      | Yes       |
| `stela-providence-128h`  | CPC small of STELA ([BabySLM][babyslm]), 128 hours of child-parent interactions        | Yes       |

Without a prediction network, only the encoder and the LSTM are pretrained.
The `stela-*` checkpoints are distributed with [BabySLM][babyslm].
The audiobooks one is the speech-biased learner trained on 1,024 hours of audiobooks in Experiment 2
of [Lavechin et al. (2024)][cognition].

The 630 models of [Poli et al. (2025)][ipl], hosted on [Hugging Face][ipl-hf], are loaded as `ipl:{name}`:

```bash
python -m minicpc list 'ipl:*'                  # all the ipl: models
python -m minicpc download 'ipl:scratch_eng-*'  # shell-style patterns are accepted
```
```python
model = CPC.from_pretrained("ipl:eng-500h_jpn-004h/s000_s124")
```

[gslm]: https://github.com/facebookresearch/fairseq/tree/main/examples/textless_nlp/gslm
[zr2021]: https://github.com/zerospeech/zerospeech2021_baseline
[babyslm]: https://github.com/MarvinLvn/BabySLM
[cognition]: https://doi.org/10.1016/j.cognition.2024.105734
[ipl]: https://doi.org/10.34842/y89t-6q31
[ipl-hf]: https://huggingface.co/mpoli/initial-phonetic-learning

### Extract intermediate representations

To extract features with a pretrained model (minicpc or CPC3, local path, URL or name):

```bash
python -m minicpc extract model manifest output
```

You will get a subdirectory `output/0` for the output of the convolutional encoder, and one subdirectory
`output/{k}` per LSTM layer `k`.

## Tests

The tests compare minicpc against the original CPC3 code, included as a git submodule in `tests/CPC3`:
```bash
git submodule update --init
uv run pytest  # Add `-m "not slow"` to skip end-to-end training, `HYPOTHESIS_PROFILE=ci` for more examples
```
On macOS with Homebrew FFmpeg, torchcodec only finds the FFmpeg libraries with
`DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib`.
