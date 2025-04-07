import dataclasses
import time
from pathlib import Path
from typing import Literal

import torch
from torch.optim import Adam, lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from .augmentation import PitchReverbAugment
from .criterion import ContrastiveLoss
from .data import AudioSequenceDataset, SameSpeakerBatchSampler
from .model import CPC
from .utils import Records, params_norm, previous_checkpoint

__all__ = ["train"]


@dataclasses.dataclass(frozen=True)
class Config:
    train_manifest: str
    val_manifest: str
    workdir: str
    wandb_name: str
    wandb_project: str
    random_seed: int = 1234
    sample_rate: int = 16000
    hidden_size: int = 256
    num_lstm_layers: int = 2
    num_predicts: int = 12
    negative_samples: int = 128
    fully_connected_dim: int = 2048
    dropout: float = 0.1
    num_heads: int = 8
    learning_rate: float = 2e-4
    scheduler_iters: int = 10
    window_size: int = 20480
    batch_size: int = 8
    num_epochs: int = 100
    num_workers: int = 4
    log_interval: int = 1000
    max_grad_norm: float = 1000
    allow_overlap: bool = True
    wandb_mode: Literal["online", "offline", "disabled"] = "offline"

    @property
    def dir(self) -> Path:
        return Path(self.workdir).resolve() / self.wandb_project / self.wandb_name


@torch.inference_mode()
def evaluation(model: CPC, criterion: CPCCriterion, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    total_loss, total_accuracy = 0, 0
    for past, future in loader:
        predictions, latent = model(past, future)
        loss, accuracy = criterion(predictions, latent)
        total_loss += loss.mean().float().item()
        total_accuracy += accuracy.mean().item()
    model.train()
    return total_loss / len(loader), total_accuracy / len(loader)


def train(cfg: Config) -> None:
    cfg.dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    seed = cfg.random_seed
    model = CPC(
        hidden_size=cfg.hidden_size,
        window_size=cfg.window_size,
        num_predicts=cfg.num_predicts,
        num_lstm_layers=cfg.num_lstm_layers,
        fully_connected_dim=cfg.fully_connected_dim,
        num_heads=cfg.num_heads,
        dropout=cfg.dropout,
    )
    criterion = ContrastiveLoss(torch.Generator(device=device).manual_seed(seed))
    optimizer = Adam(model.parameters(), lr=cfg.learning_rate)
    scheduler = lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1, total_iters=cfg.scheduler_iters)
    transform = PitchReverbAugment(random_seed=seed)
    dataset = AudioSequenceDataset(
        cfg.train_manifest,
        window_size=cfg.window_size,
        transform=transform,
        allow_overlap=cfg.allow_overlap,
    )
    sampler = SameSpeakerBatchSampler(
        dataset.sequences,
        seed,
        batch_size=cfg.batch_size,
        window_size=cfg.window_size,
    )
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=CONFIG.num_workers)

    print(f"Train duration after splitting: {dataset.duration_in_seconds / 3600:.2f}h")
    print(f"Train duration after batching: {sampler.duration_in_seconds / 3600:.2f}h")

    if (ckpt := previous_checkpoint(run_dir)) is not None:
        accelerator.print(f"Resuming from {ckpt}")
        accelerator.load_state(ckpt)
        initial_epoch = int(ckpt.stem.removeprefix("epoch_"))
        step = len(loader) * initial_epoch
        loader.iteration = initial_epoch
        loader.batch_sampler.batch_sampler.set_epoch(initial_epoch)
    else:
        step, initial_epoch = 0, 0

    records = Records(
        ["train/loss_mean", "train/acc_mean"]
        + ["train/batch_time", "train/data_time", "train/grad_norm", "train/params_norm"]
        + [f"train/loss_{i}" for i in range(cfg.num_predicts)]
        + [f"train/acc_{i}" for i in range(cfg.num_predicts)]
    )
    pbar = tqdm(total=cfg.num_epochs * len(loader), initial=step)
    for epoch in range(initial_epoch, cfg.num_epochs):
        pbar.set_description("Training")
        model.train()
        tick = time.perf_counter()
        for past, future in loader:
            records["train/data_time"].update(time.perf_counter() - tick)
            predictions, latent = model(past, future)
            losses, accuracies = criterion(predictions, latent)
            losses.sum().backward()
            if accelerator.sync_gradients:
                total_norm = accelerator.clip_grad_norm_(model.parameters(), max_norm=CONFIG.max_grad_norm)
                records["train/grad_norm"].update(total_norm)
            records["train/params_norm"].update(params_norm(model.parameters()))
            lr = scheduler.get_lr()[0]
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            records["train/loss_mean"].update(losses.detach().mean().item())
            records["train/acc_mean"].update(accuracies.mean().item())
            for i, (loss, acc) in enumerate(zip(losses.detach(), accuracies)):
                records[f"train/loss_{i}"].update(loss.item())
                records[f"train/acc_{i}"].update(acc.item())
            records["train/batch_time"].update(time.perf_counter() - tick)
            step += 1
            pbar.set_postfix(epoch=epoch, loss=records["train/loss_mean"].avg, acc=records["train/acc_mean"].avg)
            pbar.update()
            if step % CONFIG.log_interval == 0:
                accelerator.log(records.log() | {"epoch": epoch, "train/lr": lr}, step)
            tick = time.perf_counter()
        scheduler.step()
        # Disable safe serialization because of LSTM, otherwise some weights are not saved
        accelerator.save_state(run_dir / f"epoch_{epoch + 1}", safe_serialization=False)
        pbar.set_description("Validation ongoing...")
        val_loss, val_acc = evaluation(model, criterion, val_loader)
        accelerator.log({"val/loss_mean": val_loss, "val/acc_mean": val_acc, "epoch": epoch}, step)
    accelerator.end_training()
