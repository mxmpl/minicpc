import dataclasses
from contextlib import ExitStack

import orjson
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from .config import Config
from .data import SameSpeakerBatchSampler, build_dataloader
from .model import CONFIG_FILE, CPC, InfoNCELoss
from .utils import AverageMeters, params_norm, save_atomic, write_jsonl

__all__ = ["train"]

CHECKPOINT_FILE = "checkpoint.pt"  # Full training state, overwritten. Weights only in `epoch_{n}.pt`
VAL_SEED_OFFSET = 1  # Validation negatives use their own generator, reset at each evaluation


@torch.inference_mode()
def evaluation(model: CPC, criterion: InfoNCELoss, loader: StatefulDataLoader, device: torch.device) -> dict:
    model.eval()
    meters = AverageMeters(["loss", "acc"], device=device)
    for past, future in loader:
        preds, latent = model(past.to(device, non_blocking=True), future.to(device, non_blocking=True))
        losses, accuracies = criterion(preds, latent)
        meters.update(loss=losses.mean(), acc=accuracies.mean())
    model.train()
    return meters.pop()


def train(cfg: Config) -> None:
    with ExitStack() as stack:
        cfg.dir.mkdir(parents=True, exist_ok=True)
        (cfg.dir / CONFIG_FILE).write_bytes(orjson.dumps(dataclasses.asdict(cfg), option=orjson.OPT_INDENT_2))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(cfg.random_seed)

        # Model, criterion, optimizer, scheduler, dataloaders
        model = CPC(cfg.model).to(device)
        criterion = InfoNCELoss(
            torch.Generator(device=device).manual_seed(cfg.random_seed),
            num_predicts=cfg.model.num_predicts,
            negative_samples=cfg.negative_samples,
        )
        val_criterion = InfoNCELoss(
            torch.Generator(device=device),
            num_predicts=cfg.model.num_predicts,
            negative_samples=cfg.negative_samples,
        )
        optimizer = Adam(model.parameters(), lr=cfg.learning_rate)
        scheduler = LambdaLR(optimizer, lambda epoch: min(1.0, (epoch + 1) / cfg.lr_ramp_epochs))
        loader = build_dataloader(
            cfg.train_manifest,
            "train",
            seed=cfg.random_seed,
            max_offset=cfg.model.window_size // 2 if cfg.random_offset else 0,
            augment_past=cfg.augment_past,
            window_size=cfg.model.window_size,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
        )
        val_loader = build_dataloader(
            cfg.val_manifest,
            "validation",
            window_size=cfg.model.window_size,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
        )
        sampler = loader.batch_sampler
        assert isinstance(sampler, SameSpeakerBatchSampler)

        # Resume from checkpoint if it exists
        epoch, step, batch_index = 0, 0, 0
        if (ckpt_path := cfg.dir / CHECKPOINT_FILE).is_file():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            criterion.generator.set_state(ckpt["generator"])
            torch.set_rng_state(ckpt["cpu_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(ckpt["cuda_rng"])
            epoch, step, batch_index = ckpt["epoch"], ckpt["step"], ckpt["batch_index"]
            if ckpt["loader"] is not None:  # Mid-epoch: skip the batches already seen in this epoch
                sampler.set_epoch(epoch)
                loader.load_state_dict(ckpt["loader"])
            tqdm.write(f"Resuming from {ckpt_path}: epoch {epoch + 1}, step {step}")

        def save_checkpoint(*, mid_epoch: bool) -> None:
            save_atomic(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "generator": criterion.generator.get_state(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                    "loader": loader.state_dict() if mid_epoch else None,
                    "epoch": epoch,
                    "step": step,
                    "batch_index": batch_index if mid_epoch else 0,
                },
                cfg.dir / CHECKPOINT_FILE,
            )

        tqdm.write(f"Device: {device}. Run dir: {cfg.dir}")
        train_log = stack.enter_context((cfg.dir / "train.jsonl").open("ab"))
        val_log = stack.enter_context((cfg.dir / "val.jsonl").open("ab"))
        meters = AverageMeters(
            ["loss", "acc", "grad_norm", "batch_time", "data_time"]
            + [f"loss_{k}" for k in range(cfg.model.num_predicts)]
            + [f"acc_{k}" for k in range(cfg.model.num_predicts)],
            device=device,
        )

        # Training loop
        while epoch < cfg.num_epochs:
            sampler.set_epoch(epoch)
            with tqdm(total=len(sampler), initial=batch_index, desc=f"Epoch {epoch + 1}/{cfg.num_epochs}") as pbar:
                for past, future in loader:
                    preds, latent = model(past.to(device, non_blocking=True), future.to(device, non_blocking=True))
                    losses, accuracies = criterion(preds, latent)
                    losses.sum().backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    batch_index += 1
                    losses, accuracies = losses.detach(), accuracies.detach()
                    meters.update(
                        loss=losses.mean(),
                        acc=accuracies.mean(),
                        grad_norm=grad_norm,
                        **{f"loss_{k}": losses[k] for k in range(cfg.model.num_predicts)},
                        **{f"acc_{k}": accuracies[k] for k in range(cfg.model.num_predicts)},
                    )
                    pbar.update()
                    if step % cfg.log_interval == 0:
                        infos = {"step": step, "epoch": epoch, "lr": scheduler.get_last_lr()[0]} | meters.pop()
                        infos["params_norm"] = params_norm(model.parameters())
                        write_jsonl(train_log, infos)
                        pbar.set_postfix(loss=infos["loss"], acc=infos["acc"])
                    if step % cfg.save_interval == 0:
                        save_checkpoint(mid_epoch=True)
            epoch, batch_index = epoch + 1, 0
            scheduler.step()
            val_criterion.generator.manual_seed(cfg.random_seed + VAL_SEED_OFFSET)
            val_infos = {"step": step, "epoch": epoch} | evaluation(model, val_criterion, val_loader, device)
            write_jsonl(val_log, val_infos)
            tqdm.write(f"Epoch {epoch}: val loss {val_infos['loss']:.4f}, val acc {val_infos['acc']:.4f}")
            save_atomic(model.state_dict(), cfg.dir / f"epoch_{epoch}.pt")
            save_checkpoint(mid_epoch=False)
