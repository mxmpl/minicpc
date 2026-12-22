import dataclasses
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils import get_total_norm
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config
from .data import SameSpeakerBatchSampler, build_dataloader, local_batch_size
from .loss import InfoNCELoss
from .model import CONFIG_FILE, CPC
from .utils import (
    AverageMeters,
    autocast,
    autocast_dtype,
    build_profiler,
    distributed_environment,
    save_atomic,
    to_device,
    write_jsonl,
)

__all__ = ["train"]

CHECKPOINT_FILE = "checkpoint.pt"  # Full training state, overwritten. Weights only in `epoch_{n}.pt`


@torch.inference_mode()
def evaluation(
    model: CPC,
    criterion: InfoNCELoss,
    loader: DataLoader,
    device: torch.device,
    seed: int,
    dtype: torch.dtype | None = None,
) -> dict:
    """Validation metrics. Negatives come from a fresh generator, so every evaluation draws the same ones."""
    model.eval()
    generator = torch.Generator(device).manual_seed(seed)
    meters = AverageMeters(["loss", "acc"], device=device)
    for batch in loader:
        with autocast(device, dtype):
            preds, latent = model(*to_device(batch, device))
        losses, accuracies = criterion(preds.float(), latent.float(), generator)
        meters.update(loss=losses.mean(), acc=accuracies.mean())
    model.train()
    return meters.pop()


def train(cfg: Config) -> None:
    with ExitStack() as stack:
        env = distributed_environment()
        if torch.cuda.is_available():
            device = torch.device("cuda", env.local_rank % torch.cuda.device_count())
            torch.cuda.set_device(device)
            stack.callback(setattr, torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
            stack.callback(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
        else:
            device = torch.device("cpu")
        dist.init_process_group(
            "nccl" if device.type == "cuda" else "gloo",
            store=dist.HashStore() if env.world_size == 1 else None,
            rank=env.rank,
            world_size=env.world_size,
        )
        stack.callback(dist.destroy_process_group)
        torch.manual_seed(cfg.seed + env.rank)
        dtype = autocast_dtype(cfg.precision, device)
        run_dir = Path(cfg.run_dir).resolve()
        if env.is_main:
            run_dir.mkdir(parents=True, exist_ok=True)
            config = json.dumps(dataclasses.asdict(cfg), ensure_ascii=False, indent=2)
            (run_dir / CONFIG_FILE).write_text(config, encoding="utf-8")

        # Model, criterion, optimizer, scheduler, dataloaders
        model = CPC(cfg.model).to(device)
        criterion = InfoNCELoss(
            group_size=cfg.group_size,
            num_predictions=cfg.model.num_predictions,
            num_negatives=cfg.num_negatives,
        )
        if cfg.compile and device.type == "cuda":
            model.encoder.compile()
            model.predictor.compile()
            criterion.compile()
        generator = torch.Generator(device).manual_seed(cfg.seed + env.rank)  # Training negatives
        optimizer = Adam(model.parameters(), lr=cfg.learning_rate, fused=True if device.type == "cuda" else None)
        scheduler = LambdaLR(optimizer, lambda epoch: min(1.0, (epoch + 1) / cfg.lr_warmup_epochs))
        scaler = torch.GradScaler(device.type, enabled=dtype == torch.float16)
        loader = build_dataloader(
            cfg.train_manifest,
            "train",
            seed=cfg.seed,
            max_offset=cfg.model.window_size // 2 if cfg.random_offset else 0,
            augment_past=cfg.augment_past,
            window_size=cfg.model.window_size,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            group_size=cfg.group_size,
            rank=env.rank,
            world_size=env.world_size,
        )
        val_loader = build_dataloader(
            cfg.val_manifest,
            "validation",
            window_size=cfg.model.window_size,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            group_size=cfg.group_size,
            rank=env.rank,
            world_size=env.world_size,
        )
        sampler = loader.batch_sampler
        assert isinstance(sampler, SameSpeakerBatchSampler)

        # Resume from checkpoint if it exists
        epoch, step, batch_index = 0, 0, 0
        if (ckpt_path := run_dir / CHECKPOINT_FILE).is_file():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            if scaler.is_enabled() and ckpt.get("scaler"):
                scaler.load_state_dict(ckpt["scaler"])
            if len(ckpt["rng"]) != env.world_size:
                raise ValueError(f"Checkpoint saved with {len(ckpt['rng'])} processes, resuming with {env.world_size}")
            rng = ckpt["rng"][env.rank]
            generator.set_state(rng["generator"])
            torch.set_rng_state(rng["cpu"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(rng["cuda"])
            epoch, step, batch_index = ckpt["epoch"], ckpt["step"], ckpt["batch_index"]
            if env.is_main:
                tqdm.write(f"Resuming from {ckpt_path}: epoch {epoch + 1}, step {step}")
        if cfg.compile and device.type == "cuda":
            model.graph_auto_regressive(local_batch_size(cfg.batch_size, env.world_size), dtype)
        ddp_model = model if env.world_size == 1 else DistributedDataParallel(model)

        def save_checkpoint(*, mid_epoch: bool) -> None:
            """A collective: the RNG states of all processes are gathered."""
            rng = {
                "generator": generator.get_state(),
                "cpu": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None,
            }
            rngs = [None] * env.world_size
            dist.all_gather_object(rngs, rng)
            if not env.is_main:
                return
            save_atomic(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "rng": rngs,
                    "epoch": epoch,
                    "step": step,
                    "batch_index": batch_index if mid_epoch else 0,
                },
                run_dir / CHECKPOINT_FILE,
            )

        if env.is_main:
            tqdm.write(
                f"Device: {device} x {env.world_size}, "
                f"precision: {'fp32' if dtype is None else str(dtype).removeprefix('torch.')}, "
                f"compiled: {cfg.compile and device.type == 'cuda'}. Run directory: {run_dir}"
            )
            train_log = stack.enter_context((run_dir / "train.jsonl").open("ab"))
            val_log = stack.enter_context((run_dir / "val.jsonl").open("ab"))
        meters = AverageMeters(
            ["loss", "acc", "grad_norm"]
            + [f"loss_{k}" for k in range(cfg.model.num_predictions)]
            + [f"acc_{k}" for k in range(cfg.model.num_predictions)],
            device=device,
        )
        if env.is_main and step < cfg.profile_at_step:
            profiler = stack.enter_context(build_profiler(run_dir, device, cfg.profile_at_step - step))
        else:
            profiler = None

        # Training loop
        while epoch < cfg.num_epochs:
            sampler.set_epoch(epoch, start=batch_index)  # Mid-epoch resume: skip the batches already seen
            desc = f"Epoch {epoch + 1}/{cfg.num_epochs}"
            with tqdm(total=len(sampler), initial=batch_index, desc=desc, disable=not env.is_main) as pbar:
                for batch in loader:
                    with autocast(device, dtype):
                        preds, latent = ddp_model(*to_device(batch, device))
                    losses, accuracies = criterion(preds.float(), latent.float(), generator)
                    scaler.scale(losses.sum()).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = get_total_norm([p.grad for p in model.parameters() if p.grad is not None])
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    batch_index += 1
                    if profiler is not None:
                        profiler.step()
                    losses, accuracies = losses.detach(), accuracies.detach()
                    if scaler.is_enabled():
                        finite = grad_norm.isfinite()
                        meters["grad_norm"].update(torch.where(finite, grad_norm, 0.0), n=finite)
                    else:
                        meters["grad_norm"].update(grad_norm)
                    meters.update(
                        loss=losses.mean(),
                        acc=accuracies.mean(),
                        **{f"loss_{k}": losses[k] for k in range(cfg.model.num_predictions)},
                        **{f"acc_{k}": accuracies[k] for k in range(cfg.model.num_predictions)},
                    )
                    pbar.update()
                    if step % cfg.log_interval_steps == 0:
                        infos = {"step": step, "epoch": epoch, "lr": scheduler.get_last_lr()[0]} | meters.pop()
                        if env.is_main:
                            infos["params_norm"] = get_total_norm(model.parameters()).item()
                            if scaler.is_enabled():
                                infos["grad_scale"] = scaler.get_scale()
                            write_jsonl(train_log, infos)
                            pbar.set_postfix(loss=infos["loss"], acc=infos["acc"])
                    if step % cfg.save_interval_steps == 0:
                        save_checkpoint(mid_epoch=True)
            epoch, batch_index = epoch + 1, 0
            scheduler.step()
            if epoch % cfg.val_interval_epochs == 0 or epoch == cfg.num_epochs:
                val_metrics = evaluation(model, criterion, val_loader, device, cfg.seed + env.rank, dtype)
                if env.is_main:
                    val_infos = {"step": step, "epoch": epoch} | val_metrics
                    write_jsonl(val_log, val_infos)
                    tqdm.write(f"Epoch {epoch}: val loss {val_infos['loss']:.4f}, val acc {val_infos['acc']:.4f}")
            if env.is_main:
                save_atomic(model.state_dict(), run_dir / f"epoch_{epoch}.pt")
            save_checkpoint(mid_epoch=False)
