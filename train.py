import os
import json
import argparse
from datetime import timedelta

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.amp import autocast
from tqdm import tqdm
import wandb

from dataset import get_dataloaders
from resnet50 import ResNet50
from resnet18 import ResnetClassifier as ResNet18


def build_model(cfg, device):
    model_type = cfg.get("model_type", "resnet50")
    num_classes = cfg["num_classes"]
    if model_type == "resnet18":
        model = ResNet18(
            input_dim=1,
            res_dims=[64, 128, 256, 512],
            res_kernel=[3, 3, 3, 3],
            res_stride=[1, 2, 2, 2],
            num_blocks=[2, 2, 2, 2],
            first_kernel_size=7,
            first_stride=2,
            first_pool_kernel_size=3,
            first_pool_stride=2,
            num_classes=num_classes,
            block_type="basic",
        )
    else:
        model = ResNet50(in_channels=1, classes=num_classes)
    return model.to(device)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",       required=True, help="Sweep config JSON path")
    p.add_argument("--sweep_id",     required=True, help="W&B sweep ID")
    p.add_argument("--num_sweeps",   type=int, default=5)
    p.add_argument("--distributed",  action="store_true")
    return p.parse_args()


def setup_ddp(local_rank: int) -> torch.device:
    # 2-hour timeout: rank-0 wandb.init() and model uploads can be slow between runs
    dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
    torch.cuda.set_device(local_rank)
    return torch.device(f"cuda:{local_rank}")


def evaluate(model, loader, criterion, device, use_amp, distributed):
    """
    Run evaluation on ALL ranks (loader already shards via DistributedSampler).
    All-reduce aggregates results; the all_reduce itself acts as a barrier.
    Returns (avg_loss, top1_acc, top3_acc, top5_acc) as global percentages.
    """
    model.eval()
    loss_sum = top1 = top3 = top5 = total = 0.0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs  = inputs.unsqueeze(1).to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with autocast("cuda", enabled=use_amp):
                outputs = model(inputs)
                loss    = criterion(outputs, targets)

            bs        = targets.size(0)
            loss_sum += loss.item() * bs
            total    += bs

            # Single topk(5) call covers top-1, top-3, top-5
            _, pred = outputs.topk(5, dim=1)           # (N, 5)
            t       = targets.view(-1, 1)              # (N, 1)
            top5 += pred.eq(t.expand_as(pred)).any(dim=1).float().sum().item()
            top3 += pred[:, :3].eq(t.expand(-1, 3)).any(dim=1).float().sum().item()
            top1 += pred[:, :1].eq(t).float().sum().item()

    if distributed:
        stats = torch.tensor([loss_sum, top1, top3, top5, total], device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        loss_sum, top1, top3, top5, total = stats.tolist()

    n = max(total, 1)
    return loss_sum / n, 100.0 * top1 / n, 100.0 * top3 / n, 100.0 * top5 / n


def train_one_sweep(base_config, device, local_rank, distributed, world_size) -> bool:
    """
    Run one sweep configuration.
    Returns False when rank 0 sends the __stop__ sentinel (sweep finished).
    """
    global_rank = dist.get_rank() if distributed else 0

    # ── Config broadcast ──────────────────────────────────────────────────────
    # Rank 0 inits wandb (sweep agent fills wandb.config), then broadcasts.
    # Non-zero ranks wait; the gap is covered by the 2-hour NCCL timeout.
    if global_rank == 0:
        wandb.init(
            project="final-cnn-results",
            entity="egfriedm-carnegie-mellon-university",
            config=base_config,
        )
        cfg = dict(wandb.config)
        cfg["__stop__"] = False
    else:
        cfg = None

    if distributed:
        cfg_list = [cfg]
        dist.broadcast_object_list(cfg_list, src=0)
        cfg = cfg_list[0]

    if cfg.get("__stop__", False):
        return False

    if global_rank == 0:
        print(f"[{wandb.run.id}] lr={cfg['learning_rate']:.5f}  bs={cfg['batch_size']}")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader, _, _ = get_dataloaders(
        h5_file         = cfg["data_path"],
        batch_size      = cfg["batch_size"],
        world_size      = world_size,
        rank            = global_rank,
        num_classes     = cfg["num_classes"],
        num_workers     = cfg["num_workers"],
        prefetch_factor = cfg["prefetch_factor"],
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(cfg, device)
    if distributed and world_size > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    if cfg.get("model_type", "resnet50") == "resnet50":
        model = torch.compile(model)

    # ── Optimizer / AMP ───────────────────────────────────────────────────────
    optimizer = optim.Adam(model.parameters(),
                           lr=cfg["learning_rate"],
                           weight_decay=cfg["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    use_amp   = cfg.get("num_precision", 32) == 16
    scaler    = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ── Checkpoint resume ─────────────────────────────────────────────────────
    start_epoch = 0
    ckpt_path   = None
    if global_rank == 0:
        ckpt_dir  = cfg.get("model_path", "./models/")
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f"ckpt_{wandb.run.id}.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            raw  = model.module if isinstance(model, DDP) else model
            raw.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scaler.load_state_dict(ckpt["scaler"])
            start_epoch = ckpt["epoch"]
            print(f"Resumed from epoch {start_epoch}")

    if distributed:
        buf = [start_epoch, ckpt_path]
        dist.broadcast_object_list(buf, src=0)
        start_epoch, ckpt_path = buf

    # ── Training loop ─────────────────────────────────────────────────────────
    early_exit_threshold    = 5.0   # % val top-1
    early_exit_epoch_window = 3
    low_val_acc_epochs      = 0

    for epoch in range(start_epoch, cfg["num_epochs"]):

        # Train ────────────────────────────────────────────────────────────────
        model.train()
        if world_size > 1:
            train_loader.sampler.set_epoch(epoch)

        running_loss  = 0.0
        train_correct = 0
        train_total   = 0

        for inputs, targets in tqdm(train_loader,
                                    desc=f"Epoch {epoch+1}/{cfg['num_epochs']}",
                                    disable=(global_rank != 0)):
            inputs  = inputs.unsqueeze(1).to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=use_amp):
                outputs = model(inputs)
                loss    = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss  += loss.item()
            _, predicted   = torch.max(outputs, 1)
            train_total   += targets.size(0)
            train_correct += (predicted == targets).sum().item()

        avg_train_loss = running_loss / len(train_loader)
        train_acc      = 100.0 * train_correct / train_total

        # Validate — all ranks participate; all_reduce is the epoch barrier ───
        avg_val_loss, val_top1, _, _ = evaluate(
            model, val_loader, criterion, device, use_amp, distributed,
        )

        # Log / checkpoint / early-exit on rank 0 ────────────────────────────
        should_exit = False
        if global_rank == 0:
            print(f"Epoch {epoch+1:3d}/{cfg['num_epochs']} | "
                  f"Train {avg_train_loss:.4f}/{train_acc:.1f}% | "
                  f"Val   {avg_val_loss:.4f}/{val_top1:.1f}%")

            wandb.log({
                "epoch":          epoch + 1,
                "train_loss":     avg_train_loss,
                "train_accuracy": train_acc,
                "val_loss":       avg_val_loss,
                "val_accuracy":   val_top1,
            })

            raw = model.module if isinstance(model, DDP) else model
            torch.save({
                "epoch":     epoch + 1,
                "model":     raw.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler":    scaler.state_dict(),
            }, ckpt_path)

            low_val_acc_epochs = (low_val_acc_epochs + 1) if val_top1 < early_exit_threshold else 0
            if low_val_acc_epochs >= early_exit_epoch_window:
                print(f"[Early Exit] val_top1 < {early_exit_threshold}% "
                      f"for {early_exit_epoch_window} consecutive epochs.")
                wandb.finish(exit_code=0)
                should_exit = True

        # Broadcast early-exit; all_reduce above already synced all ranks ────
        if distributed:
            flag = torch.tensor([int(should_exit)], device=device)
            dist.broadcast(flag, src=0)
            should_exit = bool(flag.item())

        if should_exit:
            return True

    # ── Test evaluation — all ranks participate ───────────────────────────────
    avg_test_loss, top1, top3, top5 = evaluate(
        model, test_loader, criterion, device, use_amp, distributed,
    )

    if global_rank == 0:
        ckpt_dir   = cfg.get("model_path", "./models/")
        model_path = os.path.join(ckpt_dir, f"xrd_model_{wandb.run.id}.pth")
        raw = model.module if isinstance(model, DDP) else model
        torch.save(raw.state_dict(), model_path)
        wandb.save(model_path)

        print(f"Test | Loss {avg_test_loss:.4f} | "
              f"Top-1 {top1:.2f}% | Top-3 {top3:.2f}% | Top-5 {top5:.2f}%")
        wandb.log({
            "test_loss":          avg_test_loss,
            "test_accuracy_top1": top1,
            "test_accuracy_top3": top3,
            "test_accuracy_top5": top5,
        })
        wandb.finish()

    return True


def run_sweep(sweep_id, base_config, device, num_sweeps, local_rank, distributed, world_size):
    global_rank = dist.get_rank() if distributed else 0

    if global_rank == 0:
        wandb.agent(
            sweep_id,
            function=lambda: train_one_sweep(
                base_config, device, local_rank, distributed, world_size
            ),
            count=num_sweeps,
            entity="egfriedm-carnegie-mellon-university",
            project="final-cnn-results",
        )
        if distributed:
            dist.broadcast_object_list([{"__stop__": True}], src=0)
    else:
        while True:
            if not train_one_sweep(base_config, device, local_rank, distributed, world_size):
                break


def main():
    args = parse_args()
    with open(args.config) as f:
        base_config = json.load(f)

    # Use scratch-staged dataset if the submit script copied it over
    scratch_data = os.environ.get("SCRATCH_DATA_PATH")
    if scratch_data:
        base_config["parameters"]["data_path"]["value"] = scratch_data

    torch.backends.cudnn.benchmark = True
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if args.distributed:
        device     = setup_ddp(local_rank)
        world_size = dist.get_world_size()
    else:
        device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        world_size = 1

    run_sweep(args.sweep_id, base_config, device, args.num_sweeps,
              local_rank, args.distributed, world_size)

    if args.distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
