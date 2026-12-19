"""Train TCNv4Pro on the memmap-indexed daily datasets.

All days but the last are used for training; the last day is used for validation
and checkpoint selection, so it is not an independent test set.

Warm-up plus cosine learning rate, weight EMA, optional SWA, mixed precision,
gradient clipping. The loss is a weighted sum of three smooth-L1 terms: the
regression target, the -1/0/+1 class label (the model's class head is scalar) and
the auxiliary flow label. Validation metrics: Pearson and Spearman IC of the
regression head and classification accuracy. Checkpoints are kept for the best
IC and the best validation loss.

Usage:
    python -m cryptolab.microstructure.train_tcn --dataset_root datasets_tcn
"""

import argparse
import glob
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    from scipy.stats import spearmanr

    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

from cryptolab.microstructure.tcn import TCNv4Pro


@dataclass
class Config:
    dataset_root: str = "datasets_tcn"
    dataset_pattern: str = "dataset_BTCUSDT_*_full_features_compact_v7"
    out_dir: str = "results_train_tcn_pro"

    batch_size: int = 1024
    num_epochs: int = 6
    lr: float = 5e-4
    weight_decay: float = 5e-5
    max_grad_norm: float = 0.5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = True

    w_reg: float = 1.0
    w_cls: float = 0.75
    w_aux: float = 0.25

    # Scheduler / Warmup
    warmup_steps: int = 1000
    total_steps_estimate: int = 200_000  # schedule length when the exact step count is unknown

    # EMA
    use_ema: bool = True
    ema_decay: float = 0.9999
    ema_start_epoch: int = 0

    # SWA
    use_swa: bool = False
    swa_start_epoch: int = 4
    swa_lr: float = 1e-4

    # SWA BatchNorm update
    swa_update_bn: bool = True

    # SWA final model name
    swa_save_name: str = "model_swa.pt"

    seed: int = 1234
    num_workers: int = 0

    # debug limits
    max_train_samples: int | None = None
    max_val_samples: int | None = None

    # Model hyperparams (default)
    hidden: int = 96
    layers: int = 8
    kernel: int = 4
    dropout: float = 0.10
    proj_dropout: float = 0.05
    mixer_dropout: float = 0.05
    attn_heads: int = 4
    use_se: bool = True


cfg = Config()


# Utilities
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def set_seed(seed=1234):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pearson_corr(a: np.ndarray, b: np.ndarray):
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman_corr(a: np.ndarray, b: np.ndarray):
    if a.size == 0 or b.size == 0:
        return 0.0
    if _HAS_SCIPY:
        r, _ = spearmanr(a, b)
        if np.isnan(r):
            return 0.0
        return float(r)
    # fallback simple rank-correlation
    ar = a.argsort().argsort().astype(np.float64)
    br = b.argsort().argsort().astype(np.float64)
    return pearson_corr(ar, br)


# Data: memmap-indexed daily datasets
class DayMemmap:
    def __init__(self, day_dir: str, load_to_ram=False):  # <--- Nuevo flag
        self.day_dir = day_dir
        with open(os.path.join(day_dir, "meta.json")) as f:
            self.meta = json.load(f)

        self.n_seq = int(self.meta["n_seq"])
        self.seq_len = int(self.meta["seq_len"])
        self.feat_dim = int(self.meta["feat_dim"])

        # open as memmaps
        X_mmap = np.memmap(
            os.path.join(day_dir, self.meta["X_path"]),
            dtype=np.float32,
            mode="r",
            shape=(int(self.meta["n_flat"]), self.feat_dim),
        )

        indices_mmap = np.memmap(
            os.path.join(day_dir, self.meta["indices_path"]),
            dtype=np.int32,
            mode="r",
            shape=(self.n_seq,),
        )

        t_paths = self.meta["targets"]
        y_reg_mmap = np.memmap(
            os.path.join(day_dir, t_paths["reg_multi_norm"]),
            dtype=np.float32,
            mode="r",
            shape=(int(self.meta["n_flat"]),),
        )
        y_cls_mmap = np.memmap(
            os.path.join(day_dir, t_paths["cls_vol075"]),
            dtype=np.float32,
            mode="r",
            shape=(int(self.meta["n_flat"]),),
        )
        y_aux_mmap = np.memmap(
            os.path.join(day_dir, t_paths["aux_flow"]),
            dtype=np.float32,
            mode="r",
            shape=(int(self.meta["n_flat"]),),
        )

        # optionally copy into RAM
        if load_to_ram:
            self.X_flat = np.array(X_mmap)
            self.indices = np.array(indices_mmap)
            self.y_reg_flat = np.array(y_reg_mmap)
            self.y_cls_flat = np.array(y_cls_mmap)
            self.y_aux_flat = np.array(y_aux_mmap)
            print(f"Loaded {day_dir} into RAM.")
        else:
            self.X_flat = X_mmap
            self.indices = indices_mmap
            self.y_reg_flat = y_reg_mmap
            self.y_cls_flat = y_cls_mmap
            self.y_aux_flat = y_aux_mmap

    def __len__(self):
        return self.n_seq

    def get(self, idx: int):
        start = int(self.indices[idx])
        end = start + self.seq_len
        X_window = self.X_flat[start:end]
        target_idx = end - 1
        return (
            X_window,
            float(self.y_reg_flat[target_idx]),
            float(self.y_cls_flat[target_idx]),
            float(self.y_aux_flat[target_idx]),
        )


class MultiDayDataset(Dataset):
    def __init__(self, day_dirs, max_samples=None, shuffle=True, step=10):
        self.days = [DayMemmap(d, load_to_ram=True) for d in day_dirs]
        feat_dims = {d.feat_dim for d in self.days}
        seq_lens = {d.seq_len for d in self.days}
        if len(feat_dims) != 1:
            raise RuntimeError(f"feat_dim mismatch across days: {feat_dims}")
        if len(seq_lens) != 1:
            raise RuntimeError(f"seq_len mismatch across days: {seq_lens}")
        self.feat_dim = list(feat_dims)[0]
        self.seq_len = list(seq_lens)[0]

        self.cum_lens = []
        total = 0
        for d in self.days:
            total += len(d)
            self.cum_lens.append(total)
        self.total = total

        self.indices = np.arange(0, self.total, step)
        if shuffle:
            np.random.shuffle(self.indices)
        if max_samples is not None and max_samples < len(self.indices):
            self.indices = self.indices[:max_samples]

    def __len__(self):
        return len(self.indices)

    def _locate(self, idx):
        g = int(self.indices[idx])
        day_idx = np.searchsorted(self.cum_lens, g, side="right")
        prev = 0 if day_idx == 0 else self.cum_lens[day_idx - 1]
        local_idx = g - prev
        return day_idx, local_idx

    def __getitem__(self, idx):
        day_idx, local_idx = self._locate(idx)
        X, y_reg, y_cls, y_aux = self.days[day_idx].get(local_idx)
        X = torch.tensor(X, dtype=torch.float32)  # (T, F)
        y_reg = torch.tensor(y_reg, dtype=torch.float32)
        y_cls = torch.tensor(y_cls, dtype=torch.float32)
        y_aux = torch.tensor(y_aux, dtype=torch.float32)
        return X, y_reg, y_cls, y_aux


def make_loader(dataset: Dataset, config: Config, shuffle: bool) -> DataLoader:
    """DataLoader whose worker options are valid for any ``num_workers``.

    ``persistent_workers`` and ``prefetch_factor`` are only accepted by PyTorch when
    ``num_workers > 0``; pinning memory only helps when the model runs on CUDA.
    """
    kwargs = dict(
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=str(config.device).startswith("cuda"),
    )
    if config.num_workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(dataset, **kwargs)


# MODEL builder + EMA
def build_model(feat_dim: int, seq_len: int):
    model = TCNv4Pro(
        feat_dim=feat_dim,
        hidden=cfg.hidden,
        layers=cfg.layers,
        kernel=cfg.kernel,
        dropout=cfg.dropout,
        proj_dropout=cfg.proj_dropout,
        seq_len=seq_len,
        mixer_dropout=cfg.mixer_dropout,
        attn_heads=cfg.attn_heads,
        use_se=cfg.use_se,
    )
    return model.to(cfg.device)


class ModelEMA:
    """Simple model EMA utility."""

    def __init__(self, model: nn.Module, decay=0.9999, device=None):
        self.ema = {}
        self.decay = decay
        self.device = device
        # shadow weights as tensors
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.ema[n] = p.detach().clone().to(device) if device else p.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module):
        for n, p in model.named_parameters():
            if p.requires_grad:
                # in-place update
                self.ema[n].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    def state_dict(self):
        # stored as numpy arrays for serialisation
        return {
            k: v.cpu().numpy() if isinstance(v, torch.Tensor) else v for k, v in self.ema.items()
        }

    def load_to(self, model: nn.Module):
        # load the EMA weights into the model for evaluation
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in self.ema:
                    val = self.ema[n]
                    # values may be tensors or numpy arrays
                    if isinstance(val, np.ndarray):
                        val = torch.from_numpy(val)

                    p.copy_(val.to(p.device))


class MultiHeadLoss:
    def __init__(self, w_reg=1.0, w_cls=0.75, w_aux=0.25):
        self.w_reg = w_reg
        self.w_cls = w_cls
        self.w_aux = w_aux
        self.reg_loss = nn.SmoothL1Loss(reduction="mean")
        self.cls_loss = nn.CrossEntropyLoss()
        self.aux_loss = nn.SmoothL1Loss(reduction="mean")

    def __call__(self, reg_pred, cls_pred, aux_pred, y_reg, y_cls, y_aux):
        loss_reg = self.reg_loss(reg_pred.view(-1), y_reg.view(-1))
        # A scalar class head is trained as a regression on the -1/0/+1 label; a
        # (B, 3) head would use cross-entropy on labels shifted to 0/1/2.
        if cls_pred.ndim == 1 or (cls_pred.ndim == 2 and cls_pred.shape[1] == 1):
            loss_cls = F.smooth_l1_loss(cls_pred.view(-1), y_cls.view(-1))
        else:
            y_cls_int = (y_cls.to(torch.int64) + 1).clamp(0, 2)
            loss_cls = self.cls_loss(cls_pred, y_cls_int)

        loss_aux = self.aux_loss(aux_pred.view(-1), y_aux.view(-1))
        loss = self.w_reg * loss_reg + self.w_cls * loss_cls + self.w_aux * loss_aux
        return loss, loss_reg.detach(), loss_cls.detach(), loss_aux.detach()


# Training / Eval loops
def train_one_epoch(
    model, loader, optimizer, scaler, epoch, ema: ModelEMA | None = None, swa_obj=None
):
    model.train()
    losses = 0.0
    reg_l = 0.0
    cls_l = 0.0
    aux_l = 0.0
    n = 0
    criterion = MultiHeadLoss(cfg.w_reg, cfg.w_cls, cfg.w_aux)

    pbar = tqdm(enumerate(loader), total=len(loader), desc=f"Epoch {epoch} train", ncols=120)
    for i, (X, y_reg, y_cls, y_aux) in pbar:
        X = X.to(cfg.device)  # (B, T, F)
        y_reg = y_reg.to(cfg.device)
        y_cls = y_cls.to(cfg.device)
        y_aux = y_aux.to(cfg.device)

        optimizer.zero_grad(set_to_none=True)
        if cfg.use_amp:
            with torch.cuda.amp.autocast(enabled=True):
                reg_pred, cls_pred, aux_pred = model(X)
                loss, l_reg, l_cls, l_aux = criterion(
                    reg_pred, cls_pred, aux_pred, y_reg, y_cls, y_aux
                )
            scaler.scale(loss).backward()
            if cfg.max_grad_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            reg_pred, cls_pred, aux_pred = model(X)
            loss, l_reg, l_cls, l_aux = criterion(reg_pred, cls_pred, aux_pred, y_reg, y_cls, y_aux)
            loss.backward()
            if cfg.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

        # EMA update
        if ema is not None:
            ema.update(model)

        losses += float(loss.item())
        reg_l += float(l_reg.item())
        cls_l += float(l_cls.item())
        aux_l += float(l_aux.item())
        n += 1

        if (i + 1) % 200 == 0:
            pbar.set_postfix(loss=losses / n, reg=reg_l / n, cls=cls_l / n, aux=aux_l / n)

    return {
        "loss": losses / max(1, n),
        "reg": reg_l / max(1, n),
        "cls": cls_l / max(1, n),
        "aux": aux_l / max(1, n),
    }


@torch.no_grad()
def eval_one_epoch(model, loader, epoch, split="Val"):
    model.eval()
    losses = 0.0
    reg_l = 0.0
    cls_l = 0.0
    aux_l = 0.0
    n = 0

    reg_true = []
    reg_pred_all = []
    cls_true = []
    cls_pred_all = []

    criterion = MultiHeadLoss(cfg.w_reg, cfg.w_cls, cfg.w_aux)

    pbar = tqdm(enumerate(loader), total=len(loader), desc=f"Epoch {epoch} {split}", ncols=120)
    for _, (X, y_reg, y_cls, y_aux) in pbar:
        X = X.to(cfg.device)
        y_reg = y_reg.to(cfg.device)
        y_cls = y_cls.to(cfg.device)
        y_aux = y_aux.to(cfg.device)

        reg_pred, cls_pred, aux_pred = model(X)
        loss, l_reg, l_cls, l_aux = criterion(reg_pred, cls_pred, aux_pred, y_reg, y_cls, y_aux)

        losses += float(loss.item())
        reg_l += float(l_reg.item())
        cls_l += float(l_cls.item())
        aux_l += float(l_aux.item())
        n += 1

        reg_true.append(y_reg.cpu().numpy())
        # flatten predicted to 1D
        reg_pred_all.append(reg_pred.cpu().numpy().reshape(-1))
        cls_true.append(y_cls.cpu().numpy().reshape(-1))
        # For cls_pred: if logits 2D, take argmax as predicted class; if scalar, use value directly
        if cls_pred.ndim == 2 and cls_pred.shape[1] > 1:
            cls_pred_all.append(torch.argmax(cls_pred, dim=1).cpu().numpy())
        else:
            cls_pred_all.append(cls_pred.cpu().numpy().reshape(-1))

    if n == 0:
        return {}

    reg_true = np.concatenate(reg_true)
    reg_pred_all = np.concatenate(reg_pred_all)
    cls_true = np.concatenate(cls_true)
    cls_pred_all = np.concatenate(cls_pred_all)

    corr_reg = pearson_corr(reg_true, reg_pred_all)
    spearman = spearman_corr(reg_true, reg_pred_all)

    # classification accuracy (rounding if scalar)
    if cls_pred_all.ndim == 1:
        cls_pred_round = np.round(cls_pred_all).astype(cls_true.dtype)
        cls_acc = float((cls_pred_round == cls_true).mean())
    else:
        cls_acc = float((cls_pred_all == cls_true).mean())

    metrics = {
        "loss": losses / n,
        "reg": reg_l / n,
        "cls": cls_l / n,
        "aux": aux_l / n,
        "corr_reg": corr_reg,
        "spearman": spearman,
        "cls_acc": cls_acc,
    }

    print(
        f"[{split}] Epoch {epoch} loss={metrics['loss']:.4f} reg={metrics['reg']:.4f} "
        f"cls={metrics['cls']:.4f} aux={metrics['aux']:.4f} corr={metrics['corr_reg']:.3f} "
        f"spearman={metrics['spearman']:.3f} cls_acc={metrics['cls_acc']:.3f}"
    )
    return metrics


# LR schedule: warmup + cosine
def get_scheduler(optimizer, warmup_steps, total_steps):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        # cosine decay
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# Main training orchestration
def main_cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, default=cfg.dataset_root)
    parser.add_argument("--pattern", type=str, default=cfg.dataset_pattern)
    parser.add_argument("--out_dir", type=str, default=cfg.out_dir)
    parser.add_argument("--batch_size", type=int, default=cfg.batch_size)
    parser.add_argument("--num_epochs", type=int, default=cfg.num_epochs)
    parser.add_argument("--lr", type=float, default=cfg.lr)
    parser.add_argument("--weight_decay", type=float, default=cfg.weight_decay)
    parser.add_argument("--use_amp", action="store_true", default=cfg.use_amp)
    parser.add_argument("--use_ema", action="store_true", default=cfg.use_ema)
    parser.add_argument("--ema_decay", type=float, default=cfg.ema_decay)
    parser.add_argument("--use_swa", action="store_true", default=cfg.use_swa)
    parser.add_argument("--swa_start", type=int, default=cfg.swa_start_epoch)
    parser.add_argument("--swa_lr", type=float, default=cfg.swa_lr)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=cfg.num_workers)
    args = parser.parse_args()

    cfg.batch_size = args.batch_size
    cfg.num_epochs = args.num_epochs
    cfg.lr = args.lr
    cfg.weight_decay = args.weight_decay
    cfg.use_amp = args.use_amp
    cfg.use_ema = args.use_ema
    cfg.ema_decay = args.ema_decay
    cfg.use_swa = args.use_swa
    cfg.swa_start_epoch = args.swa_start
    cfg.swa_lr = args.swa_lr
    cfg.seed = args.seed
    cfg.max_train_samples = args.max_train_samples
    cfg.max_val_samples = args.max_val_samples
    cfg.num_workers = args.num_workers
    cfg.dataset_root = args.dataset_root
    cfg.dataset_pattern = args.pattern
    cfg.out_dir = args.out_dir

    ensure_dir(cfg.out_dir)
    set_seed(cfg.seed)

    # discover day dirs
    pattern = os.path.join(cfg.dataset_root, cfg.dataset_pattern)
    day_dirs = sorted(glob.glob(pattern))
    if len(day_dirs) < 2:
        raise RuntimeError(f"Need at least 2 day datasets (train+val). Found: {day_dirs}")

    print("Found day datasets:")
    for d in day_dirs:
        print("  ", d)

    train_dirs = day_dirs[:-1]
    val_dirs = [day_dirs[-1]]

    train_dataset = MultiDayDataset(
        train_dirs, max_samples=cfg.max_train_samples, shuffle=True, step=16
    )
    val_dataset = MultiDayDataset(val_dirs, max_samples=cfg.max_val_samples, shuffle=False, step=16)
    # optimizer
    feat_dim = train_dataset.feat_dim
    seq_len = train_dataset.seq_len
    print(f"feat_dim={feat_dim}, seq_len={seq_len}")

    train_loader = make_loader(train_dataset, cfg, shuffle=True)
    val_loader = make_loader(val_dataset, cfg, shuffle=False)

    model = build_model(feat_dim, seq_len)
    model.to(cfg.device)
    try:
        print("Compiling the model with torch.compile...")
        model = torch.compile(model)
    except Exception as e:
        print(f"torch.compile unavailable: {e}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = cfg.total_steps_estimate
    scheduler = get_scheduler(optimizer, warmup_steps=cfg.warmup_steps, total_steps=total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.use_amp)

    # EMA
    ema = ModelEMA(model, decay=cfg.ema_decay, device=cfg.device) if cfg.use_ema else None

    # SWA
    swa_model = None
    swa_enabled = cfg.use_swa
    if swa_enabled:
        from torch.optim.swa_utils import AveragedModel

        swa_model = AveragedModel(model)

    best_val = float("inf")
    best_corr = -999.0
    best_path_loss = os.path.join(cfg.out_dir, "best_by_loss.pt")
    best_path_corr = os.path.join(cfg.out_dir, "best_by_corr.pt")

    for epoch in range(1, cfg.num_epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scaler, epoch, ema=ema, swa_obj=swa_model
        )
        # step scheduler per epoch (LambdaLR expects step() calls)
        scheduler.step()
        val_model_for_eval = model
        if cfg.use_ema and ema is not None:
            # swap the EMA weights in for evaluation and restore them afterwards
            backup = {
                n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad
            }
            ema.load_to(model)  # copy ema weights into model
            val_model_for_eval = model

        val_metrics = eval_one_epoch(val_model_for_eval, val_loader, epoch, split="Val")

        # restore original model weights if we injected ema weights
        if cfg.use_ema and ema is not None:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if p.requires_grad:
                        p.copy_(backup[n].to(p.device))

        # SWA handling: start averaging after swa_start_epoch
        if swa_enabled and epoch >= cfg.swa_start_epoch:
            print("Updating SWA model parameters.")
            swa_model.update_parameters(model)

        # save best by loss
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "epoch": epoch,
                    "val_loss": best_val,
                    "feat_dim": feat_dim,
                    "seq_len": seq_len,
                },
                best_path_loss,
            )
            print(f"Saved best_by_loss -> {best_path_loss} (val_loss={best_val:.4f})")

        # save best by correlation (IC)
        if val_metrics["corr_reg"] > best_corr:
            best_corr = val_metrics["corr_reg"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "epoch": epoch,
                    "corr_reg": best_corr,
                    "feat_dim": feat_dim,
                    "seq_len": seq_len,
                },
                best_path_corr,
            )
            print(f"Saved best_by_corr -> {best_path_corr} (corr={best_corr:.4f})")

        print(
            f"Epoch {epoch} time={(time.time() - t0):.1f}s train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} corr={val_metrics['corr_reg']:.3f}"
        )

    # After all epochs: finalize SWA
    if swa_enabled and swa_model is not None:
        print("Finalizing SWA: updating BN and saving SWA model.")
        if cfg.swa_update_bn:
            from torch.optim.swa_utils import update_bn

            # update batch norm stats on train_loader
            update_bn(train_loader, swa_model, device=cfg.device)
        swa_path = os.path.join(cfg.out_dir, cfg.swa_save_name)
        torch.save(
            {
                "model_state": swa_model.state_dict(),
                "feat_dim": feat_dim,
                "seq_len": seq_len,
            },
            swa_path,
        )
        print(f"SWA model saved to: {swa_path}")

    print("Training finished.")
    print("Best val loss saved to:", best_path_loss)
    print("Best corr saved to:", best_path_corr)


if __name__ == "__main__":
    main_cli()
