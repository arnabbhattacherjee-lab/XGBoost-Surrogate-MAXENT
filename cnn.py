#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CNN Hurdle V16 — GroupNorm + LR warmup to fix BatchNorm eval-mode oscillation
==============================================================================

Root-cause analysis: V15 val_loss oscillation
----------------------------------------------

V15 ran on the HPC and showed wild epoch-to-epoch oscillation in val_loss even
though the val set is fixed (200k, seed=SEED+999):

  alphaglobin_H1 val_loss: 0.59 → 9.16 → 18.6 → 16.4 → 7.0 → ...
  cbx8_H1        val_loss: 2.23 → 10.2 → 1.16 → 7.76 → 4.46 → ...

The train_loss decreases smoothly (1.58 → 0.61 → 0.54...).  A 15–30× jump in
val_loss between consecutive epochs on a FIXED val set is impossible if only
model weights change by a normal gradient step.

Root cause: BatchNorm eval-mode running statistics mismatch
-----------------------------------------------------------
PyTorch BatchNorm2d maintains running_mean and running_var computed from
mini-batches during model.train().  These running stats are the AVERAGE over
all 11 training loci (in model.eval(), they replace the per-batch statistics).

In LOOCV, the val locus has different contact statistics from the 11 training
loci.  When model.eval() is called for validation, BN normalises val patches
using training-locus running stats → wrong feature scales → garbage predictions.

The oscillation arises because running stats are still converging in early
epochs (momentum=0.1 means ~10% update per batch; after 322 batches/epoch they
are well-estimated but not perfectly stable).  The val locus periodically
"aligns" with the converging running stats (low val_loss) or diverges from them
(high val_loss), producing the observed epoch-to-epoch swings.

V15 cbx8_H1 final result: Pearson=0.18, MAE=570 — early stopping fired during
a bad oscillation at epoch 16.

V16 fix: GroupNorm everywhere
------------------------------
GroupNorm normalises within each SAMPLE independently:
  GN: x_norm = (x - mean(x over C/G channels)) / std(x over C/G channels)

Key properties:
  • No running statistics — model.train() and model.eval() are IDENTICAL
  • Deterministic per sample (no batch dependency)
  • Immune to distribution shift between training and val loci
  • PyTorch autocast promotes GN to float32 regardless of float16 context

GroupNorm(num_groups=8, num_channels=C) requires C divisible by 8.
Our channels (64, 128, 256) are all divisible by 8. ✓

V16 also adds LR warmup (5 epochs, 1e-4 → 2e-3) to smooth early training when
GN statistics are initially computed from very few gradient steps.

Full change list vs V15:
  1. ResBlock: nn.BatchNorm2d(C) → nn.GroupNorm(GN_GROUPS, C) everywhere
  2. Scheduler: CosineAnnealingLR → LinearLR(5 ep warmup) + CosineAnnealingLR
  3. Config: WARMUP_EPOCHS=5, GN_GROUPS=8

All V15 features retained:
  • Raw-λ val metric: 0.35·Pearson + 0.25·Spearman + 0.40·max(R²,-1)
  • signed_log1p regression target + SmoothL1Loss(beta=0.2)
  • 200k fixed val set (seed=SEED+999)
  • 120k fixed train samples per locus
  • 9-channel input: 3 log1p contact scales + 6 broadcast scalars
  • PATIENCE=15, EPOCHS=40, PRED_CLIP_INFER=7.0
  • Proper TTA: swap marg_i↔marg_j + negate marg_diff

Folder structure expected:
  ./alphaglobin_H1/row_col_norm_map
  ./alphaglobin_H1/lamda_0100.txt
  ...
"""

import os
import gc
import time
import random
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score, mean_absolute_error

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ============================================================
# 0. Global configuration
# ============================================================
SEED                         = 42
SIZE                         = 1001
WINDOW_SIZE                  = 11

TRAIN_BATCH_SIZE             = 4096
INFER_BATCH_SIZE             = 8192
MAX_TRAIN_SAMPLES_PER_LOCUS  = 120_000
MAX_VAL_SAMPLES              = 200_000   # 40% of 501k — unmemorizable, stable

EPOCHS                       = 40
WARMUP_EPOCHS                = 5         # V16: linear LR warmup for stability
EMA_ALPHA                    = 0.3
PATIENCE                     = 15
LR                           = 2e-3
LR_WARMUP_START              = 1e-4      # initial LR during warmup
WEIGHT_DECAY                 = 1e-4
REG_WEIGHT                   = 1.0

PRED_CLIP_INFER              = 7.0       # signed_log1p(500)≈6.21 < 7
CLS_THRESHOLD                = 0.5
ENABLE_TTA                   = True

NUM_WORKERS                  = 8
MAX_SCALE                    = 4         # 3 scales: 1x, 2x, 4x
GN_GROUPS                    = 8         # V16: GroupNorm groups (64/8=8, 128/8=16, 256/8=32)

# Val selection metric weights  (raw lambda space)
W_PEARSON                    = 0.35
W_SPEARMAN                   = 0.25
W_R2                         = 0.40     # detects scale errors invisible to Pearson/Spearman
R2_CLIP_LOW                  = -1.0     # clip floor for R² in val_comb to avoid EMA collapse

# ============================================================
# 1. Reproducibility
# ============================================================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. CUDA setup
# ============================================================
def get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device not found.")
    return torch.device("cuda")


DEVICE = get_device()
set_seed(SEED)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32       = True
torch.backends.cudnn.benchmark        = True

print(f"Using device: {DEVICE}")
print(f"CUDA device name: {torch.cuda.get_device_name(0)}")

# ============================================================
# 3. I/O
# ============================================================
# ============================================================
# 3. I/O
# ============================================================
def read_contact_matrix(filename: str, size: int = SIZE) -> np.ndarray:
    """3-column (row, col, value) sparse text → symmetric float32 matrix."""
    matrix = np.zeros((size, size), dtype=np.float32)
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Missing contact map: {filename}")

    with open(filename, "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                r, c, val = int(parts[0]), int(parts[1]), float(parts[2])
                if 0 <= r < size and 0 <= c < size:
                    matrix[r, c] = val
                    matrix[c, r] = val
            except ValueError:
                continue

    np.nan_to_num(matrix, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(matrix, 0.0, None, out=matrix)
    return matrix


def read_lambda_matrix(filename: str, size: int = SIZE) -> np.ndarray:
    """3-column (row, col, value) sparse text → symmetric float32 lambda matrix."""
    matrix = np.zeros((size, size), dtype=np.float32)
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Missing lambda file: {filename}")

    with open(filename, "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                r, c, val = int(parts[0]), int(parts[1]), float(parts[2])
                if 0 <= r < size and 0 <= c < size:
                    matrix[r, c] = val
                    matrix[c, r] = val
            except ValueError:
                continue

    np.nan_to_num(matrix, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return matrix


def zero_diag(mat: np.ndarray) -> np.ndarray:
    mat = mat.copy()
    np.fill_diagonal(mat, 0.0)
    return mat
# ============================================================
# 4. Metrics
# ============================================================
def calculate_adj_r2(r2: float, n: int, p: int) -> float:
    if n <= p + 1:
        return float("nan")
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_features: int) -> Dict[str, float]:
    y_true = np.nan_to_num(y_true, nan=0.0, posinf=0.0, neginf=0.0)
    y_pred = np.nan_to_num(y_pred, nan=0.0, posinf=0.0, neginf=0.0)
    r2     = r2_score(y_true, y_pred)
    adj_r2 = calculate_adj_r2(r2, len(y_true), n_features)
    mae    = mean_absolute_error(y_true, y_pred)
    try:
        pear, _ = pearsonr(y_true, y_pred)
    except Exception:
        pear = float("nan")
    try:
        spear, _ = spearmanr(y_true, y_pred)
    except Exception:
        spear = float("nan")
    return {
        "R2":       float(r2),
        "Adj_R2":   float(adj_r2),
        "Pearson":  float(pear),
        "Spearman": float(spear),
        "MAE":      float(mae),
    }

# ============================================================
# 5. Signed-log1p / signed-expm1
# ============================================================
def signed_log1p_scalar(x: float) -> float:
    return float(np.sign(x) * np.log1p(abs(x)))


def signed_expm1(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.expm1(np.abs(x))


def signed_expm1_np(x: np.ndarray) -> np.ndarray:
    """Safe numpy signed-expm1 with NaN guard."""
    out = np.sign(x) * np.expm1(np.abs(x))
    np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return out

# ============================================================
# 6. Dataset  (identical channel layout to V12-V14)
# ============================================================
class PatchDatasetV16(Dataset):
    """
    9-channel dataset.

    Spatial channels (conv backbone, in_ch=3):
      ch0: scale-1 log1p contact patch  (11×11)
      ch1: scale-2 log1p contact patch  (22→11, avg-pool)
      ch2: scale-3 log1p contact patch  (44→11, avg-pool)

    Scalar channels (broadcast, extracted as x[:,k,0,0]):
      ch3: norm_dist     = |r-c| / (size-1)
      ch4: log_dist      = log1p(|r-c|) / log1p(size-1)
      ch5: marg_i_znorm  fold-aware z-norm of log1p(row_sum_r)
      ch6: marg_j_znorm  fold-aware z-norm of log1p(row_sum_c)
      ch7: log_marg_sum  z-norm of log1p(row_sum_r + row_sum_c)
      ch8: marg_diff     = marg_i_znorm - marg_j_znorm

    Regression target: signed_log1p(λ)
    """

    def __init__(
        self,
        contact_mats:  List[np.ndarray],
        lambda_mats:   List[np.ndarray],
        window_size:   int   = WINDOW_SIZE,
        max_samples_per_locus: Optional[int] = None,
        marg_mean:     float = 0.0,
        marg_std:      float = 1.0,
        marg_sum_mean: float = 0.0,
        marg_sum_std:  float = 1.0,
        seed:          int   = SEED,
    ):
        assert len(contact_mats) == len(lambda_mats)
        assert window_size % 2 == 1

        self.contact_mats          = contact_mats
        self.lambda_mats           = lambda_mats
        self.window_size           = window_size
        self.half                  = window_size // 2
        self.size                  = contact_mats[0].shape[0]
        self.marg_std              = max(marg_std, 1e-8)
        self.marg_sum_std          = max(marg_sum_std, 1e-8)
        self.marg_mean             = marg_mean
        self.marg_sum_mean         = marg_sum_mean
        self._log1p_size           = float(np.log1p(max(self.size - 1, 1)))
        self._total_pairs          = (self.size * (self.size + 1)) // 2

        self.max_pad = MAX_SCALE * (self.half + 1)   # 24
        self.padded_contacts = [
            np.pad(m, self.max_pad, mode="reflect").astype(np.float32)
            for m in self.contact_mats
        ]

        self.row_marginals_znorm: List[np.ndarray] = []
        self.raw_log_margs:       List[np.ndarray] = []
        for m in self.contact_mats:
            raw = np.log1p(m.sum(axis=1)).astype(np.float32)
            self.raw_log_margs.append(raw)
            self.row_marginals_znorm.append(
                ((raw - marg_mean) / self.marg_std).astype(np.float32)
            )

        self.max_samples_per_locus = max_samples_per_locus
        self.samples: List[Tuple[int, int, int]] = []
        self._build_samples(seed=seed)

    def _build_samples(self, seed: int) -> None:
        rng = random.Random(seed)
        self.samples = []
        for midx in range(len(self.contact_mats)):
            max_s = self.max_samples_per_locus
            if max_s is None or max_s >= self._total_pairs:
                coords = [(r, c)
                          for r in range(self.size)
                          for c in range(r, self.size)]
            else:
                seen:   set  = set()
                coords: list = []
                while len(coords) < max_s:
                    r = rng.randint(0, self.size - 1)
                    c = rng.randint(r, self.size - 1)
                    if (r, c) not in seen:
                        seen.add((r, c))
                        coords.append((r, c))
            self.samples.extend((midx, r, c) for (r, c) in coords)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        midx, r, c = self.samples[idx]
        padded = self.padded_contacts[midx]
        lam    = float(self.lambda_mats[midx][r, c])

        ws        = self.window_size
        offset_s1 = self.max_pad - self.half
        offset_s2 = self.max_pad - self.half * 2
        offset_s3 = self.max_pad - self.half * 4

        contact_s1 = np.log1p(
            padded[r + offset_s1 : r + offset_s1 + ws,
                   c + offset_s1 : c + offset_s1 + ws]
        )
        raw_s2 = padded[r + offset_s2 : r + offset_s2 + 2 * ws,
                        c + offset_s2 : c + offset_s2 + 2 * ws]
        contact_s2 = np.log1p(raw_s2.reshape(ws, 2, ws, 2).mean(axis=(1, 3)))
        raw_s3 = padded[r + offset_s3 : r + offset_s3 + 4 * ws,
                        c + offset_s3 : c + offset_s3 + 4 * ws]
        contact_s3 = np.log1p(raw_s3.reshape(ws, 4, ws, 4).mean(axis=(1, 3)))

        dist      = abs(r - c)
        norm_dist = dist / max(self.size - 1, 1)
        log_dist  = float(np.log1p(dist)) / self._log1p_size
        mi_znorm  = float(self.row_marginals_znorm[midx][r])
        mj_znorm  = float(self.row_marginals_znorm[midx][c])
        raw_mi    = float(self.raw_log_margs[midx][r])
        raw_mj    = float(self.raw_log_margs[midx][c])
        lms_raw   = float(np.log1p(np.expm1(raw_mi) + np.expm1(raw_mj)))
        lms_znorm = (lms_raw - self.marg_sum_mean) / self.marg_sum_std
        marg_diff = mi_znorm - mj_znorm

        x = np.stack([
            contact_s1,
            contact_s2,
            contact_s3,
            np.full((ws, ws), norm_dist,  dtype=np.float32),
            np.full((ws, ws), log_dist,   dtype=np.float32),
            np.full((ws, ws), mi_znorm,   dtype=np.float32),
            np.full((ws, ws), mj_znorm,   dtype=np.float32),
            np.full((ws, ws), lms_znorm,  dtype=np.float32),
            np.full((ws, ws), marg_diff,  dtype=np.float32),
        ], axis=0)

        cls_target = np.float32(1.0 if abs(lam) > 1e-7 else 0.0)
        reg_target = np.float32(signed_log1p_scalar(lam))

        return (
            torch.from_numpy(x),
            torch.tensor(cls_target, dtype=torch.float32),
            torch.tensor(reg_target, dtype=torch.float32),
        )


# ============================================================
# 7. Architecture  (V16: GroupNorm replaces BatchNorm2d)
# ============================================================
class ResBlock(nn.Module):
    """
    V16 change: nn.BatchNorm2d → nn.GroupNorm(GN_GROUPS, out_ch).

    GroupNorm normalises within each sample (no running statistics).
    model.train() and model.eval() produce IDENTICAL normalisation —
    eliminates the BN eval-mode mismatch that caused wild val_loss
    oscillation in V15 when the val locus has different statistics
    from the 11 training loci.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(GN_GROUPS, out_ch),   # V16: was BatchNorm2d
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(GN_GROUPS, out_ch),   # V16: was BatchNorm2d
        )
        needs_proj = (in_ch != out_ch) or (stride != 1)
        self.skip  = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
            nn.GroupNorm(GN_GROUPS, out_ch),   # V16: was BatchNorm2d
        ) if needs_proj else nn.Identity()
        self.act   = nn.GELU()
        self.drop  = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.net(x) + self.skip(x)))


class CNNHurdleV16(nn.Module):
    """
    V16 architecture (GroupNorm throughout):
      ResBlock( 3 →  64, stride=1)   GN(8, 64)
      ResBlock(64 → 128, stride=2)   GN(8,128)   11×11 → 6×6
      ResBlock(128→ 256, stride=2)   GN(8,256)    6×6  → 3×3
      AdaptiveAvgPool(1)             → [B, 256]
      FC: (256+6) → 256 → 128 → {cls_head, reg_head}

    GN(8, C): 8 groups of C/8 channels each.
      64  channels → 8 groups of 8   ✓
      128 channels → 8 groups of 16  ✓
      256 channels → 8 groups of 32  ✓
    """

    def __init__(self, in_ch: int = 3, n_scalars: int = 6, dropout: float = 0.1):
        super().__init__()
        self.n_scalars = n_scalars
        self.backbone  = nn.Sequential(
            ResBlock( in_ch,  64, stride=1, dropout=dropout),
            ResBlock(   64,  128, stride=2, dropout=dropout),
            ResBlock(  128,  256, stride=2, dropout=dropout),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(
            nn.Linear(256 + n_scalars, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(128, 1)
        self.reg_head = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_spatial = x[:, :3]
        scalars   = x[:, 3:3 + self.n_scalars, 0, 0]
        z         = self.backbone(x_spatial).view(x.size(0), -1)
        z         = self.fc(torch.cat([z, scalars], dim=1))
        return self.cls_head(z).squeeze(-1), self.reg_head(z).squeeze(-1)

# ============================================================
# 8. DataLoader
# ============================================================
def build_dataloader(ds: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0),
        prefetch_factor=4 if NUM_WORKERS > 0 else None,
        drop_last=False,
    )

# ============================================================
# 9. Validation metrics — V15 KEY CHANGE: evaluated in RAW lambda space
# ============================================================
def evaluate_val_metrics(
    model:       nn.Module,
    loader:      DataLoader,
    cls_loss_fn,
    reg_loss_fn,
    reg_weight:  float = REG_WEIGHT,
) -> Tuple[float, float]:
    """
    V15: val metrics computed in RAW lambda space.

    For each nonzero-λ val pair:
      y_true_raw = signed_expm1(y_true_slp)
      y_pred_raw = signed_expm1(clip(y_pred_slp, -PRED_CLIP_INFER, +PRED_CLIP_INFER))

    val_comb = W_PEARSON·Pearson_raw + W_SPEARMAN·Spearman_raw
               + W_R2·max(R²_raw, R2_CLIP_LOW)

    This directly measures what matters at inference:
      • Pearson_raw: linear correlation of raw predictions (scale-sensitive)
      • Spearman_raw: rank correlation (scale-invariant, catches reordering)
      • R²_raw: absolute scale accuracy (catches 35× over-prediction)

    val_loss is still computed in log space (SmoothL1 on signed_log1p)
    and used for monitoring only (not for model selection).
    """
    model.eval()
    total       = 0.0
    n_batches   = 0
    true_nz_raw: List[float] = []
    pred_nz_raw: List[float] = []

    with torch.no_grad():
        for xb, y_cls, y_reg in loader:
            xb    = xb.to(DEVICE, non_blocking=True)
            y_cls = y_cls.to(DEVICE, non_blocking=True)
            y_reg = y_reg.to(DEVICE, non_blocking=True)

            with torch.cuda.amp.autocast(dtype=torch.float16):
                cls_logit, reg_pred = model(xb)
                reg_pred_c = torch.clamp(reg_pred.float(), -PRED_CLIP_INFER, PRED_CLIP_INFER)
                cls_loss   = cls_loss_fn(cls_logit.float(), y_cls)
                nz_mask    = y_cls > 0.5
                if nz_mask.any():
                    reg_loss = reg_loss_fn(reg_pred_c[nz_mask], y_reg[nz_mask].float())
                else:
                    reg_loss = torch.zeros((), device=DEVICE)
                loss = cls_loss + reg_weight * reg_loss

            total     += float(loss.item())
            n_batches += 1

            # ── V15: convert to RAW space for metric accumulation ──────
            yr_slp = y_reg.float().cpu().numpy()          # signed_log1p(λ) targets
            rp_slp = reg_pred_c.float().cpu().numpy()     # signed_log1p predictions

            nz_cpu = np.abs(yr_slp) > 1e-7                # nonzero-λ mask (in log space)
            if nz_cpu.any():
                # Inverse transform: signed_log1p → raw λ
                true_raw = signed_expm1_np(yr_slp[nz_cpu])
                pred_raw = signed_expm1_np(rp_slp[nz_cpu])
                true_nz_raw.extend(true_raw.tolist())
                pred_nz_raw.extend(pred_raw.tolist())

    val_loss = total / max(n_batches, 1)
    combined = float("nan")

    if len(true_nz_raw) >= 10:
        t = np.nan_to_num(np.array(true_nz_raw, dtype=np.float64))
        p = np.nan_to_num(np.array(pred_nz_raw, dtype=np.float64))
        try:
            pear,  _ = pearsonr(t, p)
            spear, _ = spearmanr(t, p)
            r2_val   = float(r2_score(t, p))
            r2_clip  = max(r2_val, R2_CLIP_LOW)
            if not any(np.isnan(v) for v in [pear, spear, r2_val]):
                combined = float(W_PEARSON * pear + W_SPEARMAN * spear + W_R2 * r2_clip)
        except Exception:
            pass

    return val_loss, combined

# ============================================================
# 10. Marginal statistics
# ============================================================
def compute_marg_stats(contact_mats: List[np.ndarray]) -> Tuple[float, float, float, float]:
    all_log_margs = np.concatenate([np.log1p(m.sum(axis=1)) for m in contact_mats])
    marg_mean = float(all_log_margs.mean())
    marg_std  = float(all_log_margs.std()) + 1e-8

    all_log_marg_sum = np.concatenate([np.log1p(2.0 * m.sum(axis=1)) for m in contact_mats])
    marg_sum_mean = float(all_log_marg_sum.mean())
    marg_sum_std  = float(all_log_marg_sum.std()) + 1e-8

    return marg_mean, marg_std, marg_sum_mean, marg_sum_std

# ============================================================
# 11. Training
# ============================================================
def train_v16_fold(
    train_contacts: List[np.ndarray],
    train_lambdas:  List[np.ndarray],
    val_contact:    np.ndarray,
    val_lambda:     np.ndarray,
    window_size:    int   = WINDOW_SIZE,
    max_train_samples_per_locus: int = MAX_TRAIN_SAMPLES_PER_LOCUS,
    max_val_samples: int  = MAX_VAL_SAMPLES,
    batch_size:     int   = TRAIN_BATCH_SIZE,
    epochs:         int   = EPOCHS,
    patience:       int   = PATIENCE,
    lr:             float = LR,
    weight_decay:   float = WEIGHT_DECAY,
    reg_weight:     float = REG_WEIGHT,
) -> Tuple[nn.Module, Dict]:

    marg_mean, marg_std, marg_sum_mean, marg_sum_std = compute_marg_stats(train_contacts)

    # Training dataset: 120k fixed pairs per locus
    train_ds = PatchDatasetV16(
        train_contacts, train_lambdas,
        window_size=window_size,
        max_samples_per_locus=max_train_samples_per_locus,
        marg_mean=marg_mean, marg_std=marg_std,
        marg_sum_mean=marg_sum_mean, marg_sum_std=marg_sum_std,
        seed=SEED,
    )

    # Validation dataset: 200k fixed pairs (distinct seed from training)
    val_ds = PatchDatasetV16(
        [val_contact], [val_lambda],
        window_size=window_size,
        max_samples_per_locus=max_val_samples,
        marg_mean=marg_mean, marg_std=marg_std,
        marg_sum_mean=marg_sum_mean, marg_sum_std=marg_sum_std,
        seed=SEED + 999,
    )

    print(
        f"  Dataset — train: {len(train_ds):,} | "
        f"val: {len(val_ds):,} ({100*len(val_ds)/((SIZE*(SIZE+1))//2):.1f}% of matrix)"
    )

    train_loader = build_dataloader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = build_dataloader(val_ds,   batch_size=batch_size, shuffle=False)

    model = CNNHurdleV16(in_ch=3, n_scalars=6, dropout=0.10).to(DEVICE)

    pos_count   = sum(
        1 for (midx, r, c) in train_ds.samples
        if abs(float(train_lambdas[midx][r, c])) > 1e-7
    )
    pos_frac    = pos_count / max(len(train_ds.samples), 1)
    pw_val      = (1.0 - pos_frac) / max(pos_frac, 1e-6)
    pos_weight  = torch.tensor([pw_val], dtype=torch.float32, device=DEVICE)

    cls_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    reg_loss_fn = nn.SmoothL1Loss(beta=0.2)   # training in signed_log1p space

    # V16: warmup (LR_WARMUP_START → LR over WARMUP_EPOCHS) then cosine (LR → 1e-5).
    # LinearLR requires start_factor, end_factor ∈ (0, 1].
    # Init optimizer at full LR; start_factor = LR_WARMUP_START/lr scales it down to
    # LR_WARMUP_START at epoch 0, then linearly ramps back to LR by epoch WARMUP_EPOCHS.
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=LR_WARMUP_START / lr,   # = 1e-4 / 2e-3 = 0.05 ∈ (0,1] ✓
        end_factor=1.0,
        total_iters=WARMUP_EPOCHS,
    )
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs - WARMUP_EPOCHS),
        eta_min=1e-5,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_sched, cosine_sched],
        milestones=[WARMUP_EPOCHS],
    )
    scaler    = torch.cuda.amp.GradScaler()

    best_state    = None
    best_combined = float("-inf")
    best_epoch    = -1
    no_improve    = 0
    ema_combined  = None

    for epoch in range(1, epochs + 1):
        # ── Training pass ────────────────────────────────────────────
        model.train()
        running   = 0.0
        n_batches = 0
        t0        = time.time()

        for xb, y_cls, y_reg in train_loader:
            xb    = xb.to(DEVICE, non_blocking=True)
            y_cls = y_cls.to(DEVICE, non_blocking=True)
            y_reg = y_reg.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                cls_logit, reg_pred = model(xb)
                cls_loss = cls_loss_fn(cls_logit.float(), y_cls)
                nz_mask  = y_cls > 0.5
                if nz_mask.any():
                    reg_loss = reg_loss_fn(reg_pred.float()[nz_mask], y_reg[nz_mask].float())
                else:
                    reg_loss = torch.zeros((), device=DEVICE)
                loss = cls_loss + reg_weight * reg_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            running   += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running / max(n_batches, 1)

        # ── Validation pass (metrics in RAW space) ───────────────────
        val_loss, val_combined = evaluate_val_metrics(
            model, val_loader, cls_loss_fn, reg_loss_fn, reg_weight=reg_weight
        )

        epoch_time   = time.time() - t0
        comb_str     = f"{val_combined:.4f}" if not np.isnan(val_combined) else "   nan"
        ema_combined = (
            val_combined if ema_combined is None
            else EMA_ALPHA * val_combined + (1.0 - EMA_ALPHA) * ema_combined
        )
        ema_str = f"{ema_combined:.4f}" if not np.isnan(ema_combined) else "   nan"
        cur_lr  = optimizer.param_groups[0]["lr"]

        print(
            f"  Epoch {epoch:2d} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_comb(raw)={comb_str} | "
            f"ema_comb={ema_str} | lr={cur_lr:.2e} | time={epoch_time:.1f}s"
        )

        if not np.isnan(ema_combined) and ema_combined > best_combined:
            best_combined = ema_combined
            best_epoch    = epoch
            best_state    = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            print(f"  Early stopping at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    info = {
        "best_combined": best_combined,
        "best_epoch":    best_epoch,
        "pos_frac":      pos_frac,
        "marg_mean":     marg_mean,
        "marg_std":      marg_std,
        "marg_sum_mean": marg_sum_mean,
        "marg_sum_std":  marg_sum_std,
    }

    del train_loader, val_loader, train_ds, val_ds
    gc.collect()
    torch.cuda.empty_cache()

    return model, info

# ============================================================
# 12. Prediction
# ============================================================
@torch.no_grad()
def _predict_matrix_single(
    model:          nn.Module,
    contact_mat:    np.ndarray,
    window_size:    int,
    cls_threshold:  float,
    batch_size:     int,
    marg_mean:      float,
    marg_std:       float,
    marg_sum_mean:  float,
    marg_sum_std:   float,
    swap_scalars:   bool = False,
) -> np.ndarray:
    size    = contact_mat.shape[0]
    half    = window_size // 2
    max_pad = MAX_SCALE * (half + 1)
    padded  = np.pad(contact_mat, max_pad, mode="reflect").astype(np.float32)
    pred    = np.zeros((size, size), dtype=np.float32)
    ws      = window_size

    offset_s1 = max_pad - half
    offset_s2 = max_pad - half * 2
    offset_s3 = max_pad - half * 4

    marg_std_safe     = max(marg_std, 1e-8)
    marg_sum_std_safe = max(marg_sum_std, 1e-8)
    log1p_size        = float(np.log1p(max(size - 1, 1)))

    row_log_marg = np.log1p(contact_mat.sum(axis=1)).astype(np.float64)
    row_znorm    = ((row_log_marg - marg_mean) / marg_std_safe).astype(np.float32)

    for r in range(size):
        n_cols  = size - r
        patches = np.empty((n_cols, 9, ws, ws), dtype=np.float32)

        for i, c in enumerate(range(r, size)):
            dist      = abs(r - c)
            norm_d    = dist / max(size - 1, 1)
            log_d     = float(np.log1p(dist)) / log1p_size

            patches[i, 0] = np.log1p(
                padded[r + offset_s1 : r + offset_s1 + ws,
                       c + offset_s1 : c + offset_s1 + ws]
            )
            raw_s2 = padded[r + offset_s2 : r + offset_s2 + 2 * ws,
                            c + offset_s2 : c + offset_s2 + 2 * ws]
            patches[i, 1] = np.log1p(raw_s2.reshape(ws, 2, ws, 2).mean(axis=(1, 3)))
            raw_s3 = padded[r + offset_s3 : r + offset_s3 + 4 * ws,
                            c + offset_s3 : c + offset_s3 + 4 * ws]
            patches[i, 2] = np.log1p(raw_s3.reshape(ws, 4, ws, 4).mean(axis=(1, 3)))

            mi_znorm  = float(row_znorm[r])
            mj_znorm  = float(row_znorm[c])
            raw_mi    = float(row_log_marg[r])
            raw_mj    = float(row_log_marg[c])
            lms_raw   = float(np.log1p(np.expm1(max(raw_mi, 0)) + np.expm1(max(raw_mj, 0))))
            lms_znorm = (lms_raw - marg_sum_mean) / marg_sum_std_safe
            marg_diff = mi_znorm - mj_znorm

            if swap_scalars:
                mi_znorm, mj_znorm = mj_znorm, mi_znorm
                marg_diff = -marg_diff

            patches[i, 3] = norm_d
            patches[i, 4] = log_d
            patches[i, 5] = mi_znorm
            patches[i, 6] = mj_znorm
            patches[i, 7] = lms_znorm
            patches[i, 8] = marg_diff

        row_preds = np.zeros(n_cols, dtype=np.float32)
        for start in range(0, n_cols, batch_size):
            end     = min(start + batch_size, n_cols)
            xb      = torch.from_numpy(patches[start:end]).to(DEVICE, non_blocking=True)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                cls_logit, reg_pred = model(xb)
            cls_prob = torch.sigmoid(cls_logit.float()).cpu().numpy()
            reg_np   = reg_pred.float().cpu().numpy()
            np.nan_to_num(reg_np, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            reg_np   = np.clip(reg_np, -PRED_CLIP_INFER, PRED_CLIP_INFER)
            reg_np   = signed_expm1(reg_np)
            reg_np[cls_prob < cls_threshold] = 0.0
            row_preds[start:end] = reg_np

        pred[r, r:size] = row_preds
        pred[r:size, r] = row_preds

    np.fill_diagonal(pred, 0.0)
    return pred


@torch.no_grad()
def predict_full_matrix_v16(
    model:         nn.Module,
    contact_mat:   np.ndarray,
    info:          Dict,
    window_size:   int   = WINDOW_SIZE,
    cls_threshold: float = CLS_THRESHOLD,
    batch_size:    int   = INFER_BATCH_SIZE,
    enable_tta:    bool  = ENABLE_TTA,
) -> np.ndarray:
    kwargs = dict(
        window_size=window_size, cls_threshold=cls_threshold, batch_size=batch_size,
        marg_mean=info["marg_mean"], marg_std=info["marg_std"],
        marg_sum_mean=info["marg_sum_mean"], marg_sum_std=info["marg_sum_std"],
    )
    pred = _predict_matrix_single(model, contact_mat, **kwargs, swap_scalars=False)
    if enable_tta:
        pred_swap = _predict_matrix_single(model, contact_mat, **kwargs, swap_scalars=True)
        pred = (pred + pred_swap) / 2.0
        pred = (pred + pred.T)   / 2.0
        np.fill_diagonal(pred, 0.0)
    return pred

# ============================================================
# 13. LOOCV
# ============================================================
def run_loocv_v16(
    root_path:      str,
    target_folders: List[str],
    size:           int = SIZE,
    window_size:    int = WINDOW_SIZE,
) -> pd.DataFrame:

    root = Path(root_path)
    all_contacts: List[np.ndarray] = []
    all_lambdas:  List[np.ndarray] = []

    print("\nLoading data...")
    for folder in target_folders:
        cmat = read_contact_matrix(str(root / folder / "row_col_norm_map"), size=size)
        lmat = read_lambda_matrix(str(root / folder / "lamda_0100.txt"), size=size)
        
        all_contacts.append(zero_diag(cmat))
        all_lambdas.append(zero_diag(lmat))
    print(f"Loaded {len(all_contacts)} loci.")

    mask    = np.triu(np.ones((size, size), dtype=bool), k=1)
    results = []

    for i, test_name in enumerate(target_folders):
        print("\n" + "=" * 80)
        print(f"LOOCV FOLD {i + 1}/{len(target_folders)} | TEST: {test_name}")
        print("=" * 80)

        # ── No-leak split: test locus is used ONLY for final evaluation ──
        # The 11 non-test loci are split into 10 fit loci + 1 inner validation
        # locus. Early stopping and checkpoint selection use the inner
        # validation locus only. Rotation means each locus serves as inner
        # validation exactly once across the 12 folds.
        train_idx = [j for j in range(len(all_contacts)) if j != i]
        inner_val = train_idx[i % len(train_idx)]
        fit_idx   = [j for j in train_idx if j != inner_val]

        assert i not in fit_idx and inner_val != i, "test locus leaked into training/validation"

        fit_contacts = [all_contacts[j] for j in fit_idx]
        fit_lambdas  = [all_lambdas[j]  for j in fit_idx]
        val_contact  = all_contacts[inner_val]
        val_lambda   = all_lambdas[inner_val]
        test_contact = all_contacts[i]
        test_lambda  = all_lambdas[i]

        print(f"  Fit loci ({len(fit_idx)}): {[target_folders[j] for j in fit_idx]}")
        print(f"  Inner validation locus   : {target_folders[inner_val]}")
        print(f"  Test locus (eval only)   : {test_name}")

        t0 = time.time()
        model, info = train_v16_fold(
            train_contacts=fit_contacts, train_lambdas=fit_lambdas,
            val_contact=val_contact,     val_lambda=val_lambda,
            window_size=window_size,
        )
        t_train = time.time() - t0

        t1 = time.time()
        pred = predict_full_matrix_v16(model, test_contact, info, window_size=window_size)
        t_pred = time.time() - t1

        y_true  = test_lambda[mask]
        y_pred  = np.nan_to_num(pred[mask], nan=0.0, posinf=0.0, neginf=0.0)
        metrics = compute_metrics(y_true, y_pred, n_features=3 * window_size ** 2 + 6)

        results.append({
            "Folder":       test_name,
            "InnerValLocus": target_folders[inner_val],
            "BestEpoch":    info["best_epoch"],
            "BestInnerValCombined": info["best_combined"],
            "TrainTimeSec": t_train,
            "PredTimeSec":  t_pred,
            **metrics,
        })
        print(
            f"CNN V16 | Pearson={metrics['Pearson']:.4f} | "
            f"Spearman={metrics['Spearman']:.4f} | "
            f"R2={metrics['R2']:.4f} | MAE={metrics['MAE']:.4f} | "
            f"train={t_train:.1f}s | pred={t_pred:.1f}s"
        )

        del model, pred
        gc.collect()
        torch.cuda.empty_cache()

    return pd.DataFrame(results)

# ============================================================
# 14. Summary
# ============================================================
def print_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 100)
    print("CNN V16 LOOCV SUMMARY")
    print("=" * 100)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nVal metric: {W_PEARSON}·Pearson_raw + {W_SPEARMAN}·Spearman_raw "
          f"+ {W_R2}·max(R²_raw, {R2_CLIP_LOW}) — all in raw-λ space")
    print("\nOverall mean metrics:")
    print(
        df[["R2", "Pearson", "Spearman", "MAE", "TrainTimeSec", "PredTimeSec"]]
        .mean(numeric_only=True)
        .to_string(float_format=lambda x: f"{x:.4f}")
    )

    for label, suffix in [("K562", "_K562"), ("H1", "_H1")]:
        m = df["Folder"].str.endswith(suffix)
        if m.any():
            print(f"\n--- {label} loci ---")
            print(
                df[m][["Folder", "R2", "Pearson", "Spearman", "MAE"]]
                .to_string(index=False, float_format=lambda x: f"{x:.4f}")
            )
            print(f"{label} mean:")
            print(
                df[m][["R2", "Pearson", "Spearman", "MAE"]]
                .mean(numeric_only=True)
                .to_string(float_format=lambda x: f"{x:.4f}")
            )

# ============================================================
# 15. Main
# ============================================================
if __name__ == "__main__":
    root_path = "data/"
    target_folders = [
        "alphaglobin_H1", "cbx8_H1", "hoxa_H1", "hoxb_H1", "hoxc11_H1",
        "lmo2_K562", "myc_K562", "nanog_H1", "nanog_K562",
        "ppm1g_H1", "sox2_K562", "tal1_K562",
    ]

    df = run_loocv_v16(root_path=root_path, target_folders=target_folders)
    print_summary(df)

    tag = f"w{WINDOW_SIZE}_v16_noleak"
    df.to_csv(f"cnn_v16_loocv_results_{tag}.csv", index=False)
    print(f"\nSaved: cnn_v16_loocv_results_{tag}.csv")
