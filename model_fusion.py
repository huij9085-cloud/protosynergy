"""
Tri-modal gated fusion encoder.

This version keeps the original fixed-temperature TGFE and supports:
    fixed        : fixed-temperature TGFE
    learnable    : learnable scalar-temperature TGFE
    dynamic      : sample-dependent dynamic-temperature TGFE
    reliability  : reliability-aware fixed-temperature TGFE
    rdtgfe       : reliability-aware dynamic-temperature TGFE

Input feature format:
    [pair_semantic_drug | pair_molecular_drug | cell_line_feature]
"""
from __future__ import annotations

from typing import Tuple, Optional
import os
import pickle
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as cfg


def _load_one_dim(pkl_path: str) -> int:
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)

    if isinstance(obj, dict) and len(obj) > 0:
        first = next(iter(obj.values()))
        return int(np.asarray(first).shape[0])

    if isinstance(obj, (list, tuple)) and len(obj) > 0:
        return int(np.asarray(obj[0]).shape[0])

    if isinstance(obj, np.ndarray):
        return int(obj.shape[-1])

    raise TypeError(f"Unexpected pickle content in {pkl_path}: {type(obj)}")


def infer_modal_input_dims_from_embeddings() -> Tuple[int, int, int, int]:
    """
    Return:
        total_input_dim, semantic_pair_dim, molecular_pair_dim, cell_dim
    """
    sem_single_dim = _load_one_dim(cfg.DRUG_LLM_EMBED_PATH)
    mol_single_dim = _load_one_dim(cfg.DRUG_MOL_EMBED_PATH)
    cell_dim = _load_one_dim(cfg.CELL_FEAT_PATH)

    sem_pair_dim = 4 * sem_single_dim
    mol_pair_dim = 4 * mol_single_dim
    total_dim = sem_pair_dim + mol_pair_dim + cell_dim

    return int(total_dim), int(sem_pair_dim), int(mol_pair_dim), int(cell_dim)


class EncoderMLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        latent_dim: int,
        dropout_p: float,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _inverse_softplus(x: float) -> float:
    """Return y so that softplus(y) ~= x."""
    x = float(max(x, 1e-6))
    return float(math.log(math.exp(x) - 1.0))


class Gating(nn.Module):
    """
    Tri-modal gating layer.

    fixed:
        w = softmax(fc([z_sem,z_mol,z_cell]) / GATE_TAU)
    learnable:
        one positive learnable scalar temperature
    dynamic:
        sample-dependent temperature
    reliability:
        reliability-aware gate with fixed global temperature
    rdtgfe:
        reliability-aware gate with sample-dependent temperature
    """

    def __init__(self, latent_dim: int, mode: Optional[str] = None):
        super().__init__()
        latent_dim = int(latent_dim)

        # Keep the same key names as the original checkpoint: gate.fc.weight/bias.
        self.fc = nn.Linear(3 * latent_dim, 3)

        env_mode = os.getenv("GATE_MODE", "").strip().lower()
        cfg_mode = str(getattr(cfg, "GATE_MODE", "fixed")).strip().lower()
        self.mode = str(mode or env_mode or cfg_mode or "fixed").strip().lower()

        if self.mode in ("reliable", "reliability_dynamic", "reliability-dynamic"):
            self.mode = "rdtgfe"

        self.min_tau = float(getattr(cfg, "GATE_MIN_TAU", 1e-4))
        self.init_tau = float(getattr(cfg, "GATE_TAU", 1.0))
        self.rel_logit_scale = float(getattr(cfg, "RELIABILITY_LOGIT_SCALE", 1.0))
        self.missing_rel_floor = float(getattr(cfg, "MISSING_RELIABILITY_FLOOR", 0.05))
        self.use_reliability = self.mode in ("rdtgfe", "reliability")

        if self.mode == "learnable":
            init_raw = _inverse_softplus(max(self.init_tau - self.min_tau, 1e-4))
            self.raw_tau = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))
        elif self.mode in ("dynamic", "rdtgfe"):
            hidden = max(16, latent_dim // 4)
            self.tau_net = nn.Sequential(
                nn.Linear(3 * latent_dim, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, 1),
            )
        elif self.mode in ("fixed", "reliability"):
            pass
        else:
            raise ValueError(
                f"Unknown GATE_MODE={self.mode}. Expected fixed, learnable, "
                "dynamic, reliability, or rdtgfe."
            )

        if self.use_reliability:
            # raw_quality: [sem_log_energy, sem_std, sem_zero_ratio,
            #               mol_log_energy, mol_std, mol_zero_ratio,
            #               cell_log_energy, cell_std, cell_zero_ratio]
            hidden = 16
            self.rel_fc = nn.Sequential(
                nn.Linear(9, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, 3),
            )
            # Start close to the original gate on clean data.
            nn.init.zeros_(self.rel_fc[-1].weight)
            nn.init.constant_(self.rel_fc[-1].bias, 2.0)

        self.last_tau = None
        self.last_reliability = None

    def _get_tau(self, h: torch.Tensor) -> torch.Tensor:
        if self.mode in ("fixed", "reliability"):
            tau_value = max(self.min_tau, float(getattr(cfg, "GATE_TAU", self.init_tau)))
            tau = torch.tensor(tau_value, device=h.device, dtype=h.dtype)
        elif self.mode == "learnable":
            tau = F.softplus(self.raw_tau).to(device=h.device, dtype=h.dtype) + self.min_tau
        else:
            tau = F.softplus(self.tau_net(h)) + self.min_tau

        self.last_tau = tau.detach().cpu()
        return tau

    def current_tau(self):
        if self.mode in ("fixed", "reliability"):
            return float(max(self.min_tau, float(getattr(cfg, "GATE_TAU", self.init_tau))))
        if self.mode == "learnable":
            return float((F.softplus(self.raw_tau) + self.min_tau).detach().cpu().item())
        return None

    def _apply_reliability_bias(
        self,
        logits: torch.Tensor,
        raw_quality: Optional[torch.Tensor],
        missing_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not self.use_reliability:
            self.last_reliability = None
            return logits

        if raw_quality is None:
            raw_quality = torch.zeros(
                logits.size(0), 9,
                device=logits.device,
                dtype=logits.dtype,
            )

        learned_rel = torch.sigmoid(
            self.rel_fc(raw_quality.to(device=logits.device, dtype=logits.dtype))
        )

        # Deterministic safeguard for truly missing all-zero raw modality blocks.
        if missing_mask is not None:
            miss = missing_mask.to(device=logits.device, dtype=logits.dtype)
            det_rel = torch.where(
                miss > 0.5,
                torch.full_like(miss, self.missing_rel_floor),
                torch.ones_like(miss),
            )
            reliability = torch.minimum(learned_rel, det_rel)
        else:
            reliability = learned_rel

        reliability = reliability.clamp_min(1e-6).clamp_max(1.0)
        self.last_reliability = reliability.detach().cpu()

        # Low reliability gives a negative logit bias.
        return logits + self.rel_logit_scale * torch.log(reliability)

    def forward(
        self,
        z_sem: torch.Tensor,
        z_mol: torch.Tensor,
        z_cell: torch.Tensor,
        raw_quality: Optional[torch.Tensor] = None,
        missing_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = torch.cat([z_sem, z_mol, z_cell], dim=-1)
        logits = self.fc(h)
        logits = self._apply_reliability_bias(logits, raw_quality, missing_mask)
        tau = self._get_tau(h)
        return F.softmax(logits / tau, dim=-1)


class ProtoNetTriFusion(nn.Module):
    """Tri-modal gated fusion encoder."""

    def __init__(
        self,
        total_input_dim: int,
        sem_pair_dim: int,
        mol_pair_dim: int,
        cell_dim: int,
        hidden_dim: Optional[int] = None,
        latent_dim: Optional[int] = None,
        dropout_p: Optional[float] = None,
        gate_mode: Optional[str] = None,
    ):
        super().__init__()

        self.total_input_dim = int(total_input_dim)
        self.sem_pair_dim = int(sem_pair_dim)
        self.mol_pair_dim = int(mol_pair_dim)
        self.cell_dim = int(cell_dim)

        self.latent_dim = int(latent_dim if latent_dim is not None else cfg.LATENT_DIM)
        self.hidden_dim = int(hidden_dim if hidden_dim is not None else cfg.HIDDEN_DIM)
        self.dropout_p = float(dropout_p if dropout_p is not None else cfg.DROPOUT_P)

        self.input_norm = nn.LayerNorm(self.total_input_dim)
        self.enc_sem = EncoderMLP(self.sem_pair_dim, self.hidden_dim, self.latent_dim, self.dropout_p)
        self.enc_mol = EncoderMLP(self.mol_pair_dim, self.hidden_dim, self.latent_dim, self.dropout_p)
        self.enc_cell = EncoderMLP(self.cell_dim, self.hidden_dim, self.latent_dim, self.dropout_p)
        self.gate = Gating(self.latent_dim, mode=gate_mode)
        self.out_norm = nn.LayerNorm(self.latent_dim)

        self.last_gate_weight = None
        self.last_gate_matrix = None
        self.last_gate_tau = None
        self.last_reliability = None
        self.last_missing_mask = None
        self._last_raw_quality = None

        # Non-detached tensors used only for training losses.  The public
        # last_* attributes above are detached CPU copies for logging.
        self._last_gate_matrix_for_loss = None
        self._last_missing_mask_for_loss = None

        self._s1 = 0
        self._e1 = self.sem_pair_dim
        self._s2 = self._e1
        self._e2 = self._s2 + self.mol_pair_dim
        self._s3 = self._e2
        self._e3 = self._s3 + self.cell_dim

        assert self._e3 == self.total_input_dim, (
            f"Dimension mismatch: sliced={self._e3}, total={self.total_input_dim}"
        )

    @classmethod
    def from_embeddings(cls, gate_mode: Optional[str] = None) -> "ProtoNetTriFusion":
        total, d_sem, d_mol, d_cell = infer_modal_input_dims_from_embeddings()
        return cls(total, d_sem, d_mol, d_cell, gate_mode=gate_mode)

    def get_modal_slices(self):
        return {
            "sem": slice(self._s1, self._e1),
            "semantic": slice(self._s1, self._e1),
            "mol": slice(self._s2, self._e2),
            "molecular": slice(self._s2, self._e2),
            "cell": slice(self._s3, self._e3),
            "cellline": slice(self._s3, self._e3),
        }

    def _split_raw_input(self, x: torch.Tensor):
        x_sem = x[:, self._s1:self._e1]
        x_mol = x[:, self._s2:self._e2]
        x_cell = x[:, self._s3:self._e3]
        return x_sem, x_mol, x_cell

    @staticmethod
    def _raw_stats(xm: torch.Tensor):
        abs_x = xm.detach().abs()
        energy = abs_x.mean(dim=1, keepdim=True)
        std = xm.detach().std(dim=1, keepdim=True, unbiased=False)
        zero_ratio = (abs_x <= 1e-12).to(dtype=xm.dtype).mean(dim=1, keepdim=True)
        log_energy = torch.log1p(energy)
        missing = (energy <= 1e-12).to(dtype=xm.dtype)
        stats = torch.cat([log_energy, std, zero_ratio], dim=1)
        return stats, missing

    def _compute_raw_quality(self, x: torch.Tensor):
        x_sem, x_mol, x_cell = self._split_raw_input(x)
        s_sem, m_sem = self._raw_stats(x_sem)
        s_mol, m_mol = self._raw_stats(x_mol)
        s_cell, m_cell = self._raw_stats(x_cell)
        raw_quality = torch.cat([s_sem, s_mol, s_cell], dim=1)
        missing_mask = torch.cat([m_sem, m_mol, m_cell], dim=1)
        return raw_quality, missing_mask

    def _apply_raw_modality_dropout(self, x: torch.Tensor) -> torch.Tensor:
        """
        RDTGFE training augmentation: zero raw modality blocks before LayerNorm,
        so the reliability head can observe missing-modality patterns.
        """
        p = float(getattr(cfg, "MODALITY_DROPOUT_P", 0.0))
        if not self.training or p <= 0.0:
            return x
        if getattr(self.gate, "mode", "fixed") not in ("rdtgfe", "reliability"):
            return x

        x2 = x.clone()
        batch_size = x2.size(0)
        device = x2.device
        keep = torch.bernoulli(torch.full((batch_size, 3), 1.0 - p, device=device))

        all_zero = keep.sum(dim=1) == 0
        if all_zero.any():
            idx = torch.randint(0, 3, size=(int(all_zero.sum().item()),), device=device)
            keep[all_zero, idx] = 1.0

        for j, sl in enumerate([slice(self._s1, self._e1), slice(self._s2, self._e2), slice(self._s3, self._e3)]):
            rows = keep[:, j] <= 0.0
            if rows.any():
                x2[rows, sl] = 0.0
        return x2

    def split_input(self, x: torch.Tensor):
        x = self.input_norm(x)
        x_sem = x[:, self._s1:self._e1]
        x_mol = x[:, self._s2:self._e2]
        x_cell = x[:, self._s3:self._e3]
        return x_sem, x_mol, x_cell

    def encode_three(self, x: torch.Tensor):
        x_eff = self._apply_raw_modality_dropout(x)
        raw_quality, missing_mask = self._compute_raw_quality(x_eff)
        self._last_raw_quality = raw_quality
        self._last_missing_mask_for_loss = missing_mask
        self.last_missing_mask = missing_mask.detach().cpu()

        x_sem, x_mol, x_cell = self.split_input(x_eff)
        z_sem = self.enc_sem(x_sem)
        z_mol = self.enc_mol(x_mol)
        z_cell = self.enc_cell(x_cell)

        z_sem = F.normalize(z_sem, dim=1)
        z_mol = F.normalize(z_mol, dim=1)
        z_cell = F.normalize(z_cell, dim=1)

        cell_scale = float(getattr(cfg, "CELL_BRANCH_SCALE", 1.0))
        z_cell = z_cell * cell_scale
        return z_sem, z_mol, z_cell

    def _apply_modality_dropout(self, z_sem, z_mol, z_cell):
        p = float(getattr(cfg, "MODALITY_DROPOUT_P", 0.0))
        if not self.training or p <= 0.0:
            return z_sem, z_mol, z_cell

        # RDTGFE/reliability uses raw dropout instead, otherwise reliability
        # cannot see which raw block was missing.
        if getattr(self.gate, "mode", "fixed") in ("rdtgfe", "reliability"):
            return z_sem, z_mol, z_cell

        batch_size = z_sem.size(0)
        device = z_sem.device
        keep = torch.bernoulli(torch.full((batch_size, 3), 1.0 - p, device=device))
        all_zero = keep.sum(dim=1) == 0
        if all_zero.any():
            idx = torch.randint(0, 3, size=(int(all_zero.sum().item()),), device=device)
            keep[all_zero, idx] = 1.0

        z_sem = z_sem * keep[:, 0:1]
        z_mol = z_mol * keep[:, 1:2]
        z_cell = z_cell * keep[:, 2:3]
        return z_sem, z_mol, z_cell

    def gate_weights(self, x: torch.Tensor) -> torch.Tensor:
        z_sem, z_mol, z_cell = self.encode_three(x)
        return self.gate(
            z_sem, z_mol, z_cell,
            raw_quality=self._last_raw_quality,
            missing_mask=self.last_missing_mask,
        )

    def _fuse_encoded(self, z_sem: torch.Tensor, z_mol: torch.Tensor, z_cell: torch.Tensor) -> torch.Tensor:
        w = self.gate(
            z_sem, z_mol, z_cell,
            raw_quality=self._last_raw_quality,
            missing_mask=self.last_missing_mask,
        )

        self._last_gate_matrix_for_loss = w
        self.last_gate_weight = w.detach().mean(dim=0).cpu()
        self.last_gate_matrix = w.detach().cpu()
        self.last_gate_tau = self.gate.last_tau
        self.last_reliability = getattr(self.gate, "last_reliability", None)

        z = w[:, 0:1] * z_sem + w[:, 1:2] * z_mol + w[:, 2:3] * z_cell
        z = self.out_norm(z)
        z = F.normalize(z, dim=1)
        return z

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z_sem, z_mol, z_cell = self.encode_three(x)
        z_sem, z_mol, z_cell = self._apply_modality_dropout(z_sem, z_mol, z_cell)
        return self._fuse_encoded(z_sem, z_mol, z_cell)

    def encode_with_modal(self, x: torch.Tensor):
        """
        Return final fused representation plus modality-specific representations.
        KG-align uses z_sem and z_mol before final fusion.
        """
        z_sem, z_mol, z_cell = self.encode_three(x)
        z_sem, z_mol, z_cell = self._apply_modality_dropout(z_sem, z_mol, z_cell)
        z = self._fuse_encoded(z_sem, z_mol, z_cell)
        return z, z_sem, z_mol, z_cell

    def reliability_regularizer(self) -> torch.Tensor:
        """Penalize assigning gate weight to missing raw modality blocks.

        The loss must use the non-detached gate weights produced in the latest
        forward pass.  Detached CPU copies are kept only for diagnostics, and
        using them here would make RELIABILITY_LOSS_COEFF have no training
        effect.
        """
        device = next(self.parameters()).device
        if self._last_gate_matrix_for_loss is None or self._last_missing_mask_for_loss is None:
            return torch.tensor(0.0, device=device)

        w = self._last_gate_matrix_for_loss
        miss = self._last_missing_mask_for_loss.to(device=w.device, dtype=w.dtype)
        if miss.numel() == 0 or float(miss.sum().detach().cpu()) <= 0.0:
            return w.new_tensor(0.0)
        return (w * miss).sum(dim=1).mean()

    def forward(self, x: torch.Tensor, *, encode_only: bool = False):
        z = self.encode(x)
        if encode_only:
            return z
        raise RuntimeError(
            "ProtoNetTriFusion is an encoder-only model. "
            "Please call model(x, encode_only=True) or model.encode(x)."
        )
