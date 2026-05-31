"""
Episodic meta-training for ProtoNet / TGFE / RDTGFE + KG-align.

Training:
- Construct support/query episodes from source cell lines.
- Build class prototypes from support embeddings.
- Optimize query classification loss.
- Optional PMC regularizer.
- Optional CTD KG-guided semantic-molecular alignment loss.
- Optional RDTGFE reliability regularizer.
"""
from __future__ import annotations

from typing import List, Tuple, Dict, Optional

import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import config as cfg_runtime
from torch import nn, optim
from sklearn.metrics import roc_auc_score

from config import (
    SEED,
    EPOCHS,
    LR,
    WEIGHT_DECAY,
    EARLY_STOP_PATIENCE,
    ICRS_TAU,
    ICRS_ALPHA,
    TRAIN_K,
    TRAIN_Q,
    K_SHOT,
    Q_QUERY,
    EPISODES_PER_CELL,
    PMC_MARGIN,
    PMC_COEFF,
    LOGIT_SCALE,
    USE_KG_ALIGN,
    KG_MECHANISM_PATH,
    KG_MECHANISM_TYPE,
    KG_BETA,
    KG_RANDOM_ALIGN,
    KG_ALIGN_SCOPE,
)

from evaluate import _make_episode
from model import ProtoNet
from model_fusion import ProtoNetTriFusion

try:
    from build_ctd_kg_alignment import (
        load_cid_mechanism_for_training,
        build_pair_mechanism_cache,
        build_kg_jaccard_matrix,
        kg_alignment_loss,
    )
except Exception:
    load_cid_mechanism_for_training = None
    build_pair_mechanism_cache = None
    build_kg_jaccard_matrix = None
    kg_alignment_loss = None


def set_seed(seed: int = SEED):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def _distance_logits(z_qry: torch.Tensor, proto: torch.Tensor) -> torch.Tensor:
    dist_sq = torch.cdist(z_qry, proto).pow(2)
    logits = -dist_sq * float(LOGIT_SCALE)
    return logits


def _prototypes_plain(z_sup: torch.Tensor, y_sup: torch.Tensor) -> torch.Tensor:
    proto_neg = z_sup[y_sup == 0].mean(0, keepdim=True)
    proto_pos = z_sup[y_sup == 1].mean(0, keepdim=True)
    return torch.cat([proto_neg, proto_pos], dim=0)


def _prototypes_icrs(
    z_sup: torch.Tensor,
    y_sup: torch.Tensor,
    tau: float,
    alpha: float,
) -> torch.Tensor:
    pos = y_sup == 1
    neg = y_sup == 0

    p_pos = z_sup[pos].mean(0, keepdim=True)
    p_neg = z_sup[neg].mean(0, keepdim=True)

    def _weighted_average(mask, p_plain):
        zs = z_sup[mask]
        if zs.shape[0] == 1:
            return zs
        dist = torch.cdist(zs, p_plain)
        weight = torch.softmax(-dist[:, 0] / tau, dim=0).unsqueeze(1)
        return (weight * zs).sum(0, keepdim=True)

    q_pos = _weighted_average(pos, p_pos)
    q_neg = _weighted_average(neg, p_neg)

    proto_pos = alpha * q_pos + (1.0 - alpha) * p_pos
    proto_neg = alpha * q_neg + (1.0 - alpha) * p_neg
    return torch.cat([proto_neg, proto_pos], dim=0)


def _pmc_regularizer(proto: torch.Tensor, margin: float = PMC_MARGIN) -> torch.Tensor:
    p_neg = proto[0:1]
    p_pos = proto[1:2]
    dist = torch.cdist(p_neg, p_pos)
    margin_tensor = torch.tensor(margin, device=proto.device, dtype=proto.dtype)
    return torch.relu(margin_tensor - dist).mean()


def _build_model(tri_fusion: bool, device: torch.device) -> nn.Module:
    if tri_fusion:
        model = ProtoNetTriFusion.from_embeddings()
    else:
        model = ProtoNet()
    return model.to(device)


def _warmup_lazy_model(model: nn.Module, df, train_cells: List[str], device: torch.device):
    if sum(p.numel() for p in model.parameters()) > 0:
        return

    try:
        feat = df[df.cell_line_name.isin(train_cells)].features.iloc[0]
    except Exception:
        feat = df.features.iloc[0]

    x0 = torch.as_tensor(np.asarray(feat, dtype=np.float32), device=device).unsqueeze(0)
    with torch.no_grad():
        _ = model(x0, encode_only=True)


def _make_episode_with_meta(
    df,
    cell_line: str,
    k_shot: int,
    q_query: int,
    device: torch.device,
    allow_fallback: bool = True,
    rng: Optional[object] = None,
):
    """
    Same sampling logic as evaluate._make_episode, but also returns drug_row/drug_col
    for support and query samples so that KG-align can build drug-pair mechanism
    similarity within the episode.
    """
    d = df[df.cell_line_name == cell_line]

    pos_idx = np.where(d.label.values == 1)[0]
    neg_idx = np.where(d.label.values == 0)[0]

    if len(pos_idx) < k_shot or len(neg_idx) < k_shot:
        raise ValueError(f"[{cell_line}] Not enough samples for support set.")

    if allow_fallback:
        max_q_pos = max(0, len(pos_idx) - k_shot)
        max_q_neg = max(0, len(neg_idx) - k_shot)
        q_query_eff = min(q_query, max_q_pos, max_q_neg)
        if q_query_eff <= 0:
            raise ValueError(f"[{cell_line}] Not enough samples for query set.")
    else:
        if len(pos_idx) < k_shot + q_query or len(neg_idx) < k_shot + q_query:
            raise ValueError(f"[{cell_line}] Not enough samples for query set.")
        q_query_eff = q_query

    if rng is None:
        rng = np.random.default_rng()

    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    sup_pos = pos_idx[:k_shot]
    sup_neg = neg_idx[:k_shot]
    qry_pos = pos_idx[k_shot:k_shot + q_query_eff]
    qry_neg = neg_idx[k_shot:k_shot + q_query_eff]

    sup = d.iloc[np.concatenate([sup_neg, sup_pos])]
    qry = d.iloc[np.concatenate([qry_neg, qry_pos])]

    def _stack(feats):
        arr = np.stack([np.asarray(x, dtype=np.float32) for x in feats], axis=0)
        return torch.from_numpy(arr)

    x_sup = _stack(sup.features.values).to(device)
    y_sup = torch.from_numpy(sup.label.values.astype(np.int64)).to(device)
    x_qry = _stack(qry.features.values).to(device)
    y_qry = torch.from_numpy(qry.label.values.astype(np.int64)).to(device)

    sup_drug_rows = sup.drug_row.astype(str).tolist()
    sup_drug_cols = sup.drug_col.astype(str).tolist()
    qry_drug_rows = qry.drug_row.astype(str).tolist()
    qry_drug_cols = qry.drug_col.astype(str).tolist()

    return (
        x_sup, y_sup, x_qry, y_qry,
        sup_drug_rows, sup_drug_cols,
        qry_drug_rows, qry_drug_cols,
    )


def _format_gate_message(model: nn.Module) -> str:
    if not hasattr(model, "last_gate_weight"):
        return ""
    gw = getattr(model, "last_gate_weight", None)
    if gw is None:
        return ""
    try:
        gw = gw.numpy()
        return f"  gate=[sem={gw[0]:.3f}, mol={gw[1]:.3f}, cell={gw[2]:.3f}]"
    except Exception:
        return ""


def train_on_source(
    df,
    train_cells: List[str],
    val_cells: Optional[List[str]] = None,
    *,
    use_icrs: bool = False,
    use_ber: bool = False,
    ber_coeff: float = PMC_COEFF,
    early_stop_on: str = "auc",
    tri_fusion: bool = False,
    save_path: str = "best_protonet.pt",
    seed: int = SEED,
    use_kg_align: Optional[bool] = None,
    kg_mechanism_path: Optional[str] = None,
    kg_mechanism_type: Optional[str] = None,
    kg_beta: Optional[float] = None,
    kg_random_align: Optional[bool] = None,
    kg_align_scope: Optional[str] = None,
) -> Tuple[nn.Module, Dict[str, list]]:
    """Train ProtoNet on source cell lines."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.RandomState(seed)

    use_kg_align = bool(USE_KG_ALIGN if use_kg_align is None else use_kg_align)
    kg_mechanism_path = str(kg_mechanism_path or KG_MECHANISM_PATH)
    kg_mechanism_type = str(kg_mechanism_type or KG_MECHANISM_TYPE)
    kg_beta = float(KG_BETA if kg_beta is None else kg_beta)
    kg_random_align = bool(KG_RANDOM_ALIGN if kg_random_align is None else kg_random_align)
    kg_align_scope = str(kg_align_scope or KG_ALIGN_SCOPE)

    cid2mech = None
    if use_kg_align:
        if not tri_fusion:
            raise ValueError(
                "KG-align currently requires tri_fusion=True because it regularizes semantic and molecular branches."
            )
        if load_cid_mechanism_for_training is None:
            raise ImportError("Cannot import KG helpers from build_ctd_kg_alignment.py.")
        if not os.path.exists(kg_mechanism_path):
            raise FileNotFoundError(
                f"KG mechanism file not found: {kg_mechanism_path}. "
                "Please set KG_MECHANISM_PATH or pass kg_mechanism_path."
            )
        cid2mech = load_cid_mechanism_for_training(
            kg_mechanism_path,
            mechanism_type=kg_mechanism_type,
        )
        pair_mech_cache = build_pair_mechanism_cache(df, cid2mech)
        print(
            f"[KG] enabled | path={kg_mechanism_path} | "
            f"type={kg_mechanism_type} | beta={kg_beta} | "
            f"random={kg_random_align} | scope={kg_align_scope} | "
            f"pair_cache={len(pair_mech_cache)}"
        )

    model = _build_model(tri_fusion=tri_fusion, device=device)
    _warmup_lazy_model(model, df, train_cells, device)

    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_auc": [],
        "kg_loss": [],
        "base_loss": [],
        "reliability_loss": [],
    }

    best_val_auc = -1.0
    best_val_acc = -1.0
    best_state = None
    patience = 0

    if save_path:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_query = 0
        total_kg_loss = 0.0
        total_base_loss = 0.0
        total_reliability_loss = 0.0

        cells_shuffled = list(train_cells)
        rng.shuffle(cells_shuffled)

        for cell in cells_shuffled:
            for _ in range(int(EPISODES_PER_CELL)):
                try:
                    (
                        x_sup, y_sup, x_qry, y_qry,
                        sup_drug_rows, sup_drug_cols,
                        qry_drug_rows, qry_drug_cols,
                    ) = _make_episode_with_meta(
                        df=df,
                        cell_line=cell,
                        k_shot=TRAIN_K,
                        q_query=TRAIN_Q,
                        device=device,
                        allow_fallback=True,
                        rng=rng,
                    )
                except ValueError:
                    continue

                if use_kg_align and hasattr(model, "encode_with_modal"):
                    z_sup, h_sem_sup, h_mol_sup, _ = model.encode_with_modal(x_sup)
                    z_qry, h_sem_qry, h_mol_qry, _ = model.encode_with_modal(x_qry)
                else:
                    z_sup = model(x_sup, encode_only=True)
                    z_qry = model(x_qry, encode_only=True)
                    h_sem_sup = h_mol_sup = h_sem_qry = h_mol_qry = None

                if use_icrs:
                    proto = _prototypes_icrs(z_sup, y_sup, tau=ICRS_TAU, alpha=ICRS_ALPHA)
                else:
                    proto = _prototypes_plain(z_sup, y_sup)

                logits = _distance_logits(z_qry, proto)
                base_loss = F.cross_entropy(logits, y_qry.long())

                if use_ber and ber_coeff > 0.0:
                    base_loss = base_loss + ber_coeff * _pmc_regularizer(proto)

                kg_loss_value = logits.new_tensor(0.0)
                if use_kg_align and kg_beta > 0.0:
                    if kg_align_scope == "query":
                        kg_rows = qry_drug_rows
                        kg_cols = qry_drug_cols
                        h_sem_kg = h_sem_qry
                        h_mol_kg = h_mol_qry
                    else:
                        kg_rows = sup_drug_rows + qry_drug_rows
                        kg_cols = sup_drug_cols + qry_drug_cols
                        h_sem_kg = torch.cat([h_sem_sup, h_sem_qry], dim=0)
                        h_mol_kg = torch.cat([h_mol_sup, h_mol_qry], dim=0)

                    kg_sim, kg_mask = build_kg_jaccard_matrix(
                        drug_rows=kg_rows,
                        drug_cols=kg_cols,
                        cid2mech=cid2mech,
                        device=device,
                        pair_mech_cache=pair_mech_cache,
                    )
                    kg_loss_value = kg_alignment_loss(
                        h_sem=h_sem_kg,
                        h_mol=h_mol_kg,
                        kg_sim=kg_sim,
                        valid_mask=kg_mask,
                        random_kg=kg_random_align,
                    )

                reliability_loss_value = logits.new_tensor(0.0)
                reliability_coeff = float(getattr(cfg_runtime, "RELIABILITY_LOSS_COEFF", 0.0))
                if reliability_coeff > 0.0 and hasattr(model, "reliability_regularizer"):
                    reliability_loss_value = model.reliability_regularizer()

                loss = (
                    base_loss
                    + float(kg_beta) * kg_loss_value
                    + reliability_coeff * reliability_loss_value
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                batch_size = int(y_qry.numel())
                total_loss += float(loss.detach().cpu()) * batch_size
                total_base_loss += float(base_loss.detach().cpu()) * batch_size
                total_kg_loss += float(kg_loss_value.detach().cpu()) * batch_size
                total_reliability_loss += float(reliability_loss_value.detach().cpu()) * batch_size

                preds = logits.argmax(dim=1)
                total_correct += int((preds == y_qry).sum().item())
                total_query += batch_size

        train_loss = total_loss / max(1, total_query)
        train_acc = total_correct / max(1, total_query)
        mean_base_loss = total_base_loss / max(1, total_query)
        mean_kg_loss = total_kg_loss / max(1, total_query)
        mean_reliability_loss = total_reliability_loss / max(1, total_query)

        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["base_loss"].append(float(mean_base_loss))
        history["kg_loss"].append(float(mean_kg_loss))
        history["reliability_loss"].append(float(mean_reliability_loss))

        val_acc, val_auc = _eval_on_cells(
            model=model,
            df=df,
            cells=val_cells or [],
            device=device,
            use_icrs=use_icrs,
            seed=seed,
        )
        history["val_acc"].append(float(val_acc))
        history["val_auc"].append(float(val_auc))

        gate_msg = _format_gate_message(model)
        kg_msg = f"  kg_loss={mean_kg_loss:.4f}" if use_kg_align else ""
        rel_coeff_print = float(getattr(cfg_runtime, "RELIABILITY_LOSS_COEFF", 0.0))
        rel_msg = f"  rel_loss={mean_reliability_loss:.4f}" if rel_coeff_print > 0.0 else ""

        print(
            f"[Epoch {epoch:04d}] "
            f"train_loss={train_loss:.4f}  "
            f"train_acc={train_acc:.4f}  "
            f"val_acc={val_acc:.4f}  "
            f"val_auc={val_auc:.4f}"
            f"{gate_msg}"
            f"{kg_msg}"
            f"{rel_msg}"
        )

        if early_stop_on.lower() == "auc":
            improved = val_auc > best_val_auc
        else:
            improved = val_acc > best_val_acc

        if improved:
            best_val_auc = max(best_val_auc, val_auc)
            best_val_acc = max(best_val_acc, val_acc)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
            if save_path:
                torch.save(best_state, save_path)
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                print(f"[EarlyStop] No improvement in {EARLY_STOP_PATIENCE} epochs, stop.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


def _eval_on_cells(
    model: nn.Module,
    df,
    cells: List[str],
    device: torch.device,
    use_icrs: bool,
    seed: int = SEED,
) -> Tuple[float, float]:
    """Meta-validation by few-shot episodes."""
    if not cells:
        return 0.0, 0.0

    rng = np.random.RandomState(seed)
    model.eval()
    all_scores = []
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for cell in cells:
            try:
                x_sup, y_sup, x_qry, y_qry = _make_episode(
                    df=df,
                    cell_line=cell,
                    k_shot=K_SHOT,
                    q_query=Q_QUERY,
                    device=device,
                    allow_fallback=True,
                    rng=rng,
                )
            except ValueError:
                continue

            z_sup = model(x_sup, encode_only=True)
            z_qry = model(x_qry, encode_only=True)

            if use_icrs:
                proto = _prototypes_icrs(z_sup, y_sup, tau=ICRS_TAU, alpha=ICRS_ALPHA)
            else:
                proto = _prototypes_plain(z_sup, y_sup)

            logits = _distance_logits(z_qry, proto)
            preds = logits.argmax(dim=1)
            score = logits[:, 1] - logits[:, 0]

            all_scores.append(score.cpu().numpy())
            all_labels.append(y_qry.cpu().numpy())
            all_preds.append(preds.cpu().numpy())

    if not all_labels:
        return 0.0, 0.0

    y = np.concatenate(all_labels)
    s = np.concatenate(all_scores)
    p = np.concatenate(all_preds)
    acc = float((p == y).mean())

    try:
        auc_v = float(roc_auc_score(y, s))
    except Exception:
        auc_v = 0.0

    return acc, auc_v
