# ====================== evaluate.py ======================
"""
Few-shot episodic evaluation.

修改重点：
1. 与 train.py 保持一致，使用负平方距离 * LOGIT_SCALE 作为 logits。
2. 避免训练和测试阶段打分口径不一致。
"""
from __future__ import annotations

from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import torch

from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    precision_recall_curve,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    brier_score_loss,
)

try:
    from config import ICRS_TAU as _DEF_TAU
    from config import ICRS_ALPHA as _DEF_ALPHA
    from config import LOGIT_SCALE
except Exception:
    _DEF_TAU = 0.8
    _DEF_ALPHA = 0.6
    LOGIT_SCALE = 10.0


def _encode(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "encode"):
        return model.encode(x)

    try:
        return model(x, encode_only=True)
    except TypeError:
        return model(x)


def _distance_logits(z_qry: torch.Tensor, proto: torch.Tensor) -> torch.Tensor:
    dist_sq = torch.cdist(z_qry, proto).pow(2)
    logits = -dist_sq * float(LOGIT_SCALE)
    return logits


def _make_episode(
    df,
    cell_line: str,
    k_shot: int,
    q_query: int,
    device: torch.device,
    allow_fallback: bool = True,
    rng: Optional[object] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample one binary few-shot episode from a given cell line.

    Return:
        x_support, y_support, x_query, y_query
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
        arr = np.stack(
            [np.asarray(x, dtype=np.float32) for x in feats],
            axis=0,
        )
        return torch.from_numpy(arr)

    x_sup = _stack(sup.features.values).to(device)
    y_sup = torch.from_numpy(sup.label.values.astype(np.int64)).to(device)

    x_qry = _stack(qry.features.values).to(device)
    y_qry = torch.from_numpy(qry.label.values.astype(np.int64)).to(device)

    return x_sup, y_sup, x_qry, y_qry


def _prototypes_plain(
    z_sup: torch.Tensor,
    y_sup: torch.Tensor,
) -> torch.Tensor:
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


def fewshot_evaluate(
    model: torch.nn.Module,
    df,
    test_cells: List[str],
    k_shot: int,
    q_query: int,
    *,
    use_icrs: bool = False,
    tau: float = _DEF_TAU,
    alpha: float = _DEF_ALPHA,
    print_report: bool = True,
    repeats: int = 1,
    n_episode: Optional[int] = None,
    seed: Optional[int] = None,
    rng: Optional[object] = None,
) -> Dict[str, Any]:
    if n_episode is not None:
        repeats = int(n_episode)

    repeats = max(1, int(repeats))

    if rng is None:
        if seed is None:
            try:
                from config import SEED
                seed = SEED
            except Exception:
                seed = 42
        rng = np.random.default_rng(int(seed))

    device = next(model.parameters()).device
    model.eval()

    all_y = []
    all_pred = []
    all_score = []
    all_prob = []

    per_cell_records = []

    with torch.no_grad():
        for cell in test_cells:
            y_cell = []
            pred_cell = []
            score_cell = []
            prob_cell = []

            for _ in range(repeats):
                try:
                    x_sup, y_sup, x_qry, y_qry = _make_episode(
                        df=df,
                        cell_line=cell,
                        k_shot=k_shot,
                        q_query=q_query,
                        device=device,
                        allow_fallback=True,
                        rng=rng,
                    )
                except ValueError:
                    continue

                z_sup = _encode(model, x_sup)
                z_qry = _encode(model, x_qry)

                if use_icrs:
                    proto = _prototypes_icrs(
                        z_sup,
                        y_sup,
                        tau=tau,
                        alpha=alpha,
                    )
                else:
                    proto = _prototypes_plain(z_sup, y_sup)

                logits = _distance_logits(z_qry, proto)

                preds = logits.argmax(dim=1)
                score = logits[:, 1] - logits[:, 0]
                prob = torch.softmax(logits, dim=1)[:, 1]

                y_cell.append(y_qry.cpu().numpy())
                pred_cell.append(preds.cpu().numpy())
                score_cell.append(score.cpu().numpy())
                prob_cell.append(prob.cpu().numpy())

            if not y_cell:
                continue

            y_np = np.concatenate(y_cell)
            pred_np = np.concatenate(pred_cell)
            score_np = np.concatenate(score_cell)
            prob_np = np.concatenate(prob_cell)

            try:
                auc_cell = roc_auc_score(y_np, score_np)
                precision, recall, _ = precision_recall_curve(y_np, score_np)
                pr_auc_cell = auc(recall, precision)
            except Exception:
                auc_cell = 0.0
                pr_auc_cell = 0.0

            per_cell_records.append(
                {
                    "cell": cell,
                    "samples": int(len(y_np)),
                    "acc": float((pred_np == y_np).mean()),
                    "auc": float(auc_cell),
                    "pr_auc": float(pr_auc_cell),
                }
            )

            all_y.append(y_np)
            all_pred.append(pred_np)
            all_score.append(score_np)
            all_prob.append(prob_np)

    if not all_y:
        print("[WARN] No evaluable cell lines.")
        return {}

    y = np.concatenate(all_y)
    pred = np.concatenate(all_pred)
    score = np.concatenate(all_score)
    prob = np.concatenate(all_prob)

    if print_report:
        print("—— Classification report ——")
        print(classification_report(y, pred, digits=4))

    acc = float((pred == y).mean())
    balanced_acc = float(balanced_accuracy_score(y, pred))

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    sensitivity = float(tp / (tp + fn + 1e-8))
    specificity = float(tn / (tn + fp + 1e-8))
    mcc = float(matthews_corrcoef(y, pred))

    try:
        auroc = float(roc_auc_score(y, score))
        ap = float(average_precision_score(y, score))
        precision, recall, _ = precision_recall_curve(y, score)
        pr_auc = float(auc(recall, precision))
    except Exception:
        auroc = 0.0
        ap = 0.0
        pr_auc = 0.0

    try:
        brier = float(brier_score_loss(y, prob))
    except Exception:
        brier = float("nan")

    if per_cell_records:
        macro_acc = float(np.mean([r["acc"] for r in per_cell_records]))
        macro_auc = float(np.mean([r["auc"] for r in per_cell_records]))
        macro_pr_auc = float(np.mean([r["pr_auc"] for r in per_cell_records]))
    else:
        macro_acc = 0.0
        macro_auc = 0.0
        macro_pr_auc = 0.0

    if print_report:
        print("\n—— Micro metrics ——")
        print(
            f"ACC={acc:.4f}  Balanced-ACC={balanced_acc:.4f}  "
            f"AUROC={auroc:.4f}  PR-AUC={pr_auc:.4f}  AP={ap:.4f}"
        )
        print(
            f"Sensitivity={sensitivity:.4f}  Specificity={specificity:.4f}  "
            f"MCC={mcc:.4f}  Brier={brier:.4f}"
        )

        print("\n—— Macro metrics by cell line ——")
        print(
            f"Macro ACC={macro_acc:.4f}  "
            f"Macro AUROC={macro_auc:.4f}  "
            f"Macro PR-AUC={macro_pr_auc:.4f}"
        )

    return {
        "y_true": y,
        "y_pred": pred,
        "y_score": score,
        "y_prob": prob,
        "per_cell": per_cell_records,
        "micro": {
            "acc": acc,
            "balanced_acc": balanced_acc,
            "auroc": auroc,
            "pr_auc": pr_auc,
            "ap": ap,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "mcc": mcc,
            "brier": brier,
        },
        "macro": {
            "acc": macro_acc,
            "auroc": macro_auc,
            "pr_auc": macro_pr_auc,
        },
    }