# -*- coding: utf-8 -*-
# ====================== utils_data.py ======================
"""
Data loading and feature assembly.

Supported feature_mode:
- "llm"       : [pair_llm_drug, cell_llm]
- "classic"   : [pair_mol_drug, cell_classic]
- "mol_cell"  : alias of "classic"
- "tri"       : [pair_llm_drug, pair_mol_drug, cell_classic]
- "sem_only"  : [pair_llm_drug]

Labeling:
- If USE_BINARY_THRESHOLD=True:
    s >= BINARY_THRESHOLD -> label 1
    s <  BINARY_THRESHOLD -> label 0
- Otherwise:
    s >= POS_THRESHOLD -> label 1
    s <= NEG_THRESHOLD -> label 0
    neutral interval is dropped if DROP_NEUTRAL=True

修改重点：
1. 如果 tri / classic / mol_cell 模式下 cell 特征全部缺失，直接报错。
2. 保留 missing semantic drug embedding warning。
"""
from __future__ import annotations

import os
import pickle
from typing import Dict, List

import numpy as np
import pandas as pd

try:
    from config import (
        USE_BINARY_THRESHOLD,
        BINARY_THRESHOLD,
        POS_THRESHOLD,
        NEG_THRESHOLD,
        DROP_NEUTRAL,
        DRUG_LLM_EMBED_PATH,
        DRUG_MOL_EMBED_PATH,
        CELL_FEAT_PATH,
        CELL_LLM_EMBED_PATH,
    )
except Exception:
    USE_BINARY_THRESHOLD = True
    BINARY_THRESHOLD = -0.7569
    POS_THRESHOLD = 0.3
    NEG_THRESHOLD = -0.3
    DROP_NEUTRAL = True
    DRUG_LLM_EMBED_PATH = "ensem_emb_deepsynergydrug.pickle"
    DRUG_MOL_EMBED_PATH = "drug_graph_feats.pkl"
    CELL_FEAT_PATH = "cell_extra_feats.pkl"
    CELL_LLM_EMBED_PATH = "ensem_emb_deepsynergycellline.pickle"


def _load_pickle(path: str) -> Dict[str, np.ndarray]:
    with open(path, "rb") as f:
        obj = pickle.load(f)

    if not isinstance(obj, dict):
        raise TypeError(f"Expected dict in {path}, but got {type(obj)}")

    out: Dict[str, np.ndarray] = {}

    for k, v in obj.items():
        kk = str(k).strip().upper()
        out[kk] = np.asarray(v, dtype=np.float32).copy()

    return out


def _safe_load_pickle(path: str) -> Dict[str, np.ndarray]:
    if path and os.path.exists(path):
        return _load_pickle(path)
    return {}


def _zero_like_from_dict(d: Dict[str, np.ndarray]) -> np.ndarray:
    if not d:
        return np.zeros((0,), dtype=np.float32)

    shape = next(iter(d.values())).shape

    return np.zeros(shape, dtype=np.float32)


def _pair(f1: np.ndarray, f2: np.ndarray) -> np.ndarray:
    """
    Symmetric drug-pair construction:
    [f1, f2, |f1 - f2|, f1 * f2]
    """
    return np.concatenate(
        [f1, f2, np.abs(f1 - f2), f1 * f2],
        axis=0,
    ).astype(np.float32)


def _infer_columns(raw: pd.DataFrame):
    cols = {c.lower(): c for c in raw.columns}

    drow = (
        cols.get("drug_row")
        or cols.get("drug1")
        or cols.get("drug_a")
        or list(raw.columns)[0]
    )

    dcol = (
        cols.get("drug_col")
        or cols.get("drug2")
        or cols.get("drug_b")
        or list(raw.columns)[1]
    )

    cell = (
        cols.get("cell_line_name")
        or cols.get("cell")
        or cols.get("cell_id")
        or list(raw.columns)[2]
    )

    s_col = None

    for cand in ("s", "synergy", "label", "y", "score"):
        if cand in cols:
            s_col = cols[cand]
            break

    if s_col is None:
        raise ValueError(
            "No synergy/label column found. "
            "Expected one of: s, synergy, label, y, score."
        )

    return drow, dcol, cell, s_col


def _make_label(score: float):
    if USE_BINARY_THRESHOLD:
        return 1 if score >= BINARY_THRESHOLD else 0

    if score >= POS_THRESHOLD:
        return 1

    if score <= NEG_THRESHOLD:
        return 0

    if DROP_NEUTRAL:
        return None

    return 2


def load_dataset(csv_path: str, feature_mode: str = "tri") -> pd.DataFrame:
    """
    Load dataset and assemble sample-level features.

    Parameters
    ----------
    csv_path:
        Path to csv file.
    feature_mode:
        One of {"llm", "classic", "mol_cell", "tri", "sem_only"}.
    """
    raw = pd.read_csv(csv_path)
    drow, dcol, cell_col, s_col = _infer_columns(raw)

    mode = str(feature_mode).strip().lower()

    sem_drug = _safe_load_pickle(DRUG_LLM_EMBED_PATH)
    mol_drug = _safe_load_pickle(DRUG_MOL_EMBED_PATH)
    cell_cls = _safe_load_pickle(CELL_FEAT_PATH)
    cell_llm = _safe_load_pickle(CELL_LLM_EMBED_PATH)

    feats: List[np.ndarray] = []
    labels: List[int] = []
    keep_idx: List[int] = []

    missing_sem = 0
    missing_mol = 0
    missing_cell_cls = 0
    missing_cell_llm = 0

    for i, r in raw.iterrows():
        drug_a = str(r[drow]).strip().upper()
        drug_b = str(r[dcol]).strip().upper()
        cell_name = str(r[cell_col]).strip().upper()
        score = float(r[s_col])

        label = _make_label(score)

        if label is None:
            continue

        # Drug semantic pair
        if sem_drug:
            if drug_a not in sem_drug:
                missing_sem += 1
            if drug_b not in sem_drug:
                missing_sem += 1

            va = sem_drug.get(drug_a, _zero_like_from_dict(sem_drug))
            vb = sem_drug.get(drug_b, _zero_like_from_dict(sem_drug))
            pair_llm = _pair(va, vb)
        else:
            pair_llm = np.zeros((0,), dtype=np.float32)

        # Drug molecular pair
        if mol_drug:
            if drug_a not in mol_drug:
                missing_mol += 1
            if drug_b not in mol_drug:
                missing_mol += 1

            ma = mol_drug.get(drug_a, _zero_like_from_dict(mol_drug))
            mb = mol_drug.get(drug_b, _zero_like_from_dict(mol_drug))
            pair_mol = _pair(ma, mb)
        else:
            pair_mol = np.zeros((0,), dtype=np.float32)

        # Cell-line classic features
        if cell_cls:
            if cell_name not in cell_cls:
                missing_cell_cls += 1

            c_cls = cell_cls.get(cell_name, _zero_like_from_dict(cell_cls))
        else:
            c_cls = np.zeros((0,), dtype=np.float32)

        # Cell-line LLM features
        if cell_llm:
            if cell_name not in cell_llm:
                missing_cell_llm += 1

            c_llm = cell_llm.get(cell_name, _zero_like_from_dict(cell_llm))
        else:
            c_llm = np.zeros((0,), dtype=np.float32)

        parts = []

        if mode == "llm":
            if pair_llm.size > 0:
                parts.append(pair_llm)
            if c_llm.size > 0:
                parts.append(c_llm.astype(np.float32))

        elif mode in ("classic", "mol_cell"):
            if pair_mol.size > 0:
                parts.append(pair_mol)
            if c_cls.size > 0:
                parts.append(c_cls.astype(np.float32))

        elif mode == "sem_only":
            if pair_llm.size > 0:
                parts.append(pair_llm)

        elif mode == "tri":
            if pair_llm.size > 0:
                parts.append(pair_llm)
            if pair_mol.size > 0:
                parts.append(pair_mol)
            if c_cls.size > 0:
                parts.append(c_cls.astype(np.float32))

        else:
            raise ValueError(f"Unknown feature_mode: {feature_mode}")

        if not parts:
            continue

        feat = np.concatenate(parts, axis=0).astype(np.float32)

        feats.append(feat)
        labels.append(int(label))
        keep_idx.append(i)

    if not keep_idx:
        raise RuntimeError(
            "[utils_data] No samples kept. "
            "Please check feature_mode, feature pickle paths, and thresholds."
        )

    df = raw.loc[keep_idx, [drow, dcol, cell_col]].copy()

    df.rename(
        columns={
            drow: "drug_row",
            dcol: "drug_col",
            cell_col: "cell_line_name",
        },
        inplace=True,
    )

    df["features"] = feats
    df["label"] = labels

    labels_np = np.asarray(labels)

    print(
        f"[utils_data] Loaded {csv_path} | mode={mode} | "
        f"samples={len(df)} | dim={len(feats[0])} | "
        f"pos={int(np.sum(labels_np == 1))} | neg={int(np.sum(labels_np == 0))}"
    )

    if missing_sem > 0:
        print(f"[WARN] Missing semantic drug embeddings count: {missing_sem}")

    if missing_mol > 0:
        print(f"[WARN] Missing molecular drug embeddings count: {missing_mol}")

    if missing_cell_cls > 0:
        print(f"[WARN] Missing classic cell features count: {missing_cell_cls}")

    if missing_cell_llm > 0:
        print(f"[WARN] Missing cell LLM embeddings count: {missing_cell_llm}")

    # 重要保护机制：
    # 如果 tri / classic / mol_cell 模式下 cell 特征全部缺失，直接停止。
    if mode in ("tri", "classic", "mol_cell"):
        if cell_cls and missing_cell_cls >= len(df):
            raise RuntimeError(
                "[ERROR] All classic cell-line features are missing. "
                "The keys in CELL_FEAT_PATH do not match cell_line_name in the dataset. "
                "Please rebuild cell_extra_feats_fixed.pkl using cell-line names as keys."
            )

    return df.reset_index(drop=True)