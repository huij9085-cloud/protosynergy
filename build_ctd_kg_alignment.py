# ===================== build_ctd_kg_alignment.py =====================
import os
import re
import json
import time
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd


# =========================
# 1. CTD 文件固定表头
# =========================

CTD_CHEMICAL_COLS = [
    "ChemicalName",
    "ChemicalID",
    "CasRN",
    "PubChemCID",
    "PubChemSID",
    "DTXSID",
    "InChIKey",
    "Definition",
    "ParentIDs",
    "TreeNumbers",
    "ParentTreeNumbers",
    "MESHSynonyms",
    "CTDCuratedSynonyms",
]

CTD_GENE_COLS = [
    "ChemicalName",
    "ChemicalID",
    "CasRN",
    "GeneSymbol",
    "GeneID",
    "GeneForms",
    "Organism",
    "OrganismID",
    "Interaction",
    "InteractionActions",
    "PubMedIDs",
]

CTD_PATHWAY_COLS = [
    "ChemicalName",
    "ChemicalID",
    "CasRN",
    "PathwayName",
    "PathwayID",
    "PValue",
    "CorrectedPValue",
    "TargetMatchQty",
    "TargetTotalQty",
    "BackgroundMatchQty",
    "BackgroundTotalQty",
]


# =========================
# 2. 基础工具函数
# =========================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def normalize_text(x):
    """
    用于化合物名称、同义词、CAS、InChIKey 的简单标准化。
    """
    if pd.isna(x):
        return ""
    x = str(x).strip().lower()
    x = re.sub(r"\s+", " ", x)
    return x


def split_multi_value(x):
    """
    CTD 中同义词通常用 | 分隔。
    """
    if pd.isna(x) or str(x).strip() == "":
        return []
    return [v.strip() for v in str(x).split("|") if v.strip()]


def normalize_ctd_chemical_id(x):
    """
    CTD_chemicals.csv.gz 里 ChemicalID 可能是 MESH:D000077341；
    gene/pathway 文件里通常是 D000077341。
    所以后续统一去掉 MESH: 前缀。
    """
    if pd.isna(x):
        return ""
    x = str(x).strip()
    x = x.replace("MESH:", "")
    return x


def parse_raw_cid(x):
    """
    将 CID_208908 / CID:208908 / 208908 统一转换为整数 208908。
    """
    if pd.isna(x):
        return None
    s = str(x).strip()
    m = re.search(r"(\d+)", s)
    if m is None:
        return None
    return int(m.group(1))


def cid_to_raw(cid):
    return f"CID_{int(cid)}"


def parse_ctd_pubchem_cid_field(x):
    """
    CTD_chemicals.csv.gz 中 PubChemCID 通常类似 CID:2836600。
    """
    if pd.isna(x) or str(x).strip() == "":
        return []
    s = str(x)
    cids = re.findall(r"CID:(\d+)", s)
    if not cids:
        cids = re.findall(r"\d+", s)
    return [int(c) for c in cids]


# =========================
# 3. 从 train/test 提取全部 CID
# =========================

def extract_all_cids(train_csv, test_csv, drug_a_col="drug_row", drug_b_col="drug_col"):
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    for col in [drug_a_col, drug_b_col]:
        if col not in train_df.columns:
            raise ValueError(f"{train_csv} 中没有列: {col}")
        if col not in test_df.columns:
            raise ValueError(f"{test_csv} 中没有列: {col}")

    all_raw = pd.concat(
        [
            train_df[drug_a_col],
            train_df[drug_b_col],
            test_df[drug_a_col],
            test_df[drug_b_col],
        ],
        axis=0,
    ).dropna().astype(str).unique()

    records = []
    for raw in sorted(all_raw):
        cid = parse_raw_cid(raw)
        if cid is not None:
            records.append(
                {
                    "raw_cid": cid_to_raw(cid),
                    "pubchem_cid": cid,
                }
            )

    cid_df = pd.DataFrame(records).drop_duplicates("pubchem_cid")
    return cid_df, train_df, test_df


# =========================
# 4. 读取 CTD_chemicals，构建 PubChemCID / 名称 / 同义词索引
# =========================

def load_ctd_chemicals(ctd_chemicals_path):
    chem_df = pd.read_csv(
        ctd_chemicals_path,
        comment="#",
        header=None,
        names=CTD_CHEMICAL_COLS,
        dtype=str,
        low_memory=False,
    )

    direct_pubchem_index = defaultdict(list)
    text_index = defaultdict(list)

    for _, row in chem_df.iterrows():
        ctd_id_raw = row.get("ChemicalID", "")
        ctd_id_norm = normalize_ctd_chemical_id(ctd_id_raw)

        rec = {
            "ctd_chemical_id_raw": ctd_id_raw,
            "ctd_chemical_id_norm": ctd_id_norm,
            "ctd_chemical_name": row.get("ChemicalName", ""),
            "ctd_casrn": row.get("CasRN", ""),
            "ctd_inchikey": row.get("InChIKey", ""),
        }

        # 4.1 PubChemCID 直接索引
        for cid in parse_ctd_pubchem_cid_field(row.get("PubChemCID", "")):
            direct_pubchem_index[cid].append(rec)

        # 4.2 名称、CAS、InChIKey、同义词索引
        text_terms = []
        text_terms.append(row.get("ChemicalName", ""))
        text_terms.append(row.get("CasRN", ""))
        text_terms.append(row.get("InChIKey", ""))

        text_terms.extend(split_multi_value(row.get("MESHSynonyms", "")))
        text_terms.extend(split_multi_value(row.get("CTDCuratedSynonyms", "")))

        for term in text_terms:
            key = normalize_text(term)
            if key:
                text_index[key].append(rec)

    return chem_df, direct_pubchem_index, text_index


# =========================
# 5. 可选：用 PubChem API 补充名称/同义词
# =========================

def fetch_pubchem_info(cid, cache, sleep_sec=0.15):
    """
    对于 CTD_chemicals 中 PubChemCID 字段缺失的化合物，
    例如 CID_208908 -> Lapatinib，
    可以通过 PubChem API 获取 synonyms / InChIKey 后再匹配 CTD ChemicalName/Synonyms。

    如果服务器不能联网，这一步会自动失败，不影响直接 PubChemCID 匹配。
    """
    cid = int(cid)
    key = str(cid)

    if key in cache:
        return cache[key]

    info = {
        "pubchem_cid": cid,
        "synonyms": [],
        "inchikey": "",
        "canonical_smiles": "",
        "isomeric_smiles": "",
    }

    try:
        import requests

        syn_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/synonyms/JSON"
        r = requests.get(syn_url, timeout=20)
        if r.status_code == 200:
            data = r.json()
            infos = data.get("InformationList", {}).get("Information", [])
            if infos:
                info["synonyms"] = infos[0].get("Synonym", []) or []

        prop_url = (
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/"
            f"CanonicalSMILES,IsomericSMILES,InChIKey/JSON"
        )
        r = requests.get(prop_url, timeout=20)
        if r.status_code == 200:
            data = r.json()
            props = data.get("PropertyTable", {}).get("Properties", [])
            if props:
                p = props[0]
                info["inchikey"] = p.get("InChIKey", "") or ""
                info["canonical_smiles"] = p.get("CanonicalSMILES", "") or ""
                info["isomeric_smiles"] = p.get("IsomericSMILES", "") or ""

        time.sleep(sleep_sec)

    except Exception as e:
        info["error"] = str(e)

    cache[key] = info
    return info


def match_cids_to_ctd(
    cid_df,
    direct_pubchem_index,
    text_index,
    out_dir,
    use_pubchem_fallback=False,
):
    """
    完成：
    PubChem CID -> CTD ChemicalID

    匹配顺序：
    1. CTD PubChemCID 字段直接匹配
    2. 可选：PubChem InChIKey 匹配 CTD InChIKey
    3. 可选：PubChem synonyms 匹配 CTD ChemicalName / MESHSynonyms / CTDCuratedSynonyms / CasRN
    """
    ensure_dir(out_dir)

    cache_path = os.path.join(out_dir, "pubchem_cache.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            pubchem_cache = json.load(f)
    else:
        pubchem_cache = {}

    results = []

    for _, row in cid_df.iterrows():
        raw_cid = row["raw_cid"]
        pubchem_cid = int(row["pubchem_cid"])

        matched = None
        match_type = "unmatched"

        # 1. 直接 PubChemCID 匹配
        if pubchem_cid in direct_pubchem_index:
            matched = direct_pubchem_index[pubchem_cid][0]
            match_type = "direct_pubchemcid_match"

        pubchem_name = ""
        pubchem_inchikey = ""

        # 2. 可选：PubChem API fallback
        if matched is None and use_pubchem_fallback:
            info = fetch_pubchem_info(pubchem_cid, pubchem_cache)
            synonyms = info.get("synonyms", []) or []
            pubchem_name = synonyms[0] if len(synonyms) > 0 else ""
            pubchem_inchikey = info.get("inchikey", "") or ""

            # 2.1 InChIKey 优先匹配
            if pubchem_inchikey:
                key = normalize_text(pubchem_inchikey)
                if key in text_index:
                    matched = text_index[key][0]
                    match_type = "pubchem_inchikey_match"

            # 2.2 名称/同义词匹配
            if matched is None:
                for term in synonyms:
                    key = normalize_text(term)
                    if key in text_index:
                        matched = text_index[key][0]
                        match_type = "pubchem_synonym_match"
                        break

        if matched is None:
            results.append(
                {
                    "raw_cid": raw_cid,
                    "pubchem_cid": pubchem_cid,
                    "pubchem_name": pubchem_name,
                    "pubchem_inchikey": pubchem_inchikey,
                    "ctd_chemical_id_raw": "",
                    "ctd_chemical_id_norm": "",
                    "ctd_chemical_name": "",
                    "match_type": match_type,
                    "match_status": "unmatched",
                }
            )
        else:
            results.append(
                {
                    "raw_cid": raw_cid,
                    "pubchem_cid": pubchem_cid,
                    "pubchem_name": pubchem_name,
                    "pubchem_inchikey": pubchem_inchikey,
                    "ctd_chemical_id_raw": matched["ctd_chemical_id_raw"],
                    "ctd_chemical_id_norm": matched["ctd_chemical_id_norm"],
                    "ctd_chemical_name": matched["ctd_chemical_name"],
                    "match_type": match_type,
                    "match_status": "matched",
                }
            )

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(pubchem_cache, f, ensure_ascii=False, indent=2)

    mapping_df = pd.DataFrame(results)
    mapping_path = os.path.join(out_dir, "cid_to_ctd_mapping.csv")
    mapping_df.to_csv(mapping_path, index=False)

    return mapping_df


# =========================
# 6. 读取 CTD gene/pathway，构建 ChemicalID -> genes/pathways
# =========================

def build_ctd_gene_map(ctd_gene_path, human_only=True):
    gene_df = pd.read_csv(
        ctd_gene_path,
        comment="#",
        header=None,
        names=CTD_GENE_COLS,
        dtype=str,
        low_memory=False,
    )

    if human_only:
        gene_df = gene_df[gene_df["OrganismID"].astype(str) == "9606"]

    gene_df["ctd_chemical_id_norm"] = gene_df["ChemicalID"].apply(normalize_ctd_chemical_id)
    gene_df["GeneSymbol"] = gene_df["GeneSymbol"].fillna("").astype(str)

    gene_map = defaultdict(set)

    for _, row in gene_df.iterrows():
        cid = row["ctd_chemical_id_norm"]
        gene = row["GeneSymbol"].strip()
        if cid and gene:
            gene_map[cid].add(gene)

    return gene_map


def build_ctd_pathway_map(ctd_pathway_path, corrected_pvalue_threshold=0.05):
    pathway_df = pd.read_csv(
        ctd_pathway_path,
        comment="#",
        header=None,
        names=CTD_PATHWAY_COLS,
        dtype=str,
        low_memory=False,
    )

    pathway_df["CorrectedPValue_num"] = pd.to_numeric(
        pathway_df["CorrectedPValue"],
        errors="coerce",
    )

    pathway_df = pathway_df[
        pathway_df["CorrectedPValue_num"].notna()
        & (pathway_df["CorrectedPValue_num"] <= corrected_pvalue_threshold)
    ]

    pathway_df["ctd_chemical_id_norm"] = pathway_df["ChemicalID"].apply(normalize_ctd_chemical_id)
    pathway_df["PathwayName"] = pathway_df["PathwayName"].fillna("").astype(str)

    pathway_map = defaultdict(set)

    for _, row in pathway_df.iterrows():
        cid = row["ctd_chemical_id_norm"]
        pathway = row["PathwayName"].strip()
        if cid and pathway:
            pathway_map[cid].add(pathway)

    return pathway_map


# =========================
# 7. 生成 CID -> genes/pathways 机制文件
# =========================

def build_cid_mechanism_file(mapping_df, gene_map, pathway_map, out_dir):
    records = []

    for _, row in mapping_df.iterrows():
        ctd_id_norm = row["ctd_chemical_id_norm"]

        genes = sorted(gene_map.get(ctd_id_norm, set()))
        pathways = sorted(pathway_map.get(ctd_id_norm, set()))

        records.append(
            {
                "raw_cid": row["raw_cid"],
                "pubchem_cid": row["pubchem_cid"],
                "ctd_chemical_id_raw": row["ctd_chemical_id_raw"],
                "ctd_chemical_id_norm": ctd_id_norm,
                "ctd_chemical_name": row["ctd_chemical_name"],
                "match_type": row["match_type"],
                "match_status": row["match_status"],
                "genes": ";".join(genes),
                "pathways": ";".join(pathways),
                "n_genes": len(genes),
                "n_pathways": len(pathways),
                "kg_valid": int(len(genes) > 0 or len(pathways) > 0),
            }
        )

    mech_df = pd.DataFrame(records)

    mech_path = os.path.join(out_dir, "cid_mechanism_ctd.csv")
    mech_df.to_csv(mech_path, index=False)

    return mech_df


# =========================
# 8. 输出覆盖率报告
# =========================

def pair_kg_valid_ratio(df, mech_df, drug_a_col="drug_row", drug_b_col="drug_col"):
    valid_cids = set(mech_df.loc[mech_df["kg_valid"] == 1, "raw_cid"].astype(str))

    total = len(df)
    if total == 0:
        return 0, 0.0

    valid_count = 0

    for _, row in df.iterrows():
        a = cid_to_raw(parse_raw_cid(row[drug_a_col]))
        b = cid_to_raw(parse_raw_cid(row[drug_b_col]))

        # 宽松策略：一个药物有 KG 信息即可
        if a in valid_cids or b in valid_cids:
            valid_count += 1

    return valid_count, valid_count / total


def write_coverage_report(cid_df, mapping_df, mech_df, train_df, test_df, out_dir):
    total_cids = len(cid_df)
    matched_cids = int((mapping_df["match_status"] == "matched").sum())
    cids_with_genes = int((mech_df["n_genes"] > 0).sum())
    cids_with_pathways = int((mech_df["n_pathways"] > 0).sum())
    cids_with_kg = int((mech_df["kg_valid"] == 1).sum())

    train_valid_count, train_valid_ratio = pair_kg_valid_ratio(train_df, mech_df)
    test_valid_count, test_valid_ratio = pair_kg_valid_ratio(test_df, mech_df)

    report = pd.DataFrame(
        [
            {"item": "total_unique_cids", "count": total_cids, "ratio": 1.0},
            {
                "item": "ctd_matched_cids",
                "count": matched_cids,
                "ratio": matched_cids / total_cids if total_cids else 0,
            },
            {
                "item": "cids_with_genes",
                "count": cids_with_genes,
                "ratio": cids_with_genes / total_cids if total_cids else 0,
            },
            {
                "item": "cids_with_pathways",
                "count": cids_with_pathways,
                "ratio": cids_with_pathways / total_cids if total_cids else 0,
            },
            {
                "item": "cids_with_any_kg_mechanism",
                "count": cids_with_kg,
                "ratio": cids_with_kg / total_cids if total_cids else 0,
            },
            {
                "item": "train_pairs_with_any_kg_mechanism",
                "count": train_valid_count,
                "ratio": train_valid_ratio,
            },
            {
                "item": "test_pairs_with_any_kg_mechanism",
                "count": test_valid_count,
                "ratio": test_valid_ratio,
            },
        ]
    )

    report_path = os.path.join(out_dir, "kg_coverage_report.csv")
    report.to_csv(report_path, index=False)

    return report


# =========================
# 9. 训练阶段使用的 KG similarity 和 KG-align loss
# =========================

def load_cid_mechanism_for_training(mechanism_csv, mechanism_type="gene_pathway"):
    """
    训练时读取 cid_mechanism_ctd.csv。

    mechanism_type:
        gene           只使用 genes
        pathway        只使用 pathways
        gene_pathway   同时使用 genes 和 pathways
    """
    df = pd.read_csv(mechanism_csv)

    cid2mech = {}

    for _, row in df.iterrows():
        raw_cid = str(row["raw_cid"])
        pubchem_cid = int(row["pubchem_cid"])

        genes = set()
        pathways = set()

        if pd.notna(row.get("genes", "")) and str(row.get("genes", "")).strip():
            genes = set([x for x in str(row["genes"]).split(";") if x])

        if pd.notna(row.get("pathways", "")) and str(row.get("pathways", "")).strip():
            pathways = set([x for x in str(row["pathways"]).split(";") if x])

        if mechanism_type == "gene":
            mech = genes
        elif mechanism_type == "pathway":
            mech = pathways
        elif mechanism_type == "gene_pathway":
            mech = genes | pathways
        else:
            raise ValueError(f"未知 mechanism_type: {mechanism_type}")

        cid2mech[raw_cid] = mech
        cid2mech[f"CID_{pubchem_cid}"] = mech
        cid2mech[f"CID:{pubchem_cid}"] = mech
        cid2mech[str(pubchem_cid)] = mech

    return cid2mech


# =========================
# 9. Episode 内 KG Jaccard 矩阵构建（带缓存加速版）
# =========================

# 说明：
# 原始版本会在每个 episode 中反复执行 set 的交集/并集操作。
# 这里增加两级缓存：
#   1）药物对 -> 机制集合缓存；
#   2）药物对之间 -> Jaccard 相似度缓存。
# 这样同一个药物对、同一对药物对在不同 episode / epoch 中再次出现时，
# 可以直接复用结果，显著减少 CPU 端重复计算。

from collections import OrderedDict


_PAIR_MECH_CACHE = {}
_JACCARD_CACHE = OrderedDict()

# Jaccard 缓存最大条数，避免长时间训练时字典无限膨胀。
# 可通过环境变量调整，例如：
#   set KG_JACCARD_CACHE_MAXSIZE=3000000      # Windows CMD
#   $env:KG_JACCARD_CACHE_MAXSIZE="3000000"   # PowerShell
#   export KG_JACCARD_CACHE_MAXSIZE=3000000   # Linux
KG_JACCARD_CACHE_MAXSIZE = int(os.environ.get("KG_JACCARD_CACHE_MAXSIZE", "2000000"))


def clear_kg_jaccard_cache():
    """
    手动清空 KG 缓存。
    一般训练时不需要调用；如果你在同一个 Python 进程中切换不同 KG 文件，
    可以在切换前调用一次，避免复用旧缓存。
    """
    _PAIR_MECH_CACHE.clear()
    _JACCARD_CACHE.clear()


def _normalize_pair_key(drug_a, drug_b):
    """
    将一个药物对转成稳定 key。
    注意：药物 A/B 的顺序不影响协同药物对的 KG 机制集合，
    因此这里使用 sorted，保证 (A,B) 和 (B,A) 命中同一个缓存。
    """
    cid_a = parse_raw_cid(drug_a)
    cid_b = parse_raw_cid(drug_b)

    if cid_a is None or cid_b is None:
        # 极端情况下保留原始字符串，避免 parse 失败后程序崩溃。
        a = str(drug_a)
        b = str(drug_b)
    else:
        a = cid_to_raw(cid_a)
        b = cid_to_raw(cid_b)

    return tuple(sorted((a, b)))


def get_pair_mechanism(drug_a, drug_b, cid2mech):
    """
    一个药物对的机制集合 = 药物 A 的机制集合 ∪ 药物 B 的机制集合。

    缓存粒度：
        (id(cid2mech), sorted(CID_A, CID_B)) -> mechanism set

    加入 id(cid2mech) 是为了避免在同一个 Python 进程中使用不同 KG 文件
    或不同 mechanism_type 时错误复用旧结果。
    """
    pair_key = _normalize_pair_key(drug_a, drug_b)
    cache_key = (id(cid2mech), pair_key)

    if cache_key in _PAIR_MECH_CACHE:
        return _PAIR_MECH_CACHE[cache_key]

    a, b = pair_key
    mech_a = cid2mech.get(a, set())
    mech_b = cid2mech.get(b, set())
    mech = mech_a | mech_b

    _PAIR_MECH_CACHE[cache_key] = mech
    return mech


def _get_jaccard_from_cache(pair_key_i, mech_i, pair_key_j, mech_j, cid2mech):
    """
    计算两个药物对机制集合的 Jaccard 相似度，并进行缓存。

    返回：
        None: 表示无有效 KG 监督，例如某个药物对没有机制集合；
        float: Jaccard similarity，范围 [0, 1]。
    """
    # 两个 pair 的相似度是对称的，所以排序后作为 key。
    if pair_key_i <= pair_key_j:
        cache_key = (id(cid2mech), pair_key_i, pair_key_j)
    else:
        cache_key = (id(cid2mech), pair_key_j, pair_key_i)

    if cache_key in _JACCARD_CACHE:
        # LRU：最近使用的放到最后。
        value = _JACCARD_CACHE.pop(cache_key)
        _JACCARD_CACHE[cache_key] = value
        return value

    if len(mech_i) == 0 or len(mech_j) == 0:
        value = None
    else:
        union = mech_i | mech_j
        if len(union) == 0:
            value = None
        else:
            inter = mech_i & mech_j
            value = float(len(inter) / len(union))

    _JACCARD_CACHE[cache_key] = value

    # 控制缓存大小，避免内存持续增长。
    if KG_JACCARD_CACHE_MAXSIZE > 0:
        while len(_JACCARD_CACHE) > KG_JACCARD_CACHE_MAXSIZE:
            _JACCARD_CACHE.popitem(last=False)

    return value


def build_kg_jaccard_matrix(drug_rows, drug_cols, cid2mech, device=None):
    """
    根据一个 batch 或一个 episode 中的药物对，计算 KG Jaccard similarity matrix。

    输入：
        drug_rows: list[str]，例如 ["CID_208908", "CID_176870"]
        drug_cols: list[str]，例如 ["CID_176870", "CID_16224745"]
        cid2mech: CID -> mechanism set

    输出：
        kg_sim: [B, B]，KG 相似度矩阵
        valid_mask: [B, B]，哪些位置有有效 KG 监督

    加速点：
        1. 药物对机制集合缓存；
        2. pair-pair Jaccard 缓存；
        3. 只计算上三角，再对称赋值，避免 i,j 和 j,i 重复计算。
    """
    import torch

    drug_rows = list(drug_rows)
    drug_cols = list(drug_cols)

    pair_keys = []
    pair_mechs = []
    pair_valid = []

    for a, b in zip(drug_rows, drug_cols):
        pair_key = _normalize_pair_key(a, b)
        mech = get_pair_mechanism(a, b, cid2mech)

        pair_keys.append(pair_key)
        pair_mechs.append(mech)
        pair_valid.append(len(mech) > 0)

    B = len(pair_mechs)
    kg_sim = np.zeros((B, B), dtype=np.float32)
    valid_mask = np.zeros((B, B), dtype=np.float32)

    # 只计算上三角，然后对称填回。
    for i in range(B):
        if not pair_valid[i]:
            continue

        for j in range(i + 1, B):
            if not pair_valid[j]:
                continue

            value = _get_jaccard_from_cache(
                pair_key_i=pair_keys[i],
                mech_i=pair_mechs[i],
                pair_key_j=pair_keys[j],
                mech_j=pair_mechs[j],
                cid2mech=cid2mech,
            )

            if value is None:
                continue

            kg_sim[i, j] = value
            kg_sim[j, i] = value
            valid_mask[i, j] = 1.0
            valid_mask[j, i] = 1.0

    kg_sim = torch.tensor(kg_sim, dtype=torch.float32, device=device)
    valid_mask = torch.tensor(valid_mask, dtype=torch.float32, device=device)

    return kg_sim, valid_mask

def kg_alignment_loss(h_sem, h_mol, kg_sim, valid_mask, random_kg=False):
    """
    计算 KG-align loss。

    输入：
        h_sem: [B, D]，语义编码器输出
        h_mol: [B, D]，分子编码器输出
        kg_sim: [B, B]，KG Jaccard 相似度矩阵
        valid_mask: [B, B]，有效 KG 监督位置

    输出：
        loss: scalar

    注意：
        cosine similarity 原始范围是 [-1, 1]。
        KG Jaccard 范围是 [0, 1]。
        所以这里将 cosine similarity 转为 [0, 1]：
        sim_01 = (cosine + 1) / 2
    """
    import torch
    import torch.nn.functional as F

    mask = valid_mask.bool()

    if mask.sum() == 0:
        return h_sem.new_tensor(0.0)

    h_sem = F.normalize(h_sem, p=2, dim=-1)
    h_mol = F.normalize(h_mol, p=2, dim=-1)

    sem_sim = torch.matmul(h_sem, h_sem.t())
    mol_sim = torch.matmul(h_mol, h_mol.t())

    sem_sim = (sem_sim + 1.0) / 2.0
    mol_sim = (mol_sim + 1.0) / 2.0

    target = kg_sim.clone()


    if random_kg:
        values = target[mask]
        if values.numel() > 1:
            perm = torch.randperm(values.numel(), device=values.device)
            target[mask] = values[perm]

    loss_sem = ((sem_sim - target) ** 2)[mask].mean()
    loss_mol = ((mol_sim - target) ** 2)[mask].mean()

    return loss_sem + loss_mol


# =========================
# 10. 主程序
# =========================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train", type=str, default="train_set.csv")
    parser.add_argument("--test", type=str, default="test_set.csv")

    parser.add_argument("--ctd_chemicals", type=str, default="CTD_chemicals.csv.gz")
    parser.add_argument("--ctd_gene", type=str, default="CTD_chem_gene_ixns.csv.gz")
    parser.add_argument("--ctd_pathway", type=str, default="CTD_chem_pathways_enriched.csv.gz")

    parser.add_argument("--out_dir", type=str, default="data/kg_ctd")

    parser.add_argument("--drug_a_col", type=str, default="drug_row")
    parser.add_argument("--drug_b_col", type=str, default="drug_col")

    parser.add_argument("--human_only", action="store_true")
    parser.add_argument("--pathway_q", type=float, default=0.05)

    parser.add_argument(
        "--use_pubchem_fallback",
        action="store_true",
        help="是否对 CTD PubChemCID 直接匹配失败的 CID 使用 PubChem API 补充名称/同义词。",
    )

    args = parser.parse_args()

    ensure_dir(args.out_dir)

    print("[1/7] Extracting unique PubChem CIDs from train/test...")
    cid_df, train_df, test_df = extract_all_cids(
        args.train,
        args.test,
        drug_a_col=args.drug_a_col,
        drug_b_col=args.drug_b_col,
    )
    cid_df.to_csv(os.path.join(args.out_dir, "all_cids.csv"), index=False)
    print(f"  Unique CIDs: {len(cid_df)}")

    print("[2/7] Loading CTD chemicals and building indexes...")
    _, direct_pubchem_index, text_index = load_ctd_chemicals(args.ctd_chemicals)
    print(f"  Direct PubChemCID index size: {len(direct_pubchem_index)}")
    print(f"  Text index size: {len(text_index)}")

    print("[3/7] Matching PubChem CID to CTD ChemicalID...")
    mapping_df = match_cids_to_ctd(
        cid_df,
        direct_pubchem_index,
        text_index,
        out_dir=args.out_dir,
        use_pubchem_fallback=args.use_pubchem_fallback,
    )
    print(
        "  Matched CIDs:",
        int((mapping_df["match_status"] == "matched").sum()),
        "/",
        len(mapping_df),
    )

    print("[4/7] Loading CTD chemical-gene interactions...")
    gene_map = build_ctd_gene_map(
        args.ctd_gene,
        human_only=args.human_only,
    )
    print(f"  Chemicals with genes: {len(gene_map)}")

    print("[5/7] Loading CTD chemical-pathway enriched associations...")
    pathway_map = build_ctd_pathway_map(
        args.ctd_pathway,
        corrected_pvalue_threshold=args.pathway_q,
    )
    print(f"  Chemicals with pathways: {len(pathway_map)}")

    print("[6/7] Building CID mechanism file...")
    mech_df = build_cid_mechanism_file(
        mapping_df,
        gene_map,
        pathway_map,
        out_dir=args.out_dir,
    )
    print(
        "  CIDs with any KG mechanisms:",
        int((mech_df["kg_valid"] == 1).sum()),
        "/",
        len(mech_df),
    )

    print("[7/7] Writing coverage report...")
    report = write_coverage_report(
        cid_df,
        mapping_df,
        mech_df,
        train_df,
        test_df,
        out_dir=args.out_dir,
    )

    print("\n========== KG Coverage Report ==========")
    print(report.to_string(index=False))

    print("\nDone.")
    print(f"Output directory: {args.out_dir}")
    print("Main output files:")
    print("  - all_cids.csv")
    print("  - cid_to_ctd_mapping.csv")
    print("  - cid_mechanism_ctd.csv")
    print("  - kg_coverage_report.csv")


if __name__ == "__main__":
    main()