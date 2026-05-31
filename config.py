import os

# -------- 全局随机种子 --------
SEED = 42

# -------- Few-shot 评估设置 --------
K_SHOT = 10
Q_QUERY = 30

# -------- 训练 episode 设置 --------
TRAIN_K = 30
TRAIN_Q = 30
EPISODES_PER_CELL = 3

# -------- 训练与模型超参数 --------
EPOCHS = 1000
LR = 1.0e-4
HIDDEN_DIM = 512
LATENT_DIM = 384
DROPOUT_P = 0.15
ATTN_RED_RATIO = 16
WEIGHT_DECAY = 1.0e-5

# -------- 距离 logits 缩放 --------
LOGIT_SCALE = float(os.getenv("LOGIT_SCALE", 10.0))

# -------- IDRP / ICRS 超参数 --------
ICRS_TAU = float(os.getenv("ICRS_TAU", 0.8))
ICRS_ALPHA = float(os.getenv("ICRS_ALPHA", 0.6))

# -------- PMC / BER 超参数 --------
PMC_MARGIN = float(os.getenv("PMC_MARGIN", 0.5))
PMC_COEFF = float(os.getenv("PMC_COEFF", 0.01))

# 为了兼容旧代码，暂时保留 BER 命名
BER_MARGIN = PMC_MARGIN
BER_COEFF = PMC_COEFF

# -------- 三模态门控融合 --------
# fixed / learnable / dynamic / reliability / rdtgfe
GATE_MODE = os.getenv("GATE_MODE", "fixed")
GATE_TAU = float(os.getenv("GATE_TAU", 1.2))
GATE_MIN_TAU = float(os.getenv("GATE_MIN_TAU", 1e-4))

# RDTGFE 推荐训练时设置 0.05 或 0.10；普通 fixed 训练默认 0。
MODALITY_DROPOUT_P = float(os.getenv("MODALITY_DROPOUT_P", 0.0))
CELL_BRANCH_SCALE = float(os.getenv("CELL_BRANCH_SCALE", 1.0))

# -------- Reliability-aware Dynamic TGFE (RDTGFE) --------
RELIABILITY_LOGIT_SCALE = float(os.getenv("RELIABILITY_LOGIT_SCALE", 1.0))
MISSING_RELIABILITY_FLOOR = float(os.getenv("MISSING_RELIABILITY_FLOOR", 0.05))
RELIABILITY_LOSS_COEFF = float(os.getenv("RELIABILITY_LOSS_COEFF", 0.05))

# -------- 元验证与早停 --------
VAL_CELL_RATIO = 0.20
EARLY_STOP_PATIENCE = 50

# -------- 标签阈值设置 --------
USE_BINARY_THRESHOLD = True
BINARY_THRESHOLD = -0.7569

# 兼容旧的三段式标签划分逻辑
POS_THRESHOLD = -0.7569
NEG_THRESHOLD = -0.7569
DROP_NEUTRAL = True

# -------- 向量文件路径 --------
DRUG_EMBED_PATH = os.getenv("DRUG_EMBED_PATH", "ensem_emb_drug_biobert.pickle")
CELL_EMBED_PATH = os.getenv("CELL_EMBED_PATH", "ensem_emb_cellline_biobert.pickle")
DRUG_MOL_EMBED_PATH = os.getenv("DRUG_MOL_EMBED_PATH", "drug_graph_feats.pkl")
CELL_FEAT_PATH = os.getenv("CELL_FEAT_PATH", "cell_extra_feats_fixed.pkl")

# 路径别名，兼容其它文件
DRUG_LLM_EMBED_PATH = DRUG_EMBED_PATH
CELL_LLM_EMBED_PATH = CELL_EMBED_PATH

# 仅用于向后兼容，实际维度由数据自动推断
INPUT_DIM = 3073

# -------- CTD / KG-guided semantic-molecular alignment --------
USE_KG_ALIGN = os.getenv("USE_KG_ALIGN", "0") == "1"
KG_MECHANISM_PATH = os.getenv(
    "KG_MECHANISM_PATH",
    "data/kg_ctd_improved_all/cid_mechanism_ctd_improved.csv",
)
KG_MECHANISM_TYPE = os.getenv("KG_MECHANISM_TYPE", "gene_pathway")
KG_BETA = float(os.getenv("KG_BETA", 0.05))
KG_RANDOM_ALIGN = os.getenv("KG_RANDOM_ALIGN", "0") == "1"
KG_ALIGN_SCOPE = os.getenv("KG_ALIGN_SCOPE", "support_query")
