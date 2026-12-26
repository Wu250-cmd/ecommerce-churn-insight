"""全局配置：路径、时间窗口、模型与外部服务参数。

所有可调参数集中在此，便于复现实验与报告对齐。
"""
from pathlib import Path
import os

# ---------------- 路径 ----------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
CHROMA_DIR = DATA_DIR / "chroma_db"

# 数据集存放说明：将 UCI Online Retail II 的 xlsx 放入 data/ 下，
# 支持单文件（含两个 sheet）或两个分年份文件。
RAW_XLSX_CANDIDATES = [
    "online_retail_II.xlsx",
    "Online Retail II.xlsx",
    "online_retail_II_2009-2010.xlsx",
    "online_retail_II_2010-2011.xlsx",
]
RAW_CSV_CANDIDATES = ["online_retail_II.csv", "online_retail_II_uci.csv"]

# ---------------- 时间窗口（相对数据集末尾） ----------------
# 落地阶段①确认口径：特征观察期 10 个月，流失结果期 2 个月。
# 从数据集最大日期往前推 12 个月：
#   特征期 = [max_date - 12个月, max_date - 2个月)
#   结果期 = [max_date - 2个月, max_date]
FEATURE_WINDOW_MONTHS = 10
OUTCOME_WINDOW_MONTHS = 2

# 流失标签口径：特征期有购买、结果期无购买 => churn = 1
# 说明：仅纳入在特征期出现过且数据量足够的客户。

# ---------------- 流失预测模型 ----------------
RANDOM_SEED = 42
TEST_SIZE = 0.2
LGBM_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 20,
    "reg_lambda": 1.0,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbosity": -1,
}
SHAP_SAMPLE_N = 300  # SHAP 解释抽样数，控制耗时

# ---------------- 大模型画像（可选） ----------------
# provider: deepseek | dashscope | template
# template 为离线兜底，无需任何 Key
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "template").strip().lower()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
DASHSCOPE_MODEL = "qwen-plus"

# 画像生成范围：按消费金额排序取前 N 名高价值客户
PROFILE_TOP_N = 2000
# API 模式下最多调用次数（控制成本与时长），模板模式不受此限制
LLM_API_MAX_CALLS = 100

# ---------------- 向量检索 ----------------
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LOOKALIKE_TOP_K = 5  # 每个流失客户检索的相似活跃客户数

# ---------------- 可视化 ----------------
FIG_DPI = 130
