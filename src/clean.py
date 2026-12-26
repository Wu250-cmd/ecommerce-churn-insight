"""① 数据加载与清洗。

数据源：UCI Online Retail II（英国非实体零售交易数据，2009-12 ~ 2011-12）。
用户需自行下载后放入 data/ 目录，详见 README。
"""
from pathlib import Path
import pandas as pd
import config

REQUIRED_COLS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
]

# 不同来源的数据集列名叫法不一致，统一映射到标准列名
COLUMN_ALIASES = {
    "invoice": "InvoiceNo", "invoiceno": "InvoiceNo", "invoice no": "InvoiceNo",
    "stockcode": "StockCode", "stock code": "StockCode",
    "description": "Description", "quantity": "Quantity",
    "invoicedate": "InvoiceDate", "invoice date": "InvoiceDate",
    "price": "UnitPrice", "unitprice": "UnitPrice", "unit price": "UnitPrice",
    "customerid": "CustomerID", "customer id": "CustomerID",
    "country": "Country",
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """将不同数据源的列名别名统一到标准列名（大小写/空格不敏感）。"""
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower()
        std = COLUMN_ALIASES.get(key)
        if std and std != col:
            rename[col] = std
    return df.rename(columns=rename) if rename else df


def find_raw_file(data_dir=None) -> Path:
    """在 data/ 下定位原始数据文件，找不到则返回 None。"""
    data_dir = Path(data_dir) if data_dir else config.DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)

    for name in config.RAW_XLSX_CANDIDATES:
        p = data_dir / name
        if p.exists():
            return p
    xlsx = sorted(data_dir.glob("*.xlsx"))
    if xlsx:
        return xlsx[0]

    for name in config.RAW_CSV_CANDIDATES:
        p = data_dir / name
        if p.exists():
            return p
    csv = sorted(data_dir.glob("*.csv"))
    if csv:
        return csv[0]
    return None


def _norm_customer_id(x):
    """CustomerID 在 xlsx 中常为 13085.0，统一为字符串 '13085'。"""
    if pd.isna(x):
        return None
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s or None


def load_raw_data(path=None) -> pd.DataFrame:
    """读取原始数据（xlsx 的所有 sheet 或 csv），统一列名与类型。"""
    path = Path(path) if path else find_raw_file()
    if path is None:
        raise FileNotFoundError(
            "未在 data/ 找到原始数据文件。请将 UCI Online Retail II 数据集"
            f"下载后放入 {config.DATA_DIR}，详见 README。"
        )

    if path.suffix.lower() in {".xlsx", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None)
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        df = pd.read_csv(path, encoding_errors="replace", low_memory=False)

    df.columns = [str(c).strip() for c in df.columns]
    df = _normalize_columns(df)
    missing = set(REQUIRED_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"原始数据缺少必需列：{sorted(missing)}；实际列：{list(df.columns)}")

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["CustomerID"] = df["CustomerID"].map(_norm_customer_id)
    # 标记取消单（InvoiceNo 以 C 开头），供退货率特征使用
    df["is_cancel"] = df["InvoiceNo"].str.upper().str.startswith("C")
    return df


def clean_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """剔除取消单/非正数数量与单价/缺失值/重复行，保留正常交易。"""
    df = raw_df.copy()
    n0 = len(df)

    df = df[~df["is_cancel"]].copy()
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df = df[df["CustomerID"].notna() & (df["Description"].notna()) & (df["InvoiceDate"].notna())]
    df = df.drop_duplicates(
        subset=["InvoiceNo", "StockCode", "InvoiceDate", "CustomerID", "Quantity", "UnitPrice"]
    )

    df["revenue"] = df["Quantity"] * df["UnitPrice"]
    df = df.sort_values("InvoiceDate").reset_index(drop=True)

    print(f"[clean] 原始 {n0:,} 行 -> 清洗后 {len(df):,} 行（剔除 {n0 - len(df):,} 行）")
    return df


def get_customer_returns(raw_df: pd.DataFrame) -> pd.DataFrame:
    """统计每个客户的取消单次数，作为'退货次数'特征。"""
    cancels = raw_df[raw_df["is_cancel"] & raw_df["CustomerID"].notna()].copy()
    if cancels.empty:
        return pd.DataFrame(columns=["CustomerID", "return_count"])
    out = (
        cancels.groupby("CustomerID")
        .size()
        .rename("return_count")
        .reset_index()
    )
    return out
