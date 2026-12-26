"""⑥ 用户画像向量化入 Chroma + lookalike 相似客户检索。

用途：为高价值流失客户，检索画像相似但仍活跃的客户，支撑精准挽留运营。
"""
from pathlib import Path
import pandas as pd
import config


def build_and_query(profiles_df: pd.DataFrame, output_dir=None) -> pd.DataFrame:
    """构建向量库并检索 lookalike，返回结果表。"""
    try:
        from sentence_transformers import SentenceTransformer
        import chromadb
    except ImportError as e:
        print(f"[vector] 依赖缺失，跳过向量检索：{e}")
        return pd.DataFrame()

    if profiles_df.empty:
        print("[vector] 画像为空，跳过。")
        return pd.DataFrame()

    # --- 1. 向量化（模型首次运行需联网下载，失败则优雅跳过，不影响主流程） ---
    try:
        encoder = SentenceTransformer(config.EMBEDDING_MODEL)
        texts = profiles_df["profile_text"].tolist()
        embeddings = encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    except Exception as e:
        print(f"[vector] Embedding 模型加载/编码失败，跳过向量检索：{e}")
        print("[vector] 提示：首次运行需联网下载模型，或设置 HF_ENDPOINT 镜像后重试。")
        return pd.DataFrame()

    # --- 2. 入 Chroma（重建集合保证可复现） ---
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    name = "user_profiles"
    try:
        client.delete_collection(name)
    except Exception:
        pass
    coll = client.create_collection(name)

    ids = [str(x) for x in profiles_df["CustomerID"]]
    metadatas = [
        {"churn": int(r.churn), "monetary": float(r.monetary)}
        for r in profiles_df.itertuples()
    ]
    coll.add(ids=ids, embeddings=embeddings.tolist(), metadatas=metadatas, documents=texts)
    print(f"[vector] 已写入 {len(ids)} 条画像向量。")

    # --- 3. 对高价值流失客户做 lookalike 检索 ---
    median = profiles_df["monetary"].median()
    churn_high = profiles_df[
        (profiles_df["churn"] == 1) & (profiles_df["monetary"] >= median)
    ]
    if churn_high.empty:
        print("[vector] 未找到高价值流失客户，跳过 lookalike。")
        return pd.DataFrame()

    id_to_idx = {cid: i for i, cid in enumerate(ids)}
    results = []
    for r in churn_high.itertuples():
        query_vec = embeddings[id_to_idx[str(r.CustomerID)]].tolist()
        res = coll.query(
            query_embeddings=[query_vec],
            n_results=min(config.LOOKALIKE_TOP_K, len(ids)),
            where={"churn": 0},  # 仅检索"仍活跃"客户
            include=["metadatas", "documents", "distances"],
        )
        for cid, meta, doc, dist in zip(
            res["ids"][0], res["metadatas"][0], res["documents"][0], res["distances"][0]
        ):
            results.append({
                "churned_customer": r.CustomerID,
                "lookalike_customer": cid,
                "similarity": 1 - dist,  # 余弦距离 -> 相似度
                "lookalike_monetary": meta["monetary"],
                "lookalike_profile": doc,
            })

    out_df = pd.DataFrame(results)
    if output_dir and not out_df.empty:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out / "lookalike_results.csv", index=False, encoding="utf-8-sig")
    print(f"[vector] lookalike 检索完成，共 {len(out_df)} 条结果。")
    return out_df
