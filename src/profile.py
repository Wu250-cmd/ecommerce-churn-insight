"""⑤ 大模型生成用户画像文本（DeepSeek / 通义 / 离线模板兜底）。

默认离线模板模式，无需任何 API Key；配置 provider 与 Key 后可切换真实大模型。
"""
import requests
import pandas as pd
import config


def _value_level(monetary, q75, q50, q25):
    if monetary >= q75:
        return "高价值"
    if monetary >= q50:
        return "中高价值"
    if monetary >= q25:
        return "中等价值"
    return "低价值"


def _active_level(recency_days):
    if recency_days <= 30:
        return "近期活跃"
    if recency_days <= 90:
        return "活跃度一般"
    return "已沉睡"


def _template_profile(row, thresholds):
    q75, q50, q25 = thresholds
    level = _value_level(row["monetary"], q75, q50, q25)
    active = _active_level(row["recency_days"])
    state = "已流失" if int(row["churn"]) == 1 else "仍活跃"
    return (
        f"{level}客户，{active}，{state}。"
        f"累计消费£{row['monetary']:.0f}，共{int(row['frequency'])}次下单，"
        f"最近一次购买距今{row['recency_days']:.0f}天，"
        f"平均客单价£{row['avg_order_value']:.0f}，"
        f"购买过{int(row['n_products'])}种商品，"
        f"历史取消订单{int(row['return_count'])}次。"
    )


def _call_deepseek(prompt: str):
    if not config.DEEPSEEK_API_KEY:
        return None
    resp = requests.post(
        f"{config.DEEPSEEK_BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {config.DEEPSEEK_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": config.DEEPSEEK_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 200,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _call_dashscope(prompt: str):
    if not config.DASHSCOPE_API_KEY:
        return None
    resp = requests.post(
        "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {config.DASHSCOPE_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": config.DASHSCOPE_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 200,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def generate_profiles(labeled_df: pd.DataFrame, top_n=None, use_template=False) -> pd.DataFrame:
    """为高价值客户生成画像文本表（CustomerID, profile_text, churn, monetary）。"""
    top_n = top_n or config.PROFILE_TOP_N
    high = labeled_df.sort_values("monetary", ascending=False).head(top_n).copy()

    provider = "template" if use_template else config.LLM_PROVIDER
    if provider in {"deepseek", "dashscope"}:
        high = high.head(min(top_n, config.LLM_API_MAX_CALLS))
        print(f"[profile] API 模式({provider})，为控制成本仅处理前 {len(high)} 名。")

    thresholds = (
        high["monetary"].quantile(0.75),
        high["monetary"].quantile(0.50),
        high["monetary"].quantile(0.25),
    )

    rows, api_fail = [], 0
    for _, row in high.iterrows():
        text = _template_profile(row, thresholds)
        if provider in {"deepseek", "dashscope"}:
            prompt = (
                "根据以下电商客户的交易特征，用一句简洁中文概括其用户画像"
                "（不超过80字，不要虚构信息）：" + text
            )
            try:
                api_text = (
                    _call_deepseek(prompt) if provider == "deepseek" else _call_dashscope(prompt)
                )
                if api_text:
                    text = api_text
            except Exception:
                api_fail += 1
        rows.append({
            "CustomerID": row["CustomerID"],
            "profile_text": text,
            "churn": int(row["churn"]),
            "monetary": float(row["monetary"]),
        })

    if provider in {"deepseek", "dashscope"}:
        print(f"[profile] API 调用失败降级模板 {api_fail}/{len(rows)} 条。")
    print(f"[profile] 已生成 {len(rows)} 条用户画像（provider={provider}）。")
    return pd.DataFrame(rows)
