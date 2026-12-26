# 🛒 电商用户流失预警与精细化运营

> 《大数据应用综合实习 II》实践项目 · 选题方向：实习岗位实际需求（数据分析 / 用户增长实习生）
>
> 基于 UCI Online Retail II 真实交易数据，构建 **RFM + 行为特征 → 流失预测 → 大模型画像 → 向量库 lookalike 检索** 的完整闭环。

---

## 📁 一、目录结构

```
ecommerce-churn-insight/
├── README.md              # 本文件：部署与运行说明
├── requirements.txt       # 依赖清单
├── .gitignore
├── config.py              # 全局配置（路径 / 时间窗口 / 模型参数）
├── data/                  # 数据集存放（需自行下载，见第二节）
├── outputs/               # 运行产物（自动生成的图表与结果表）
├── src/
│   ├── clean.py           # 数据加载与清洗
│   ├── feature.py         # RFM + 行为特征工程
│   ├── label.py           # 流失标签定义
│   ├── model.py           # LightGBM 流失预测 + SHAP 可解释
│   ├── profile.py         # 大模型 / 模板生成用户画像
│   ├── vector.py          # Chroma 向量化 + lookalike 检索
│   └── viz.py             # 可视化
└── main.py                # 主流程（一键运行）
```

## ⚙️ 二、环境安装

```bash
# 1. 进入项目目录
cd ecommerce-churn-insight

# 2. 创建虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. 安装依赖
pip install -r requirements.txt
```

## 📊 三、数据准备（重要）

本项目使用 **UCI Online Retail II** 真实数据集，需**自行下载**后放入 `data/` 目录：

| 项 | 说明 |
|---|---|
| 下载地址 | https://archive.ics.uci.edu/ml/datasets/online+retail+II |
| 直接文件链接 | https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip |
| 文件名 | `online_retail_II.xlsx`（解压后重命名） |
| 时间跨度 | 2009-12-01 ~ 2011-12-09（约 2 年） |
| 记录数 | 1,067,371 条交易明细 |
| 字段 | InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country |
| 许可 | CC BY 4.0（**必须署名**，见第七节） |

> 也支持放入两个分年份 xlsx（含 `2009-2010` / `2010-2011` 字样的文件名），代码会自动合并所有 sheet。

**没有数据时也可自检代码**：运行 `python main.py --demo`，会用内置模拟数据跑通全流程（模拟数据非真实数据，报告里不得使用）。

## ▶️ 四、一键运行

```bash
# 标准运行（使用 data/ 下的真实数据）
python main.py

# 仅用离线模板画像（无需任何 API Key）
python main.py --skip-llm

# 跳过向量检索（不安装 sentence-transformers/chromadb 时使用）
python main.py --skip-vector

# 代码自检（模拟数据）
python main.py --demo --skip-llm --skip-vector
```

## 🧩 五、模块与流程

```
原始交易 → ①清洗 → ②RFM+行为特征 → ③流失标签 → ④LightGBM+SHAP
        → ⑤大模型画像 → ⑥Chroma向量检索 → ⑦可视化与结论
```

**流失口径**（对齐开题方案）：从数据集末尾往前取 12 个月，前 10 个月为**特征观察期**，后 2 个月为**结果期**；特征期有购买、结果期无购买判定为流失（`churn=1`）。窗口可在 `config.py` 调整。

## 🤖 六、画像模式（可选）

默认 `template` 离线模板，**无需 API Key**。切换真实大模型：

```bash
# DeepSeek
export LLM_PROVIDER=deepseek
export DEEPSEEK_API_KEY=your_key_here
python main.py

# 通义千问
export LLM_PROVIDER=dashscope
export DASHSCOPE_API_KEY=your_key_here
python main.py
```

> API 模式下为控制成本，默认仅处理前 100 名高价值客户（`config.LLM_API_MAX_CALLS` 可调）；API 失败会自动降级为模板，不影响主流程。

## 📤 七、运行产物

| 文件 | 内容 |
|---|---|
| `outputs/user_features_labeled.csv` | 用户级特征与流失标签 |
| `outputs/model_metrics.csv` | 模型评估指标（AUC / Precision / Recall / F1） |
| `outputs/feature_importance.csv` | LightGBM 特征重要性 |
| `outputs/shap_importance.csv` | SHAP 可解释重要性 |
| `outputs/user_profiles.csv` | 用户画像文本 |
| `outputs/lookalike_results.csv` | 流失客户的相似活跃客户检索结果 |
| `outputs/*.png` | 流失率、RFM 散点、特征重要性等图表 |

## 📚 八、数据引用（课程要求：必须署名）

> Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C5CG6D

（许可证：CC BY 4.0）

## 🤝 九、AI 辅助使用说明（课程要求：如实填写）

> ⚠️ 以下内容为模板，请**根据你本人的真实使用情况修改**，切勿照抄虚假陈述。

| 项 | 说明（示例，需按实修改） |
|---|---|
| 使用的 AI 工具 | 如 CodeBuddy / 大模型对话工具 |
| 辅助环节 | 选题构思、代码骨架编写、调试、报告结构梳理 |
| 具体用途 | 生成代码框架与注释、解释报错、润色文字 |
| 占比程度 | 核心数据处理与结果验证由本人完成；AI 辅助部分均已理解与核验 |

## ❓ 十、常见问题

| 问题 | 解决 |
|---|---|
| 找不到数据文件 | 确认数据集已放入 `data/`，或 `--data-file` 指定绝对路径 |
| SHAP 图未生成 | 不影响主流程，检查 `shap` 版本即可 |
| 中文字体显示为方框 | 安装中文字体（如 Noto Sans CJK），或忽略（仅影响图表标签） |
| 向量检索跳过 | 安装 `sentence-transformers`、`chromadb`；首次运行会下载模型，需联网 |
