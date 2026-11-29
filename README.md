# 多模态融合网络流量分类模型

基于多模态融合的网络流量恶意检测模型：79 维统计特征 + 中文模板文本两种模态，在 LLM 外部融合后分类，并支持开集未知攻击检测。项目核心问题是「**LLM 主干能否带来开集增益**」——四条主结论已冻结为 [docs/claims.md](docs/claims.md) v2.7（tag `claims-v2.7-frozen`）。

**复现只有一个人口：[REPRODUCE.md](REPRODUCE.md)**（环境、组件来源、C-01–C-35 逐条命令、容差与排查）。

## 阅读路径

| 你想… | 去哪里 |
|---|---|
| 看结论（35 条，含状态与边界） | [docs/claims.md](docs/claims.md)（唯一登记处） |
| 复现结果（无需 GPU 的最小路径约 30 分钟） | [REPRODUCE.md](REPRODUCE.md) §0.4 |
| 理解方法与原理 | [docs/theory.md](docs/theory.md)、[docs/原理图_mermaid.md](docs/原理图_mermaid.md)、[docs/数据集处理流程图_mermaid.md](docs/数据集处理流程图_mermaid.md) |
| 读论文草稿 | `docs/chapters/`（第 1–9 章） |
| 查历史记录与旧口径 | `docs/history/`、`docs/archive/` |
| 查产物有效性 | [artifacts/README.md](artifacts/README.md) 与 `artifacts/ledger.csv` |
| 查编号/符号含义 | [docs/symbols.yaml](docs/symbols.yaml)（唯一注册处；AI 会话必读） |

## 研究结论（4 条，已冻结 2026-11-22）

**统一口径**：单数据集 **CSE-CIC-IDS2017**（`dataset_200 / split_openset_0`），10 个已知类 + 留出 `Web Attack` 作为未知；79 维数值特征 + 20 字段中文模板文本；编码器为 BERT-base（A3）与 Qwen2.5-1.5B（A0\*）。

| 贡献 | 结论 | 状态 | 主要产物 |
|---|---|---|---|
| **C1** | LLM 作文本编码器，相对 BERT 无可检测的 OOD 增益 | 未支持（+1.87pp，95% CI [−8.85, +12.59] 跨零） | `results/2026-11-03/` |
| **C2** | 文本是数值特征的模板化重编码，独立增量未检出超过约 **6%** | 部分证实（去文本会掉点：冗余 ≠ 无效） | `results/2026-11-19/e8_audit*`、`results/2026-11-20/{e10_*,e11_*}` |
| **C3** | LLM 语义原型在零样本 / 少样本 / 开集上均未达预注册门槛 | 未支持（三个编码器空间 × k∈{1,5,10,20} 全负） | `results/2026-11-20/{e3_e4_bert,e5_qwen,e6_*,e9_qwen7b}` |
| **C4** | 成本-精度前沿在 79 维 MLP 处饱和（约 1040× 延迟换 +0.85pp） | 已证实（描述性） | `results/2026-11-20/c4_latency/` |

口径纪律：AUROC 以未知为正类；α/τ 只在 val 上选；负结论只能写「未支持 / 不可区分」，不得反向断言。逐条编号、边界与状态以 [docs/claims.md](docs/claims.md) 为唯一登记处。

## 模型变体（6 变体故事线）

> 架构（路线 B）：`use_llm=True` 时 LLM 文本编码路径优先，BERT 分支被绕过；融合在 LLM 外部完成。

| 变体 | 数值 | 文本来源 | LLM / LoRA | 角色定位 |
|------|------|---------|-----------|---------|
| A3 | ✓ | BERT（768维） | ✗ | **基线**：数值+BERT，纯 MLP 分类 |
| A0 | ✓ | LLM 文本编码（1536维） | ✓ / 全冻结 | 旧用法对照（无 LoRA，BERT 闲置） |
| A0\* | ✓ | LLM 文本编码（1536维） | ✓ / **LoRA** | ★ 新方案核心：LLM 作文本编码器 + 领域适配 |
| A0_frozen | ✓ | LLM 文本编码（1536维） | ✓ / 全冻结 | LoRA 对照组（与 A0\* 比 LoRA 增益） |
| A0\*_no_num | ✗ | LLM 文本编码（1536维） | ✓ / LoRA | 模态贡献：仅文本 |
| A0\*_no_text | ✓ | 无 | ✗ | 模态贡献：仅数值 |

六变体回答四个递进问题：① LLM 作文本编码器行不行（A0\* vs A3）；② 旧用法是「放错位置」而非「LLM 没用」（A0\* vs A0）；③ LoRA 领域适配有无用（A0\* vs A0_frozen）；④ 数值/文本各自贡献（A0\* / A0\*_no_num / A0\*_no_text）。

## 快速开始

```bash
# 1) 环境安装（conda + pip + 镜像加速，完整步骤）
#    见 REPRODUCE.md §3；验证：REPRODUCE.md §3.2 版本自检
conda create -n multimodal-fusion python=3.10 -y && conda activate multimodal-fusion
pip install -r requirements.txt

# 2) 基座权重（约 400MB + 3GB，内置 hf-mirror 加速）
python tools/download_bert.py
python tools/download_qwen.py

# 3) 数据与资产：原始 CSV 不入库；最小复现数据包随 Release stage-1-frozen 发布
#    split_openset_0.tar.gz(19MB) / ood_reports.tar.gz / saved_ood_heads.tar.gz + SHA256SUMS
#    下载后按 REPRODUCE.md §2.2 验收哈希

# 4) 最小验证（30 分钟，无需 GPU）
#    见 REPRODUCE.md §0.4

# 5) 从零训练闭集（需 GPU；主口径 dataset_200 / split_0）
export PY=/root/miniconda3/bin/python   # 非交互 SSH 下 python 不在 PATH
$PY scripts/data_cleaning.py
$PY scripts/extract_subset.py --mode balanced --total_samples 9999 --dataset_id 200 --random_state 42
$PY scripts/split_modality.py --dataset_id 200 --input_csv processed_dataset/dataset_200.csv \
    --test_size 0.2 --val_size 0.1 --random_state 42
$PY scripts/make_openset_split.py --dataset_id 200 --source_split_id 0 --hold_out_classes 10 \
    --simulated_unknown_ratio 0.1 --val_unknown_count 50 --allow_mixed_calibration
$PY scripts/validate_inputs.py --dataset_id 200    # 必须全通过再往下训
$PY scripts/train.py --dataset_id 200 --split_id 0 --variant A3          # 无 LLM 基线，最快
$PY scripts/train.py --dataset_id 200 --split_id 0 --variant "A0*"       # 需 GPU；A0* 必须加引号
$PY scripts/test_model.py --dataset_id 200 --split_id 0 --model_id <model_id>
```

验收：`split_data/dataset_200/split_openset_0/` 下 train/val/test = **6362 / 960 / 2040**（test 含 163 模拟未知 + 222 真实未知）。

> **口径警告**：主口径固定为 `dataset_200` + `split_openset_0`。`split_data/` 下的 `dataset_0/2/3/4/5`（12/15 类）是 2026-08 旧口径，**不得**用于复现本仓库任何结论。`docs/commands.md` 是旧口径快照，主口径命令以 REPRODUCE.md 为准。

## 目录结构

```
Multimodal-Fusion-Model/
├── README.md                  # 本文件：项目定位 + 阅读路径 + 快速开始
├── REPRODUCE.md               # 唯一复现入口（L0–L3 分级，逐条命令）
├── requirements.txt
├── main.py / run.py           # 运行入口与运行记录封装
├── scripts/                   # 实验脚本（数据清洗/划分/训练/测试/OOD/解释/评测）
├── src/                       # 核心源码（数据加载、编码器、融合、OOD 头、解释检索）
├── utils/                     # 共享工具（flow_features 单一真相源、口径校验、运行记录）
├── config/                    # 标签配置
├── tools/                     # 基座模型下载
├── tests/                     # 测试套件
├── docs/                      # 全部文档
│   ├── README.md              # 文档索引
│   ├── claims.md              # 结论唯一登记处（C-01–C-35）
│   ├── claims_v2.7_frozen.md  # 冻结基线副本
│   ├── 00-必读-执行总纲*.md    # 项目总纲（E12/E13 预注册依据）
│   ├── theory.md / 研究思路与论证链.md
│   ├── run_tracker_usage.md   # 运行记录规范
│   ├── 原理图_mermaid.md / 数据集处理流程图_mermaid.md
│   ├── chapters/              # 论文章节草稿（第1–9章、全文v1）
│   ├── history/               # 历史记录（Phase1 旧口径、8月调研、旧版指南）
│   └── archive/               # 旧版复现文档（以 REPRODUCE.md 为准）
├── artifacts/                 # 产物台账（ledger.csv + README，唯一有效性依据）
├── results/                   # 各批次结果与汇总（含论文图表脚本）
├── _archive/                  # 归档件（已废弃脚本，不入仓库视图）
├── data_processing/           # 原始数据集（手动放入，不入库）
├── processed_dataset/ split_data/ saved_models/ saved_ood_heads/
├── ood_reports/ test_reports/ explanation_results/ logs/   # 自动生成
```

## 注意事项

- **硬件**：训练 Qwen2.5-1.5B 需 ≥16GB 显存 GPU；L0/L1 级复核与多数汇总重算仅 CPU 即可。
- **主键体系**：`dataset_id`（数据集子集）→ `split_id`（划分）→ `model_id`（训练产物），目录依次为 `processed_dataset/` → `split_data/` → `saved_models/`。
- **运行记录**：所有实验经 `run.py` 封装运行，记录入 `run_history/`（规范见 [docs/run_tracker_usage.md](docs/run_tracker_usage.md)）。
- **测试**：`python -m pytest tests/test_project.py -v`。
- **日志**：各阶段自动写入 `logs/` 子目录（subset/split/training/ood_* 等），产物登记见 `artifacts/`。

## 适用边界

- **少样本线已检验且为负**：三个嵌入空间 × k∈{1,5,10,20} × 5 seed，语义原型增益未达预注册门槛（C-20 未支持）。
- 主结论来自**单一数据集**、**单一留出家族**（Web Attack）、单模板文本；不得外推为「通用未知检测」或「跨数据集泛化」。
- **未做人类评测**：解释层只报客观指标，不写 `actionability` / `sufficiency` 的正向结论。
- 扩展项 E12（第二数据集）/ E13（非 Qwen 家族）在 [docs/claims.md](docs/claims.md) 登记为 `待检验`，不影响上述四条。

## 生成物台账

`saved_models/`、`saved_ood_heads/`、`test_reports/`、`ood_reports/` 中哪些产物有效、哪些仅为历史证据，统一以 [artifacts/README.md](artifacts/README.md) 与 `artifacts/ledger.csv` 为准。审查代码或引用历史指标前请先读台账。
