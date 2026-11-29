# Phase 1 历史记录（2026-09 旧口径存档）

> 本文件由 README.md 迁出（2026-11-29）。内容为 dataset_3/dataset_0 旧口径的历史命令、
> OOD 流水线 BUG 清单与生成式路由放弃决策，仅供追溯。现行口径与命令以 REPRODUCE.md 为准。

## Phase 1: 开集未知攻击检测

> ⚠️ **本节是 2026-09-03 的历史记录，命令用 `dataset_3`，与当前主口径不一致，仅存档**。主口径（`dataset_200 / split_openset_0`）的开集命令见 [`REPRODUCE.md`](REPRODUCE.md) §1–2。

> **更新（2026-11-03）**：A3 对照实验已在 `dataset_200` / `split_openset_0` 上完成（3 主干 × 3 头），结论为「A3 与 A0\*_no_num 统计上不可区分；与 A0\* 呈 AUROC 更高 / 低误报召回更低的 trade-off」，详见 `docs/stage_conclusion_20261103.md`。本节其余内容（dataset_3 命令、08-28 失效运行、脚本 BUG 清单）是 2026-09-03 的历史记录，与当前口径不一致，待重写。

> **状态（2026-09-03，历史）**：本阶段对应项目 Phase 1 主假设——「开集（未知攻击）场景下，以 LLM 作文本编码器的主干（A0\*）融合特征，比无 LLM 主干（A3）具有更好的分布外（OOD）可分性，从而在 **Unknown F1 / AUROC** 上显著更优」。写下这段时该假设**尚未被有效验证**（2026-08-28 的一次探索性运行因 OOD 脚本集成缺陷 `unknown_f1=0.0` 已失效）；**该假设已于 2026-11-03 用 A3 对照检验，结论见上方更新与 `docs/stage_conclusion_20261103.md`**。
>
> **方法调整（重要）**：原计划中「未知样本交由 LLM 生成式路由做语义推理」的设计存在**结构性缺陷**（闭集 `argmax` 永远无法输出 `unknown`，见下方 BUG D），已决定**放弃生成式路由**，改为更干净、可直接支撑假设的方案：**所有主干共用同一个原型距离 OOD 头，公平对比「主干特征质量」**（A3 vs A0_frozen vs A0\*）。

### 核心架构：共享 OOD 检测头（原型距离）

OOD 检测头基于**类原型距离**检测未知样本；同一套头分别接在不同主干的融合特征上，比较的是「主干特征本身的 OOD 可分性」而非检测算法。

```
任一主干 (A3 / A0_frozen / A0*) 的融合特征 (batch, D维)
  │
  ├── OOD 头：计算与每个已知类原型的 distance
  ├── distance → 温度缩放 → softmax → 已知类概率
  ├── 最小 distance > 自适应阈值? → 标记为 unknown
  │
输出: {distances, scores, unknown_mask, pred_labels}
```

**关键设计**：
- **可训练原型**：每个已知类一个可学习的原型向量（`nn.Parameter`）
- **距离度量**：支持欧氏距离/余弦距离/马氏距离
- **自适应阈值**：在验证集上搜索最优 F1 对应的阈值
- **Center-Loss**：训练时拉近同类特征与原型的距离
- **OOD 来源**：用 `make_openset_split.py` 的**留出类别**策略（真实分布偏移），而非随机打标

### 历史记录：OOD 流水线集成缺陷（2026-09 已修复，仅留档）

| BUG | 位置 | 问题 | 后果 |
|-----|------|------|------|
| A | `train_ood_head.py` 165–168/177；`run_ood_routing.py` 320–324/357 | `collate_fn(use_llm=False)` 且只传 `(stat, bert)`，**未传 `input_ids`** | A0\*/A0_frozen 的 LLM 文本分支取不到 input_ids，文本张量退化为**全零**，OOD 流水线里实际只用数值特征（根因） |
| B | 两脚本 `variant_configs` 仅含 A0/A1/A2/A3 | 缺 A0\*/A0_frozen/A0\*_no_num/A0\*_no_text | 无法对比 A0\* vs A3 |
| C | 两脚本 DataLoader 全 `use_llm=False` | 无 input_ids 产出 | 与 BUG A 同源 |
| D | `run_ood_routing.py` 把 unknown 交给 `llm_model.predict()`（闭集 argmax） | 只能输出 0..K-1 已知类，**永不输出 unknown** | 生成式路由结构不可行 → 已决定放弃，改 OOD 头特征质量对比 |

> 上述缺陷已于 2026-09 修复。截至 2026-11 已产出 43 个 backbone、86 个 OOD 头与 237 份路由报告，C1（C-25）的 A3 对照即在此基础之上完成。下方「执行步骤」为历史命令；现行命令见 `docs/commands.md` 与 `how_to_run.md`。

### 执行步骤（历史命令，保留用于追溯）

> 通过直接脚本 CLI 调用。`<A3_id>`、`<A0*_id>`、`<ood_id>` 为前序步骤真实目录名。**注意：本节命令对应 2026-09 的 dataset_3（15 类）/ dataset_0（12 类）旧口径，现行主口径为 `dataset_200` / `split_openset_0`（10 类 + Web Attack 未知），开集流程见 `docs/commands.md`。**

#### Step 1 — 构造开集数据（留出类别→unknown）

```bash
$PY scripts/make_openset_split.py --dataset_id 3 --source_split_id 0 --simulated_unknown_ratio 0.3
```

产物：`split_data/dataset_3/split_openset_0/`（train/val 不含未知，test 含 `unknown`）

#### Step 2 — 训练 OOD 检测头（在 A3 / A0_frozen / A0\* 主干上各训一个）

```bash
# 先确保对应闭集主干已训好存档
$PY scripts/train_ood_head.py --model_id <A3_id>       --dataset_id 3 --split_id 0 --variant A3
$PY scripts/train_ood_head.py --model_id <MODEL_ID>      --dataset_id 3 --split_id 0 --variant "A0*"
$PY scripts/train_ood_head.py --model_id <A0_frozen_id> --dataset_id 3 --split_id 0 --variant A0_frozen
```

产物：`saved_ood_heads/ood_<id>/`（原型向量 + 阈值）

#### Step 3 — 评测（OOD 头特征质量对比）

```bash
$PY scripts/run_ood_routing.py \
    --backbone_model_id <A0*_id> \
    --ood_id <ood_id> \
    --dataset_id 3 --split_id 0
```

产物：`ood_reports/ood_routing_<时间戳>.json`（Unknown F1 / AUROC / Macro-F1 / Recall）

#### Step 4 — 生成汇总报告

```bash
$PY scripts/report_generator.py
```

产物：
- `openworld_summary.csv` 按主干汇总对比
- `openworld_experiment_summary_<ts>.md` 可读 Markdown 报告
- `openworld_metrics_<timestamp>.json` 结构化指标

### 核心评估指标

| 指标 | 说明 |
|------|------|
| Macro-F1 | 已知类 + unknown 宏平均 F1 |
| **Unknown F1** | 将 unknown 视为正类的 F1（**核心指标**） |
| Unknown Recall | 未知攻击被正确检测的比例 |
| **AUROC** | 阈值无关的 OOD 可分性（推荐主报） |
| Known Macro-F1 | 确认「开集不损闭集」 |

