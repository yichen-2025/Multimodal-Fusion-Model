# 结论登记（claims.md）

> 本文件是**对外结论的唯一登记处**。写摘要、汇报、论文、周报之前先在这里核对状态；
> 引用任何结论都必须带 `C-xx` 编号与状态，并附产物路径。
> 产物是否可用以 `artifacts/ledger.csv` 为准：只有 `active` 的产物能支撑结论，
> `deprecated` 只能作为历史证据。

> 🔒 **冻结声明（2026-11-22，v2.7 基线）**
> 本文件 v2.7 的全部条目（C-01–C-30）与其数值已冻结为论文主结论基线，用于提交与审稿。
> - 冻结副本：`docs/claims_v2.7_frozen.md`；git tag：`claims-v2.7-frozen`
> - 冻结范围：`dataset_200 / split_openset_0` 口径下已登记的全部结论与边界
> - 后续扩展条目 **C-31（跨数据集复现）/ C-32（模型家族）** 为新增登记，状态一律从「待检验」起
> - **禁止**为迁就新结果回改 C-01–C-30 的数值、状态或边界；如需推翻，必须新立条目并写明冲突

## 0. 状态定义与引用规则

| 状态 | 定义 | 允许的表述 |
|---|---|---|
| **已证实** | 有预注册口径、可复现产物，且有统计检验/置信区间支持该方向 | 可直接陈述，但必须同时给出效应量与区间 |
| **已证实（负向上界）** | 负结果专用：预注册 margin 已锁定，且 95% CI **上界严格小于** margin，即"超过门槛的效应"被排除 | 必须写"效应 ≤ 上界值"并附 margin、CI 与估计器档；**禁止**写"等价""无差异"，除非另做正式等价性检验 |
| **未支持** | 检验已做，但方向不支持、或两组统计上不可区分；**不等于"相反结论成立"** | 只能写"不支持 / 不可区分"，禁止反向断言 |
| **待检验** | 尚无预注册口径或产物 | 只能写"待检验"，不得进入摘要与标题 |

补充规则：

- 描述性事实（如"闭集已到天花板"）标 `已证实（描述性）`，不附带统计显著性含义。
- 负向条目（C-33–C-35）由既有产物**派生**，不新增实验、不改门槛；只能引用其登记的上界，不得反向当作"正向已证实"。
- 统一口径：`dataset_200 / split_openset_0`，`test_samples=2040`（已知 1655 + 未知 385 = 真实 222 + 模拟 163）。
  跨数据集、多未知家族的结论必须另立条目，不得沿用本口径的数字。
- 比值型指标一律同时给分子/分母（72 条子集中 1 条 ≈ 1.39pp）。

## 1. 闭集与融合设计

| ID | 结论 | 状态 | 证据（数值｜产物） | 边界 |
|---|---|---|---|---|
| C-01 | 闭集分类已到天花板，4 个 A0\* 变体无可区分差距 | 已证实（描述性） | accuracy 0.9915–0.9944（seed 42/123/456）｜`test_reports/report_*.json`（26 份 active）、`docs/stage_conclusion_20261027.md` §2 | 仅 `dataset_200 / split_0` 闭集口径 |
| C-02 | A3（BERT+数值、无 LLM）闭集比 A0\* 系低 1–2pp | 已证实（描述性） | 0.9703 / 0.9846 / 0.9813 vs 0.9923（A0\*_no_num）、0.9934（A0\*）｜`saved_models/model_3001`–`3003`、`docs/stage_conclusion_20261103.md` §3 | 未调参、未调阈值（按红线） |
| C-03 | 数值模态在 OOD 检测上带来增益 | **未支持** | concat 与纯文本：`auroc_genuine` −2.36pp [−3.65, −1.11]，但 `tpr@fpr=1%` +3.55pp [+0.99, +5.93]、`unknown_recall_simulated` +5.11pp [+1.66, +8.96]，两口径方向相反｜`results/2026-10-28/bootstrap_ood_ci_20261028.json`、`results/2026-10-28/ood_multiseed_summary_20261028.json` | 不得表述为"数值模态无效"，只能说无变体双口径同时占优 |
| C-04 | 纯文本（无数值）在 OOD 上整体更优 | **未支持** | 同上：纯文本仅赢 AUROC 一侧，低 FPR 与模拟未知召回均落后｜`results/2026-10-28/bootstrap_ood_ci_20261028.json` | 与 C-03 互为镜像，两条都只能写"无单一排序结论" |

## 2. LLM 是否提升检测（A3 对照）

| ID | 结论 | 状态 | 证据（数值｜产物） | 边界 |
|---|---|---|---|---|
| C-05 | LLM 主干能提升 OOD 检测 | **未支持** | A3 − A0\*_no_num：`auroc_genuine` −0.28pp [−1.41, 0.71]、`tpr@fpr=1%` −2.16pp [−4.03, 0.00]、`unknown_recall_simulated` +0.82pp [−1.72, 3.25]，三项含 seed CI 全跨零｜`results/2026-11-03/bootstrap_ood_ci_with_a3.json`、`docs/stage_conclusion_20261103.md` §5–§6 | 仅 A3 vs A0\*_no_num 可比；A3 vs A0\* 不适用"无差异"表述 |
| C-06 | A3 与 A0\*（concat）是 trade-off，不是单向占优 | 已证实 | `auroc_genuine` A3 +2.08pp [1.16, 2.99]；`tpr@fpr=1%` A3 −5.71pp [−7.50, −3.15]；`unknown_recall_simulated` A3 −4.29pp [−8.17, −0.77]｜`docs/stage_conclusion_20261103.md` §5、`results/2026-11-03/bootstrap_ood_ci_with_a3.json` | 两组 CI 均不跨零且方向相反 |
| C-07 | 只报 AUROC 会高估 A3 的部署价值 | 已证实（方法学） | 同一批报告：AUROC 上 A3 占优、低 FPR 操作点上 A3 明显落后｜`results/2026-11-03/ood_multiseed_with_a3.json` | 对外必须 AUROC 与 `tpr@fpr=1%` 成对给出 |
| C-08 | 低 FPR 与模拟未知召回是共同短板 | 已证实（描述性） | `tpr@fpr=1%` 0.027–0.084；`unknown_recall_simulated` 0.039–0.127（A0\*_attn 最高 0.1268）｜`docs/stage_conclusion_20261027.md` §3、`docs/stage_conclusion_20261103.md` §4 | 按红线不调 `distance_type` / `temperature` / 阈值来遮掩 |
| C-09 | 混合 `unknown_recall`（真实未知 + 模拟未知）可当作真实 OOD 能力 | **未支持** | 台账中 144 份 OOD 报告因旧划分缺 `unknown_origin` 仍为 `deprecated`；活跃开集划分才可分解 genuine/simulated｜`artifacts/ledger.csv`（`kind=split`、`kind=ood_report`）、`artifacts/README.md` | 引用旧报告必须标注"deprecated，混合口径" |
| C-10 | 同一 backbone 上换 head seed 会明显改变结论 | **未支持** | head 极差：`auroc_genuine` ≤0.00014（≤0.014pp），多数工作点指标极差为 0｜`docs/stage_conclusion_20261027.md` §3.1、`results/2026-10-28/ood_head_seed_summary.csv` | 例外：`A0*_add` 的 `unknown_recall_simulated` head 极差 0.00613，单头数值需带 seed 波动 |
| C-25 | **G1 终局**：LLM 主干（`A0*` 系）相对最佳 no-LLM 变体在 `tpr@fpr=1%` 上无可检测增益 | **未支持** | `best_llm = A0*` 0.0878 ± 0.0079（n=5）vs `best_no_llm = A3` 0.0691 ± 0.0920（n=5）：`A0* − A3` = +1.87pp，配对 t-CI [−8.85, +12.59] 跨零、bootstrap（B=4000，sample+seed）p=0.549；未过“≥2pp 且 CI 不重叠”门槛，也未确认方向相反｜`results/2026-11-03/ood_multiseed_fair_encoder_n5.json`、`bootstrap_ood_ci_fair_encoder_n5.json`、`ood_fair_encoder_table_n5.md` §2 | 仅 `dataset_200 / split_openset_0`、单 Web Attack 家族。**本阶段不再新增检测变体**：`A3_ft`（BERT 联合微调）未参评——训练时的文本特征是离线预算的 `bert` 向量，`BertEncoder.forward` 带 `@torch.no_grad()`，`save_pretrained` 也不落 BERT 权重，加 `trainable` 开关只会得到一个与 `A3` 数值等价的假变体；`A0*_cti` 因 `dataset_200` 无文本列未做 |

## 3. ATT&CK 映射与检索

| ID | 结论 | 状态 | 证据（数值｜产物） | 边界 |
|---|---|---|---|---|
| C-11 | 检索显著优于 LLM 自选技术 | 已证实 | 同一批 72 条：检索 61/72（0.8472）vs LLM 40/72（0.5556），并集 67/72（0.9306），`both=34` / `rag_rescues=27` / `rag_hurts=6` / `neither=5`，McNemar 精确检验 p=0.000324｜`explanation_results/eval_mapping_hybrid_20261027_094918.json`、`docs/stage_conclusion_20261027.md` §4 | 检索不进 known 判类路径，避免污染闭集指标 |
| C-12 | 检索 84.9% 在更大候选库上依然成立 | **未支持** | 7 条库 0.8494（家族 0.9505）→ 10 条 0.4220（家族 0.9471）→ 22 条 0.3331（家族 0.7490）｜`results/2026-10-28/cti_kb_scale_{a,b,c}.json`、`cti_kb_scale_summary_20261028.json` | 对外必须连知识库规模一起报；不得称"开放候选集上的检索能力" |
| C-13 | LLM 可直接指派 ATT&CK 技术（含 unknown 路径） | **未支持** | unknown 路径 98/100 返回 `null`；单步 abstain prompt 后仍 100/100 null 且无理由（`explanation_results/unknown_explanations_abstain_20261103.json`）；两步式 `null_with_reason_rate=1.0` 但 step1 100/100 判证据不足，LLM 映射仍 0/22、0/25（`explanation_results/unknown_explanations_twostep_20261105.json`）；模拟未知组 LLM 0/25、检索 top-1 1/25、top-3 21/25｜`docs/stage_conclusion_20261027.md` §5、`explanation_results/unknown_explanations_model2011_ood22_20261028_093615.json` | 展示形态定为"检索 top-3 映射 + LLM 叙述" |

## 4. 解释质量

| ID | 结论 | 状态 | 证据（数值｜产物） | 边界 |
|---|---|---|---|---|
| C-14 | 解释一致性 0.56 反映解释质量差 | **未支持** | 同一份 JSON 换尺子：`strict_v1` 0.56、`family_v2` 0.81，人工抽检 20/20 与 `family_v2` 一致；0.56 主因是词表过窄｜`explanation_results/eval_model2000_20261026_100154.json`（v2/v3 版本）｜`docs/stage_conclusion_20261027.md` §5 | 真正跑偏的是只复述特征、不给类别结论的样本，需单独统计 |
| C-15 | 解释中的数字不编造（`unverified_number_rate ≤ 0.05`） | **未支持** | legacy 0.20 → v2 0.13 → v3 0.11（11/100），关卡 0.05 未达；剩余为 1.5B 模型的真实量级改写（如 `6.329e+07` 写成 `6.329亿`）｜`explanation_results/eval_model2000_20261026_100154_rule_v3.json` | 唯一有效手段是改 prompt，但一致性会从 0.81 掉到 0.70，净负收益，已回退 |
| C-16 | unknown 路径 LLM 解释可满足引用率关卡 | 已证实 | 100 条：`reference_rate` 1.00（≥0.90 PASS）、`unverified_number_rate` 0.09、空解释 0｜`docs/stage_conclusion_20261027.md` §5（C1）、`explanation_results/unknown_explanations_model2011_ood22_20261028_093615.json` | 抽样按 `unknown_origin` 分层；路由回归 `routed` 与基线逐位一致 |
| C-17 | LLM 解释比模板解释更有用（人工可感知价值） | **未支持** | 20 条 unknown 样本盲标（L1+L2 两轮取均值，`A0` 模板 vs `A3` LLM+RAG）：`actionability` 3.00 ± 0.00 vs 2.925 ± 0.977，配对差 **−0.075**、Wilcoxon `p=0.555`（10 胜 0 平 10 负）；`sufficiency` 3.00 vs 4.50，差 +1.50、`p=0.0001`（20 胜 0 平 0 负）｜`results/2026-11-06/triage/summary_kappa.json`、`blind_pack.csv`、`blind_scores_L1/L2.csv` | 主指标 `actionability` 无差异；`sufficiency` 增益来自 S2/S4/S5 填得更满，**S3（ATT&CK）两臂皆空**（`A3` 20/20 abstain），不含技术定位能力；κ=0.748/0.757 为**重测信度**（单人，非标注者间）；n=20，仅 `dataset_200 / split_openset_0`；详见 **C-26** |

| ID | 结论 | 状态 | 证据（数值｜产物） | 边界 |
|---|---|---|---|---|
| C-26 | **方向 2 终局**：LLM+RAG 解释层相对模板/检索在 triage `actionability` 上无可检测增益 | **未支持** | 四臂中 `A0`/`A3` 已完成人工盲评（`A1` 未标，不影响判定：`max(A0,A1) ≥ A0 = 3.00 > A3 = 2.925`，差值上限 −0.075 < 门槛 +1.00）：`A3 − A0` = **−0.075**、`p=0.555`，未过"≥1 分且 p<0.05"门；κ（`actionability` 0.748 / `sufficiency` 0.757，n=40，重测）达标后才出此判定｜`results/2026-11-06/triage/summary_kappa.json`、`gen_all4.jsonl`（80 行）、`blind_pack.csv` | 仅 `dataset_200 / split_openset_0`、n=20、`qwen2.5-1.5b`、检索 `k=3`。**不再扩量**：扩量只会把 −0.075 估得更准，不会翻正。abstain 退化：`A0` 20/20、`A1` 0/20、`A2` 20/20、`A3` 20/20，除 `A1` 外三臂恒 100%，`abstain` 校准在本批无区分度 |
| C-27 | 检索-only（BM25 + 规则拼装、不开 LLM）的 triage 卡片可作为 unknown 处置交付形态 | **不确定** | 客观面已达标：`cards_all516.csv` 516 行 / `cards_true249.csv` 249 行，五槽非空率 1.00、`S3` 覆盖 1.00、abstain 0/516、单卡 BM25 检索 p50 **0.12 ms** / p95 **0.34 ms**（CPU、无模型加载），`top1` 复算一致 **516/516**；置信 high 81 / med 90 / low 345（真未知 249 条中 high 仅 9）；`--mode arms` 复现 A0 3.00 / A3 2.925、`p=0.5552` 与 C-26 逐位一致｜`results/2026-11-10/triage_delivery/`（`cards_all516.csv`、`cards_true249.csv`、`sample_cards.md`、`metrics.json`、`summary_arms.json`）、`scripts/triage_card.py` | **人评未完成**：`blind_pack_a1a2.csv` 38 行未标，`A1−A3` 的 `actionability` 无法计算，判定门落"不确定"，不写"可交付/不足"。`S3` 覆盖 100% 是结构性的（BM25 恒返回 k=3），**不等于映射正确**；真未知 249 条无 ATT&CK 真值；部署视图 516 条里 267 条是已知类误报（`Bot` 159/159 全被判 unknown），不得合并成"未知召回" |

## 5. 泛化与工程结论

| ID | 结论 | 状态 | 证据（数值｜产物） | 边界 |
|---|---|---|---|---|
| C-18 | 结论可推广到多未知家族 / 跨数据集 | **待检验** | 当前只留出 1 个 Web Attack 家族，未做 CIC-IDS2017→UNSW-NB15、时间切分、少样本 | — |
| C-19 | 公平编码器对照（≥4 变体 × 3 seeds，控制 batch/epoch/pooling/适配）会改变现有判读 | 已证实（本数据/本实现） | 5 变体 backbone 级：`A0*` `tpr@fpr=1%` 0.0878 ± 0.0079（n=5）vs `A3` 0.0691 ± 0.0920（n=5），差 +1.87pp、CI 跨零；`A0*` vs `A3_adapter` +5.61pp [+3.02, +8.20]，但 AUROC −3.52pp [−6.71, −0.32]；G1 判定**不确定**（未过 ≥2pp 且 CI 不重叠）｜`results/2026-11-03/ood_multiseed_fair_encoder_n5.json`、`bootstrap_ood_ci_fair_encoder_n5.json`、`ood_fair_encoder_table_n5.md` | 仅单 Web Attack 家族；`A0*_last`/`A0_frozen` 仍 n=3；判定按 `best_llm − best_no_llm`，`best_no_llm = A3`；G1 终局判定见 **C-25** |
| C-20 | 语义原型在 `auroc_simulated` 或 `tpr@fpr=1%` 上带来 ≥2pp 提升 | **未支持** | **已检验（2026-11-20）**：零样本 acc BERT **0.1281**、Qwen1.5B 0.1462、Qwen7B 0.1130；少样本 α* 最大贡献 k=1 时 +0.44pp（CI[−0.64,+1.49] 跨零）；开集 `tpr@fpr=1%` BERT 0.0000→0.0045（CI[0.00,1.35]）、Qwen 0.0000→0.0000；开集 AUROC 三档 0.259/0.386/0.523（均接近随机，7B 仅 0.523），热启动 BERT 0.259→0.242、Qwen 0.386→0.536；容量阶梯（E9）无增益 → 无一处达 ≥2pp｜`results/2026-11-20/{e3_e4_bert,e5_qwen,e6_bert,e6_qwen,e9_qwen7b}/metrics.json` | 仅 BERT / Qwen1.5B / Qwen7B 三个嵌入空间、单数据集；E7 表明描述来源不是瓶颈 |
| C-21 | 成本-精度 Pareto 能决定 LLM 该放哪一层 | **已证实（描述性）** | **已检验（2026-11-20）**：`dataset_200` 闭集 acc / 单样本延迟 = 79 维 MLP **0.9855 / 0.035 ms** vs `A0*` **0.9940 / 36.36 ms**（≈1040×）；前沿在轻量层饱和，LLM 仅约 +0.85pp｜`results/2026-11-20/c4_latency/metrics.json` | **batch=1 单样本**口径，不外推到批处理/服务端吞吐；未计显存与每千样本成本 |
| C-22 | `llm_pooling` 由 mean 改 last 能改善 OOD | **未支持** | `A0*_last − A0*`：AUROC +0.04pp、`tpr@fpr=1%` −1.47pp、recsim +1.23pp，n=3 全跨零；二者统计不可区分｜`results/2026-11-03/ood_multiseed_fair_encoder_n5.json`、`bootstrap_ood_ci_fair_encoder_n5.json` | 只测 `last` 一处改动，未测 attention/加权 pooling |
| C-23 | 冻结 LLM 主体（`A0_frozen`）与 LoRA 是 trade-off | 已证实 | `A0_frozen − A0*`：AUROC +3.47pp [+2.96, +3.99]、`tpr@fpr=1%` −2.68pp [−5.29, −0.08]、recsim −7.57pp [−10.74, −4.39]（n=3，t-CI）｜`results/2026-11-03/ood_fair_encoder_table_n5.md` | n=3，未补 seed；训练成本仅约 `A0*_last` 的 1/3 |
| C-24 | A3 加 `text_adapter` 能提升 OOD | **未支持** | `A3_adapter − A3`：AUROC +0.60pp、`tpr@fpr=1%` −3.74pp、recsim −1.72pp，n=5 全部跨零；闭集 known_acc 0.9403 vs 0.9253｜`results/2026-11-03/ood_fair_encoder_table_n5.md` | adapter 只加在冻结 BERT 之后，未做 joint finetune |
| C-28 | **机制优先的负结果论文：E0–E8 预注册** | **部分证实** | 预注册见 §5.1（2026-11-19 跑数前登记）；结果回填见 §5.2：E0 0.9855、E8.1 R² 0.498/0.691、E8.2 `I`≈0（HGB −0.020）、E8.4 旧产物不可采信（同估计器 Δ≈0）、E3 0.1281（未支持）、E4 Δ=0、E5 0.1462、E6 未达标（均未支持）；E7 描述性；E8.3 文本翻转 2.42%（通过；阳性对照 66.2% 推翻「不读文本」解读，E8.4 仍待检验）；E10（§5.5）全 79 字段文本 R=0.059/0.013/−0.003（logreg/mlp/hgb），正例 R=0.168/0.065（CI>0，未达 0.30） | 单数据集（`dataset_200 / split_openset_0`）、单模型（`qwen2.5-1.5b` + `bert`）、**无人类评测**；门槛锁定后不得事后调整 |
| C-31 | 跨数据集复现：C-25 的「无开集增益」在第二数据集上复现（E12） | **已证实（第一档 CIC-IDS2018）** | 预注册见 §5.7；**结果回填（2026-12-17）**：主判据 `A0* − A3` `tpr@fpr=1%` **+2.01pp**，配对 bootstrap（B=4000，test 行 + seed 双重重采样）CI **[−3.71, +8.81]**（p=0.392）**跨零** → 「复现未检出增益」，与 C-25 同方向；样本级 CI [+0.47, +5.58]（p=0.014）并列如实报告，判据口径以 sample+seed 为准。次判据：`auroc_genuine` +6.60pp [+2.98, +10.35]（不跨零）、`unknown_recall_simulated` −2.61pp [−6.93, +1.52]（跨零）。产物：`results/2026-12-17/bootstrap_ood_ci_dataset1_e12.json`（复算校验 0 不一致）、45 头 oid 98–142（`config/ood_report_whitelist_dataset1.json`）、`scripts/bootstrap_ood_ci_dataset1.py`（判据逻辑复刻 C-25 口径） | 不改变 C-25/C-28 口径；**禁止** train-on-A / test-on-B；两档分别立结论，不得合并为「跨数据集泛化」；第二档 UNSW-NB15 未做，不影响第一档判定 |
| C-32 | 模型家族无关性：C-25 的「无增益」不依赖 Qwen 家族（E13） | **待检验** | 预注册见 §5.8；**尚无结果**。设计：`dataset_200` 不变，1 个非 Qwen 1B 级（Llama-3.2-1B / GLM-Edge-1.5B），只跑 A0\* 一臂 + A3 对照，3 seed | 只覆盖 1 个非 Qwen 家族；不覆盖全参微调与 API 模型；7B 家族可选，不改变判据 |
| C-33 | LLM 编码器（A0\*）相对 BERT（A3）在 `tpr@fpr=1%` 上的增益 95% 上界为 **+12.6pp** | 已证实（负向上界，描述性） | `A0*−A3` = +1.87pp，t-CI [−8.85, +12.59]（n=5，seed 配对）；据此仅排除 >12.6pp 的增益，2–5pp 小增益无法排除｜`results/2026-11-03/ood_multiseed_fair_encoder_n5.json`、`bootstrap_ood_ci_fair_encoder_n5.json` | 单数据集/单家族/单 1.5B；**不与 C-25 的状态混写**；正文引 C-33，不引 C-25 的 `未支持`；不得写成"无增益" |
| C-34 | 文本相对数值特征的独立增量 `R` ≤ **0.082**（logreg 档 CI 上界），四组合点估计 0.052–0.059 | 已证实（负向上界，logreg 档） | E8 0.057、E10-a 0.0588 CI[0.041,0.082]、E11 0.0523；取已登记最大上界 0.082 为保守值；mlp 0.0099–0.0131、hgb −0.0073（天花板效应）｜`results/2026-11-19/e8_audit/`、`results/2026-11-20/e10_full79*/`、`e11_text20_g6*/` | **不可跨估计器比较**；上界仅对 logreg 容量档成立；C-28 状态不变；不得写"文本无独立信息"；E8.4 的 −1.33pp 须并置并标容量混叠 |
| C-35 | 语义原型路线（零样本/少样本/开集）的增益 ≤ **2pp**，未达门槛 | 已证实（负向上界） | E4 k≤5：Δ=0.0000 CI95[0,0]（门槛 3pp）；E6 BERT 热启动 `tpr@fpr=1%` 0.0000→0.0045 CI[0.00,1.35]（上界 1.35pp < 2pp），Qwen 两臂均 0；E9 Qwen7B tpr=0、Δ=0；零样本 acc 0.113–0.146｜`results/2026-11-20/{e3_e4_bert,e5_qwen,e6_bert,e6_qwen,e9_qwen7b}/metrics.json` | 仅 BERT / Qwen1.5B / 7B 三个嵌入空间；单侧非劣性判定，margin=2pp 为预注册值、四实验共用、**未做多重比较校正** → 只写"未达门槛"，不写"等价"；C-20/C-29 状态不变 |

### 5.1 C-28 预注册：机制优先的负结果论文（2026-11-19，跑数前登记）

> 依据：`docs/00-必读-执行总纲-基于LLM的恶意流量识别研究-下一步方案.md` v1.1 §5。
> **本节在 E0/E8 跑数前写入。跑完只能按此判「达标 / 未达标」，不得修改门槛迁就结果。**

**统一口径**：`dataset_200 / split_openset_0`；test 2040（已知 1655 + 未知 385 = 真实 222 + 模拟 163）；编码器全程冻结（未在本数据集训练）；距离度量 / α / τ 只在 val 上选，test 只评估一次；少样本每类从 train 均匀抽 k，5 个采样种子，报 mean ± sd。

| 实验 | 指标 | 预注册门槛 | 判读规则 |
|---|---|---|---|
| E0 轻量基线（79 维 → MLP / XGBoost） | 闭集 acc / macro-F1；OOD 用 max-softmax | 描述性，不设门槛（为「LLM 值不值 60×」提供锚点） | 只报数值 |
| E1 闭集多模态基线 | acc / macro-F1 | 复述 0.970–0.993，**不重跑** | 只引用 |
| E2 主干对照 A3 vs A0\* | auroc_genuine / tpr@fpr=1% | 复述 C-25，**不重跑** | 只引用 |
| E3 零样本语义原型（BERT） | acc / macro-F1 | `acc ≥ 0.50` | 未达标 → `未支持`，停零样本路线 |
| E4 少样本 4 来源 × k∈{0,1,5,10,20}（BERT，5 seed） | acc 曲线 | `P_mix − P_shot ≥ 3pp @ k≤5` 且配对 bootstrap 95% CI 不跨零 | 达标 → `已证实` |
| E5 同上（Qwen 1536） | 同上 | 同 E4；无 GPU 窗口则降级为 500 条子集或仅 BERT 空间（摘要注明「描述由 LLM 生成、由 BERT 编码」） | 未完成不影响论文成立 |
| E6 开集（零样本 / 语义热启动 / 随机初始化） | AUROC、tpr@fpr=1% | `tpr@fpr=1%` +2pp 且 bootstrap CI（B=4000）不跨零 | 未达标只报描述性 |
| E7 消融（描述来源 / α / 距离 / 原型条数） | — | 描述性，不设门槛 | — |
| E8 模态信息审计 | R²、`I(text;y\|features)`、扰动敏感率 | `I ≈ 0` 且扰动敏感率 < 0.2 | 达标 → 「文本无独立信息」（`已证实`） |

**判读三态（互斥）**：达标 → `已证实`，摘要可出现，须附效应量与区间；未达标 → `未支持`，只写「不支持 / 不可区分」，**禁止反向断言**；没跑 → `待检验`，不得进摘要。

**边界（写作时不得删除）**：

1. 单数据集 / 单平台（CSE-CIC-IDS2017 `dataset_200`），**不得称「跨数据集泛化」**；
2. 单模型（`qwen2.5-1.5b` 本地权重 + `bert`），**不得外推到 GPT-4 级或 API 模型**；
3. **无人类评测**：禁止任何 `actionability` / `sufficiency` 的正向表述；
4. E1/E2 只复述，沿用 C-25「本阶段不再新增检测变体」；
5. 成本口径为 **batch=1 单样本**，**不得外推**到批处理或服务端吞吐；
6. 文本只由 79 个数值字段生成，**不含 payload / 原始字节 / 协议字段语义**；
7. 跨嵌入空间的距离尺度**不可比**（E6：同口径下 BERT 热启动 AUROC 0.242 vs Qwen 0.536，随机原型臂更高，均为尺度伪影）。
8. 条件互信息为**分类器插件估计**（`logreg` / `hgb` / `mlp`，单位 nats，`I = H − CE`），**不是**非参数一致估计；`R = I(text;y|features) / I(features;y)` **不是估计器无关量**——它随特征侧精度单调下降（pos59 正例：logreg acc 0.9045→R 0.168、mlp 0.9486→0.065、hgb 0.9927→−0.000），因此 **R 不可跨估计器比较**；bootstrap CI 只重采 test 行、**不重训**，不含估计器选择与训练方差，报 R 时必须同时标明估计器容量档，并以三档跨度（如 full79 的 −0.003–0.059）作为真实误差棒。

**降级分支（按顺序触发）**：E8 判「文本无独立信息」→ 第 5 章定稿、第 6 章降级为「边界内的尝试」，不再追加变体；E3 `acc < 0.30` → 停零样本路线，主线切 `P_mix`（k=1/5）；GPU 窗口始终拿不到 → E5 用 500 条子集或只做 BERT 空间；E6 无增益 → 保留描述性表格，不写「改善」。

### 5.2 C-28 结果回填（2026-11-20，按 5.1 门槛判读，门槛未改）

| 实验 | 预注册门槛 | 实测 | 判定 | 产物 |
|---|---|---|---|---|
| E0 轻量基线 | 描述性 | 79 维 MLP：acc **0.9855**、macro-F1 **0.9858**；OOD AUROC_genuine 0.8323、`tpr@fpr=1%` 0.0450 | 只报数值 | `results/2026-11-19/e0_baseline/metrics.json` |
| E8.1 文本↔特征可预测性 | 描述性 | 79→768：R² **0.498**（方差加权）；768→79：R² **0.691** | 只报数值（文本高度冗余） | `results/2026-11-19/e8_audit/metrics.json` |
| E8.2 条件互信息 | `I ≈ 0` | logreg：`I(text;y\|features)` = 0.121 nats CI95 [0.077, 0.180]；HGB 复核：**−0.020** nats CI95 [−0.041, −0.004] | **I 项通过，理由修正（v2.5）**：logreg 的 0.121 nats（CI 排除零）≈ 特征信息的 **5.7%**，判为**真实的小增量**；HGB 的 −0.020 是天花板效应（特征侧 acc 0.9958）压出的 0，**不能**用来否掉 logreg——E10 正例（§5.5）已显示 HGB 在必然 `R>0` 的数据上同样读 0。故本条只支持「**未检出超过约 6% 特征信息的增量**」，不支持「文本无独立信息」 | `results/2026-11-19/e8_audit/metrics.json`、`e8_audit_hgb/metrics.json`、`results/2026-11-20/e10_pos59_hgb/metrics.json` |
| E8.3 反事实扰动 | 文本侧翻转率 < 0.20 | A0*（`saved_models/model_2013`）原 acc **0.9939**；同类 donor 替换 20 个 `TEXT_FEATURES`：文本侧 **2.42%** CI95 [1.69, 3.14]，特征侧 **3.38%** CI95 [2.54, 4.23]；两侧均不变 **94.4%**；差值 CI [−0.18pp, +2.00pp] 跨零 | **门槛通过、解读修正**：同类内扰动不改变判定；阳性对照（跨类 66.2%）证明文本分支在读内容 → 不支持「模型不读文本」，文本的额外信息受 E8.1 的高冗余与 E8.2 的 ≤6% 上界共同约束 | `results/2026-11-20/e83_perturbation/metrics.json` |
| E8.3 阳性对照（跨类 donor） | 描述性（不入门槛） | 文本侧翻转 **66.2%** CI95 [63.9, 68.3]、特征侧 **10.1%** CI95 [8.6, 11.5]，特征−文本 CI [−58.9pp, −53.3pp] | **扰动有效**：文本分支对内容高度敏感，E8.3 原「模型不读文本」解读不成立 | `results/2026-11-20/e83_perturbation_cross/metrics.json` |
| E8.4 去文本消融 | 描述性（不设门槛） | 旧产物同 seed 配对 11 对：Δacc = **+20.4pp**（sd 7.4，CI95 [19.8, 21.1]）；但 no_text 检查点闭集仅 0.54–0.71（<< E0 0.9855），属 2026-09/10 旧批次，跨批次混淆。同估计器去文本对照：logreg 0.9674→0.9873（+2.0pp）、HGB 0.9958→0.9897（−0.6pp） | **待检验 → 已由 §5.4 判「未通过」**（旧产物不可采信；同估计器对照 Δ≈0，方向与 H1 一致） | `results/2026-11-20/e84_text_ablation/metrics.json` |
| E8 检查1 确定性复核 | 描述性 | 逐条字符串精确比对：**9362/9362 一致**（train 6362 / val 960 / test 2040），非法标记 0；文本按 `:.4g` 格式化，为**有损**编码（test 2040 条仅 1872 种文本，碰撞 8.24%；train 11.30%） | 文本＝f(20 字段)，**R≈0 属构造性必然**；文本信息量严格少于 20 字段 | `results/2026-11-20/e8_check1_determinism/metrics.json` |
| E3 零样本语义原型（BERT） | acc ≥ 0.50 | test acc **0.1281**、macro-F1 0.050（距离 cosine，val 选） | **未支持**（未达标） | `results/2026-11-20/e3_e4_bert/metrics.json`、`results/2026-11-20/prototypes/prototypes.json`、`emb/bert_protos.npz` |
| E4 少样本 4 来源 × k × 5 seed（BERT） | `P_mix − P_shot ≥ 3pp @ k≤5` 且 CI 不跨零 | P_shot：k=1 **0.4481**、k=5 **0.5078**、k=10 **0.5190**、k=20 **0.5175**；P_llm 0.1281；P_rand 0.09–0.12；val 选 α*=0 → Δ = 0.0000，CI95 [0, 0] | **未支持**（语义原型对少样本无增益） | `results/2026-11-20/e3_e4_bert/metrics.json`、`curve.csv` |
| E5 少样本（Qwen 空间，1536） | 同 E4 | 零样本 **0.1462**；P_shot：k=1 **0.1782**、k=5 **0.1861**、k=10 **0.2268**、k=20 **0.2329**；α* 贡献 k=1 +0.44pp（CI[−0.64,+1.49]）、k=5 +0.12pp、k≥10 为 0 | **未支持**（负结论在 Qwen 空间复现，且弱于 BERT） | `results/2026-11-20/e5_qwen/metrics.json`、`emb/qwen_*.npz|npy` |
| E6 开集三组（原型距离） | `tpr@fpr=1%` +2pp 且 CI 不跨零 | BERT：AUROC 0.2593→**0.2416**，`tpr@fpr=1%` 0.0000→**0.0045**（CI[0.00,1.35]），P_rand 3.6% 更高；Qwen：AUROC 0.3861→**0.5357**，`tpr` 均为 0 | **未支持**（语义热启动不改善开集；距离尺度不可比） | `results/2026-11-20/e6_bert/metrics.json`、`e6_qwen/metrics.json` |
| E7 原型构造消融 | 描述性 | 零样本 acc：BERT 0.0961–0.1281、Qwen 0.1027–0.1462；描述子集 1/2/3 条、原型 1/2/3 条、cosine/euclidean 全接近随机 | 只报数值（**描述来源不是瓶颈**） | `results/2026-11-20/e7_ablation/{bert,qwen}.json` |

**回填说明**：E3/E4/E5/E6 全部未达标 → 第 6 章按「边界内的尝试（负）」定稿，语义原型不进入主线；E7 表明描述来源不是瓶颈。E8.3 完成（文本翻转 2.42%，门槛通过）→ E8 整体记「部分证实」（E8.4 仍缺可采信产物）。**检查1 完成（9362/9362 一致、`:.4g` 有损编码）→ 文本＝f(20 字段) 确认，R≈0 属构造性必然，「全 79 字段文本正例」由可选升为必需（判据刻度）。** G1/G2 于 2026-11-20 在 GPU 窗口完成（Qwen2.5-1.5B，4000 条 + 30 条描述，< 5 min）。

### 5.3 C-29 预注册与回填：E9 容量阶梯（2026-11-20）

> 门槛在《执行总纲》v1.2（2026-11-19）§5 中已固定，本条目为**补登**，非事后设定。

**门槛**：`tpr@fpr=1%` 较 BERT **+2pp** 且 bootstrap CI 不跨零 → 「容量有效」；否则「容量无效」。闭集 acc 不作判据。

**结果**（Qwen2.5-7B，3584 维，免训练原型/NCM 同口径）：
- 零样本闭集 **0.1130**；P_shot：k=1 **0.1960**、k=5 **0.1908**、k=10 **0.2028**、k=20 **0.2202**
- P_mix 最佳 k=10、α=0.25：**+0.88pp** CI95 [0.30, 1.44]（< 3pp）
- 开集：AUROC **0.5233**、`tpr@fpr=1%` **0.0**；三档 AUROC **0.259(BERT) → 0.386(1.5B) → 0.523(7B)**，均接近随机
- 判读：Δtpr = 0 → **容量无效**；AUROC 虽随规模上升，但 7B 仅 0.523，未越过随机水平

**边界**：只覆盖 BERT-base → Qwen2.5-7B；不得外推到 API 模型或更大规模。
**产物**：`results/2026-11-20/e9_qwen7b/metrics.json`、`emb/qwen7b_protos.npy`、`emb/qwen7b_texts.npz`

### 5.4 C-30 预注册：E8.4 去文本消融（重训版，2026-11-20，**跑数前**）

**假设**：H1 预测文本分支可省。
**设计**：`scripts/train.py --variant "A0*_no_text"`（仅 79 维数值，同 split/预处理/超参），seeds = {42, 43, 44, 45, 46}；指标 = 闭集 test 已知类准确率。
**基准**：A0*（`saved_models/model_2013`，单 seed），同 split test 已知类 acc = **0.9940**。
**判据（不得事后修改）**：
- Δ = mean(acc_no_text) − 0.9940；5 seed bootstrap 95% CI **下界 > −1pp** → 「文本可省」（支持 H1）
- 下界 ≤ −1pp → 「文本不可省」，须修订 H1 表述
**已知局限**（预先声明）：
- 基准为单 seed，Δ 的不确定性被低估；结论仅用于方向判定，不用于精确效应量
- `A0*_no_text` 关闭 LLM 后参数量与 A0* 差异极大，Δ 含容量因素
**旧产物处理**：2026-09/10 的 `A0*_no_text` 检查点（闭集 0.54–0.71）为旧批次，**不作证据**；本轮全部重训。
**产物**：`saved_models/model_*`（A0*_no_text 变体）、`results/2026-11-20/e84_retrain/metrics.json`

**结果与判定（2026-11-20，跑后照门槛判）**

| 项 | 值 |
|---|---|
| `A0*_no_text` 5 seeds（model_5023–5027） | 0.9825 / 0.9807 / 0.9740 / 0.9843 / 0.9819，**0.9807 ± 0.0039** |
| A0* 基准（model_2013，同脚本同口径） | **0.9940** |
| Δ = mean(no_text) − A0* | **−1.33pp**，5-seed bootstrap CI95 **[−1.67, −1.08]** |
| 判定 | **未通过**（CI 下界 −1.67pp ≤ −1pp）→ **不能声称「文本可省」** |

**解释边界（必须随结果一起报告）**：
- 该消融同时移除了文本分支与 Qwen1.5B+LoRA 容量，Δ 无法单独归因于文本；因此**不能**用它反推「文本携带了额外信息」。
- 与 E8.1/E8.2 的张力（互信息 ≈0 但去文本掉 1.33pp）在正文中必须如实并置，最可能的解释是**容量效应**；`A0*_no_text`（0.9807）甚至略低于 E0 的 79 维 MLP（0.9855），支持这一解释。
- 旧批次 no_text 检查点（0.54–0.71）继续不作证据。

### 5.5 C-28 补充：E10 文本覆盖审计（2026-11-20，门槛预注册于 `plan/2026-11-20.md` §4.1）

> **动机**：检查1 已证明「文本＝f(20 字段)」，因此 E8.2 的 `I≈0` 可能是**构造决定的必然**而非数据性质。E10 用两个新 split 目录把「构造」与「数据」分开：
> - `split_openset_0_full79`：文本覆盖全部 79 个数值列，`scaled_features` 仍 79 维 → 检验上界是否被人为压低；
> - `split_openset_0_pos59`：`scaled_features` 切到 20 维、文本只含其余 59 字段 → **人为正例**，真值必然 `R>0`。
>
> 文本用位置键紧凑模板（`0=1.06e+07 1=8 …`），两目录均 `truncation_rate=0.0`、`determinism=600/600`、`text_dim=768`、行数 6362/960/2040（与 `split_openset_0` 同源同行）。产物：`split_data/dataset_200/split_openset_0_{full79,pos59}/`（含 `manifest.json`）。

| 实验 | 预注册门槛 | 实测 `R = I(text;y\|features) / I(features;y)` | 判定 | 产物 |
|---|---|---|---|---|
| E10-a full79 | ≤0.06 且 HGB CI 不含正 → 通过；0.06<R<0.15 或 CI 跨 0.06 → 不确定；R≥0.15 且 CI 下界>0.06 → 不通过 | logreg **0.0588** CI[0.041, 0.082]；mlp **0.0131** CI[−0.002, 0.036]；hgb **−0.0030** CI[−0.008, 0.002] | **不确定（偏通过）**：logreg 命中「CI 跨 0.06」行；但**无任何估计器给出 R ≥ 0.15** → 「20 字段构造压低上界」这一替代解释被排除 | `results/2026-11-20/e10_full79{,_mlp,_hgb}/metrics.json` |
| E10-b pos59 | ≥0.30 且 CI 下界>0 → 通过；<0.10 或 CI 跨零 → 不通过 | logreg **0.1676** CI[0.137, 0.200]；mlp **0.0646** CI[0.052, 0.076]；hgb **−0.0003** CI 含零 | **部分通过**：logreg/MLP 正例 CI 下界 > 0 → **判据有刻度**；但未达 0.30，且读数随特征侧精度单调下降（0.9045→0.168、0.9486→0.065、0.9927→−0.000），属**天花板效应** | `results/2026-11-20/e10_pos59{,_mlp,_hgb}/metrics.json` |

**判读（不得上调）**：

- 「文本冗余对字段覆盖鲁棒」只能写「全 79 字段文本下 R 在 **0.01–0.06** 区间，未随字段覆盖扩大而升高」；**不得**写「已证实文本无独立信息」。
- C2 判据**部分成立**：方向可判（正例 CI 排除零），但**幅度不可跨估计器比较**；`hgb` 版判据在该数据上无刻度（特征侧已 acc 0.9927），不得单独引用其 `R≈0` 作为「无信息」证据。
- 与 §5.4（去文本掉 1.33pp）的张力照旧并置，最可能解释仍是容量效应。

### 5.6 C-28 补充：E11 同口径复核（20 字段 + `.6g`，2026-11-20）

> **动机**：E8.2 的文本来自 `generate_text_description`，用 `:.4g` 编码且为中文模板；检查1 测得其碰撞率 train 11.30% / test 8.24%。若这种**有损编码**压低了 `I(text;y|features)`，则「文本冗余」部分由编码精度决定。E11 把 20 个 `TEXT_FEATURES` 用 E10 的位置键紧凑模板 + `.6g` 重生成，`scaled_features` 保持 79 维，从而在**同一模板/同一精度**下与 `full79` 只差字段覆盖。
>
> 产物：`split_data/dataset_200/split_openset_0_text20_g6/`（`truncation_rate=0.0`、`determinism=600/600`、`text_dim=768`、6362/960/2040）；`results/2026-11-20/e11_text20_g6{,_mlp,_hgb}/metrics.json`。

| 估计器 | 特征侧 acc | `I_cond` (nats) | CI95 | `I_feat` | **R** |
|---|---|---|---|---|---|
| logreg | 0.9674 | 0.1115 | [0.0716, 0.1556] | 2.1307 | **0.0523** |
| mlp | 0.9831 | 0.0216 | [−0.0102, 0.0693] | 2.2012 | **0.0098** |
| hgb | 0.9958 | −0.0168 | [−0.0339, 0.0003] | 2.2840 | **−0.0073** |

- **碰撞率**：`.6g` 下 train 11.30%→**2.26%**、test 8.24%→**0.39%**（同源同 20 字段，仅编码精度变化）。
- **E8.1（同一文本）**：79→768 R² = **0.4103**、768→79 R² = **0.6300**（E8 的 `.4g` 版为 0.498 / 0.691）——精度提高后线性可预测性**下降**，说明低 R² 不等于「信息更少」。

**判读**：

- 三种组合的 logreg 读数：中文 `.4g` × 20 字段 **0.057**（E8）、紧凑 `.6g` × 20 字段 **0.0523**（E11）、紧凑 `.6g` × 79 字段 **0.0588**（E10-a）。跨度 **< 0.007**，全部落在 0.05–0.06。
- 因此「有损编码压低上界」与「字段覆盖压低上界」两条替代解释**均被排除**；mlp/hgb 两组同样与 E10 同量级。
- 可写：「独立增量在 20/79 字段 × `.4g`/`.6g` 的四种组合下均 ≤ 约 6%」；**仍不得**写「已证实文本无独立信息」。

### 5.7 C-31 预注册：E12 跨数据集复现（2026-11-22，**跑数前**）

> 依据：执行总纲 v1.10 §5 E12。**本节在 E12 跑数前写入；跑完只按此判达标/未达标，不得改门槛。**

**目的**：检验 C-25「LLM 编码器相对冻结 BERT 无开集检测增益」是否为单数据集特例。

**数据与设计**：

- 第一档（必做）：CIC-IDS2018；第二档（可选）：UNSW-NB15。两档各自独立预处理、独立开集划分，各留出 1 个未知家族。
- schema 适配只允许新增 `dataset_schemas/` 与 `utils/schema_registry.py`，**不得**改写 `utils/flow_features.py` 的现有常量与 `scripts/split_modality.py` 主流程。
- 三臂：E0（79 维数值 MLP）、A3（BERT 冻结）、A0\*（Qwen1.5B + LoRA）各 5 seed；batch / epoch / pooling / adapter 与 `dataset_200` 保持一致。
- **禁止** train-on-A / test-on-B（两数据集特征语义不可对齐）。

**主判据（只此一条）**：`A0* − A3` 的 `tpr@fpr=1%` 配对 bootstrap（B=4000，同时重采样 test 行与 seed）95% CI。

- CI 跨零 → 「**复现未检出增益**」；
- CI 下界 > 0 且点估计 ≥ 2pp → 「**该数据集检出增益**」，必须如实报告，并复核该数据集文本是否仍满足 `text = f(features)`；
- CI 上界 < 0 → 「该数据集上 LLM 更差」。

**次判据（成对报告，不作否决）**：`auroc_genuine`、recsim@95。

**边界**：不与 C-25 数字混算；两档数据集分别判定、分别写；CI 跨零只能写「未检出增益」，**不得**写「证明无增益」。

**附录（2026-12-14，跑数前锁定）**：第一档 CIC-IDS2018 的留出家族锁定为 `Web Attack`（= Brute Force -Web / Brute Force -XSS / SQL Injection 合并家族，`dataset_schemas/cicids2018.py` MERGED_LABEL_MAPPING 编码 9）。理由：与 dataset_200 的 Web Attack 留出在语义上平行，跨数据集开集划分可比性最强。样本量待真实 CSV 下载后以 `validate_dataset_schema.py` 输出复核；若实际样本量不支持开集评估，按 §5.7 边界另行登记后再议，**不得静默更换家族**。

**附录（2026-12-17，跑数前补充登记，不改 2026-12-14 附录）**：

- **码值重排**：`MERGED_LABEL_MAPPING` 于 2026-12-17（跑数前、训练未启动）重排为已知类 0..9 连续 + 留出家族 `Web Attack` = 10（最大码）。理由：openset 构造要求 known_classes 连续且 unknown_label 无冲突（`CaliberError` 实证拦截）；重排不改变家族构成与留出语义，2026-12-14 附录中"编码 9"以此为准更新为"编码 10"。
- **留出家族样本量复核**：Web Attack 合并家族原始 928 行（Brute Force -Web 611 / Brute Force -XSS 230 / SQL Injection 87），去重后 859 唯一 78 维向量，balanced 截断 769 行；openset 中 val genuine unknown 50 + test genuine unknown 154，规模支持开集评估。
- **退化类登记（2026-12-17 用户确认口径）**：`FTP-BruteForce`（5000 采样池仅 4 个唯一 78 维向量）与 `DoS attacks-SlowHTTPTest`（仅 5 个）作为已知类不可训练（CICFlowMeter 对该两类输出常数特征），主实验剔除（schema 隔离码 90/91，清洗脚本实证核查登记值与数据一致）；重复填充消融变体另立 C-37（§5.11），**不得混入主 split**。已知类构成（10 类）：Benign / Bot / DDoS attacks-LOIC-HTTP / DDOS attack-HOIC / DDOS attack-LOIC-UDP / DoS attacks-GoldenEye / DoS attacks-Hulk / DoS attacks-Slowloris / Infilteration / SSH-Bruteforce。
- **数据规模**：`processed_dataset/dataset_1.csv` 8459 行 × 79 列；openset `split_data/dataset_1/split_openset_0/`：train 5382（known only）/ val 820（含 50 genuine unknown）/ test 1718（known 1400 + genuine 180 + simulated 138）；`allow_mixed_calibration` 已声明，下游报告须标注 mixed-calibration。
- **名字表校正**：红线 `split_modality.py` 以 IDS2017 label_config 渲染 `label_mapping.json`（名字与 dataset_1 实际类错位），由非红线 `scripts/fix_dataset1_label_mapping.py` 按 schema 校正（仅名字表，npz 码值零改动，已过 npz 码值一致性验证）。


**结果回填（2026-12-17，E12 第一档跑完后）**：

- **主判据**：`A0* − A3` 的 `tpr@fpr=1%` = **+2.01pp**，配对 bootstrap（B=4000，test 行 + seed 双重重采样）CI **[−3.71, +8.81]**（p=0.392）→ **CI 跨零 →「复现未检出增益」**（与 C-25 同方向；按本节边界不得写「证明无增益」）。样本级 CI [+0.47, +5.58]（p=0.014）并列如实报告；判据口径按本节"同时重采样 test 行与 seed"以 sample+seed 为准。
- **次判据（成对报告，不作否决）**：`auroc_genuine` +6.60pp [+2.98, +10.35]（不跨零，LLM 臂 AUROC 占优）；`unknown_recall_simulated` −2.61pp [−6.93, +1.52]（跨零）。AUROC 占优与低 FPR 工作点不占优并存，形态与 C-03/C-06 的 trade-off 一致。
- **产物**：`results/2026-12-17/bootstrap_ood_ci_dataset1_e12.json`（复算校验 0 不一致）；15 backbone（3 臂 × 5 seed，映射 `/root/autodl-tmp/e12_model_map.json`，冒烟重复已去重）× 3 head seed = **45 头（oid 98–142）**，白名单 `config/ood_report_whitelist_dataset1.json` 逐头锁定；bootstrap 脚本 `scripts/bootstrap_ood_ci_dataset1.py`（判据逻辑逐位复刻 C-25 口径，仅改 NPZ/VARIANTS/白名单三处常量）。
- **E0 臂实现注记**：预注册"E0（79 维数值 MLP）"以现有变体 `A0*_no_text` 实现（`scripts/train.py:68` 无独立 E0 变体），batch/epoch/lr 与 §8.2 形态一致；该映射于训练启动前（2026-12-17）登记。
- 第二档 UNSW-NB15（C-36，§5.10）未做；第一档判定独立成立，不得与 dataset_200 数字混算。

### 5.8 C-32 预注册：E13 模型家族（2026-11-22，**跑数前**）

> 依据：执行总纲 v1.10 §5 E13。**门槛在跑数前锁定。**

**目的**：检验 C-25 的「无增益」是否含 Qwen 家族特性。

**设计**：`dataset_200 / split_openset_0` 不变；新增 1 个非 Qwen 1B 级家族（Llama-3.2-1B 或 GLM-Edge-1.5B）；只跑 A0\* 一臂（3 seed）+ 现有 A3 对照；LoRA 超参与 A0\* 同档；若目标模型 LoRA 模块名不同，须显式传 `lora_target_modules` 并在产物中记录。

**主判据**：各家族 `tpr@fpr=1%` 两两差值的 bootstrap 95% CI（B=4000）。

- 全部 CI 跨零 → 「**在所测家族间无差异**」；
- 某家族相对 A3 点估计 ≥ 2pp 且 CI 下界 > 0 → 「**该家族检出增益**」，须报告并做机制复核。

**次判据**：`auroc_genuine`、recsim@95 成对报告。

**边界**：只覆盖所测 1 个非 Qwen 家族；不覆盖全参微调、API 模型；7B 家族为可选扩展、不改变判据；**不得**写成「LLM 都不行」或「家族无关」的全称命题。

### 5.9 C-33–C-35 负向登记与判定规则（2026-11-25，**派生，无新实验**）

> 动机：C1/C2/C3 三条主张原本只有 `未支持` 标签，对外无法引用具体效应上限。本节把"已排除多大效应"单独登记为负向条目；冻结区 C-01–C-30 一字不动。

| 项 | 规则 |
|---|---|
| 判定条件 | 预注册 margin 已锁定，且 95% CI **上界 < margin** → 记 `已证实（负向上界）`；否则维持原状态 |
| margin 来源 | C-25 = 2pp；E4 = 3pp；E6 = 2pp（均为跑数前登记值，不得事后调整） |
| 数据来源 | 全部由既有产物派生：无新实验、无新 seed、无新阈值、无重训 |
| C1 为何不能升级 | `A0*−A3` 的 CI 上界为 +12.59pp，远大于 2pp；只能写"未检出"，不得写"无增益" |
| 为何不写"等价" | 未做正式等价性检验/TOST；四个实验共用同一 margin 且未做多重比较校正，只写"未达门槛" |
| 与旧条目关系 | C-20 / C-25 / C-28 的状态与数值不变；C-33–C-35 只增不减，不得反向覆盖 |

写作映射：台账 `未支持` → 正文"未检出 / 上界"；正文引 C-33–C-35，不引 C-25 的 `未支持` 标签。

### 5.10 C-36 预注册：UNSW-NB15 独立信源档（2026-12-17，**跑数前**）

> 依据：执行总纲 §1.3 流程 + `plan/2026-12-14.md` §3.7。**本节在任何 UNSW 下载/清洗动作之前写入。**

**目的**：检验同源（text = f(features)）与独立信源（text 携带数值之外的信息）在开集主判据上的差异方向，即独立文本信源是否为融合增益的必要条件（对 C2 / C-25 机制结论的检验性实验）。

**数据与设计**：

- 数据：UNSW-NB15，`text_format=independent_fields`；文本字段取自数值分支之外的原始字段，且必须从数值分支中排除（防同源冗余）。
- schema：新增 `dataset_schemas/unsw_nb15.py` 独立适配层（红线文件零改动）；清洗/划分入口脚本独立新增，复用 `utils/schema_registry.py` 闸门。
- 留出家族：跑数前锁定并回写本节附录；样本量以清洗产物复核。
- 三臂与 seed 与 C-31 第一档一致；**禁止 train-on-A / test-on-B**。

**主判据（只此一条）**：`A0* − A3` 的 `tpr@fpr=1%` 配对 bootstrap（B=4000）95% CI，解读规则同 §5.7（跨零=未检出增益；下界>0 且点估计≥2pp=检出增益；上界<0=LLM 更差）。

**次判据（成对报告，不作否决）**：`auroc_genuine`、recsim@95、条件互信息 R（须标注估计器容量档）。

**边界**：状态**待检验**；结果只追加新条目，不修改 C-01–C-35 与 C-31 门槛；与 C-31 第一档分别判定、分别写。

### 5.11 C-37 预注册：E12 退化类重复填充消融（2026-12-17，**跑数前**）

> 动机：CIC-IDS2018 的 `FTP-BruteForce` / `DoS attacks-SlowHTTPTest` 在 78 维特征空间分别只有 4/5 个唯一向量（CICFlowMeter 常数输出），主实验（C-31）已剔除（§5.7 附录 2026-12-17）。本消融检验该剔除是否影响主判据结论。

**设计**：生成重复填充变体划分（独立目录，类内重复组保留至截断上限），仅跑 A3 一臂（3 seed）+ 主 split 同臂对照；**不得**改动主 split、C-31 门槛与三臂构成。

**判据（登记性，不作门槛）**：两口径下 A3 的 `tpr@fpr=1%` / `auroc_genuine` 成对报告；若纳入退化类使结论方向翻转，必须升级为主实验重判（另立条目）并复核泄漏。

**边界**：仅限 dataset_1；重复填充类的 train/test 特征向量完全重合，其 per-class 指标须单独披露为"背答案"口径，不得纳入未披露的汇总均值。

## 6. 产物索引

| 用途 | 路径 | 台账状态 |
|---|---|---|
| 台账（产物有效性唯一判据） | `artifacts/ledger.csv` | active（本文件引用基准） |
| A3 对照阶段结论 | `docs/stage_conclusion_20261103.md` | 文档 |
| OOD 三 seed 阶段结论 | `docs/stage_conclusion_20261027.md` | 文档 |
| A3 backbone | `saved_models/model_3001`–`model_3003` | active |
| A3 OOD 头 | `saved_ood_heads/ood_head_39`–`ood_head_47` | active |
| A3 路由报告（9 份） | `ood_reports/ood_routing_20261103_0940*`–`0942*` | active |
| A0\* 路由报告 | `ood_reports/ood_routing_*.json` | 明细见台账 |
| A3 汇总 / bootstrap | `results/2026-11-03/ood_multiseed_with_a3.json`、`bootstrap_ood_ci_with_a3.json` | — |
| 2026-10-28 汇总 / bootstrap | `results/2026-10-28/ood_multiseed_summary_20261028.json`、`bootstrap_ood_ci_20261028.json` | — |
| 公平编码器对照（n=5 补 seed） | `results/2026-11-03/ood_multiseed_fair_encoder_n5.json`、`bootstrap_ood_ci_fair_encoder_n5.json`、`ood_fair_encoder_table_n5.md` | — |
| 知识库规模敏感性 | `results/2026-10-28/cti_kb_scale_{a,b,c,c_behavior,c_strip}.json` | — |
| 映射对比（McNemar） | `explanation_results/eval_mapping_hybrid_20261027_094918.json` | active |
| 解释一致性（strict/v2/v3） | `explanation_results/eval_model2000_20261026_100154{,_rule_v2,_rule_v3}.json` | active |
| 检索命中率 | `explanation_results/eval_retrieval_20261026_105616.json` | active |
| unknown 路径解释 | `explanation_results/unknown_explanations_model2011_ood22_20261028_093615.json` | active |
| 检索-only 交付卡片（C-27） | `results/2026-11-10/triage_delivery/`（`cards_all516.csv`、`cards_true249.csv`、`sample_cards.md`、`metrics.json`、`summary_arms.json`）、`scripts/triage_card.py` | — |
| E10/E11 文本覆盖与同口径审计（C-28） | `split_data/dataset_200/split_openset_0_{full79,pos59,text20_g6}/`（各含 `manifest.json`）、`results/2026-11-20/e10_*`、`e11_text20_g6*`、`scripts/audit_text_coverage.py` | active（split 目录已登记台账） |

## 7. 变更记录

| 日期 | 版本 | 变更 |
|---|---|---|
| 2026-11-03 | v1.0 | 建表：21 条结论（已证实 7 / 未支持 9 / 待检验 5）按闭集、LLM 检测、映射检索、解释质量、泛化五组登记 |
| 2026-11-05 | v1.1 | 公平编码器对照收口：C-19 由“待检验”升为“已证实（本数据/本实现）”，G1 判“不确定”；新增 C-22（last pooling 未支持）、C-23（A0_frozen trade-off 已证实）、C-24（text_adapter 未支持）；C-13 补两步式证据 |
| 2026-11-06 | v1.2 | G1 **终局判定**固化为 C-25（`未支持`：+1.87pp、t-CI [−8.85, +12.59] 跨零，未过 ≥2pp 门槛）；C-19 边界加指向 C-25；明确本阶段不再新增检测变体，`A3_ft`（文本特征离线预算，加开关只会得到与 A3 等价的假变体）与 `A0*_cti`（无文本列）不参评 |
| 2026-11-10 | v1.3 | 方向 2（unknown triage）收口：新增 C-26（四臂 `actionability` 无可检测增益，`A3−A0` −0.075、p=0.555）；C-17 由 `待检验` 改为 `未支持`（首个人工盲评证据，κ 0.748/0.757 为重测信度）；更正 `eval_triage.py` 的 κ 标签（函数实为不加权 Cohen's κ，原打印误写"线性加权"） |
| 2026-11-10 | v1.4 | 检索-only 交付形态收口：新增 C-27（**不确定**——客观指标全达标，`A1−A3` 人评 38 行未标，判定门落"不确定"）；新增 `scripts/triage_card.py` 与 `results/2026-11-10/triage_delivery/`；`eval_triage.py` 增 `--mode arms`（单轮臂间比较，**不输出 κ**，A1/A2 缺分写 `missing` 不插补）；补 C-26 所在表头（原 C-26 为缺表头的孤立行） |
| 2026-11-19 | v1.5 | **预注册 C-28**（E0–E8 口径、门槛、判读规则与边界，依据执行总纲 v1.1 §5；跑数前登记）；新增 §5.1 预注册细则；边界明写单数据集 / 单 1.5B 模型 / 无人类评测 |
| 2026-11-20 | v1.6 | C-28 结果回填（新增 §5.2）：E0/E8.1/E8.2 完成；E8.4 判「待检验」（旧 no_text 检查点跨批次混淆，同估计器对照 Δ≈0）；E3 acc 0.1281 **未支持**、E4 Δ=0 **未支持**（门槛未改）；新增 `scripts/build_semantic_prototypes.py`、`scripts/eval_fewshot_prototypes.py`、`scripts/audit_modality_info.py` 的 `e84` 分支 |
| 2026-11-20 | v1.7 | E8.3 结果回填：A0*(model_2013) 文本侧翻转 2.42% CI[1.69,3.14]、特征侧 3.38% CI[2.54,4.23]（同类 donor、20 字段对齐），门槛 <0.20 **通过**；E8 整体判「部分证实」（E8.4 旧产物仍不可采信）；C-28 状态 `待检验`→**部分证实**；新增 `scripts/e83_perturbation.py`（总纲 v1.3 G4） |
| 2026-11-20 | v1.8 | E8.3 阳性对照（跨类 donor）回填：文本侧 66.2% CI[63.9,68.3] vs 特征侧 10.1%；修正 E8.3 判读为「门槛通过但解读需修正」——不支持「模型不读文本」，文本无额外信息仍由 E8.1/E8.2 承担；`scripts/e83_perturbation.py` 增 `--donor {same,cross}` |
| 2026-11-20 | v1.9 | E9 容量阶梯完成并回填（§5.3 C-29）：Qwen2.5-7B 零样本闭集 0.1130、开集 AUROC 0.4767 / tpr@fpr=1% 0.0（BERT 0.741 / 1.5B 0.614 / 7B 0.477）→ **容量无效**；`scripts/cache_text_embeddings.py` 支持任意维度编码器（3584 维）；新增 `emb/qwen7b_*`、`results/2026-11-20/e9_qwen7b/`（**注**：本条 AUROC 为错误取向，v2.7 已更正为 0.2593/0.3861/0.5233） |
| 2026-11-20 | v2.0 | C4 成本-精度完成（第 7 章）：batch=1 实测延迟 MLP(CPU,1线程) 0.035ms / MLP(GPU) 0.103ms / BERT 编码 7.07ms / A0* 36.36ms（p95 46.71）/ tokenize 0.38ms；前沿在 79 维 MLP（0.9855）饱和，A0* 约 1040 倍成本换 +0.85pp；新增 `scripts/bench_latency.py`、`results/2026-11-20/c4_latency/` |
| 2026-11-20 | v2.1 | 新增 §5.4 **C-30 预注册**（E8.4 重训版）：5 seeds `A0*_no_text`，判据 Δ ≥ −1pp；总纲升 v1.5 授予唯一重训例外 |
| 2026-11-20 | v2.2 | E8.4 重训版完成：5 seeds `A0*_no_text` = 0.9807±0.0039，Δ=−1.33pp CI[−1.67,−1.08] → **未通过** C-30 判据；结论限定为「不能声称文本可省」，并声明与 LLM 容量混叠 |
| 2026-11-20 | v2.3 | §5.2 新增「E8 检查1 确定性复核」行（**补记**，原误标 v1.9）：9362/9362 逐条一致、`:.4g` 有损编码（test 碰撞 8.24%）→ 文本＝f(20 字段)，R≈0 属构造性必然；新增 `scripts/check_text_determinism.py` 与该产物；E8.4 产物加机器可读标记 `trustworthy:false / usable_for_claim:false / verdict:待检验`；`e83_perturbation.py` 的 gate 改为按 donor 角色输出（阳性对照标 `applicable:false`，不再出现误导性 `pass:false`）；两份 e83 产物按新 schema 重跑，数值逐位复现 |
| 2026-11-20 | v2.4 | **E10 文本覆盖审计**（新增 §5.5）：新建 `split_openset_0_{full79,pos59}`（位置键紧凑模板 + 59/79 字段文本，`truncation=0`、`determinism=600/600`）；full79 R=0.0588(CI[0.041,0.082])/0.0131/hgb −0.0030 → 「不确定（偏通过）」，排除「20 字段压低上界」；pos59 正例 logreg 0.1676(CI[0.137,0.200])、mlp 0.0646(CI[0.052,0.076])、hgb ≈0 → 「部分通过」，判据有刻度但未达 0.30 且随特征侧精度单调下降（天花板）；C-20 状态 `待检验`→**未支持**（E3–E6/E9 全部未达 ≥2pp）；C-21 状态 `待检验`→**已证实（描述性）**（C4：0.9855/0.035ms vs 0.9940/36.36ms）；§5.1 边界补第 5–7 条；新增 `scripts/audit_text_coverage.py`、`utils/flow_features.py::generate_compact_text`、`BertEncoder.forward(max_length=)`、`audit_modality_info.py --estimator mlp` |
| 2026-11-20 | v2.5 | §5.1 补第 8 条方法学边界：条件互信息为分类器插件估计（`I=H−CE`，nats），`R` 随特征侧精度单调下降、不可跨估计器比较，bootstrap CI 不重训、不含估计器方差 → 报 R 须标容量档并以三档跨度为真实误差棒；据此**修正 §5.2 E8.2 判读**：0.121 nats 改判「真实的小增量（≈5.7%）」，HGB 的 −0.020 归因天花板效应、不得用于否决，本条只支持「未检出 > 约 6% 特征信息的增量」；§5.2 E8.3 行同步改为「额外信息受 E8.1 高冗余 + E8.2 ≤6% 上界约束」 |
| 2026-11-20 | v2.6 | 新增 §5.6 **E11 同口径复核**：20 字段 + 位置键模板 + `.6g`（碰撞率 test 8.24%→0.39%），`R` = logreg 0.0523 / mlp 0.0098 / hgb −0.0073 → 与 E8（0.057）、E10-a（0.0588）跨度 <0.007，**「有损编码压低上界」与「字段覆盖压低上界」两条替代解释均被排除**；同文本 E8.1 的 R² 反降至 0.4103/0.6300，说明低 R² 不等于信息少；`audit_text_coverage.py` 增 `--fields text20`；§6 补 E10/E11 产物索引 |
| 2026-11-20 | v2.7 | **修正 E3/E5/E6/E9 的 AUROC 取向**：`eval_fewshot_prototypes.py` / `eval_open_set_prototypes.py` 原把「已知」设为正类、以距离为分数，算出的是检测取向的**补**（1−AUROC）；改为「未知=正类」后：BERT 0.7407→**0.2593**、Qwen1.5B 0.6139→**0.3861**、7B 0.4767→**0.5233**；E6 BERT 热启动 0.7584→0.2416、Qwen 0.4643→0.5357。`tpr@fpr=1%` 与全部门槛判定不变。同步更新表 6-1/6-3/6-5、图 4、SUMMARY 与总纲 v1.9 |
| 2026-11-22 | v2.8 | **冻结 v2.7 基线**（tag `claims-v2.7-frozen`、副本 `docs/claims_v2.7_frozen.md`）；新增 **C-31**（E12 跨数据集复现）与 **C-32**（E13 模型家族），状态均为 `待检验`；新增 §5.7 / §5.8 预注册；**C-01–C-30 的数值、状态与门槛一律不动** | 用户决定在保住现有结论的前提下探索扩展；按总纲 v1.10 先登记后执行 | 新增 E12/E13；主论文结论不变 |
| 2026-11-25 | v2.9 | 新增 §0 状态 `已证实（负向上界）` 与判定规则（预注册 margin + CI 上界严格小于 margin）；新增 **C-33/C-34/C-35** 三条负向登记（派生自 C-25/C-28/C-20 产物，**无新实验**）：增益上界 +12.6pp、文本增量 ≤0.082（logreg 档）、语义原型增益 ≤2pp；新增 §5.9 判定说明；**C-01–C-30 的数值、状态、边界一律不动**；论文正文改引 C-33–C-35，`未支持` 仅保留在台账 | 用户要求把 C1–C3 的"未证实"转为可引用的效应上界；冻结区不动，只增负向条目 | 新增 C-33–C-35；主论文结论不变 |

> 新增结论必须先定状态再写数值；状态升级（未支持 → 已证实）需要新的预注册口径与产物，
> 并在此表追加变更行。
