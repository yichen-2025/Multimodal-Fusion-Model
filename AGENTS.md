# AI 协作规范（AGENTS.md）

AI 助手在本仓库工作时必须遵守以下规则。本文件是 AI 会话的行为约束；符号定义的唯一注册处是 [docs/symbols.yaml](docs/symbols.yaml)。

## 符号规则

1. **先读注册表**：任何涉及编号（`C-xx` 结论、`C1`–`C4` 创新点、`E0`–`E13` 实验、`A` 系列变体/解释臂、`L0`–`L4` 复现等级、`G1`–`G5` GPU 任务、`P0`/`P1`/`P2` 里程碑、`model_*`/`dataset_*`/`ood_head_*` 产物流水号）的输出之前，先读 `docs/symbols.yaml`，禁止凭记忆解释编号。
2. **首现展开**：编号在输出中首次出现必须写为「编号（全称，一句话含义）」，例如「`A0*`（Qwen2.5-1.5B + LoRA 文本编码器主干变体，命令行需加引号）」；后续方可单独使用编号。
3. **禁止造新编号**：输出中出现的每个编号都必须能在注册表查到；确需新符号，先登记 `docs/symbols.yaml` 再使用，不得引入第二套编号/等级体系。
4. **高危歧义**：`A3`（变体 vs 解释臂）、`C-01`（结论）vs `C1`（创新点）、`A0*`（变体名，非 shell 通配符）、`P1`（里程碑 vs Phase1 历史子步骤）——写作时必须显式消歧。
5. **编号只作索引**：面向复现者的文本（README、REPRODUCE.md）中，结论本身用自然语言陈述，编号放括号或表格里；复现者不读编号也应能看懂句子。

## 引用与红线

6. 引用任何结论必须带 `C-xx` 编号、状态（已证实/未支持/待检验等）与产物路径，以 `docs/claims.md` 为唯一登记处。
7. **冻结物不得修改**：`docs/claims_v2.7_frozen.md`、git tag `claims-v2.7-frozen`、GitHub Release `stage-1-frozen` 及其三个资产包；新资产用独立新 tag（带 scope 命名 + MANIFEST.json）。
8. **不修改现有 ID 命名**（`dataset_200`、`A0*`、`model_2013`、目录名等），避免破坏代码、台账、历史产物的引用一致性。
9. 归档代替删除：废弃产物/脚本移入 `_archive/`，不删除日志与台账。

## 提交前检查

10. 运行 `python tools/lint_symbols.py`：所有 markdown（不含 `docs/archive/`、`docs/claims_v2.7_frozen.md`、`results/`）中出现而未注册的编号必须清零。
