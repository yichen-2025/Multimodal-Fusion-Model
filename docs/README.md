# 文档索引

复现只有一个人口：仓库根的 [`REPRODUCE.md`](../REPRODUCE.md)。

| 类别 | 文件 | 用途 |
|---|---|---|
| 复现入口 | `../REPRODUCE.md` | 从零环境、组件来源、C-01–C-35 逐条命令与容差 |
| 结论登记 | `claims.md` | 唯一登记处；编号、边界、状态 |
| 冻结基线 | `claims_v2.7_frozen.md` | v2.7 冻结副本（tag `claims-v2.7-frozen`），禁止回改 |
| 项目总纲 | `00-必读-执行总纲-基于LLM的恶意流量识别研究-下一步方案.md` | 执行总纲（E12/E13 预注册依据） |
| 运行规范 | `run_tracker_usage.md` | run.py 运行记录规范 |
| 设计说明 | `explain-rag分支复现方式.md` | 分支设计与背景，不提供复现步骤 |
| 理论与论证 | `theory.md`、`研究思路与论证链.md` | 方法定义与论证结构 |
| 阶段结论 | `stage_conclusion_*.md` | 各阶段结果快照 |
| 协议 | `triage_protocol.md` | 人工盲评协议，不在论文范围内 |
| 旧口径速查 | `commands.md` | 2026-08 参数快照，不得用于复现 |
| 示意图 | `原理图_mermaid.md`、`数据集处理流程图_mermaid.md` | 架构与数据流程图 |
| 论文正文 | `chapters/` | 第 1–9 章草稿与全文 v1 |
| 历史 | `history/` | Phase1 旧口径记录、2026-08 调研、旧版实施指南（how_to_run、implementation_guide） |
| 存档 | `archive/` | 旧版复现文档，仅存档；以 `REPRODUCE.md` 为准 |

新增文档时先判断属于哪一类；复现相关内容只允许写在 `REPRODUCE.md`。
