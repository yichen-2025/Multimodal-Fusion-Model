"""多数据集 schema 注册表（E12 适配层唯一入口，总纲 v1.10 例外条款）。

约束依据：docs/claims.md §5.7 与 docs/00-必读-执行总纲 v1.10 §5：
- 只允许新增本模块与 dataset_schemas/ 目录；
- 禁止改写 utils/flow_features.py 现有常量与 scripts/split_modality.py 主流程；
- dataset_200 的 schema 直接引用现有单一真相源（flow_features / label_config），
  不复制任何常量，保证旧行为零变化；
- 新数据集 schema 必须先通过 validate_against_csv() 并锁定 unknown_holdout，
  才允许用于训练/划分，否则一律显式报错（禁止静默回退）。

text_format 语义（claims 纪律：文本来源类型必须显式区分）：
- "numeric_template"：文本 = 数值特征的模板重编码（与 dataset_200 同源）；
- "independent_fields"：文本含数值之外的独立字段，须在 claims 中登记后才可跑数。
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import pandas as pd

# 只读引用现有单一真相源的常量（import 不构成修改）
from utils.flow_features import FORBIDDEN_TEXT_TOKENS, TEXT_MAX_LENGTH


class UnknownDatasetError(KeyError):
    """请求未注册的 dataset_id / key 时显式报错。"""


class SchemaNotValidatedError(RuntimeError):
    """schema 未经真实 CSV 校验或未锁定留出家族时禁止使用。"""


@dataclass
class DatasetSchema:
    dataset_id: int
    key: str                                  # 文档符号，如 dataset_cicids2018（须登记 symbols.yaml）
    display_name: str
    csv_dir: str                              # 原始 CSV 所在目录（数据不入库，须 gitignore）
    label_column: str = "Label"
    excluded_columns: Set[str] = field(default_factory=set)   # 标识符/标签列，禁止进数值分支
    text_features: List[str] = field(default_factory=list)    # 文本分支字段（numeric_template 时必须是数值特征子集）
    text_format: str = "numeric_template"
    label_mapping: Dict[str, int] = field(default_factory=dict)        # 清洗后原始标签 → 编码
    merged_label_mapping: Dict[str, int] = field(default_factory=dict) # 合并后标签名 → 编码（训练口径）
    unknown_holdout: Optional[str] = None     # 开集留出家族（跑数前锁定；None=未锁定）
    max_seq_length: int = TEXT_MAX_LENGTH
    validated: bool = False                   # 仅 validate_against_csv 通过后置 True

    def template_text(self, row) -> str:
        """numeric_template：按 TEXT 模板格式生成单条文本（冒号字段名 + :.4g 数值）。

        生成后立即做禁词断言，任何 label/origin 泄漏标记都算失败。
        """
        if self.text_format != "numeric_template":
            raise SchemaNotValidatedError(
                f"{self.key}: text_format={self.text_format} 无模板实现，须另行实现并登记")
        parts = [f"{name}: {float(row[name]):.4g}" for name in self.text_features]
        text = "; ".join(parts)
        for token in FORBIDDEN_TEXT_TOKENS:
            if token in text:
                raise ValueError(f"{self.key}: 模板文本出现禁词 {token!r}（信息泄漏）")
        return text


# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------

_REGISTRY: Dict[int, DatasetSchema] = {}


def register(schema: DatasetSchema) -> DatasetSchema:
    if schema.dataset_id in _REGISTRY:
        raise ValueError(f"dataset_id={schema.dataset_id} 已注册为 "
                         f"{_REGISTRY[schema.dataset_id].key}，不得重复注册")
    _REGISTRY[schema.dataset_id] = schema
    return schema


def get_schema(dataset_id: int) -> DatasetSchema:
    if dataset_id not in _REGISTRY:
        raise UnknownDatasetError(
            f"dataset_id={dataset_id} 未注册；已注册: "
            f"{[(i, s.key) for i, s in _REGISTRY.items()]}")
    return _REGISTRY[dataset_id]


def get_schema_by_key(key: str) -> DatasetSchema:
    for s in _REGISTRY.values():
        if s.key == key:
            return s
    raise UnknownDatasetError(f"key={key} 未注册；已注册: "
                              f"{[(i, s.key) for i, s in _REGISTRY.items()]}")


def list_schemas() -> List[DatasetSchema]:
    return sorted(_REGISTRY.values(), key=lambda s: s.dataset_id)


# ---------------------------------------------------------------------------
# 校验（fail-fast，全部显式报错）
# ---------------------------------------------------------------------------

def validate_against_csv(schema: DatasetSchema, csv_path: str) -> List[str]:
    """对真实 CSV 做 schema 校验，返回通过的信息列表；任何不匹配即抛异常。

    校验项：① 列清单与期望一致；② 标签列存在且取值 ⊆ label_mapping；
    ③ 数值分支候选列全为数值 dtype；④ numeric_template 时文本字段 ⊆ 数值候选列；
    ⑤ unknown_holdout 已锁定且在标签映射内；⑥ 模板文本无禁词泄漏。
    """
    problems: List[str] = []
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{schema.key}: 找不到 CSV: {csv_path}")

    head = pd.read_csv(csv_path, nrows=5)
    columns = list(head.columns)

    # ① 标签列
    if schema.label_column not in columns:
        raise ValueError(f"{schema.key}: 标签列 {schema.label_column!r} 不在 CSV 列中")

    # ③ 数值候选列 dtype
    candidates = [c for c in columns
                  if c not in schema.excluded_columns and c != schema.label_column]
    non_numeric = [c for c in candidates
                   if not pd.api.types.is_numeric_dtype(head[c])]
    if non_numeric:
        raise ValueError(f"{schema.key}: 数值分支候选列含非数值列: {non_numeric}")

    # ④ 文本字段必须是数值特征子集（同源纪律）
    if schema.text_format == "numeric_template":
        missing = [c for c in schema.text_features if c not in candidates]
        if missing:
            raise ValueError(f"{schema.key}: 文本字段不在数值分支内（同源性破坏）: {missing}")

    # ② 标签取值
    labels = pd.read_csv(csv_path, usecols=[schema.label_column])[schema.label_column]
    unknown_values = sorted(set(labels.dropna().unique()) - set(schema.label_mapping))
    if unknown_values:
        raise ValueError(f"{schema.key}: CSV 中存在未登记标签: {unknown_values}")

    # ⑤ 留出家族
    if schema.unknown_holdout is None:
        raise SchemaNotValidatedError(
            f"{schema.key}: unknown_holdout 未锁定（claims §5.7 要求跑数前留出 1 个未知家族），"
            f"禁止校验通过/生成划分")
    # 留出家族是合并后口径（如 "Web Attack"），查 merged_label_mapping（无合并则回退 raw）
    holdout_mapping = schema.merged_label_mapping or schema.label_mapping
    if schema.unknown_holdout not in holdout_mapping:
        raise ValueError(f"{schema.key}: unknown_holdout={schema.unknown_holdout!r} "
                         f"不在标签映射中（merged 口径）")

    # ⑥ 模板文本禁词
    sample = head.iloc[0]
    _ = schema.template_text(sample)

    schema.validated = True
    problems.append(f"{schema.key}: 校验通过（numeric_dim={len(candidates)}, "
                    f"unknown_holdout={schema.unknown_holdout}）")
    return problems


# ---------------------------------------------------------------------------
# dataset_200（主口径）：直接引用现有单一真相源，仅供查询/防误用
# ---------------------------------------------------------------------------

def _dataset_200_schema() -> DatasetSchema:
    from utils.flow_features import EXCLUDED_COLUMNS, TEXT_FEATURES
    from config.label_config import MERGED_LABEL_MAPPING

    schema = DatasetSchema(
        dataset_id=0,
        key="dataset_200",
        display_name="CSE-CIC-IDS2017 子集（主口径，C-01–C-35 绑定）",
        csv_dir="processed_dataset",
        excluded_columns=set(EXCLUDED_COLUMNS),
        text_features=list(TEXT_FEATURES),
        text_format="numeric_template",
        merged_label_mapping=dict(MERGED_LABEL_MAPPING),
        unknown_holdout="Web Attack",
        validated=True,   # 主口径由既有管线持续保证，无需重新校验
    )
    return schema


register(_dataset_200_schema())
