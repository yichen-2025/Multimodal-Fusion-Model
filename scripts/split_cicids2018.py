"""CIC-IDS2018 闭集划分入口（dataset_id=1，E12 第一档）。

清洗产物 processed_dataset/dataset_1.csv → split_data/dataset_1/split_0。
红线脚本 split_modality.py 零修改复用（清洗产物列名已改为 dataset_200 规范名，
TEXT_FEATURES / select_numeric_columns / generate_text_description 全部适用）。
本入口仅做 schema 一致性前置断言，然后转调 split_modality(dataset_id=1)。

用法：/root/miniconda3/bin/python scripts/split_cicids2018.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dataset_schemas.cicids2018 import MERGED_LABEL_MAPPING  # noqa: E402
from utils.flow_features import (  # noqa: E402
    EXCLUDED_COLUMNS,
    TEXT_FEATURES,
    assert_finite,
    select_numeric_columns,
)
from utils.schema_registry import get_schema_by_key  # noqa: E402
from scripts.split_modality import split_modality  # noqa: E402

INPUT_CSV = PROJECT_ROOT / "processed_dataset" / "dataset_1.csv"


def preflight(df):
    """schema 一致性断言（任何不匹配即退出，禁止静默适配）。"""
    schema = get_schema_by_key("dataset_cicids2018")
    if schema.unknown_holdout is None:
        raise RuntimeError("unknown_holdout 未锁定（claims §5.7）")

    missing_text = [c for c in TEXT_FEATURES if c not in df.columns]
    if missing_text:
        raise ValueError(f"清洗产物缺规范文本字段: {missing_text}")

    numeric = select_numeric_columns(df)
    assert_finite(df, numeric, split_name="dataset_1 清洗产物")
    print(f"数值分支维度: {len(numeric)}（schema 校验口径 78）")
    if len(numeric) != 78:
        raise ValueError(f"numeric_dim={len(numeric)} != 78，与 schema 校验不一致")

    labels = df["Label"]
    if not pd.api.types.is_numeric_dtype(labels):
        raise ValueError("Label 必须为 merged 编码数值列")
    unknown_codes = set(labels.unique()) - set(MERGED_LABEL_MAPPING.values())
    if unknown_codes:
        raise ValueError(f"出现未登记编码: {sorted(unknown_codes)}")

    holdout_code = MERGED_LABEL_MAPPING[schema.unknown_holdout]
    n_holdout = int((labels == holdout_code).sum())
    if n_holdout == 0:
        raise ValueError(f"留出家族 {schema.unknown_holdout!r}(code={holdout_code}) "
                         f"在清洗产物中为空")
    print(f"留出家族 {schema.unknown_holdout}(code={holdout_code}): {n_holdout} 行")
    known_codes = sorted(set(labels.unique()) - {holdout_code})
    print(f"已知类编码: {known_codes}（{len(known_codes)} 类）")
    return len(known_codes), len(numeric)


def _rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) // 1024
    return -1


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"{INPUT_CSV} 不存在，先运行 scripts/clean_cicids2018.py")
    df = pd.read_csv(INPUT_CSV)
    print(f"载入 {INPUT_CSV}: {df.shape[0]} 行 × {df.shape[1]} 列 (rss={_rss_mb()}MB)")
    num_classes, numeric_dim = preflight(df)
    print(f"前置断言全部通过 (rss={_rss_mb()}MB)，转调 split_modality(dataset_id=1, split_id=0) ...\n")
    split_modality(dataset_id=1, split_id=0)
    print("\n完成。后续: make_openset_split --dataset_id 1 --source_split_id 0 "
          f"--hold_out_classes {MERGED_LABEL_MAPPING['Web Attack']} ...")
    print(f"validate_inputs 建议参数: --num_classes {num_classes} "
          f"--expected_numeric_dim {numeric_dim}")


if __name__ == "__main__":
    main()
