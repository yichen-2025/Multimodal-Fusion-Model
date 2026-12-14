"""E12 数据集 schema 校验 CLI（跑数前的强制闸门）。

用法：
    python scripts/validate_dataset_schema.py --dataset dataset_cicids2018 \
        --csv data/cicids2018/Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv

行为：加载注册表中的 schema，对给定 CSV 执行 validate_against_csv()；
通过则打印校验摘要，失败则以非零退出码终止（禁止静默回退）。
本脚本只读，不写任何产物。
"""

import argparse
import os
import sys

# 允许以 `python scripts/validate_dataset_schema.py` 方式从仓库根目录运行
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入 dataset_schemas 即完成注册
import dataset_schemas.cicids2018  # noqa: F401,E402
from utils.schema_registry import get_schema_by_key, validate_against_csv  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="E12 dataset schema 校验")
    parser.add_argument("--dataset", required=True,
                        help="schema key，如 dataset_cicids2018")
    parser.add_argument("--csv", required=True, help="待校验的 CSV 文件路径")
    args = parser.parse_args()

    schema = get_schema_by_key(args.dataset)
    try:
        messages = validate_against_csv(schema, args.csv)
    except Exception as exc:
        print(f"[FAIL] schema 校验未通过: {exc}")
        sys.exit(1)

    for msg in messages:
        print(f"[OK] {msg}")
    print(f"[OK] {schema.key} 可用于 E12 管线（numeric_dim/text_features/"
          f"unknown_holdout 已对齐真实 CSV）")


if __name__ == "__main__":
    main()
