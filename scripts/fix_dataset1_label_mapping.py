"""dataset_1 专用：用 schema 的 2018 标签名校正 split_modality 产出的 IDS2017 名字表。

红线 split_modality.py 以 IDS2017 label_config 渲染 label_mapping.json；
dataset_1 的类名来自 CIC-IDS2018 合并家族（schema MERGED_LABEL_MAPPING）。
本脚本按 schema 重写 split_0 / split_openset_0 的 label_mapping.json（仅名字表，
npz 码值不动），并在 stdout 留存前后对照供台账登记。
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dataset_schemas.cicids2018 import MERGED_LABEL_MAPPING, UNKNOWN_HOLDOUT


def main():
    mapping = {name: code for name, code in
               sorted(MERGED_LABEL_MAPPING.items(), key=lambda kv: kv[1])
               if code < 90}
    assert mapping[UNKNOWN_HOLDOUT] == max(mapping.values()), "留出家族必须持最大码"
    names = {code: name for name, code in mapping.items()}
    for split in ["split_0", "split_openset_0"]:
        p = PROJECT_ROOT / "split_data" / "dataset_1" / split / "label_mapping.json"
        if not p.exists():
            print(f"{p}: 不存在，跳过")
            continue
        old = json.loads(p.read_text(encoding="utf-8"))
        if split == "split_0":
            out = dict(mapping)  # 名->码
        else:
            # openset 原格式为 码->名；留出家族持最大码，在 openset 中即 unknown_label，
            # 码值不变仅名字改为 unknown（与 make_openset_split 的 unknown_label 一致）
            holdout_code = max(mapping.values())
            out = {str(c): names[c] for c in sorted(names) if c != holdout_code}
            out[str(holdout_code)] = "unknown"
        p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"=== {p.name} ({split}) ===")
        print("old:", json.dumps(old, ensure_ascii=False))
        print("new:", json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
