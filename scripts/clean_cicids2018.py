"""CIC-IDS2018 清洗入口（E12 第一档，claims §5.7 / C-31）。

流式清洗 10 个官方 CSV（容器 2GB 内存约束，禁止整体加载）：

  1. 列名 strip；丢弃规范白名单之外的列（Thuesday-20-02 特有 5 个标识列，
     见 schema FILE_EXTRA_EXCLUDED_COLUMNS 的动态化实现——任何白名单外列均丢弃并计数）；
  2. 丢弃 KNOWN_GLITCH_LABELS 脏行（Thuesday-20-02 Excel 1048576 行截断的表头残留）；
  3. 任何标签值不在 RAW_LABEL_MAPPING → 立即报错（禁止静默丢弃未知标签）；
  4. 数值列 to_numeric（errors='coerce'），±inf → NaN，任一数值列含 NaN 的行剔除（逐文件计数）；
  5. 12 处缩写列名改为 dataset_200 规范名（schema CANONICAL_RENAME），
     使红线脚本 split_modality.py 零修改即可处理 dataset_id=1；
  6. 标签经 RAW_FAMILY → MERGED_LABEL_MAPPING 得到训练编码（Web Attack 合并家族=9）；
  7. 全量清洗行逐文件存档 data_cleaned/cicids2018/<原文件名>.csv（审计证据，gitignore）；
  8. 每类 reservoir 采样（cap 5000，seed 42）构成候选池（≈65k 行，内存可控），
     候选池内按 extract_subset 同语义去重（跨标签重复特征组整组剔除、组内保留首个），
     再 balanced 截断至每类 769 行（13×769=9997，镜像 dataset_200 的 9999 行量级）；
  9. 输出 processed_dataset/dataset_1.csv（79 列 = 78 数值 + Label 编码）。

与 dataset_200 管线的口径偏差（受 2GB 内存约束，显式登记不得静默）：
  extract_subset 是"全量去重 → 采样"；本脚本是"全量 reservoir 采样 → 池内去重 → 截断"。
  去重语义一致（同一实现语义），仅顺序不同；计数全部打印，ledger 登记时引用。

用法：/root/miniconda3/bin/python scripts/clean_cicids2018.py [--no-archive]
"""

import argparse
import gc
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dataset_schemas.cicids2018 import (  # noqa: E402
    CANONICAL_RENAME,
    FILE_EXTRA_EXCLUDED_COLUMNS,
    KNOWN_GLITCH_LABELS,
    MERGED_LABEL_MAPPING,
    RAW_COLUMNS,
    DEGENERATE_CODES,
    RAW_FAMILY,
    RAW_LABEL_MAPPING,
)
from utils.schema_registry import get_schema_by_key, validate_against_csv  # noqa: E402

# 参照 CSV：非脏文件（无 glitch 行/额外列），进程内先行校验 schema
REF_CSV = "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv"

CSV_DIR = PROJECT_ROOT / "data" / "cicids2018"
ARCHIVE_DIR = PROJECT_ROOT / "data_cleaned" / "cicids2018"
OUTPUT_CSV = PROJECT_ROOT / "processed_dataset" / "dataset_1.csv"

CHUNK_SIZE = 8_000     # 无卡模式实测容器仅 ~500MB RAM（非计划预期 2GB），对象块需 ≤35MB    # 2GB 内存约束：dtype=str 读取时对象块 ≈100MB/块，
                       # 100k 块会 OOM（首次运行 DONE_137 实证）
POOL_CAP = 5000        # 每类 reservoir 容量
TARGET_PER_CLASS = 769 # 13 类 × 769 = 9997 ≈ dataset_200 的 9999 行量级
SEED = 42
STATE_PATH = Path("/root/autodl-tmp/cicids2018_clean_state.pkl")

NUMERIC_COLS = [c for c in RAW_COLUMNS if c not in ("Timestamp", "Label")]
WHITELIST_SET = set(RAW_COLUMNS)

RAW_TO_CODE = {
    raw: MERGED_LABEL_MAPPING[family] for raw, family in RAW_FAMILY.items()
}


def rss_mb() -> int:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return -1


def strip_glitch_lines(src: Path, dst: Path) -> int:
    """行过滤剥掉表头残留脏行（以 ',Label' 结尾的行，含首行表头保留）。"""
    removed = 0
    with src.open("r", errors="replace") as fin, dst.open("w") as fout:
        for i, line in enumerate(fin):
            if i == 0:
                fout.write(line)
                continue
            if line.rstrip("\r\n").endswith(",Label"):
                removed += 1
                continue
            fout.write(line)
    return removed


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-archive", action="store_true",
                    help="跳过全量清洗存档（仅输出 dataset_1.csv）")
    return ap.parse_args()


def clean_chunk(chunk, file_name, stats):
    """单块清洗：返回 (features float32 array, codes array, cleaned df or None)。"""
    chunk.columns = chunk.columns.str.strip()

    extra = [c for c in chunk.columns if c not in WHITELIST_SET]
    if extra:
        chunk = chunk.drop(columns=extra)
        stats["extra_col_rows"] += len(chunk)

    missing = [c for c in RAW_COLUMNS if c not in chunk.columns]
    if missing:
        raise ValueError(f"{file_name}: 块内缺列 {missing}（禁止静默处理）")
    chunk = chunk[RAW_COLUMNS]

    labels = chunk["Label"].astype(str).str.strip()
    glitch_mask = labels.isin(KNOWN_GLITCH_LABELS) | labels.isna()
    stats["glitch_rows"] += int(glitch_mask.sum())
    chunk = chunk[~glitch_mask]
    labels = labels[~glitch_mask]

    unknown = set(labels.unique()) - set(RAW_LABEL_MAPPING)
    if unknown:
        raise ValueError(f"{file_name}: 出现未登记标签 {sorted(unknown)}（禁止静默丢弃）")

    feats = chunk[NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")
    feats = feats.replace([np.inf, -np.inf], np.nan)
    good = feats.notna().all(axis=1)
    stats["naninf_rows"] += int((~good).sum())

    feats = feats[good]
    labels = labels[good]
    codes = labels.map(RAW_TO_CODE).to_numpy(np.int64)
    stats["kept_rows"] += len(feats)
    for code, cnt in pd.Series(codes).value_counts().items():
        stats["class_counts"][int(code)] += int(cnt)
    return feats.to_numpy(np.float32), codes, feats, codes


def main():
    args = parse_args()
    t0 = time.time()
    schema = get_schema_by_key("dataset_cicids2018")
    if schema.unknown_holdout is None:
        raise RuntimeError("unknown_holdout 未锁定（claims §5.7），禁止清洗")
    ref = CSV_DIR / REF_CSV
    if not ref.exists():
        raise FileNotFoundError(f"参照 CSV 不存在: {ref}")
    for msg in validate_against_csv(schema, str(ref)):
        print(msg)

    files = [f for f in sorted(CSV_DIR.glob("*.csv"))
             if not f.name.startswith("_")]
    if not files:
        raise FileNotFoundError(f"未找到 CSV: {CSV_DIR}")

    rng = random.Random(SEED)
    pools = defaultdict(list)      # merged_code -> list[(np.ndarray float32 78,)]
    pool_seen = defaultdict(int)   # 每类已见行数（reservoir 分母）
    file_stats = {}
    done_names = []

    import pickle
    if STATE_PATH.exists():
        state = pickle.load(STATE_PATH.open("rb"))
        if state["files_done"] == [f.name for f in files][:len(state["files_done"])]:
            pools = defaultdict(list,
                {int(k): v for k, v in state["pools"].items()})
            pool_seen = defaultdict(int,
                {int(k): v for k, v in state["pool_seen"].items()})
            rng = state["rng"]
            file_stats = state["file_stats"]
            done_names = state["files_done"]
            files = files[len(done_names):]
            print(f"断点续跑：跳过已完成 {len(done_names)} 个文件", flush=True)
        else:
            print("状态文件与文件列表不匹配，忽略", flush=True)

    if not args.no_archive:
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    for f in files:
        stats = {"extra_col_rows": 0, "glitch_rows": 0, "naninf_rows": 0,
                 "kept_rows": 0, "class_counts": defaultdict(int)}
        archive_path = ARCHIVE_DIR / f.name
        archive_started = False
        print(f"\n=== {f.name} ===", flush=True)
        if f.name in FILE_EXTRA_EXCLUDED_COLUMNS:
            # 大文件（3.8GB）：先剥脏行再 float32 直读（str 对象 churn 会 RSS 碎片化，
            # 无卡模式 500MB cgroup 下实测 DONE_137；float32 块 ~17MB 无此问题）
            tmp = CSV_DIR / f"_stripped_{f.name}"
            n_strip = strip_glitch_lines(f, tmp)
            stats["glitch_rows"] += n_strip
            print(f"  行过滤剥离脏行 {n_strip}，改 float32 直读", flush=True)
            read_path = tmp
            dt = {c: "float32" for c in NUMERIC_COLS}
            dt["Label"] = "str"
            extra_names = FILE_EXTRA_EXCLUDED_COLUMNS[f.name]
            dt.update({c: "str" for c in extra_names})
            reader = pd.read_csv(read_path, chunksize=50_000, dtype=dt,
                                 keep_default_na=True)
        else:
            read_path = f
            reader = pd.read_csv(read_path, chunksize=CHUNK_SIZE, dtype=str)
        for i, chunk in enumerate(reader):
            arr, codes, feats_df, codes_series = clean_chunk(chunk, f.name, stats)
            if arr.shape[0] == 0:
                continue
            # reservoir 每类采样
            for row, code in zip(arr, codes):
                pool_seen[code] += 1
                pool = pools[code]
                if len(pool) < POOL_CAP:
                    pool.append(row.copy())   # copy() 断开视图：否则视图钉住整个块基数组（~17MB/块），RSS 线性涨到 OOM
                else:
                    j = rng.randint(0, pool_seen[code] - 1)
                    if j < POOL_CAP:
                        pool[j] = row.copy()
            # 全量存档（规范列名 + merged 编码）
            if not args.no_archive:
                out = feats_df.rename(columns=CANONICAL_RENAME).copy()
                out["Label"] = codes
                if not archive_started:
                    out.to_csv(archive_path, index=False, mode="w", header=True)
                    archive_started = True
                else:
                    out.to_csv(archive_path, index=False, mode="a", header=False)
            if (i + 1) % 20 == 0:
                gc.collect()
                print(f"  chunk {i+1}: 累计保留 {stats['kept_rows']} / rss={rss_mb()}MB",
                      flush=True)
        file_stats[f.name] = stats
        gc.collect()
        if read_path != f:
            read_path.unlink(missing_ok=True)
        done_names.append(f.name)
        with STATE_PATH.open("wb") as fh:
            pickle.dump({"files_done": done_names, "pools": dict(pools),
                         "pool_seen": dict(pool_seen), "rng": rng,
                         "file_stats": file_stats}, fh)
        print(f"  [checkpoint] 已完成 {len(done_names)}/10 文件", flush=True)
        print(f"  保留 {stats['kept_rows']} 行 / 脏行 {stats['glitch_rows']} / "
              f"NaN-inf 行 {stats['naninf_rows']} / 额外列行 {stats['extra_col_rows']}",
              flush=True)

    # ---- 候选池汇总 → 去重 → balanced 截断 ----
    print("\n=== 候选池汇总 ===", flush=True)
    rows, codes = [], []
    for code, pool in sorted(pools.items()):
        for row in pool:
            rows.append(row)
            codes.append(code)
    X = np.vstack(rows)
    y = np.array(codes, dtype=np.int64)
    print(f"池大小: {len(y)} 行（目标 cap {POOL_CAP}/类）")

    canon_cols = [CANONICAL_RENAME.get(c, c) for c in NUMERIC_COLS]
    df = pd.DataFrame(X, columns=canon_cols)
    df["Label"] = y

    # 跨标签重复特征组整组剔除；组内重复保留首个（extract_subset 同语义）
    row_hash = pd.util.hash_pandas_object(df[canon_cols], index=False)
    grp_nunique = df.groupby(row_hash)["Label"].nunique()
    conflict_hashes = grp_nunique[grp_nunique > 1].index
    n_conflict = int(row_hash.isin(conflict_hashes).sum())
    df = df[~row_hash.isin(conflict_hashes)]
    before = len(df)
    df = df.drop_duplicates(subset=canon_cols, keep="first")
    n_dup = before - len(df)
    print(f"跨标签冲突剔除 {n_conflict} 行 / 组内重复剔除 {n_dup} 行 / 去重后 {len(df)} 行")

    # 退化类核查（2026-12-17 跑数前决策，见 schema DEGENERATE_CLASSES）：
    # 去重后每类行数 = 该类唯一 78 维特征向量数；登记的退化类必须实证一致，禁止静默扩缩
    class_unique = df["Label"].value_counts()
    print("去重后每类唯一向量数:")
    for code, cnt in sorted(class_unique.items()):
        name = next(k for k, v in MERGED_LABEL_MAPPING.items() if v == code)
        print(f"  {code:3d} {name:<26s} = {cnt}")
    degen_codes = set(DEGENERATE_CODES)
    degen_found = {c for c in degen_codes if int(class_unique.get(c, 0)) < TARGET_PER_CLASS}
    if degen_found != degen_codes:
        raise ValueError(f"登记的退化类与数据实证不符: 登记={sorted(degen_codes)}, "
                         f"实证={sorted(degen_found)}（须人工重新登记，禁止静默）")
    nondegen_low = sorted(int(c) for c in class_unique.index
                          if c not in degen_codes and int(class_unique[c]) < TARGET_PER_CLASS)
    if nondegen_low:
        raise ValueError(f"未登记类唯一向量数不足 {TARGET_PER_CLASS}: {nondegen_low}"
                         f"（须先登记为退化类再剔除，禁止静默）")
    n_degen_rows = int(df["Label"].isin(degen_codes).sum())
    df = df[~df["Label"].isin(degen_codes)]
    print(f"退化类剔除 {n_degen_rows} 行（codes={sorted(degen_codes)}，主实验口径；重复填充消融见 C-37）")

    # balanced 截断
    parts = []
    for code, g in df.groupby("Label"):
        n = min(TARGET_PER_CLASS, len(g))
        parts.append(g.sample(n=n, random_state=SEED))
    out = pd.concat(parts, ignore_index=True)
    print("\n最终分布:")
    for code, cnt in out["Label"].value_counts().sort_index().items():
        name = next(k for k, v in MERGED_LABEL_MAPPING.items() if v == code)
        print(f"  {code:2d} {name:<26s} = {cnt}")
    print(f"总计: {len(out)} 行")

    # 最终断言
    missing_text = [c for c in ["Destination Port", "Flow Duration", "Flow Bytes/s"]
                    if c not in out.columns]
    assert not missing_text, f"规范文本字段缺失 {missing_text}"
    holdout_code = MERGED_LABEL_MAPPING[schema.unknown_holdout]
    assert (out["Label"] == holdout_code).sum() > 0, "留出家族在清洗产物中为空"

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_CSV, index=False)
    print(f"\n写出 {OUTPUT_CSV}（{len(out)} 行 × {out.shape[1]} 列）")
    print(f"numeric_dim={out.shape[1]-1}, unknown_holdout={schema.unknown_holdout}"
          f"(code={holdout_code})")
    STATE_PATH.unlink(missing_ok=True)
    print(f"耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
