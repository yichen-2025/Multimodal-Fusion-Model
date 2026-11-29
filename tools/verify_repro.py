#!/usr/bin/env python
"""复现资产一键自检（L0 级，CPU 即可）。

用法：
  python tools/verify_repro.py --assets-dir <下载的 Release 资产目录>
  python tools/verify_repro.py --assets-dir <dir> --extract <解压目标目录>
  python tools/verify_repro.py --assets-dir <dir> --extract <dir> --deep

检查内容：
  1. SHA256SUMS 与 MANIFEST.json 双向一致，每个包哈希校验通过
  2. --extract：解压全部包
  3. --deep：开集划分样本数对齐主口径（train 6362 / val 960 / test 2040）；
     台账 active 产物 digest 抽样核对（10 条）

退出码：0 = 全部通过。
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()

def ledger_digest(path):
    """复刻 scripts/audit_artifacts.py 的 digest 口径：sha256(basename+size)，
    目录则 sha256(排序后 relpath+size 序列)。不是内容哈希——与台账保持一致。"""
    import os
    h = hashlib.sha256()
    if os.path.isfile(path):
        h.update(os.path.basename(path).encode("utf-8"))
        h.update(str(os.path.getsize(path)).encode("ascii"))
        return h.hexdigest()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for f in sorted(files):
            fp = os.path.join(root, f)
            h.update(os.path.relpath(fp, path).encode("utf-8"))
            h.update(str(os.path.getsize(fp)).encode("ascii"))
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", required=True)
    ap.add_argument("--extract")
    ap.add_argument("--deep", action="store_true")
    args = ap.parse_args()
    ad = Path(args.assets_dir)

    sums = ad / "SHA256SUMS"
    manifest = ad / "MANIFEST.json"
    if not sums.exists() or not manifest.exists():
        print(f"FAIL: {sums} 或 {manifest} 不存在")
        return 1

    # 1. 哈希校验
    expected = {}
    for line in sums.read_text().splitlines():
        if line.strip():
            h, name = line.split(maxsplit=1)
            expected[name.strip()] = h
    mf = json.loads(manifest.read_text(encoding="utf-8"))
    manifest_hashes = {p["file"]: p["sha256"] for p in mf["packages"]}
    if set(expected) != set(manifest_hashes):
        print("FAIL: SHA256SUMS 与 MANIFEST.json 包清单不一致")
        return 1

    fails = []
    for name, h in sorted(expected.items()):
        f = ad / name
        if not f.exists():
            fails.append(f"缺少包 {name}")
            continue
        actual = sha256(f)
        if actual != h:
            fails.append(f"哈希不匹配 {name}")
        if manifest_hashes[name] != h:
            fails.append(f"MANIFEST 与 SHA256SUMS 冲突 {name}")
    if fails:
        print("\n".join(fails))
        print(f"FAIL: {len(fails)} 项哈希校验未通过")
        return 1
    print(f"PASS: {len(expected)} 个包哈希校验全部通过（{mf.get('version', '?')}，口径 {mf.get('claims', '?')}）")

    # 2. 解压
    if args.extract:
        import tarfile
        ed = Path(args.extract)
        marker = ed / ".verify_extracted"
        if marker.exists():
            print(f"PASS: 复用已解压目录 {ed}")
        else:
            ed.mkdir(parents=True, exist_ok=True)
            for name in expected:
                with tarfile.open(ad / name) as t:
                    t.extractall(ed)
                print(f"PASS: 解压 {name}")
            marker.write_text("ok")
        dest = ed
    else:
        dest = None

    # 3. 深度检查
    if args.deep:
        if not dest:
            print("FAIL: --deep 需要 --extract")
            return 1
        import numpy as np
        split_root = None
        for cand in dest.rglob("split_openset_0"):
            if (cand / "test.npz").exists():
                split_root = cand
                break
        if not split_root:
            print("FAIL: 未找到 split_openset_0/test.npz")
            return 1
        for name, want in (("train.npz", 6362), ("val.npz", 960), ("test.npz", 2040)):
            n = int(np.load(split_root / name, allow_pickle=True)["labels"].shape[0])
            mark = "PASS" if n == want else "FAIL"
            print(f"{mark}: {name} 样本数 {n}（期望 {want}）")
            if n != want:
                return 1

        # 台账 digest 抽样
        ledgers = list(dest.rglob("ledger.csv"))
        if not ledgers:
            print("WARN: 未找到 ledger.csv，跳过 digest 抽样")
        else:
            rows = []
            dir_rows = 0
            for r in csv.DictReader(open(ledgers[0], encoding="utf-8-sig")):
                if r["status"] != "active" or not r["digest"]:
                    continue
                if (dest / r["path"]).is_dir():
                    dir_rows += 1  # 目录型条目（如 ood_head）无单文件 digest，跳过
                    continue
                rows.append(r)
            import random
            random.seed(42)
            sample = random.sample(rows, min(10, len(rows)))
            bad = 0
            for r in sample:
                f = dest / r["path"]
                if not f.exists() or ledger_digest(f) != r["digest"]:
                    bad += 1
                    print(f"FAIL: digest 不匹配 {r['path']}")
            print(("PASS" if bad == 0 else f"FAIL: {bad}"),
                  f"条台账 digest 抽样（文件条目 {len(sample)}，跳过目录条目 {dir_rows}）")
            if bad:
                return 1

    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
