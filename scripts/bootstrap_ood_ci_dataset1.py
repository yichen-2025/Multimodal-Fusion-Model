"""dataset_1（CIC-IDS2018, E12/C-31）的 OOD 路由 bootstrap 置信区间。

改编自 scripts/bootstrap_ood_ci.py（C-25 口径，dataset_200），仅改常量：
- NPZ: split_data/dataset_1/split_openset_0/test.npz
- VARIANTS: A0*_no_text=oid98-112, A3=oid113-127, A0*=oid128-142
- WHITELIST_PATH: config/ood_report_whitelist_dataset1.json
判据逻辑（配对 bootstrap、复算校验、指标口径）与原脚本逐位一致。
C-31 主判据为 A0* - A3 的 tpr_at_fpr_1（本脚本输出 A3 - A0*，取相反数即为主判据）。
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OOD_DIR = os.path.join(PROJECT_ROOT, "ood_reports")
HEAD_DIR = os.path.join(PROJECT_ROOT, "saved_ood_heads")
NPZ = os.path.join(PROJECT_ROOT, "split_data", "dataset_1", "split_openset_0", "test.npz")

VARIANTS = {
    "A0*_no_text": list(range(98, 113)),
    "A3": list(range(113, 128)),
    "A0*": list(range(128, 143)),
}

REQUIRED_VARIANTS = {"A0*_no_text", "A3", "A0*"}

WHITELIST_PATH = os.path.join(PROJECT_ROOT, "config", "ood_report_whitelist_dataset1.json")


def load_whitelist(path=WHITELIST_PATH):
    if not os.path.exists(path):
        return None
    return json.load(open(path, encoding="utf-8"))["pins"]


def pinned_report(ood_id, pins):
    name = pins.get(str(ood_id))
    if name is None:
        return None
    path = os.path.join(OOD_DIR, name)
    if not os.path.exists(path):
        raise SystemExit("白名单锁定的报告缺失: %s -> %s" % (ood_id, name))
    return (name, name, json.load(open(path, encoding="utf-8")))


def newest_report(ood_id):
    best = None
    for path in glob.glob(os.path.join(OOD_DIR, "ood_routing_*.json")):
        try:
            d = json.load(open(path, encoding="utf-8"))
        except Exception:
            continue
        if d.get("ood_id") != ood_id:
            continue
        ts = os.path.basename(path).split("_", 2)[-1]
        if best is None or ts > best[0]:
            best = (ts, os.path.basename(path), d)
    return best


def head_threshold(ood_id):
    cfg = os.path.join(HEAD_DIR, "ood_head_%d" % ood_id, "config.json")
    return float(json.load(open(cfg, encoding="utf-8"))["ood_threshold"])


def tpr_at_fpr(y_true, score, target_fpr):
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(-score, kind="stable")
    s = score[order]
    y = y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    last = np.r_[s[1:] != s[:-1], True]
    tpr = tp[last] / n_pos
    fpr = fp[last] / n_neg
    ok = fpr <= target_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def compute(idx, score, masks):
    s = score[idx]
    gm = masks["genuine"][idx]
    yg = masks["y_genuine"][idx]
    out = {}
    if gm.any() and 0 < int(yg[gm].sum()) < int(gm.sum()):
        out["auroc_genuine"] = float(roc_auc_score(yg[gm], s[gm]))
    else:
        out["auroc_genuine"] = None
    out["tpr_at_fpr_1"] = tpr_at_fpr(masks["y_ood"][idx], s, 0.01)
    sm = masks["simulated"][idx]
    out["unknown_recall_simulated"] = float(np.mean(s[sm] >= masks["thr"])) if sm.any() else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    z = np.load(NPZ)
    labels = np.asarray(z["labels"], dtype=int)
    origin = np.asarray(z["unknown_origin"], dtype=int)
    n = len(labels)

    y_ood = (labels == 10).astype(int)
    genuine_mask = (origin == 0) | (origin == 1)
    y_genuine = (origin == 1).astype(int)

    pins = load_whitelist()
    if pins is None:
        print("[警告] 未找到白名单，按目录取每头最新报告", file=sys.stderr)

    runs = {}
    missing = []
    unpinned = []
    for v, oids in VARIANTS.items():
        runs[v] = []
        for oid in oids:
            hit = pinned_report(oid, pins) if pins is not None else None
            if hit is None:
                if pins is not None and str(oid) not in pins:
                    unpinned.append(oid)
                hit = newest_report(oid)
            if hit is None:
                missing.append((v, oid))
                continue
            _, name, d = hit
            score = np.asarray(d["all_ood_scores"], dtype=float)
            if not np.array_equal(np.asarray(d["all_labels"]), labels):
                raise SystemExit("样本顺序不一致: %s" % name)
            runs[v].append({"ood_id": oid, "report": name, "score": score,
                            "thr": head_threshold(oid)})
    if missing:
        raise SystemExit("缺报告: %s" % (missing,))
    if unpinned:
        print("[警告] 以下头不在白名单内，回退取最新报告: %s" % (unpinned,), file=sys.stderr)
    runs = {v: rs for v, rs in runs.items() if rs}

    print("=" * 100)
    print("复算校验（全样本）")
    print("=" * 100)
    bad = []
    for v, rs in runs.items():
        for r in rs:
            masks = {"genuine": genuine_mask, "y_genuine": y_genuine, "y_ood": y_ood,
                     "simulated": origin == 2, "thr": r["thr"]}
            m = compute(np.arange(n), r["score"], masks)
            d = json.load(open(os.path.join(OOD_DIR, r["report"]), encoding="utf-8"))["routed"]
            diffs = {k: abs(m[k] - d[k]) for k in m}
            flag = max(diffs.values()) > 1e-6
            if flag:
                bad.append((r["ood_id"], diffs))
            print("ood %-3d %-40s auroc d=%9.2e  tpr d=%9.2e  recsim d=%9.2e %s" % (
                r["ood_id"], r["report"], diffs["auroc_genuine"], diffs["tpr_at_fpr_1"],
                diffs["unknown_recall_simulated"], "  <== 不一致" if flag else ""))
    if bad:
        print("[警告] 复算与报告不一致: %s" % (bad,))
        print("[警告] 原实现按 unique 阈值全量扫描，本脚本用去重累积 ROC，若仅 tpr 末位不同可接受")

    rng = np.random.default_rng(args.seed)
    metrics = ["auroc_genuine", "tpr_at_fpr_1", "unknown_recall_simulated"]

    def masks_for(rs):
        return [{"genuine": genuine_mask, "y_genuine": y_genuine, "y_ood": y_ood,
                 "simulated": origin == 2, "thr": r["thr"]} for r in rs]

    ms = {v: masks_for(rs) for v, rs in runs.items()}

    print("\n" + "=" * 100)
    print("单次运行指标 95%% CI（样本级 bootstrap，B=%d）" % args.n_boot)
    print("=" * 100)
    sample_ci = {}
    for v, rs in runs.items():
        for i, r in enumerate(rs):
            vals = {k: [] for k in metrics}
            for _ in range(args.n_boot):
                idx = rng.integers(0, n, n)
                m = compute(idx, r["score"], ms[v][i])
                for k in metrics:
                    if m[k] is not None:
                        vals[k].append(m[k])
            sample_ci[(v, r["ood_id"])] = {k: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
                                           for k, x in vals.items()}
            pt = compute(np.arange(n), r["score"], ms[v][i])
            print("%-11s ood %-3d  auroc %.4f [%.4f, %.4f]   tpr1 %.4f [%.4f, %.4f]   recsim %.4f [%.4f, %.4f]" % (
                v, r["ood_id"],
                pt["auroc_genuine"], *sample_ci[(v, r["ood_id"])]["auroc_genuine"],
                pt["tpr_at_fpr_1"], *sample_ci[(v, r["ood_id"])]["tpr_at_fpr_1"],
                pt["unknown_recall_simulated"], *sample_ci[(v, r["ood_id"])]["unknown_recall_simulated"]))

    print("\n" + "=" * 100)
    print("差值 95% CI（配对 bootstrap：同一重采样样本，两个变体同口径比较）")
    print("=" * 100)

    def diff_between(ref_name, other_name):
        dst = {k: [] for k in metrics}
        dst_h = {k: [] for k in metrics}
        for _ in range(args.n_boot):
            idx = rng.integers(0, n, n)
            a = [compute(idx, r["score"], m) for r, m in zip(runs[ref_name], ms[ref_name])]
            b = [compute(idx, r["score"], m) for r, m in zip(runs[other_name], ms[other_name])]
            for k in metrics:
                av = [x[k] for x in a if x[k] is not None]
                bv = [x[k] for x in b if x[k] is not None]
                if av and bv:
                    dst[k].append(float(np.mean(av) - np.mean(bv)))
            ra = rng.integers(0, len(runs[ref_name]), len(runs[ref_name]))
            rb = rng.integers(0, len(runs[other_name]), len(runs[other_name]))
            a2 = [compute(idx, runs[ref_name][j]["score"], ms[ref_name][j]) for j in ra]
            b2 = [compute(idx, runs[other_name][j]["score"], ms[other_name][j]) for j in rb]
            for k in metrics:
                av = [x[k] for x in a2 if x[k] is not None]
                bv = [x[k] for x in b2 if x[k] is not None]
                if av and bv:
                    dst_h[k].append(float(np.mean(av) - np.mean(bv)))

        point = {}
        for k in metrics:
            pa = np.mean([compute(np.arange(n), r["score"], m)[k] for r, m in zip(runs[ref_name], ms[ref_name])])
            pb = np.mean([compute(np.arange(n), r["score"], m)[k] for r, m in zip(runs[other_name], ms[other_name])])
            point[k] = float(pa - pb)
        res = {
            k: {
                "point": point[k],
                "ci_sample": [float(np.percentile(dst[k], 2.5)), float(np.percentile(dst[k], 97.5))],
                "p_sample_two_sided": float(2 * min(np.mean(np.array(dst[k]) <= 0), np.mean(np.array(dst[k]) >= 0))),
                "ci_sample_plus_seed": [float(np.percentile(dst_h[k], 2.5)), float(np.percentile(dst_h[k], 97.5))],
                "p_sample_plus_seed_two_sided": float(2 * min(np.mean(np.array(dst_h[k]) <= 0), np.mean(np.array(dst_h[k]) >= 0))),
            } for k in metrics
        }
        for k in metrics:
            r0 = res[k]
            print("%-22s %-25s diff=%+7.2fpp  CI[%.2f, %.2f] p=%.4f   (含 seed) CI[%.2f, %.2f] p=%.4f" % (
                ref_name + " - " + other_name, k, r0["point"] * 100, r0["ci_sample"][0] * 100, r0["ci_sample"][1] * 100,
                r0["p_sample_two_sided"],
                r0["ci_sample_plus_seed"][0] * 100, r0["ci_sample_plus_seed"][1] * 100,
                r0["p_sample_plus_seed_two_sided"]))
        return res

    # 主判据 A0* - A3：与原脚本一致，以 A3 为 ref 输出 A3 - A0*（读数取相反数）
    diff_a3 = {}
    for other in ("A0*", "A0*_no_text"):
        if other in runs and "A3" in runs:
            diff_a3[other] = diff_between("A3", other)
    diff_res = {}
    if "A0*_no_text" in runs and "A0*" in runs:
        diff_res["A0*_no_text"] = diff_between("A0*", "A0*_no_text")

    summary = {
        "n_boot": args.n_boot,
        "seed": args.seed,
        "test_samples": n,
        "dataset": "dataset_1 (CIC-IDS2018) E12 C-31",
        "runs": {v: [{"ood_id": r["ood_id"], "report": r["report"]} for r in rs] for v, rs in runs.items()},
        "single_run_ci": {"%s|%d" % k: v for k, v in sample_ci.items()},
        "diff_vs_no_text": diff_res,
        "diff_A3": diff_a3,
        "recompute_mismatch": bad,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(summary, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("\n[写出] %s" % args.out)


if __name__ == "__main__":
    main()

