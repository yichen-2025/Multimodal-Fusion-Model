#!/usr/bin/env python
"""符号注册检查：扫描 markdown 中的编号，凡 docs/symbols.yaml 未注册者报错。

扫描范围：仓库全部 *.md，排除 docs/archive/、docs/claims_v2.7_frozen.md、results/、_archive/。
用法：python tools/lint_symbols.py
退出码：0 = 全部已注册；1 = 存在未注册符号或注册表缺失。
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
YAML = ROOT / "docs" / "symbols.yaml"

TOKEN_RE = re.compile(
    r"\bC-\d+\b"
    r"|\bC\d\b"
    r"|\bE\d+\b"
    r"|\bA0\*(?:_\w+)?(?![\w*])"
    r"|\bA[0-3](?:_\w+)?(?!\w)"
    r"|\bL[0-4]\b"
    r"|\bG\d\b"
    r"|\bP\d(?:\.\d)?\b"
    r"|\bS[1-5]\b"
    r"|\bK[01]\b"
    r"|\bB[1-3]\b"
    r"|\bmodel_\d+\b"
    r"|\bdataset_\d+\b"
    r"|\bood_head_\d+\b"
    r"|\bsplit_[0-9A-Za-z_]+\b"
)


def load_registry(text):
    def block(key):
        m = re.search(rf"^{key}:\n((?:[ \t]+[^\n]*\n)+)", text, re.M)
        if not m:
            return []
        out = []
        for line in m.group(1).splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue  # 跳过独立注释行
            s = re.split(r"\s+#", s)[0]  # 去行内注释
            for part in s.split(";"):
                tok = part.strip().lstrip("-").strip().strip("'\"").strip()
                if tok:
                    out.append(tok)
        return out

    return block("allowed"), block("allowed_patterns")


def main():
    if not YAML.exists():
        print(f"FAIL: 注册表不存在: {YAML}")
        return 1
    text = YAML.read_text(encoding="utf-8")
    allowed, patterns = load_registry(text)
    if not allowed or not patterns:
        print("FAIL: 注册表中 allowed / allowed_patterns 块缺失或为空")
        return 1

    import subprocess
    tracked = subprocess.run(
        ["git", "-c", "core.quotepath=off", "ls-files", "*.md"], cwd=ROOT, capture_output=True, text=True
    ).stdout.splitlines()
    skip_parts = ("docs/archive/", "docs/history/", "_archive/", "results/")
    files = []
    for rel in tracked:
        if rel.startswith(skip_parts):
            continue
        if Path(rel).name == "claims_v2.7_frozen.md":
            continue
        files.append(ROOT / rel)

    errors = []
    for p in files:
        found = set(TOKEN_RE.findall(p.read_text(encoding="utf-8")))
        for t in sorted(found):
            if t in allowed:
                continue
            if any(re.fullmatch(pat, t) for pat in patterns):
                continue
            errors.append(f"{p.relative_to(ROOT).as_posix()}: 未注册符号 {t!r}")

    if errors:
        print("\n".join(sorted(errors)))
        print(f"FAIL: {len(files)} 个文档中存在 {len(errors)} 处未注册符号")
        return 1
    print(f"OK: {len(files)} 个文档，全部符号已注册（allowed={len(allowed)} 条字面 + {len(patterns)} 条模式）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
