"""独立最小进程预计算 BERT 嵌入（E12 准备，500MB 无卡容器专用）。

只 import torch/transformers/BertEncoder（不 import pandas/sklearn），
复现探针的低内存环境（实测峰值 ~1.2GB），避开与 pandas 共存的加载峰值。
输入：JSON 文本列表；输出：float32 npy 嵌入。

用法：python scripts/precompute_bert_embeddings.py --texts T.json --out E.npy --batch 2
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.model_architectures.bert_encoder import BertEncoder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()

    texts = json.loads(Path(args.texts).read_text(encoding="utf-8"))
    print(f"texts={len(texts)}", flush=True)

    enc = BertEncoder(local_model_path=str(PROJECT_ROOT / "models" / "bert"),
                      batch_size=args.batch, force_cpu=True)
    enc.eval()
    with torch.no_grad():
        embs = enc(texts)
    arr = embs.cpu().numpy().astype(np.float32)
    np.save(args.out, arr)
    print(f"saved {args.out} shape={arr.shape}", flush=True)


if __name__ == "__main__":
    main()
