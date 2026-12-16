"""独立最小进程预计算 BERT 嵌入（E12 准备，500MB 无卡容器专用）。

只 import torch/transformers/BertEncoder（不 import pandas/sklearn），
复现探针的低内存环境（实测峰值 ~1.2GB），避开与 pandas 共存的加载峰值。
输入：JSON 文本列表；输出：float32 npy 嵌入。

用法：python scripts/precompute_bert_embeddings.py --texts T.json --out E.npy --batch 2
"""

import argparse
import json
import os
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
    # 分块模式：--chunk-size > 0 时只处理第 chunk_index 块并落盘 .partN
    # （500MB 无卡容器存在 ~30-40 分钟窗口的外部 SIGKILL，机制未明；
    #   分块 checkpoint + 重试使任何一次死亡最多损失一块）
    ap.add_argument("--chunk-size", type=int, default=0)
    ap.add_argument("--chunk-index", type=int, default=0)
    args = ap.parse_args()

    all_texts = json.loads(Path(args.texts).read_text(encoding="utf-8"))
    out_path = args.out
    if args.chunk_size > 0:
        lo = args.chunk_index * args.chunk_size
        hi = min(lo + args.chunk_size, len(all_texts))
        texts = all_texts[lo:hi]
        out_path = f"{args.out}.part{args.chunk_index}"
        print(f"chunk={args.chunk_index} rows={len(texts)} [{lo}:{hi}]", flush=True)
    else:
        texts = all_texts
        print(f"texts={len(texts)}", flush=True)

    enc = BertEncoder(local_model_path=str(PROJECT_ROOT / "models" / "bert"),
                      batch_size=args.batch, force_cpu=True)
    enc.eval()
    with torch.no_grad():
        embs = enc(texts)
    arr = embs.cpu().numpy().astype(np.float32)
    with open(out_path, "wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())  # autodl-tmp 网络盘写入会异步丢失，强制落盘
    print(f"saved {out_path} shape={arr.shape}", flush=True)


if __name__ == "__main__":
    main()
