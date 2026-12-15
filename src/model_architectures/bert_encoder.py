import os

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from utils.flow_features import TEXT_MAX_LENGTH


class BertEncoder(nn.Module):
    """
    BERT文本编码器模块
    功能：将网络流量的文本描述（如协议类型、URL路径等）编码为语义特征向量
    
    工作流程：
    1. 使用BERT预训练模型对文本进行token化
    2. 将文本输入BERT模型，提取[CLS]标记的输出作为文本语义特征
    3. 冻结BERT参数，仅作为特征提取器使用，不参与训练更新
    
    优化：
    - GPU上使用半精度(FP16)推理以节省显存
    - 支持分批处理，避免一次性处理大量文本导致OOM
    """

    def __init__(self, bert_model_name="bert-base-chinese", local_model_path=None, batch_size=32, force_cpu=False):
        """
        初始化BERT编码器
        
        Args:
            bert_model_name (str): BERT预训练模型名称，默认使用bert-base-chinese
            local_model_path (str): 本地模型目录路径，若提供则从本地加载模型（离线模式）
            batch_size (int): 分批处理的批次大小，默认32
            force_cpu (bool): 强制使用CPU运行，即使CUDA可用
        """
        super().__init__()

        model_path = local_model_path if local_model_path is not None else bert_model_name

        # E12 准备专用缓存模式：E12_EMB_CACHE 指向预计算嵌入 npy 时跳过模型加载。
        # 500MB 级无卡容器内 split_modality（红线不可改）需要 BERT 嵌入，
        # 由入口脚本先以小 batch 预计算落盘，本类直接返回缓存行。
        # 未设置 E12_EMB_CACHE 时本分支不生效，行为与历史完全一致（零变化）。
        self._emb_cache = None
        _cache = os.environ.get("E12_EMB_CACHE")
        if _cache and os.path.exists(_cache):
            self._emb_cache = np.load(_cache)
            self.device = torch.device("cpu")
            self.batch_size = batch_size
            self.hidden_size = int(self._emb_cache.shape[1])
            print(f"BERT编码器[缓存模式]: rows={self._emb_cache.shape[0]} "
                  f"dim={self.hidden_size}（跳过模型加载）")
            return
        
        self.bert = AutoModel.from_pretrained(model_path, local_files_only=(local_model_path is not None),
                                              low_cpu_mem_usage=True)  # mmap 增量载入，消除 state dict 双缓冲峰值（500MB 级无卡容器 E12 准备）
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=(local_model_path is not None))
        
        self.batch_size = batch_size
        # 500MB 级无卡容器（E12 准备）专用钳制：E12_CPU_BATCH 设置时压低有效批次，
        # 降低 CPU 推理激活内存峰值。不设置该环境变量时行为与历史完全一致（零变化）。
        _cap = os.environ.get("E12_CPU_BATCH")
        if _cap:
            self.batch_size = min(self.batch_size, max(1, int(_cap)))
        
        if not force_cpu and torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.bert.to(self.device)
            self.bert.half()
            print(f"BERT编码器已加载到GPU（半精度FP16），批次大小: {batch_size}")
        else:
            self.device = torch.device("cpu")
            print(f"BERT编码器已加载到CPU，批次大小: {batch_size}")
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS"):
                        print(f"[rss] 编码器载入完成: {int(line.split()[1]) // 1024}MB")
                        break
        except OSError:
            pass
        
        self.hidden_size = self.bert.config.hidden_size

        for param in self.bert.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def forward(self, text_descriptions, max_length=None):
        """
        前向传播：将文本描述转换为BERT语义特征（分批处理）
        
        Args:
            text_descriptions (str or list): 单个文本字符串或文本列表
            
        Returns:
            torch.Tensor: [CLS]标记的嵌入向量，形状为 [total_samples, hidden_size]
        """
        if isinstance(text_descriptions, str):
            text_descriptions = [text_descriptions]

        if self._emb_cache is not None:
            if len(text_descriptions) != len(self._emb_cache):
                raise ValueError(
                    f"[缓存模式] 文本数 {len(text_descriptions)} != 缓存行数 "
                    f"{len(self._emb_cache)}，行序可能不一致，禁止静默错位")
            return torch.from_numpy(self._emb_cache)

        max_length = TEXT_MAX_LENGTH if max_length is None else max_length
        all_embeddings = []
        num_total = len(text_descriptions)

        for start_idx in range(0, num_total, self.batch_size):
            batch_texts = text_descriptions[start_idx:start_idx + self.batch_size]

            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            ).to(self.device)

            outputs = self.bert(**inputs)
            cls_embedding = outputs.last_hidden_state[:, 0, :]

            all_embeddings.append(cls_embedding.cpu())

            del inputs, outputs, cls_embedding
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            current = min(start_idx + self.batch_size, num_total)
            if current % (self.batch_size * 10) == 0 or current == num_total:
                print(f"  BERT编码进度: {current}/{num_total}")

        return torch.cat(all_embeddings, dim=0)

    def get_tokenizer(self):
        """返回tokenizer实例"""
        return self.tokenizer

    def get_hidden_size(self):
        """返回BERT模型的隐藏层维度"""
        return self.hidden_size
