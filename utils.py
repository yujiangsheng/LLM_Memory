"""
共享工具模块
=============
跨模块通用工具，包括:

- **EmbeddingCache**: LRU 嵌入向量缓存 — 对话中同一文本可能被多次嵌入
  （检索 + 写入 + 持久化），缓存可显著减少重复的 LLM 前向传播或 HTTP 请求。
- **estimate_tokens**: 中英混合文本的粗略 token 数估算函数。
"""

import logging
from collections import OrderedDict
from typing import Optional

import torch

__all__ = ["EmbeddingCache", "estimate_tokens"]

logger = logging.getLogger(__name__)


class EmbeddingCache:
    """
    LRU 嵌入向量缓存

    对话中同一文本可能被多次嵌入（检索 + 写入 + 持久化），
    缓存可显著减少重复的 LLM 前向传播或 Ollama HTTP 请求。

    实现细节:
      - key = text[:KEY_TRUNC]  截断以防止超长 key 占用过多内存
      - value 存储为 CPU float32 Tensor (分离设备，节省 GPU 显存)
      - 命中时返回 .clone()，防止调用方就地修改缓存
      - 淮汰策略: LRU (Least Recently Used)

    Args:
        max_size: 缓存容量，超过时驱逐最久未访问的条目
    """

    # 缓存 key 截断长度 — 与 embedding_max_length 对齐，
    # 确保同一文本的截断后 key 一致
    KEY_TRUNC = 4096

    def __init__(self, max_size: int = 256):
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._max_size = max_size
        self.hits = 0
        self.misses = 0

    def get(self, text: str) -> Optional[torch.Tensor]:
        """查询缓存，命中时提升到 MRU 端"""
        key = text[:self.KEY_TRUNC]
        if key in self._cache:
            self._cache.move_to_end(key)
            self.hits += 1
            return self._cache[key].clone()
        self.misses += 1
        return None

    def put(self, text: str, embedding: torch.Tensor):
        """写入缓存，超容量时驱逐 LRU"""
        key = text[:self.KEY_TRUNC]
        if key in self._cache:
            self._cache.move_to_end(key)
        else:
            if len(self._cache) >= self._max_size:
                self._cache.popitem(last=False)
        self._cache[key] = embedding.detach().cpu()

    def clear(self):
        """清空缓存及统计"""
        self._cache.clear()
        self.hits = 0
        self.misses = 0

    @property
    def size(self) -> int:
        return len(self._cache)

    @property
    def hit_rate(self) -> float:
        """缓存命中率 (0.0 ~ 1.0)，无访问时返回 0.0"""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def get_stats(self) -> dict:
        """返回缓存统计信息 (供 API / 展示面板使用)"""
        return {
            "cache_size": self.size,
            "cache_capacity": self._max_size,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": f"{self.hit_rate:.1%}",
        }


def estimate_tokens(text: str) -> int:
    """
    粗略估算文本 token 数 — 针对中英混合文本优化

    用于工作记忆窗口满度检测、记忆注入预算控制等场景，
    无需精确但要求 O(n) 无额外内存分配。

    Token 比例参考 (BPE/SentencePiece 经验值):
      - 中文 CJK 字符: ~1.5 tokens/字 (常见字单独编码，生僻字被拆分)
      - ASCII 英文:     ~1.3 tokens/词 (平均词长 ~4.5 字符)
      - 标点/特殊字符:  ~1 token/字符

    Args:
        text: 输入文本

    Returns:
        估算的 token 数 (整数)
    """
    if not text:
        return 0
    cjk = 0
    ascii_chars = 0
    for ch in text:
        cp = ord(ch)
        # CJK Unified Ideographs + common CJK ranges
        if (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF
                or 0xF900 <= cp <= 0xFAFF):
            cjk += 1
        elif cp < 0x80:  # ASCII
            ascii_chars += 1
    # ASCII words ≈ ascii_chars / 4.5 (average word length), × 1.3 tokens/word
    ascii_tokens = ascii_chars / 3.5
    cjk_tokens = cjk * 1.5
    # Other characters (punctuation, etc.) ≈ 1 token each
    other = len(text) - cjk - ascii_chars
    return max(1, int(cjk_tokens + ascii_tokens + other))
