"""
共享工具模块
=============
嵌入缓存、文本处理等跨模块通用工具。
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
    缓存可显著减少重复的 LLM 前向传播。

    使用策略:
      key = text[:KEY_TRUNC]  (截断防止超长 key，KEY_TRUNC=4096)
      value = 嵌入向量 (cpu, float32)
      淘汰 = LRU (least recently used)
    """

    # 缓存 key 截断长度（与 embedding_max_length 对齐）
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
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def get_stats(self) -> dict:
        return {
            "cache_size": self.size,
            "cache_capacity": self._max_size,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": f"{self.hit_rate:.1%}",
        }


def estimate_tokens(text: str) -> int:
    """
    粗略估算文本 token 数（针对中英混合文本优化）

    策略:
      - CJK 字符约 1 字 ≈ 1.5 tokens (BPE 常见表现)
      - ASCII 字符按空格分词，每词 ≈ 1.3 tokens

    比简单的 len//2 更准确，但仍为 O(n) 无额外分配。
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
