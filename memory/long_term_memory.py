"""
长期记忆 (Long-Term Memory)
============================
基于 Google Titans 论文的核心思想实现。

Titans 的关键创新：
1. **惊奇度驱动的记忆写入**：信息越"意外"（高 loss / 低预测概率），
   越应该被记住。这模拟了人类对新奇/重要事件印象更深的特点。
2. **可学习的遗忘机制**：使用遗忘门控制旧记忆的衰减。
3. **动量更新**：使用过去梯度的指数移动平均来稳定记忆更新。

记忆架构:
    M(t+1) = M(t) - α * forget_gate * M(t) + η * surprise_gate * k(t) * v(t)^T

其中:
    - M(t): 时刻 t 的记忆矩阵
    - forget_gate: 基于当前输入计算的遗忘门
    - surprise_gate: 基于预测误差（惊奇度）的写入门
    - k(t), v(t): 当前输入的 key 和 value 向量
    - α: 遗忘率
    - η: 学习率
"""

import logging
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any

from config import LongTermMemoryConfig

__all__ = ["LongTermMemory", "MemoryEntry"]

logger = logging.getLogger(__name__)


@dataclass
class MemoryEntry:
    """长期记忆条目"""
    content: str  # 记忆文本内容
    embedding: Optional[torch.Tensor] = None  # 向量表示
    surprise_score: float = 0.0  # 惊奇度分数
    access_count: int = 0  # 访问次数
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    importance: float = 0.0  # 综合重要性分数
    metadata: Dict[str, Any] = field(default_factory=dict)


class SurpriseGate(nn.Module):
    """
    惊奇度门控模块 (Titans 核心)

    计算输入信息的"惊奇度"——即该信息在当前记忆状态下有多意外。
    惊奇度高的信息会被更强烈地写入记忆。

    S(x) = σ(W_s * [x; M(x)] + b_s)

    其中 M(x) 是从记忆中检索到的与 x 最相关的内容。
    如果 x 与记忆中已有内容差异大，惊奇度高。
    网络结构: Linear(2d→1d) + ReLU + Linear(d→1) + Sigmoid
    - 两层 MLP 提供非线性建模能力，单层无法捕捉复杂的惊奇模式
    - ReLU 而非 Tanh: 避免梯度消失，且惊奇度不需要负值特征
    - Sigmoid 输出: 确保惊奇度在 [0, 1] 范围内    """

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Linear(dim, 1),
            nn.Sigmoid()
        )

    def forward(self, input_emb: torch.Tensor, retrieved_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_emb: 输入嵌入 [batch, dim]
            retrieved_emb: 从记忆检索到的嵌入 [batch, dim]

        Returns:
            surprise: 惊奇度分数 [batch, 1]，范围 [0, 1]
        """
        combined = torch.cat([input_emb, retrieved_emb], dim=-1)
        return self.gate(combined)


class ForgetGate(nn.Module):
    """
    遗忘门控模块

    决定哪些旧记忆应该被遗忘。
    F(x) = σ(W_f * x + b_f)
    """

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

    def forward(self, input_emb: torch.Tensor) -> torch.Tensor:
        return self.gate(input_emb)


class LongTermMemory:
    """
    长期记忆管理器 - 基于 Titans 的神经记忆模块

    核心机制:
    1. 维护一个记忆矩阵 M ∈ R^{num_slots × dim}
    2. 新信息通过惊奇度门控写入记忆
    3. 旧信息通过遗忘门逐渐衰减
    4. 使用余弦相似度检索相关记忆
    """

    def __init__(
        self,
        config: Optional[LongTermMemoryConfig] = None,
        device: Optional[torch.device] = None
    ):
        self.config = config or LongTermMemoryConfig()
        self.device = device or torch.device("cpu")

        # 核心记忆矩阵: [num_slots, dim] (统一使用 float32)
        self.memory_matrix = torch.zeros(
            self.config.num_memory_slots,
            self.config.memory_dim,
            dtype=torch.float32,
            device=self.device
        )

        # 记忆使用标记 (哪些槽位已被占用)
        self.memory_usage = torch.zeros(
            self.config.num_memory_slots, dtype=torch.float32, device=self.device
        )

        # 记忆详情列表
        self.entries: List[MemoryEntry] = []

        # 惊奇度门控和遗忘门
        if self.config.use_surprise_gate:
            self.surprise_gate = SurpriseGate(self.config.memory_dim).to(self.device)
            self.forget_gate = ForgetGate(self.config.memory_dim).to(self.device)
        else:
            self.surprise_gate = None
            self.forget_gate = None

        # 动量缓冲 (Titans 的动量更新)
        self.momentum_buffer = torch.zeros_like(self.memory_matrix)

        logger.info(
            f"长期记忆初始化: slots={self.config.num_memory_slots}, "
            f"dim={self.config.memory_dim}, device={self.device}"
        )

    @torch.no_grad()
    def write(
        self,
        content: str,
        embedding: torch.Tensor,
        surprise_score: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        将信息写入长期记忆

        基于 Titans 的写入机制:
        M(t+1) = M(t) - α * F(x) * M(t) + η * S(x) * k * v^T

        Args:
            content: 记忆文本
            embedding: 文本嵌入向量 [dim]
            surprise_score: 预计算的惊奇度 (若为 None 则自动计算)
            metadata: 额外元数据

        Returns:
            是否成功写入
        """
        emb = embedding.to(self.device).float()  # 统一 float32
        if emb.dim() == 1:
            emb = emb.unsqueeze(0)  # [1, dim]

        # 适配维度
        if emb.shape[-1] != self.config.memory_dim:
            # 使用线性投影或截断/填充
            emb = self._adapt_dim(emb)

        # 1. 计算惊奇度
        if surprise_score is None:
            surprise_score = self._compute_surprise(emb)

        # 2. 检查是否超过惊奇度阈值
        if surprise_score < self.config.surprise_threshold:
            logger.debug(
                f"惊奇度 {surprise_score:.3f} 低于阈值 "
                f"{self.config.surprise_threshold}，跳过写入"
            )
            return False

        # 3. 应用遗忘（全局衰减）
        self._apply_forget(emb)

        # 4. 写入新记忆
        slot_idx = self._get_write_slot()

        # 带动量的更新
        update = self.config.learning_rate * surprise_score * emb.squeeze(0)
        self.momentum_buffer[slot_idx] = (
            self.config.momentum * self.momentum_buffer[slot_idx]
            + (1 - self.config.momentum) * update
        )
        self.memory_matrix[slot_idx] = self.momentum_buffer[slot_idx]
        self.memory_usage[slot_idx] = 1.0

        # 5. 记录条目
        entry = MemoryEntry(
            content=content,
            embedding=emb.squeeze(0).cpu(),
            surprise_score=surprise_score,
            importance=surprise_score,
            metadata=metadata or {}
        )
        if slot_idx < len(self.entries):
            self.entries[slot_idx] = entry
        else:
            self.entries.append(entry)

        logger.info(
            f"长期记忆写入: slot={slot_idx}, surprise={surprise_score:.3f}, "
            f"content={content[:50]}..."
        )
        return True

    @torch.no_grad()
    def retrieve(
        self,
        query_embedding: torch.Tensor,
        top_k: Optional[int] = None
    ) -> List[Tuple[MemoryEntry, float]]:
        """
        从长期记忆中检索相关信息

        使用余弦相似度在记忆矩阵中搜索。

        Args:
            query_embedding: 查询嵌入 [dim]
            top_k: 返回条目数

        Returns:
            (记忆条目, 相似度分数) 列表，按相似度降序
        """
        if not self.entries or self.memory_usage.sum() == 0:
            return []

        top_k = top_k or self.config.retrieval_top_k

        query = query_embedding.to(self.device).float()  # 统一 float32
        if query.dim() == 1:
            query = query.unsqueeze(0)

        if query.shape[-1] != self.config.memory_dim:
            query = self._adapt_dim(query)

        # 余弦相似度检索
        active_mask = self.memory_usage > 0
        if not active_mask.any():
            return []

        active_memory = self.memory_matrix[active_mask]  # [n_active, dim]
        query_norm = F.normalize(query, dim=-1)  # [1, dim]
        memory_norm = F.normalize(active_memory, dim=-1)  # [n_active, dim]
        similarities = torch.mm(query_norm, memory_norm.t()).squeeze(0)  # [n_active]

        # 获取 top-k
        k = min(top_k, len(similarities))
        top_scores, top_indices_in_active = torch.topk(similarities, k)

        # 映射回原始索引
        active_indices = torch.where(active_mask)[0]
        results = []
        for score, idx_in_active in zip(top_scores, top_indices_in_active):
            original_idx = active_indices[idx_in_active].item()
            if original_idx < len(self.entries):
                entry = self.entries[original_idx]
                entry.access_count += 1
                entry.last_accessed = time.time()
                results.append((entry, score.item()))

        return results

    @torch.no_grad()
    def _compute_surprise(self, embedding: torch.Tensor) -> float:
        """
        计算惊奇度分数

        Titans 的核心: 如果当前输入与记忆中已有内容差异越大，惊奇度越高。
        """
        if self.memory_usage.sum() == 0:
            # 记忆为空时，一切都是新奇的
            return 1.0

        if self.surprise_gate is not None:
            # 使用学习到的惊奇度门
            active_mask = self.memory_usage > 0
            active_memory = self.memory_matrix[active_mask]
            # 检索最相似的记忆
            query_norm = F.normalize(embedding, dim=-1)
            memory_norm = F.normalize(active_memory, dim=-1)
            sims = torch.mm(query_norm, memory_norm.t()).squeeze(0)
            max_sim_idx = sims.argmax()
            most_similar = active_memory[max_sim_idx].unsqueeze(0)

            surprise = self.surprise_gate(embedding, most_similar)
            return surprise.item()
        else:
            # 简单方法：1 - max_cosine_similarity
            active_mask = self.memory_usage > 0
            active_memory = self.memory_matrix[active_mask]
            query_norm = F.normalize(embedding, dim=-1)
            memory_norm = F.normalize(active_memory, dim=-1)
            sims = torch.mm(query_norm, memory_norm.t())
            max_sim = sims.max().item()
            return 1.0 - max_sim

    @torch.no_grad()
    def _apply_forget(self, current_embedding: torch.Tensor):
        """
        应用遗忘机制

        Titans 的遗忘: M = M - α * F(x) * M
        """
        if self.forget_gate is not None:
            # 学习到的遗忘
            forget_mask = self.forget_gate(current_embedding)  # [1, dim]
            forget_factor = self.config.forget_rate * forget_mask
            self.memory_matrix *= (1 - forget_factor)
        else:
            # 均匀衰减
            self.memory_matrix *= (1 - self.config.forget_rate)

        # 衰减使用度
        self.memory_usage *= (1 - self.config.forget_rate * 0.5)

        # 清除使用度过低的槽位
        dead_mask = self.memory_usage < 0.01
        self.memory_matrix[dead_mask] = 0
        self.memory_usage[dead_mask] = 0

    def _get_write_slot(self) -> int:
        """
        获取写入槽位

        策略: 优先写入空槽位，如果没有空槽则替换使用度最低的
        """
        # 寻找空槽
        empty_mask = self.memory_usage == 0
        if empty_mask.any():
            idx = torch.where(empty_mask)[0][0].item()
            return idx

        # 替换使用度最低的
        min_idx = self.memory_usage.argmin().item()
        logger.debug(f"记忆已满，替换槽位 {min_idx} (usage={self.memory_usage[min_idx]:.4f})")
        return min_idx

    def _adapt_dim(self, tensor: torch.Tensor) -> torch.Tensor:
        """适配张量维度到 memory_dim"""
        current_dim = tensor.shape[-1]
        target_dim = self.config.memory_dim

        if current_dim == target_dim:
            return tensor

        if current_dim > target_dim:
            # 截断
            return tensor[..., :target_dim]
        else:
            # 零填充
            padding = torch.zeros(
                *tensor.shape[:-1], target_dim - current_dim,
                device=tensor.device
            )
            return torch.cat([tensor, padding], dim=-1)

    def get_memory_summary(self) -> str:
        """获取记忆内容摘要"""
        if not self.entries:
            return "长期记忆为空。"

        active = [e for e in self.entries if e.embedding is not None]
        if not active:
            return "长期记忆为空。"

        # 按重要性排序
        sorted_entries = sorted(active, key=lambda e: e.importance, reverse=True)
        lines = [f"长期记忆 ({len(sorted_entries)} 条):"]
        for i, entry in enumerate(sorted_entries[:10]):
            lines.append(
                f"  [{i+1}] (重要性:{entry.importance:.2f}, "
                f"访问:{entry.access_count}次) {entry.content[:80]}"
            )
        return "\n".join(lines)

    def get_stats(self) -> dict:
        """获取统计信息"""
        active_count = (self.memory_usage > 0).sum().item()
        return {
            "total_slots": self.config.num_memory_slots,
            "active_slots": int(active_count),
            "num_entries": len(self.entries),
            "avg_surprise": (
                sum(e.surprise_score for e in self.entries) / len(self.entries)
                if self.entries else 0.0
            ),
            "memory_utilization": active_count / self.config.num_memory_slots,
        }

    def clear(self):
        """清空长期记忆"""
        self.memory_matrix.zero_()
        self.memory_usage.zero_()
        self.momentum_buffer.zero_()
        self.entries.clear()
        logger.info("长期记忆已清空")

    def __repr__(self):
        active = (self.memory_usage > 0).sum().item()
        return (
            f"LongTermMemory(active={int(active)}/{self.config.num_memory_slots}, "
            f"dim={self.config.memory_dim})"
        )
