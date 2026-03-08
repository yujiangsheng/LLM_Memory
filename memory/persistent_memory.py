"""
持久记忆 (Persistent Memory)
==============================
对应 Titans 中的 Persistent Memory 模块。

Titans 中的持久记忆是一组与输入无关的可学习参数，
编码了任务特定的先验知识。

在本实现中，持久记忆扩展为：
1. **固定知识参数**：类似 Titans，一组可学习的嵌入向量，
   编码跨会话的通用知识模式
2. **显式持久存储**：用户偏好、关键事实等，以 JSON 持久化到磁盘
3. **跨会话持续**：即使程序重启，持久记忆依然存在
"""

import json
import logging
import os
import time
import torch
import torch.nn.functional as F
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple, Dict, Any

from config import PersistentMemoryConfig

__all__ = ["PersistentMemory", "PersistentEntry"]

logger = logging.getLogger(__name__)


@dataclass
class PersistentEntry:
    """持久记忆条目"""
    id: str
    content: str
    category: str = "general"  # general / preference / fact / instruction
    importance: float = 0.8
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    source: str = "conversation"  # conversation / manual / consolidation
    metadata: Dict[str, Any] = field(default_factory=dict)


class PersistentMemory:
    """
    持久记忆管理器

    双层持久记忆:
    1. 神经持久参数 (Neural Persistent Params) - Titans 式
       - 一组可学习的记忆嵌入向量
       - 不依赖于输入，而是编码通用的任务知识
       - 在每次推理时会被注入到模型上下文中

    2. 显式知识库 (Explicit Knowledge Store)
       - JSON 文件存储关键事实和用户偏好
       - 支持按类别检索
       - 跨会话持久化
    """

    def __init__(
        self,
        config: Optional[PersistentMemoryConfig] = None,
        device: Optional[torch.device] = None,
        embedding_dim: int = 768
    ):
        self.config = config or PersistentMemoryConfig()
        self.device = device or torch.device("cpu")
        self.embedding_dim = embedding_dim

        # 显式记忆存储
        self.entries: Dict[str, PersistentEntry] = {}

        # 神经持久参数 (Titans 的 persistent memory)
        # 这些是与输入无关的"任务知识嵌入"
        self.num_persistent_tokens = 16  # 持久记忆token数
        self.persistent_params = torch.randn(
            self.num_persistent_tokens,
            self.embedding_dim,
            device=self.device
        ) * 0.02  # 小随机初始化

        # 嵌入存储（用于检索）
        self.entry_embeddings: Dict[str, torch.Tensor] = {}
        self._dirty = False  # 脏标记，避免频繁 I/O
        self._write_count = 0  # 写操作计数
        self._save_interval = 5  # 每 N 次写操作触发一次磁盘保存

        # 确保存储目录存在
        os.makedirs(self.config.storage_dir, exist_ok=True)

        # 加载已有的持久记忆
        self._load()

        logger.info(
            f"持久记忆初始化: entries={len(self.entries)}, "
            f"persistent_tokens={self.num_persistent_tokens}, "
            f"storage={self.config.storage_dir}"
        )

    def add(
        self,
        content: str,
        category: str = "general",
        importance: float = 0.8,
        embedding: Optional[torch.Tensor] = None,
        source: str = "conversation",
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        添加持久记忆

        Args:
            content: 记忆内容
            category: 类别 (general/preference/fact/instruction)
            importance: 重要性分数
            embedding: 文本嵌入向量
            source: 来源
            metadata: 额外元数据

        Returns:
            记忆 ID
        """
        # 检查是否超过上限
        if len(self.entries) >= self.config.max_persistent_memories:
            self._evict_least_important()

        # 检查是否有相似的已存在条目（去重）
        if embedding is not None:
            duplicate = self._find_duplicate(content, embedding)
            if duplicate:
                logger.debug(f"持久记忆去重: 已存在相似条目 {duplicate}")
                # 更新已有条目
                self.entries[duplicate].access_count += 1
                self.entries[duplicate].last_accessed = time.time()
                return duplicate

        # 生成 ID
        entry_id = f"pm_{int(time.time() * 1000)}_{len(self.entries)}"

        entry = PersistentEntry(
            id=entry_id,
            content=content,
            category=category,
            importance=importance,
            source=source,
            metadata=metadata or {}
        )
        self.entries[entry_id] = entry

        if embedding is not None:
            emb = embedding.to(self.device)
            if emb.dim() == 2:
                emb = emb.squeeze(0)
            self.entry_embeddings[entry_id] = emb

        # 标记脏并延迟保存
        self._dirty = True
        self._auto_save()

        logger.info(
            f"持久记忆添加: id={entry_id}, category={category}, "
            f"importance={importance:.2f}, content={content[:50]}..."
        )
        return entry_id

    def retrieve_by_embedding(
        self,
        query_embedding: torch.Tensor,
        top_k: int = 5,
        category: Optional[str] = None
    ) -> List[Tuple[PersistentEntry, float]]:
        """
        通过嵌入向量检索持久记忆

        Args:
            query_embedding: 查询向量
            top_k: 返回条数
            category: 可选的类别过滤

        Returns:
            (条目, 相似度) 列表
        """
        if not self.entry_embeddings:
            return []

        query = query_embedding.to(self.device).float()  # 统一 float32
        if query.dim() == 1:
            query = query.unsqueeze(0)

        # 过滤
        candidates = {}
        for eid, emb in self.entry_embeddings.items():
            if eid in self.entries:
                if category is None or self.entries[eid].category == category:
                    candidates[eid] = emb

        if not candidates:
            return []

        # 计算相似度 — 先统一维度再 stack
        ids = list(candidates.keys())
        target_dim = query.shape[-1]
        unified = []
        for eid in ids:
            e = candidates[eid].float()
            if e.shape[-1] > target_dim:
                e = e[..., :target_dim]
            elif e.shape[-1] < target_dim:
                e = F.pad(e, (0, target_dim - e.shape[-1]))
            unified.append(e)
        embs = torch.stack(unified)

        query_norm = F.normalize(query, dim=-1)
        embs_norm = F.normalize(embs, dim=-1)
        sims = torch.mm(query_norm, embs_norm.t()).squeeze(0)

        k = min(top_k, len(sims))
        top_scores, top_indices = torch.topk(sims, k)

        results = []
        for score, idx in zip(top_scores, top_indices):
            eid = ids[idx.item()]
            entry = self.entries[eid]
            entry.access_count += 1
            entry.last_accessed = time.time()
            results.append((entry, score.item()))

        return results

    def retrieve_by_category(self, category: str) -> List[PersistentEntry]:
        """按类别检索"""
        return [
            e for e in self.entries.values()
            if e.category == category
        ]

    def retrieve_all(self) -> List[PersistentEntry]:
        """获取所有持久记忆"""
        return list(self.entries.values())

    def get_persistent_context(self) -> str:
        """
        获取持久记忆上下文文本

        将所有持久记忆整理为文本，注入到 prompt 中。
        """
        if not self.entries:
            return ""

        # 按类别组织
        by_category: Dict[str, List[PersistentEntry]] = {}
        for entry in self.entries.values():
            by_category.setdefault(entry.category, []).append(entry)

        lines = []
        category_names = {
            "preference": "用户偏好",
            "fact": "关键事实",
            "instruction": "特殊指令",
            "general": "通用记忆"
        }

        for cat, entries in by_category.items():
            cat_name = category_names.get(cat, cat)
            lines.append(f"【{cat_name}】")
            # 按重要性排序
            sorted_entries = sorted(entries, key=lambda e: e.importance, reverse=True)
            for entry in sorted_entries[:10]:
                lines.append(f"  - {entry.content}")
            lines.append("")

        return "\n".join(lines)

    def get_persistent_params(self) -> torch.Tensor:
        """
        获取 Titans 式的神经持久参数

        返回: [num_persistent_tokens, embedding_dim]
        """
        return self.persistent_params

    def update_persistent_params(self, gradient: torch.Tensor, lr: float = 0.01):
        """
        更新神经持久参数 (可选的在线学习)

        Args:
            gradient: 参数梯度
            lr: 学习率
        """
        with torch.no_grad():
            self.persistent_params -= lr * gradient

    def remove(self, entry_id: str) -> bool:
        """删除持久记忆"""
        if entry_id in self.entries:
            del self.entries[entry_id]
            self.entry_embeddings.pop(entry_id, None)
            self._dirty = True
            self._auto_save()
            logger.info(f"持久记忆删除: {entry_id}")
            return True
        return False

    @torch.no_grad()
    def _find_duplicate(
        self, content: str, embedding: torch.Tensor, threshold: float = 0.95
    ) -> Optional[str]:
        """向量化查重 — 一次矩阵运算替代逐条比较"""
        if not self.entry_embeddings:
            return None

        query = embedding.to(self.device).float()
        if query.dim() == 2:
            query = query.squeeze(0)

        eids = list(self.entry_embeddings.keys())
        target_dim = query.shape[-1]
        unified = []
        for eid in eids:
            e = self.entry_embeddings[eid].float()
            if e.shape[-1] > target_dim:
                e = e[..., :target_dim]
            elif e.shape[-1] < target_dim:
                e = F.pad(e, (0, target_dim - e.shape[-1]))
            unified.append(e)
        embs = torch.stack(unified)

        q_norm = F.normalize(query.unsqueeze(0), dim=-1)
        e_norm = F.normalize(embs, dim=-1)
        sims = torch.mm(q_norm, e_norm.t()).squeeze(0)

        max_val, max_idx = sims.max(dim=0)
        if max_val.item() > threshold:
            return eids[max_idx.item()]
        return None

    def _evict_least_important(self):
        """
        驱逐最不重要的记忆条目

        综合评分公式:
            score = importance * 0.6 + recency * 0.3 + frequency * 0.1

        权重设计:
          - importance (60%): 核心权重，高惊奇度/手动标记的记忆被保留
          - recency (30%): 按天衰减 1/(1 + days_since_access)，近期活跃的记忆更重要
          - frequency (10%): min(access_count/10, 1.0)，被频繁检索的记忆获加分
        """
        if not self.entries:
            return

        # 综合评分: importance * recency_factor
        now = time.time()
        scored = []
        for eid, entry in self.entries.items():
            recency = 1.0 / (1.0 + (now - entry.last_accessed) / 86400)  # 天为单位衰减
            score = entry.importance * 0.6 + recency * 0.3 + min(entry.access_count / 10, 1.0) * 0.1
            scored.append((eid, score))

        scored.sort(key=lambda x: x[1])
        # 移除最低分的
        to_remove = scored[0][0]
        self.remove(to_remove)
        logger.info(f"持久记忆驱逐: {to_remove}")

    def _auto_save(self):
        """按写操作计数批量保存: 每 _save_interval 次脏写触发一次 I/O"""
        if self._dirty:
            self._write_count += 1
            if self._write_count >= self._save_interval:
                self._save()
                self._dirty = False
                self._write_count = 0

    def flush(self):
        """强制刷新到磁盘"""
        self._save()
        self._dirty = False

    def _save(self):
        """保存到磁盘"""
        # 保存文本记忆
        memory_path = os.path.join(self.config.storage_dir, self.config.memory_file)
        data = {}
        for eid, entry in self.entries.items():
            d = asdict(entry)
            data[eid] = d

        with open(memory_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        # 保存嵌入
        if self.entry_embeddings:
            emb_path = os.path.join(self.config.storage_dir, self.config.embedding_file)
            emb_data = {k: v.cpu() for k, v in self.entry_embeddings.items()}
            torch.save(emb_data, emb_path)

        # 保存持久参数
        params_path = os.path.join(self.config.storage_dir, "persistent_params.pt")
        torch.save(self.persistent_params.cpu(), params_path)

    def _load(self):
        """从磁盘加载"""
        # 加载文本记忆
        memory_path = os.path.join(self.config.storage_dir, self.config.memory_file)
        if os.path.exists(memory_path):
            with open(memory_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for eid, d in data.items():
                self.entries[eid] = PersistentEntry(**d)
            logger.info(f"从磁盘加载 {len(self.entries)} 条持久记忆")

        # 加载嵌入
        emb_path = os.path.join(self.config.storage_dir, self.config.embedding_file)
        if os.path.exists(emb_path):
            emb_data = torch.load(emb_path, map_location=self.device, weights_only=True)
            self.entry_embeddings = {k: v.to(self.device) for k, v in emb_data.items()}

        # 加载持久参数
        params_path = os.path.join(self.config.storage_dir, "persistent_params.pt")
        if os.path.exists(params_path):
            self.persistent_params = torch.load(
                params_path, map_location=self.device, weights_only=True
            )
            logger.info("从磁盘加载持久记忆参数")

    def clear(self):
        """清空持久记忆（谨慎使用）"""
        self.entries.clear()
        self.entry_embeddings.clear()
        self.persistent_params = torch.randn(
            self.num_persistent_tokens,
            self.embedding_dim,
            device=self.device
        ) * 0.02
        self._save()
        logger.info("持久记忆已清空")

    def get_stats(self) -> dict:
        """获取统计信息"""
        categories = {}
        for entry in self.entries.values():
            categories[entry.category] = categories.get(entry.category, 0) + 1

        return {
            "total_entries": len(self.entries),
            "categories": categories,
            "total_embeddings": len(self.entry_embeddings),
            "persistent_params_shape": list(self.persistent_params.shape),
        }

    def __repr__(self):
        return (
            f"PersistentMemory(entries={len(self.entries)}, "
            f"persistent_tokens={self.num_persistent_tokens})"
        )
