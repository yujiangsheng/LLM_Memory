"""
memory — 四层记忆系统 + 智能路由器
====================================

基于 Google Titans (arXiv:2501.00663) 的 MAC 架构思想，
扩展为四层记忆 + RAG + 意图路由。

层次结构::

    ┌─────────────────────────────────────────────┐
    │  WorkingMemory    精确但容量有限 (注意力窗口)  │
    ├─────────────────────────────────────────────┤
    │  LongTermMemory   惊奇度门控的神经记忆矩阵    │
    ├─────────────────────────────────────────────┤
    │  PersistentMemory 跨会话持久化 (JSON + 参数)  │
    ├─────────────────────────────────────────────┤
    │  ExternalMemory   RAG 文档知识库检索          │
    ├─────────────────────────────────────────────┤
    │  MemoryRouter     关键词 + LLM 意图分类路由   │
    └─────────────────────────────────────────────┘
"""

from memory.working_memory import WorkingMemory
from memory.long_term_memory import LongTermMemory
from memory.persistent_memory import PersistentMemory
from memory.external_memory import ExternalMemory
from memory.memory_router import MemoryRouter, MemoryType, RouteDecision

__all__ = [
    "WorkingMemory", "LongTermMemory", "PersistentMemory",
    "ExternalMemory", "MemoryRouter", "MemoryType", "RouteDecision",
]
