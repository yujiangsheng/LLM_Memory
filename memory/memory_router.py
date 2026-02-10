"""
记忆路由器 (Memory Router)
============================
让智能体根据查询意图自主选择最优的记忆组合。

路由策略：
  LLM 分析用户输入 → 判定查询类型 → 选择记忆源 → 并行检索 → 合并结果

记忆类型:
  working  - 工作记忆: 当前对话上下文 (始终参与)
  longterm - 长期记忆: 历史对话中的高惊奇度信息
  persist  - 持久记忆: 用户偏好、关键事实
  external - 外部记忆: RAG 文档知识库
"""

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Any

__all__ = ["MemoryRouter", "MemoryType", "RouteDecision"]

logger = logging.getLogger(__name__)


class MemoryType(Enum):
    WORKING = "working"
    LONG_TERM = "longterm"
    PERSISTENT = "persist"
    EXTERNAL = "external"


# ── 路由规则 ────────────────────────────────────────────────

# 查询类型与推荐记忆源的映射
QUERY_TYPE_MEMORY_MAP: Dict[str, List[MemoryType]] = {
    "personal":   [MemoryType.PERSISTENT, MemoryType.LONG_TERM],
    "knowledge":  [MemoryType.EXTERNAL, MemoryType.LONG_TERM],
    "recall":     [MemoryType.PERSISTENT, MemoryType.LONG_TERM, MemoryType.EXTERNAL],
    "casual":     [MemoryType.WORKING],
    "document":   [MemoryType.EXTERNAL],
    "preference": [MemoryType.PERSISTENT],
    "technical":  [MemoryType.EXTERNAL, MemoryType.LONG_TERM],
}

# 关键词快速路由 (无需 LLM 推理)
# 按 key 长度降序排序，优先匹配更具体的关键词
_KEYWORD_ROUTES_RAW: Dict[str, str] = {
    # → personal
    "我叫": "personal", "我的名字": "personal", "我住": "personal",
    "我是": "personal", "我在": "personal", "关于我": "personal",
    # → preference
    "我喜欢": "preference", "我偏好": "preference", "我讨厌": "preference",
    "我不喜欢": "preference", "我习惯": "preference",
    # → recall
    "还记得": "recall", "之前说过": "recall", "我之前": "recall",
    "你记得": "recall", "回忆": "recall", "回顾": "recall",
    # → document / external
    "文档": "document", "文件": "document", "论文": "document",
    "资料": "document", "文献": "document",
    # → knowledge
    "解释": "knowledge", "什么是": "knowledge", "原理": "knowledge",
    "怎么": "knowledge", "如何": "knowledge", "区别": "knowledge",
    "对比": "knowledge", "为什么": "knowledge",
    # → casual
    "你好": "casual", "谢谢": "casual", "再见": "casual",
}

# 按 key 长度降序排序，保证更具体的关键词优先匹配
# 例如 "我不喜欢" 应优先于 "我喜欢"
KEYWORD_ROUTES: List[tuple] = sorted(
    _KEYWORD_ROUTES_RAW.items(), key=lambda kv: len(kv[0]), reverse=True
)


@dataclass
class RouteDecision:
    """路由决策结果"""
    query_type: str
    selected_memories: List[MemoryType]
    confidence: float = 1.0
    reasoning: str = ""
    method: str = "keyword"  # keyword / llm


class MemoryRouter:
    """
    记忆路由器

    两级路由:
    1. 快速路由: 基于关键词匹配，零开销
    2. LLM 路由: 当关键词匹配失败时，用 LLM 分析查询意图

    工作记忆 (working) 始终参与，不需要路由决策。
    """

    def __init__(self, enable_llm_routing: bool = True, max_history: int = 1000):
        self.enable_llm_routing = enable_llm_routing
        self._max_history = max_history
        self._route_history: List[RouteDecision] = []
        self._has_external_data = False  # 是否有外部文档

        logger.info(f"记忆路由器初始化: llm_routing={enable_llm_routing}")

    def set_has_external_data(self, has_data: bool):
        """告知路由器是否有外部文档可用"""
        self._has_external_data = has_data

    def route(
        self,
        query: str,
        llm_classify_fn: Optional[Any] = None,
    ) -> RouteDecision:
        """
        核心路由: 分析查询 → 选择记忆源

        Args:
            query: 用户查询
            llm_classify_fn: LLM 分类函数 (query → query_type str)

        Returns:
            RouteDecision
        """
        # 第一级: 关键词路由
        decision = self._keyword_route(query)
        if decision is not None:
            decision = self._filter_decision(decision)
            self._record(decision)
            logger.info(
                f"路由决策[关键词]: type={decision.query_type}, "
                f"memories={[m.value for m in decision.selected_memories]}"
            )
            return decision

        # 第二级: LLM 路由
        if self.enable_llm_routing and llm_classify_fn is not None:
            decision = self._llm_route(query, llm_classify_fn)
            if decision is not None:
                decision = self._filter_decision(decision)
                self._record(decision)
                logger.info(
                    f"路由决策[LLM]: type={decision.query_type}, "
                    f"memories={[m.value for m in decision.selected_memories]}"
                )
                return decision

        # 默认: 全部检索
        decision = RouteDecision(
            query_type="general",
            selected_memories=self._all_available_memories(),
            confidence=0.5,
            reasoning="无法确定类型，使用全量检索",
            method="fallback",
        )
        decision = self._filter_decision(decision)
        self._record(decision)
        logger.info(
            f"路由决策[fallback]: memories={[m.value for m in decision.selected_memories]}"
        )
        return decision

    def _record(self, decision: RouteDecision):
        """记录路由历史，自动截断防止无限增长"""
        self._route_history.append(decision)
        if len(self._route_history) > self._max_history:
            self._route_history = self._route_history[-self._max_history:]

    def _keyword_route(self, query: str) -> Optional[RouteDecision]:
        """基于关键词的快速路由（已按长度降序，优先匹配更具体的词）"""
        for keyword, qtype in KEYWORD_ROUTES:
            if keyword in query:
                memories = QUERY_TYPE_MEMORY_MAP.get(qtype, self._all_available_memories())
                return RouteDecision(
                    query_type=qtype,
                    selected_memories=list(memories),
                    confidence=0.85,
                    reasoning=f"关键词匹配: '{keyword}' → {qtype}",
                    method="keyword",
                )
        return None

    def _llm_route(
        self,
        query: str,
        llm_classify_fn: Any,
    ) -> Optional[RouteDecision]:
        """使用 LLM 进行意图分类"""
        try:
            result = llm_classify_fn(query)
            qtype = result.strip().lower()

            # 清理 LLM 输出
            valid_types = set(QUERY_TYPE_MEMORY_MAP.keys())
            if qtype not in valid_types:
                # 尝试模糊匹配
                for vt in valid_types:
                    if vt in qtype:
                        qtype = vt
                        break
                else:
                    qtype = "recall"  # 保守策略: 多源检索

            memories = QUERY_TYPE_MEMORY_MAP.get(qtype, self._all_available_memories())
            return RouteDecision(
                query_type=qtype,
                selected_memories=list(memories),
                confidence=0.7,
                reasoning=f"LLM 分类: {qtype}",
                method="llm",
            )
        except Exception as e:
            logger.warning(f"LLM 路由失败: {e}")
            return None

    def _filter_decision(self, decision: RouteDecision) -> RouteDecision:
        """过滤掉不可用的记忆源"""
        if not self._has_external_data:
            decision.selected_memories = [
                m for m in decision.selected_memories
                if m != MemoryType.EXTERNAL
            ]
        # 确保至少有工作记忆
        if MemoryType.WORKING not in decision.selected_memories:
            decision.selected_memories.insert(0, MemoryType.WORKING)
        return decision

    def _all_available_memories(self) -> List[MemoryType]:
        """返回所有可用的记忆类型"""
        all_types = [MemoryType.WORKING, MemoryType.LONG_TERM, MemoryType.PERSISTENT]
        if self._has_external_data:
            all_types.append(MemoryType.EXTERNAL)
        return all_types

    def get_route_stats(self) -> Dict[str, Any]:
        """路由统计"""
        if not self._route_history:
            return {"total_routes": 0}

        method_counts: Dict[str, int] = {}
        type_counts: Dict[str, int] = {}
        memory_counts: Dict[str, int] = {}

        for d in self._route_history:
            method_counts[d.method] = method_counts.get(d.method, 0) + 1
            type_counts[d.query_type] = type_counts.get(d.query_type, 0) + 1
            for m in d.selected_memories:
                memory_counts[m.value] = memory_counts.get(m.value, 0) + 1

        return {
            "total_routes": len(self._route_history),
            "by_method": method_counts,
            "by_query_type": type_counts,
            "by_memory_used": memory_counts,
        }

    def reset_stats(self):
        """重置路由统计"""
        self._route_history.clear()

    # ── LLM 分类 prompt 构建 ─────────────────────────────

    @staticmethod
    def build_classify_prompt(query: str) -> List[dict]:
        """
        构建意图分类 prompt

        返回 messages 列表，供 LLM 生成分类结果。
        """
        system = (
            "你是一个查询意图分类器。根据用户的查询，输出一个分类标签。\n"
            "只输出标签，不要解释。\n\n"
            "可选标签:\n"
            "- personal: 关于用户个人信息(姓名、年龄、住所等)\n"
            "- preference: 关于用户偏好或习惯\n"
            "- recall: 要求回忆过去的对话或信息\n"
            "- knowledge: 技术问题、知识查询\n"
            "- document: 明确涉及文档或文件内容\n"
            "- technical: 深度技术问题需要详细资料\n"
            "- casual: 日常闲聊、打招呼\n"
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": f"查询: {query}\n标签:"},
        ]
