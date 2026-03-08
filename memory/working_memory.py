"""
工作记忆 (Working Memory)
=========================
对应 Titans 中的 Core (Attention) 模块。

工作记忆是当前对话的即时上下文窗口，类似于 Transformer 的注意力机制。
- 管理对话历史（滑动窗口）
- 当对话过长时自动摘要压缩
- 为 LLM 构建上下文 prompt
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Dict, Any

from config import WorkingMemoryConfig
from utils import estimate_tokens

__all__ = ["WorkingMemory", "Message"]

logger = logging.getLogger(__name__)

# LLM 摘要回调签名: (messages_text: str) -> str
SummarizeFn = Optional[Callable[[str], str]]


@dataclass
class Message:
    """单条消息"""
    role: str  # "system" / "user" / "assistant"
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


class WorkingMemory:
    """
    工作记忆管理器

    基于 Titans 的 Core 模块思想：
    - 精确但容量有限的短期记忆
    - 类似注意力窗口的上下文管理
    - 当容量不足时，旧信息被压缩/摘要后推入长期记忆
    """

    def __init__(self, config: Optional[WorkingMemoryConfig] = None):
        self.config = config or WorkingMemoryConfig()
        self.messages: List[Message] = []
        self.system_message: Optional[Message] = None
        self._summary_buffer: str = ""  # 近期摘要 (最近一次压缩)
        self._archival_buffer: str = ""  # 归档摘要 (更久远的压缩历史)
        self._summarize_fn: SummarizeFn = None  # LLM 摘要回调
        self._compress_count: int = 0  # 压缩次数计数

        logger.info(
            f"工作记忆初始化: max_turns={self.config.max_turns}, "
            f"max_tokens={self.config.max_context_tokens}"
        )

    def set_summarize_fn(self, fn: "Callable[[str], str]"):
        """
        注入 LLM 摘要函数

        Agent 初始化后调用此方法，将 LLM 摘要能力注入工作记忆。
        fn 签名: (raw_text: str) -> summary_text: str
        """
        self._summarize_fn = fn
        logger.info("工作记忆: LLM 摘要函数已注入")

    def set_system_prompt(self, prompt: str):
        """设置系统提示词"""
        self.system_message = Message(role="system", content=prompt)

    def add_message(self, role: str, content: str, **metadata) -> Optional[List[Message]]:
        """
        添加消息到工作记忆

        Args:
            role: 角色 ("user" / "assistant")
            content: 消息内容
            **metadata: 额外元数据

        Returns:
            如果触发了压缩，返回被压缩的消息列表，供长期记忆处理
        """
        msg = Message(role=role, content=content, metadata=metadata)
        self.messages.append(msg)

        overflowed = None
        # 检查是否需要压缩
        if len(self.messages) > self.config.max_turns:
            overflowed = self._compress()

        logger.debug(f"工作记忆添加消息: role={role}, 当前轮数={len(self.messages)}")
        return overflowed

    def _compress(self) -> List[Message]:
        """
        分层压缩工作记忆

        两级摘要架构:
        - _summary_buffer (近期摘要): 最近压缩出的对话摘要，信息密度中等
        - _archival_buffer (归档摘要): 将旧的近期摘要进一步压缩归档，信息极致浓缩

        每次压缩时:
        1. 旧的 _summary_buffer → 合并到 _archival_buffer (二次压缩)
        2. 溢出消息 → 新的 _summary_buffer (一次压缩)

        Returns:
            被移出的消息列表
        """
        self._compress_count += 1

        # 保留最近 2/3 的对话
        # 相比 1/2，2/3 保留更多近期上下文，牢牺了压缩效率换取对话连贯性
        keep_count = (self.config.max_turns * 2) // 3
        overflow = self.messages[:-keep_count]
        self.messages = self.messages[-keep_count:]

        # 溢出消息转文本
        overflow_text = self._messages_to_text(overflow)

        # ---- 第一步: 旧近期摘要 → 归档摘要 (二次压缩) ----
        if self._summary_buffer:
            if self.config.use_llm_summary and self._summarize_fn is not None:
                try:
                    to_archive = self._summary_buffer
                    if self._archival_buffer:
                        to_archive = (
                            f"[已有归档]:\n{self._archival_buffer}\n\n"
                            f"[待归档内容]:\n{self._summary_buffer}"
                        )
                    self._archival_buffer = self._summarize_fn(to_archive)
                    logger.info(
                        f"归档压缩: {len(to_archive)} 字 → {len(self._archival_buffer)} 字"
                    )
                except Exception as e:
                    logger.warning(f"归档压缩失败，直接拼接: {e}")
                    if self._archival_buffer:
                        self._archival_buffer += "\n---\n" + self._summary_buffer
                    else:
                        self._archival_buffer = self._summary_buffer
            else:
                if self._archival_buffer:
                    self._archival_buffer += "\n---\n" + self._summary_buffer
                else:
                    self._archival_buffer = self._summary_buffer

            # 归档摘要上限
            max_archival = self.config.max_archival_chars
            if len(self._archival_buffer) > max_archival:
                self._archival_buffer = self._archival_buffer[-max_archival:]

        # ---- 第二步: 溢出消息 → 近期摘要 (一次压缩) ----
        summary_text = None
        if self.config.use_llm_summary and self._summarize_fn is not None:
            try:
                summary_text = self._summarize_fn(overflow_text)
                logger.info(
                    f"近期摘要: {len(overflow_text)} 字 → {len(summary_text)} 字 "
                    f"(压缩率 {len(summary_text)/max(1,len(overflow_text)):.0%})"
                )
            except Exception as e:
                logger.warning(f"LLM 摘要失败，退回纯文本拼接: {e}")
                summary_text = None

        self._summary_buffer = summary_text if summary_text else overflow_text

        # 近期摘要上限
        max_chars = self.config.max_summary_chars
        if len(self._summary_buffer) > max_chars:
            self._summary_buffer = self._summary_buffer[-max_chars:]

        logger.info(
            f"工作记忆压缩 #{self._compress_count}: "
            f"移出 {len(overflow)} 条, 保留 {len(self.messages)} 条, "
            f"近期摘要={len(self._summary_buffer)}字, "
            f"归档摘要={len(self._archival_buffer)}字"
        )
        return overflow

    def get_context_messages(self, memory_context: str = "") -> List[dict]:
        """
        构建发送给 LLM 的上下文消息列表

        注入顺序 (从远到近):
        1. 归档摘要 — 最久远的压缩历史
        2. 近期摘要 — 最近一次压缩
        3. 记忆上下文 — 四层记忆检索结果
        4. 当前对话 — 工作记忆窗口内的消息

        Args:
            memory_context: 从长期/持久记忆中检索到的上下文信息

        Returns:
            格式化的消息列表
        """
        messages = []

        # 系统消息
        if self.system_message:
            system_content = self.system_message.content

            # 注入归档摘要 (最远)
            if self._archival_buffer:
                system_content += (
                    f"\n\n[长期对话归档 - 很久以前的对话关键信息]:\n"
                    f"{self._archival_buffer}"
                )

            # 注入近期摘要
            if self._summary_buffer:
                system_content += (
                    f"\n\n[近期对话摘要 - 较早前的对话总结]:\n"
                    f"{self._summary_buffer}"
                )

            # 注入记忆上下文
            if memory_context:
                system_content += (
                    f"\n\n[记忆上下文 - 以下是你从记忆中检索到的相关信息，"
                    f"可以参考但不要直接复述]:\n{memory_context}"
                )
            messages.append({"role": "system", "content": system_content})

        # 对话消息
        for msg in self.messages:
            messages.append(msg.to_dict())

        return messages

    def get_recent_messages(self, n: int = 5) -> List[Message]:
        """获取最近 n 条消息"""
        return self.messages[-n:]

    def get_last_user_message(self) -> Optional[str]:
        """获取最后一条用户消息"""
        for msg in reversed(self.messages):
            if msg.role == "user":
                return msg.content
        return None

    def get_last_assistant_message(self) -> Optional[str]:
        """获取最后一条助手消息"""
        for msg in reversed(self.messages):
            if msg.role == "assistant":
                return msg.content
        return None

    def clear(self):
        """清空工作记忆"""
        self.messages.clear()
        self._summary_buffer = ""
        self._archival_buffer = ""
        self._compress_count = 0
        logger.info("工作记忆已清空")

    def get_stats(self) -> dict:
        """获取统计信息"""
        total_chars = sum(len(m.content) for m in self.messages)
        est_tokens = sum(estimate_tokens(m.content) for m in self.messages)
        return {
            "num_messages": len(self.messages),
            "total_chars": total_chars,
            "est_tokens": est_tokens,
            "has_summary": bool(self._summary_buffer),
            "summary_length": len(self._summary_buffer),
            "has_archival": bool(self._archival_buffer),
            "archival_length": len(self._archival_buffer),
            "compress_count": self._compress_count,
        }

    @staticmethod
    def _messages_to_text(messages: List[Message]) -> str:
        """将消息列表转为纯文本"""
        lines = []
        for msg in messages:
            prefix = {"user": "用户", "assistant": "助手", "system": "系统"}.get(msg.role, msg.role)
            lines.append(f"{prefix}: {msg.content}")
        return "\n".join(lines)

    def __repr__(self):
        return (
            f"WorkingMemory(messages={len(self.messages)}, "
            f"max_turns={self.config.max_turns})"
        )
