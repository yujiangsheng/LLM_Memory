"""
LLM Memory Agent 配置文件
基于 Google Titans 架构思想的记忆管理配置

Author: Jiangsheng Yu
Maintainer: Jiangsheng Yu
"""

import os
from dataclasses import dataclass, field
from typing import Optional

__all__ = [
    "DeviceConfig", "ModelConfig", "WorkingMemoryConfig",
    "LongTermMemoryConfig", "PersistentMemoryConfig",
    "ExternalMemoryConfig", "MemoryRouterConfig", "AgentConfig",
]


@dataclass
class DeviceConfig:
    """设备配置 - 优先级: GPU > MPS > CPU"""
    prefer_gpu: bool = True
    prefer_mps: bool = True  # Apple Silicon


@dataclass
class ModelConfig:
    """LLM 模型配置"""
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    trust_remote_code: bool = True
    torch_dtype: str = "auto"  # auto / float16 / bfloat16
    embedding_max_length: int = 4096  # 嵌入编码最大 token 数（长文本分段 mean-pool）
    model_max_context: int = 131072  # 模型原生上下文窗口 (128K for Qwen2.5)


@dataclass
class WorkingMemoryConfig:
    """工作记忆配置 - 类似 Transformer 注意力窗口"""
    max_context_tokens: int = 32768  # 上下文窗口大小 (可利用 128K 的 ~25%)
    max_turns: int = 100  # 最大对话轮数
    summary_threshold: int = 80  # 触发摘要的轮数阈值
    max_summary_chars: int = 10000  # 摘要缓冲区上限
    max_archival_chars: int = 6000  # 归档摘要上限 (更久远的压缩)
    use_llm_summary: bool = True  # 使用 LLM 生成摘要（否则纯文本拼接）


@dataclass
class LongTermMemoryConfig:
    """长期记忆配置 - 基于 Titans 的惊奇度驱动记忆"""
    memory_dim: int = 768  # 默认值，运行时由 Agent 自动设为 model.hidden_size
    num_memory_slots: int = 512  # 记忆槽数量
    surprise_threshold: float = 0.5  # 惊奇度阈值，超过则写入记忆
    forget_rate: float = 0.01  # 遗忘率
    learning_rate: float = 0.1  # 记忆更新学习率
    retrieval_top_k: int = 15  # 检索时返回 top-k 条记忆
    momentum: float = 0.9  # 记忆更新动量
    use_surprise_gate: bool = True  # 是否使用惊奇度门控


@dataclass
class PersistentMemoryConfig:
    """持久记忆配置 - 跨会话持久化存储"""
    storage_dir: str = os.path.join(os.path.dirname(__file__), "data", "persistent_memory")
    memory_file: str = "persistent_memories.json"
    embedding_file: str = "persistent_embeddings.pt"
    max_persistent_memories: int = 5000  # 最大持久记忆条数
    importance_threshold: float = 0.7  # 重要性阈值，超过则持久化
    consolidation_interval: int = 10  # 每N轮对话进行一次记忆巩固


@dataclass
class ExternalMemoryConfig:
    """外部记忆 (RAG) 配置"""
    storage_dir: str = os.path.join(os.path.dirname(__file__), "data", "external_memory")
    chunk_size: int = 512  # 文档分块大小 (字符)
    chunk_overlap: int = 64  # 分块重叠
    max_chunks: int = 20000  # 最大 chunk 数 (~1000万字)
    retrieval_top_k: int = 15  # 检索 top-k
    score_threshold: float = 0.25  # 最低相似度阈值


@dataclass
class MemoryRouterConfig:
    """记忆路由器配置"""
    enable_llm_routing: bool = True  # 是否启用 LLM 意图分类路由
    enable_keyword_routing: bool = True  # 是否启用关键词快速路由


@dataclass
class AgentConfig:
    """总配置"""
    device: DeviceConfig = field(default_factory=DeviceConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    working_memory: WorkingMemoryConfig = field(default_factory=WorkingMemoryConfig)
    long_term_memory: LongTermMemoryConfig = field(default_factory=LongTermMemoryConfig)
    persistent_memory: PersistentMemoryConfig = field(default_factory=PersistentMemoryConfig)
    external_memory: ExternalMemoryConfig = field(default_factory=ExternalMemoryConfig)
    memory_router: MemoryRouterConfig = field(default_factory=MemoryRouterConfig)

    # 嵌入缓存
    embedding_cache_size: int = 512  # LRU 嵌入缓存容量

    # 记忆注入预算
    memory_injection_budget: int = 16384  # 注入到 prompt 的记忆上下文 token 上限
    dynamic_budget: bool = True  # 动态调整注入预算（根据实际 prompt 大小）
    budget_utilization: float = 0.40  # 动态模式下，模型窗口的最大利用率

    # 日志
    log_level: str = "INFO"
    log_file: Optional[str] = None

    # 系统提示词
    system_prompt: str = (
        "你是一个拥有多层记忆系统的智能助手。\n"
        "1. **工作记忆**：当前对话的即时上下文，用于理解和回应当前话题。\n"
        "2. **长期记忆**：通过惊奇度机制学到的重要信息，帮助你联想相关知识。\n"
        "3. **持久记忆**：你永久记住的关键事实和用户偏好。\n"
        "4. **外部记忆**：从文档知识库中检索到的资料 (RAG)。\n\n"
        "你会根据问题自动选择最合适的记忆源来生成回复。\n"
        "请自然地利用你的多层记忆来提供更有上下文、更个性化的回复。"
    )
