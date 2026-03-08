"""
LLM Memory Agent — 全局配置
============================
基于 Google Titans (https://arxiv.org/abs/2501.00663) 架构思想的
四层记忆管理系统配置。每个 dataclass 对应一个子系统，最终汇总
到 ``AgentConfig`` 供 ``MemoryAgent`` 使用。

配置层次:
    AgentConfig
    ├── DeviceConfig          # 计算设备 (GPU / MPS / CPU)
    ├── ModelConfig           # Transformers 后端参数
    ├── OllamaConfig          # Ollama 后端参数
    ├── WorkingMemoryConfig   # 工作记忆 (对话上下文窗口)
    ├── LongTermMemoryConfig  # 长期记忆 (Titans 惊奇度门控)
    ├── PersistentMemoryConfig# 持久记忆 (跨会话 JSON + 嵌入)
    ├── ExternalMemoryConfig  # 外部记忆 (RAG 文档知识库)
    └── MemoryRouterConfig    # 记忆路由器 (关键词 + LLM 分类)

Author: Jiangsheng Yu
"""

import os
from dataclasses import dataclass, field
from typing import Optional

__all__ = [
    "DeviceConfig", "ModelConfig", "OllamaConfig", "WorkingMemoryConfig",
    "LongTermMemoryConfig", "PersistentMemoryConfig",
    "ExternalMemoryConfig", "MemoryRouterConfig", "AgentConfig",
]


@dataclass
class DeviceConfig:
    """
    计算设备配置

    选择优先级: CUDA GPU > Apple MPS > CPU。
    当 ``prefer_gpu`` 和 ``prefer_mps`` 均为 True 时，
    有 CUDA 用 CUDA，无 CUDA 但有 MPS 则用 MPS，否则 CPU。
    """
    prefer_gpu: bool = True       # 优先使用 NVIDIA CUDA GPU
    prefer_mps: bool = True       # 优先使用 Apple Silicon MPS


@dataclass
class ModelConfig:
    """
    Transformers 后端 — LLM 模型配置

    仅在 ``AgentConfig.backend == "transformers"`` 时生效。
    使用 HuggingFace AutoModelForCausalLM 加载。
    """
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"  # HuggingFace 模型 ID
    max_new_tokens: int = 512          # 单次生成最大 token 数
    temperature: float = 0.7           # 采样温度 (越高越随机)
    top_p: float = 0.9                 # nucleus 采样阈值
    top_k: int = 50                    # top-k 采样
    repetition_penalty: float = 1.1    # 重复惩罚
    do_sample: bool = True             # 是否采样 (False = 贪心)
    trust_remote_code: bool = True     # 信任远程代码 (Qwen 等模型需要)
    torch_dtype: str = "auto"          # 权重精度: "auto" / "float16" / "bfloat16"
    embedding_max_length: int = 4096   # 嵌入编码最大 token 数 (长文本分段 mean-pool)
    model_max_context: int = 131072    # 模型原生上下文窗口 (Qwen2.5 = 128K)


@dataclass
class OllamaConfig:
    """
    Ollama 后端配置

    通过 HTTP 调用本地 Ollama 服务进行 Chat / Embedding 推理。
    需要先执行 ``ollama pull <model>`` 下载模型。

    API 端点:
      - Chat:      POST {base_url}/api/chat
      - Embedding: POST {base_url}/api/embeddings
    """
    base_url: str = "http://localhost:11434"   # Ollama 服务地址
    chat_model: str = "qwen2.5:7b-instruct"   # 对话模型名
    embedding_model: str = "nomic-embed-text"  # 嵌入模型名
    embedding_dim: int = 768                   # 嵌入输出维度 (nomic-embed-text = 768)
    timeout: int = 120                         # HTTP 请求超时 (秒)
    num_predict: int = 512                     # 单次生成最大 token 数
    temperature: float = 0.7                   # 采样温度
    top_p: float = 0.9                         # nucleus 采样
    top_k: int = 50                            # top-k 采样
    repeat_penalty: float = 1.1                # 重复惩罚


@dataclass
class WorkingMemoryConfig:
    """
    工作记忆配置 — 类似 Transformer 滑动注意力窗口

    当消息数超过 ``max_turns`` 时触发压缩:
    保留最近 2/3 消息，溢出部分由 LLM 摘要后写入``summary_buffer``;
    ``summary_buffer`` 超过 ``max_summary_chars`` 时再归档到
    ``archival_buffer``（更久远的压缩层）。

    约束: ``summary_threshold`` 应 ≤ ``max_turns``。
    """
    max_context_tokens: int = 32768   # 上下文窗口大小 (token)
    max_turns: int = 100              # 最大保留对话轮数
    summary_threshold: int = 80       # 触发摘要压缩的轮数阈值
    max_summary_chars: int = 10000    # 摘要缓冲区字符上限
    max_archival_chars: int = 6000    # 归档摘要字符上限
    use_llm_summary: bool = True      # 使用 LLM 生成摘要 (否则纯文本拼接)


@dataclass
class LongTermMemoryConfig:
    """
    长期记忆配置 — 基于 Titans 惊奇度门控的神经记忆

    核心公式 (Titans §3.2):
      M(t) = (1 - α·forget_gate) · M(t-1) + α·surprise_gate · V
    其中 α = learning_rate, momentum 用于梯度平滑。

    记忆矩阵形状: [num_memory_slots × memory_dim]。
    ``memory_dim`` 运行时会被 Agent 改写为实际 hidden_size。
    """
    memory_dim: int = 768              # 嵌入维度 (运行时自动对齐 model hidden_size)
    num_memory_slots: int = 512        # 记忆槽数量
    surprise_threshold: float = 0.5    # 惊奇度阈值: 高于此值才写入长期记忆
    forget_rate: float = 0.01          # 遗忘门衰减率
    learning_rate: float = 0.1         # 记忆更新学习率 α
    retrieval_top_k: int = 15          # 语义检索返回的 top-k 条数
    momentum: float = 0.9              # 梯度动量 (抑制震荡)
    use_surprise_gate: bool = True     # 启用 Titans 惊奇度门控网络


@dataclass
class PersistentMemoryConfig:
    """
    持久记忆配置 — 跨会话持久化存储

    记忆以 JSON + Embedding (.pt) 文件落盘，重启后自动加载。
    当条目超过 ``max_persistent_memories`` 时，按
    重要性 × 新近度 × 访问频次 综合评分驱逐最低项。

    巩固机制: 每 ``consolidation_interval`` 轮对话，
    将长期记忆中高重要性条目提升到持久记忆。
    """
    storage_dir: str = os.path.join(os.path.dirname(__file__), "data", "persistent_memory")
    memory_file: str = "persistent_memories.json"    # 元数据文件
    embedding_file: str = "persistent_embeddings.pt"  # 嵌入向量文件
    max_persistent_memories: int = 5000   # 最大条目数
    importance_threshold: float = 0.7     # 重要性阈值 (高于此值才持久化)
    consolidation_interval: int = 10      # 每 N 轮对话执行一次巩固


@dataclass
class ExternalMemoryConfig:
    """
    外部记忆 (RAG) 配置 — 文档知识库

    文档按 ``chunk_size`` 字符分块，相邻块有 ``chunk_overlap``
    字符重叠以保留上下文连贯性。检索时通过余弦相似度排序，
    低于 ``score_threshold`` 的结果被过滤。
    """
    storage_dir: str = os.path.join(os.path.dirname(__file__), "data", "external_memory")
    chunk_size: int = 512         # 文档分块大小 (字符)
    chunk_overlap: int = 64       # 相邻分块重叠字符数
    max_chunks: int = 20000       # 最大 chunk 数 (约 1000 万字)
    retrieval_top_k: int = 15     # 语义检索返回 top-k
    score_threshold: float = 0.25 # 最低余弦相似度阈值


@dataclass
class MemoryRouterConfig:
    """
    记忆路由器配置

    路由器决定每次查询应检索哪些记忆源:
      1. 关键词路由 (快速): 按触发词匹配查询类型
      2. LLM 路由 (精准):  关键词未命中时，调用 LLM 推理分类
    两者可独立启用/禁用。
    """
    enable_llm_routing: bool = True     # 启用 LLM 意图分类路由
    enable_keyword_routing: bool = True # 启用关键词快速路由


@dataclass
class AgentConfig:
    """
    MemoryAgent 总配置

    汇总所有子系统配置，作为 ``MemoryAgent.__init__()`` 的唯一参数。
    通过 ``backend`` 字段选择推理后端:
      - ``"ollama"``       — 调用本地 Ollama 服务 (推荐，启动快)
      - ``"transformers"`` — 直接加载 HuggingFace 模型 (需大显存)
    """
    backend: str = "ollama"  # 推理后端: "ollama" | "transformers"
    # ── 子系统配置 ────────────────────────────────────
    device: DeviceConfig = field(default_factory=DeviceConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    working_memory: WorkingMemoryConfig = field(default_factory=WorkingMemoryConfig)
    long_term_memory: LongTermMemoryConfig = field(default_factory=LongTermMemoryConfig)
    persistent_memory: PersistentMemoryConfig = field(default_factory=PersistentMemoryConfig)
    external_memory: ExternalMemoryConfig = field(default_factory=ExternalMemoryConfig)
    memory_router: MemoryRouterConfig = field(default_factory=MemoryRouterConfig)

    # ── 嵌入缓存 ──────────────────────────────────────
    embedding_cache_size: int = 512  # LRU 嵌入缓存容量 (对话中同一文本避免重复编码)

    # ── 记忆注入预算 ──────────────────────────────────
    #    控制注入到 LLM prompt 中的记忆上下文总 token 量,
    #    防止记忆内容挤占模型生成空间。
    memory_injection_budget: int = 16384   # 固定模式下的 token 上限
    dynamic_budget: bool = True            # 启用动态预算 (根据 prompt 实际长度调整)
    budget_utilization: float = 0.40       # 动态模式: 模型窗口利用率上限 (0.4 = 40%)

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


def build_config_from_args(args) -> AgentConfig:
    """
    从 argparse 命名空间构建 AgentConfig (main.py / web_server.py 共用)

    仅设置 args 中存在的属性，缺失的保持 AgentConfig 默认值。
    """
    config = AgentConfig()

    # 通用参数
    if hasattr(args, "model"):
        config.model.model_name = args.model
    if hasattr(args, "max_tokens"):
        config.model.max_new_tokens = args.max_tokens
    if hasattr(args, "temperature"):
        config.model.temperature = args.temperature
    if hasattr(args, "log_level"):
        config.log_level = args.log_level
    if hasattr(args, "no_llm_routing") and args.no_llm_routing:
        config.memory_router.enable_llm_routing = False

    # 设备偏好 (仅 CLI 入口有)
    if hasattr(args, "no_gpu"):
        config.device.prefer_gpu = not args.no_gpu
    if hasattr(args, "no_mps"):
        config.device.prefer_mps = not args.no_mps

    # 后端选择 (仅 web 入口有)
    if hasattr(args, "backend"):
        config.backend = args.backend

    # Ollama 配置 (仅 web 入口有)
    if hasattr(args, "ollama_url"):
        config.ollama.base_url = args.ollama_url
    if hasattr(args, "ollama_chat_model"):
        config.ollama.chat_model = args.ollama_chat_model
    if hasattr(args, "ollama_embed_model"):
        config.ollama.embedding_model = args.ollama_embed_model
    if hasattr(args, "backend") and args.backend == "ollama":
        config.ollama.num_predict = getattr(args, "max_tokens", 512)
        config.ollama.temperature = getattr(args, "temperature", 0.7)

    return config
