"""
LLM 记忆管理智能体 (Memory Management Agent)
==============================================
基于 Google Titans 思想，整合四层记忆 + 智能路由的智能体。

Author: Jiangsheng Yu
Maintainer: Jiangsheng Yu

架构概览 (对应 Titans MAC 架构 + RAG 扩展):
┌───────────────────────────────────────────────────────┐
│                    Memory Agent                        │
│                                                        │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ │
│  │ Working  │ │ Long-Term│ │Persistent│ │ External │ │
│  │ Memory   │ │ Memory   │ │ Memory   │ │ Memory   │ │
│  │ (Core)   │ │ (Neural) │ │ (Params) │ │  (RAG)   │ │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘ │
│       │             │             │             │       │
│       └─────────────┼─────────────┼─────────────┘       │
│                     ▼                                   │
│              ┌──────────────┐                           │
│              │ 记忆路由器    │ ← 关键词 + LLM 意图分类   │
│              └──────┬───────┘                           │
│                     ▼                                   │
│              ┌──────────────┐                           │
│              │  Qwen 2.5-7B │                           │
│              │   Instruct    │                           │
│              └──────────────┘                           │
└───────────────────────────────────────────────────────┘

信息流:
1. 用户输入 → 工作记忆（添加到上下文窗口）
2. 用户输入 → 记忆路由器 → 选择最优记忆源组合
3. 针对选中的记忆源进行嵌入检索
4. 检索到的记忆 + 工作记忆上下文 → LLM 生成回复
5. 回复 + 输入 → 计算惊奇度 → 决定是否写入长期记忆
6. 周期性地将高重要性的长期记忆巩固到持久记忆
"""

import json
import logging
import math
import time
import torch
import torch.nn.functional as F
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, List, Dict, Any, Tuple

from config import AgentConfig
from device import get_device, get_device_info
from utils import EmbeddingCache, estimate_tokens
from memory.working_memory import WorkingMemory
from memory.long_term_memory import LongTermMemory
from memory.persistent_memory import PersistentMemory
from memory.external_memory import ExternalMemory
from memory.memory_router import MemoryRouter, MemoryType, RouteDecision

logger = logging.getLogger(__name__)

# ── 内容分类触发词 (模块级常量，避免每次调用重建) ──────────
# 用于 _try_persist_important_info() 中的关键词匹配，
# 当用户输入包含这些触发词时自动持久化到对应类别。

# 偏好类: 匹配 → category="preference"，写入持久记忆
_PREFERENCE_TRIGGERS = (
    "我喜欢", "我不喜欢", "我偏好", "我讨厌", "我更喜欢",
    "我习惯", "对我来说", "我觉得", "我认为",
)
# 事实类: 匹配 → category="fact"，写入持久记忆
_FACT_TRIGGERS = (
    "我叫", "我是", "我住在", "我的工作", "我在",
    "我今年", "我的名字", "我来自",
)
# 指令类: 匹配 → category="instruction"，写入持久记忆
_INSTRUCTION_TRIGGERS = (
    "请记住", "记住", "以后", "以后请", "帮我记",
    "不要忘记", "永远记住", "一直",
)


class MemoryAgent:
    """
    Titans 风格的四层记忆管理智能体

    核心功能:
    1. 管理四层记忆: 工作记忆 + 长期记忆 + 持久记忆 + 外部记忆(RAG)
    2. 记忆路由器自主选择最优记忆源
    3. 惊奇度驱动的记忆写入
    4. 自动记忆巩固和遗忘
    """

    def __init__(self, config: Optional[AgentConfig] = None):
        self.config = config or AgentConfig()
        self.turn_count = 0

        # 设置日志
        logging.basicConfig(
            level=getattr(logging, self.config.log_level),
            format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            datefmt="%H:%M:%S"
        )

        logger.info("=" * 60)
        logger.info("初始化 Titans 风格记忆管理智能体")
        logger.info("=" * 60)

        # 1. 选择设备
        self.device = get_device(
            prefer_gpu=self.config.device.prefer_gpu,
            prefer_mps=self.config.device.prefer_mps
        )
        logger.info(f"设备信息: {get_device_info(self.device)}")

        # 2. 加载后端
        self._backend = self.config.backend
        self._load_model()

        # 3. 初始化四层记忆 + 路由器
        self._init_memories()

        # 4. 嵌入向量缓存 (LRU，避免重复前向传播)
        self._embedding_cache = EmbeddingCache(
            max_size=self.config.embedding_cache_size
        )

        # 5. 设置系统提示词
        self.working_memory.set_system_prompt(self.config.system_prompt)

        # 6. 压力测试快速模式 (关闭 LLM 路由, 缩短生成)
        self._stress_mode = False

        logger.info("✓ 记忆管理智能体初始化完成")

    def set_stress_mode(self, enabled: bool):
        """
        启用/关闭压力测试快速模式

        快速模式优化 (降低延迟, 牺牲回复质量):
          - 跳过 LLM 意图分类 (仅用关键词路由)
          - num_predict 512 → 128 (缩短生成长度)
        """
        self._stress_mode = enabled
        logger.info(f"压力测试模式: {'开启' if enabled else '关闭'}")

    def _load_model(self):
        """加载模型后端 (Ollama 或 transformers)"""
        if self._backend == "ollama":
            self._load_ollama()
        else:
            self._load_transformers()

    def _load_ollama(self):
        """验证 Ollama 服务可用并预热模型"""
        cfg = self.config.ollama
        logger.info(f"使用 Ollama 后端: {cfg.base_url}")
        logger.info(f"  对话模型: {cfg.chat_model}")
        logger.info(f"  嵌入模型: {cfg.embedding_model}")

        # 验证服务可达
        try:
            req = urllib.request.Request(f"{cfg.base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read())
            available = [m["name"] for m in data.get("models", [])]
            logger.info(f"Ollama 可用模型: {available}")
        except Exception as e:
            raise RuntimeError(f"Ollama 服务不可达 ({cfg.base_url}): {e}")

        # 预热对话模型（触发 Ollama 加载模型到内存）
        logger.info(f"预热对话模型: {cfg.chat_model}")
        self._ollama_chat(
            [{"role": "user", "content": "hi"}],
            num_predict=1, temperature=0.0
        )

        # 预热嵌入模型
        logger.info(f"预热嵌入模型: {cfg.embedding_model}")
        self._ollama_embedding("warmup")

        self._hidden_size = cfg.embedding_dim
        self.config.long_term_memory.memory_dim = self._hidden_size
        logger.info(f"✓ Ollama 后端就绪 (embedding_dim={self._hidden_size})")

    def _load_transformers(self):
        """加载 Qwen2.5-7B-Instruct 模型和分词器 (transformers 后端)"""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = self.config.model.model_name
        logger.info(f"加载模型: {model_name}")

        # 加载分词器
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=self.config.model.trust_remote_code
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 加载模型
        load_kwargs = {
            "trust_remote_code": self.config.model.trust_remote_code,
            "device_map": "auto" if self.device.type == "cuda" else None,
        }

        # 设置精度
        if self.config.model.torch_dtype == "auto":
            if self.device.type == "cuda":
                load_kwargs["torch_dtype"] = torch.bfloat16
            elif self.device.type == "mps":
                load_kwargs["torch_dtype"] = torch.float16
            else:
                load_kwargs["torch_dtype"] = torch.float32
        elif self.config.model.torch_dtype == "float16":
            load_kwargs["torch_dtype"] = torch.float16
        elif self.config.model.torch_dtype == "bfloat16":
            load_kwargs["torch_dtype"] = torch.bfloat16

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, **load_kwargs
        )

        if self.device.type != "cuda":
            self.model = self.model.to(self.device)

        self.model.eval()
        logger.info(f"✓ 模型加载完成: {model_name}")

        # 获取模型隐藏层维度
        self._hidden_size = self.model.config.hidden_size
        logger.info(f"模型 hidden_size: {self._hidden_size}")
        # 更新长期记忆配置维度
        self.config.long_term_memory.memory_dim = self._hidden_size

    def _init_memories(self):
        """初始化四层记忆 + 路由器"""
        hidden_size = self._hidden_size

        # 工作记忆
        self.working_memory = WorkingMemory(self.config.working_memory)
        # 注入 LLM 摘要能力
        if self.config.working_memory.use_llm_summary:
            self.working_memory.set_summarize_fn(self._summarize_messages)

        # 长期记忆 (Titans 神经记忆)
        self.long_term_memory = LongTermMemory(
            config=self.config.long_term_memory,
            device=self.device
        )

        # 持久记忆
        self.persistent_memory = PersistentMemory(
            config=self.config.persistent_memory,
            device=self.device,
            embedding_dim=hidden_size
        )

        # 外部记忆 (RAG)
        self.external_memory = ExternalMemory(
            storage_dir=self.config.external_memory.storage_dir,
            chunk_size=self.config.external_memory.chunk_size,
            chunk_overlap=self.config.external_memory.chunk_overlap,
            max_chunks=self.config.external_memory.max_chunks,
            device=self.device,
        )

        # 记忆路由器
        self.memory_router = MemoryRouter(
            enable_llm_routing=self.config.memory_router.enable_llm_routing
        )
        self.memory_router.set_has_external_data(
            self.external_memory.get_stats()["total_chunks"] > 0
        )

        logger.info(f"✓ 四层记忆 + 路由器初始化完成")
        logger.info(f"  工作记忆: {self.working_memory}")
        logger.info(f"  长期记忆: {self.long_term_memory}")
        logger.info(f"  持久记忆: {self.persistent_memory}")
        logger.info(f"  外部记忆: {self.external_memory}")
        logger.info(f"  记忆路由: LLM={self.config.memory_router.enable_llm_routing}")

    # ══════════════════════════════════════════════════════
    # Ollama HTTP 辅助方法
    # ══════════════════════════════════════════════════════

    def _ollama_chat(self, messages: List[dict], **overrides) -> str:
        """通过 Ollama /api/chat 生成回复"""
        cfg = self.config.ollama
        body = {
            "model": cfg.chat_model,
            "messages": messages,
            "stream": False,
            "options": {
                "num_predict": overrides.get("num_predict", cfg.num_predict),
                "temperature": overrides.get("temperature", cfg.temperature),
                "top_p": overrides.get("top_p", cfg.top_p),
                "top_k": overrides.get("top_k", cfg.top_k),
                "repeat_penalty": overrides.get("repeat_penalty", cfg.repeat_penalty),
            },
        }
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            f"{cfg.base_url}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=cfg.timeout) as resp:
            result = json.loads(resp.read())
        return result["message"]["content"].strip()

    def _ollama_embedding(self, text: str) -> List[float]:
        """通过 Ollama /api/embeddings 获取文本嵌入向量"""
        cfg = self.config.ollama
        body = {"model": cfg.embedding_model, "prompt": text}
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            f"{cfg.base_url}/api/embeddings",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=cfg.timeout) as resp:
            result = json.loads(resp.read())
        return result["embedding"]

    # ══════════════════════════════════════════════════════
    # 统一接口: 嵌入 / 生成 / 摘要 / 惊奇度 / 分类
    # ══════════════════════════════════════════════════════

    def _get_embedding(self, text: str) -> torch.Tensor:
        """获取文本嵌入向量 (带 LRU 缓存，支持 Ollama / transformers 后端)"""
        cached = self._embedding_cache.get(text)
        if cached is not None:
            return cached.to(self.device)

        if self._backend == "ollama":
            vec = self._ollama_embedding(text)
            embedding = torch.tensor([vec], dtype=torch.float32)
        else:
            embedding = self._get_embedding_transformers(text)

        self._embedding_cache.put(text, embedding)
        return embedding.to(self.device)

    @torch.no_grad()
    def _get_embedding_transformers(self, text: str) -> torch.Tensor:
        """
        transformers 后端: 使用 LLM 隐藏层获取嵌入

        短文本: 取最后一层的最后一个 token 向量 (causal LM 特征)
        长文本: 分段后各段 mean-pool，再对所有段取均值
        分段重叠: chunk_size / 10，避免分段边界信息丢失
        """
        max_len = self.config.model.embedding_max_length
        chunk_size = max_len
        overlap = max_len // 10

        full_ids = self.tokenizer.encode(text, add_special_tokens=False)

        if len(full_ids) <= max_len:
            inputs = self.tokenizer(
                text, return_tensors="pt", truncation=True, max_length=max_len,
            ).to(self.device)
            outputs = self.model(**inputs, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]
            embedding = last_hidden[:, -1, :].detach().float()
        else:
            embeddings = []
            start = 0
            while start < len(full_ids):
                end = min(start + chunk_size, len(full_ids))
                chunk_ids = full_ids[start:end]
                input_ids = torch.tensor([chunk_ids], device=self.device)
                attn_mask = torch.ones_like(input_ids)
                outputs = self.model(
                    input_ids=input_ids, attention_mask=attn_mask,
                    output_hidden_states=True,
                )
                last_hidden = outputs.hidden_states[-1]
                chunk_emb = last_hidden.mean(dim=1).detach().float()
                embeddings.append(chunk_emb)
                if end >= len(full_ids):
                    break
                start += chunk_size - overlap
            embedding = torch.stack(embeddings, dim=0).mean(dim=0)
            logger.debug(
                f"长文本分段嵌入: {len(full_ids)} tokens → "
                f"{len(embeddings)} 段 (chunk={chunk_size})"
            )
        return embedding

    def _compute_surprise_from_loss(
        self, input_text: str, generated_text: str
    ) -> float:
        """
        惊奇度计算

        Ollama 后端: 基于语义相似度的启发式方法
        transformers 后端: 基于 loss 的精确计算
        """
        if self._backend == "ollama":
            return self._compute_surprise_heuristic(input_text, generated_text)
        else:
            return self._compute_surprise_transformers(input_text, generated_text)

    def _compute_surprise_heuristic(
        self, input_text: str, generated_text: str,
        emb_in: torch.Tensor = None, emb_out: torch.Tensor = None,
    ) -> float:
        """
        Ollama 后端启发式惊奇度: 输入-输出嵌入相似度越低 → 越惊奇

        计算公式:
            sim = cosine_similarity(emb_in, emb_out)  ∈ [-1, 1]
            surprise = clamp(1 - (sim + 1)/2 + 0.2, 0, 1)

        +0.2 偏移量: cos_sim 通常在 0.6~0.9 之间，不加偏移会导致
        惊奇度过低（< 0.2），不足以触发 surprise_gate 写入。
        0.5 回退值: 计算异常时使用中等惊奇度，避免完全丢失写入。
        """
        try:
            if emb_in is None:
                emb_in = self._get_embedding(input_text)
            if emb_out is None:
                emb_out = self._get_embedding(generated_text)
            sim = F.cosine_similarity(emb_in, emb_out, dim=-1).item()
            surprise = max(0.0, min(1.0, 1.0 - (sim + 1.0) / 2.0 + 0.2))
            logger.debug(f"惊奇度(启发式): sim={sim:.3f}, surprise={surprise:.3f}")
            return surprise
        except Exception as e:
            logger.warning(f"惊奇度计算失败: {e}")
            return 0.5

    @torch.no_grad()
    def _compute_surprise_transformers(
        self, input_text: str, generated_text: str
    ) -> float:
        """
        transformers 后端: 基于 cross-entropy loss 的惊奇度

        计算公式:
            surprise = sigmoid(loss - 2.5)

        2.5 是 Qwen2.5-7B 在中文对话中的典型 loss 值，
        作为 sigmoid 中心点使惊奇度在 0.5 附近分布。
        """
        try:
            combined = f"{input_text}\n{generated_text}"
            inputs = self.tokenizer(
                combined, return_tensors="pt", truncation=True,
                max_length=self.config.model.embedding_max_length
            ).to(self.device)
            outputs = self.model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss.item()
            surprise = 1.0 / (1.0 + math.exp(-(loss - 2.5)))
            logger.debug(f"惊奇度计算: loss={loss:.3f}, surprise={surprise:.3f}")
            return surprise
        except Exception as e:
            logger.warning(f"惊奇度计算失败: {e}")
            return 0.5

    def _generate_response(self, messages: List[dict]) -> str:
        """使用 LLM 生成回复 (支持两种后端)"""
        if self._backend == "ollama":
            overrides = {}
            if self._stress_mode:
                overrides["num_predict"] = 128
            return self._ollama_chat(messages, **overrides)
        else:
            return self._generate_response_transformers(messages)

    @torch.no_grad()
    def _generate_response_transformers(self, messages: List[dict]) -> str:
        """transformers 后端: 使用本地模型生成回复"""
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.config.model.max_new_tokens,
            temperature=self.config.model.temperature,
            top_p=self.config.model.top_p,
            top_k=self.config.model.top_k,
            repetition_penalty=self.config.model.repetition_penalty,
            do_sample=self.config.model.do_sample,
            pad_token_id=self.tokenizer.pad_token_id
        )
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def _summarize_messages(self, raw_text: str) -> str:
        """使用 LLM 生成对话摘要 (支持两种后端)"""
        max_input_chars = 12000
        truncated = raw_text[:max_input_chars]
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个对话摘要助手。请用简洁的中文总结以下对话内容，"
                    "保留所有关键信息（用户身份、偏好、重要事实、待办事项、"
                    "技术讨论要点、核心观点），去除寒暄和重复。"
                    "输出纯摘要文本，不要加标题或额外格式。"
                ),
            },
            {
                "role": "user",
                "content": f"请总结以下对话:\n\n{truncated}",
            },
        ]

        if self._backend == "ollama":
            return self._ollama_chat(
                messages, num_predict=500, temperature=0.3
            )
        else:
            return self._summarize_transformers(messages)

    @torch.no_grad()
    def _summarize_transformers(self, messages: List[dict]) -> str:
        """transformers 后端摘要"""
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        outputs = self.model.generate(
            **inputs, max_new_tokens=500, temperature=0.3,
            top_p=0.9, do_sample=True, repetition_penalty=1.1,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def _compute_dynamic_budget(self) -> int:
        """
        根据当前对话上下文动态计算记忆注入预算

        策略: 模型原生窗口 × 利用率 - 已占用空间 = 可用预算
        已占用空间 = 系统提示 + 对话消息 + 摘要 + 生成空间
        """
        if not self.config.dynamic_budget:
            return self.config.memory_injection_budget

        model_window = self.config.model.model_max_context  # 128K
        utilization = self.config.budget_utilization  # 40%
        usable = int(model_window * utilization)  # 可用总预算

        # 估算已占用空间
        system_tokens = estimate_tokens(
            self.config.system_prompt
        ) if self.config.system_prompt else 0

        conv_tokens = sum(
            estimate_tokens(m.content) for m in self.working_memory.messages
        )

        summary_tokens = estimate_tokens(
            self.working_memory._summary_buffer
        ) if self.working_memory._summary_buffer else 0

        # 归档摘要
        archival_tokens = estimate_tokens(
            self.working_memory._archival_buffer
        ) if self.working_memory._archival_buffer else 0

        gen_reserve = self.config.model.max_new_tokens  # 生成预留

        occupied = system_tokens + conv_tokens + summary_tokens + archival_tokens + gen_reserve
        available = max(1024, usable - occupied)  # 至少 1024 tokens

        # 不超过静态上限
        budget = min(available, self.config.memory_injection_budget)

        logger.debug(
            f"动态预算: 可用={usable}, 已占={occupied} "
            f"(sys={system_tokens} conv={conv_tokens} sum={summary_tokens} "
            f"arch={archival_tokens} gen={gen_reserve}), "
            f"预算={budget}"
        )
        return budget

    def _retrieve_memories(self, query: str) -> str:
        """
        智能记忆检索: 路由器分析意图 → 选择性检索 → token 预算裁剪

        检索策略升级:
        - 按路由器给出的记忆源优先级排序
        - 设有总 token 预算 (memory_injection_budget)，
          优先填充高优先级源，剩余预算分给低优先级源
        - 单源 top-k 取 config 默认值，不再硬编码

        Args:
            query: 用户查询

        Returns:
            格式化的记忆上下文（不超过 token 预算）
        """
        # ---------- 路由决策 ----------
        decision = self.memory_router.route(
            query,
            llm_classify_fn=None if self._stress_mode else self._classify_query,
        )
        selected = set(decision.selected_memories)
        logger.info(
            f"记忆路由: type={decision.query_type}, "
            f"sources={[m.value for m in decision.selected_memories]}, "
            f"method={decision.method}"
        )

        query_emb = self._get_embedding(query)
        budget = self._compute_dynamic_budget()
        used_tokens = 0

        # 自适应 top-k: 预算越大，检索越多
        # 按每条记忆 ~100 tokens 估算，预算 / 100 = 合理 top-k
        adaptive_ltm_k = max(
            self.config.long_term_memory.retrieval_top_k,
            min(30, budget // 300)
        )
        adaptive_rag_k = max(
            self.config.external_memory.retrieval_top_k,
            min(30, budget // 300)
        )

        # 按路由优先级收集各源结果（列表保序 = 优先级从高到低）
        raw_parts: List[Tuple[str, str]] = []  # (标签, 文本)

        # ---------- 按路由检索 ----------
        # 1. 长期记忆
        if MemoryType.LONG_TERM in selected:
            ltm_results = self.long_term_memory.retrieve(
                query_emb, top_k=adaptive_ltm_k
            )
            if ltm_results:
                ltm_texts = [
                    f"(相关度:{s:.2f}) {e.content}"
                    for e, s in ltm_results if s > 0.3
                ]
                if ltm_texts:
                    raw_parts.append(("【长期记忆】", "\n".join(ltm_texts)))

        # 2. 持久记忆
        if MemoryType.PERSISTENT in selected:
            pm_results = self.persistent_memory.retrieve_by_embedding(query_emb)
            persistent_texts = []
            if pm_results:
                persistent_texts = [
                    f"(相关度:{s:.2f}) [{e.category}] {e.content}"
                    for e, s in pm_results if s > 0.3
                ]
            persistent_ctx = self.persistent_memory.get_persistent_context()
            combined = "\n".join(persistent_texts)
            if persistent_ctx:
                combined = (combined + "\n" + persistent_ctx) if combined else persistent_ctx
            if combined.strip():
                raw_parts.append(("【持久记忆】", combined))

        # 3. 外部记忆 (RAG)
        if MemoryType.EXTERNAL in selected:
            rag_results = self.external_memory.retrieve(
                query_emb,
                top_k=adaptive_rag_k,
                score_threshold=self.config.external_memory.score_threshold,
            )
            if rag_results:
                rag_texts = [
                    f"(相关度:{s:.2f}) [{c.source}] {c.content}"
                    for c, s in rag_results
                ]
                raw_parts.append(("【外部知识库(RAG)】", "\n".join(rag_texts)))

        # ---------- Token 预算裁剪 ----------
        memory_parts: List[str] = []
        for label, text in raw_parts:
            part_text = f"{label}\n{text}"
            part_tokens = estimate_tokens(part_text)
            if used_tokens + part_tokens <= budget:
                memory_parts.append(part_text)
                used_tokens += part_tokens
            else:
                # 尝试裁剪到剩余预算
                remaining = budget - used_tokens
                if remaining > 50:  # 至少 50 token 才值得保留
                    # 按行裁剪，保留高相关度的前几行
                    lines = text.split("\n")
                    kept_lines = []
                    line_tokens = estimate_tokens(label) + 2
                    for line in lines:
                        lt = estimate_tokens(line) + 1
                        if line_tokens + lt <= remaining:
                            kept_lines.append(line)
                            line_tokens += lt
                        else:
                            break
                    if kept_lines:
                        memory_parts.append(f"{label}\n" + "\n".join(kept_lines))
                        used_tokens += line_tokens
                break  # 预算耗尽，不再处理后续源

        result = "\n\n".join(memory_parts) if memory_parts else ""
        if result:
            logger.info(f"记忆注入: {len(memory_parts)} 个源, ~{used_tokens} tokens (预算 {budget})")
        return result

    def _classify_query(self, query: str) -> str:
        """
        使用 LLM 对查询进行意图分类 (轻量级推理)

        仅在关键词路由未命中时调用，num_predict=10 以最小化延迟。
        返回值为 QUERY_TYPE_MEMORY_MAP 的 key 之一。
        """
        messages = MemoryRouter.build_classify_prompt(query)

        if self._backend == "ollama":
            result = self._ollama_chat(
                messages, num_predict=10, temperature=0.1
            )
            return result.strip().lower()
        else:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, max_new_tokens=10, temperature=0.1,
                    do_sample=False, pad_token_id=self.tokenizer.pad_token_id,
                )
            new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            result = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            return result.strip().lower()

    # ── 外部记忆操作接口 ──────────────────────────────

    def _sync_router_external_flag(self):
        """同步路由器的外部数据标志"""
        self.memory_router.set_has_external_data(
            self.external_memory.get_stats()["total_chunks"] > 0
        )

    def load_document(self, text: str, source: str) -> int:
        """加载文本到外部记忆(RAG)"""
        count = self.external_memory.add_document(
            text, source=source, embed_fn=self._get_embedding
        )
        self._sync_router_external_flag()
        return count

    def load_file(self, file_path: str) -> int:
        """加载文件到外部记忆(RAG)"""
        count = self.external_memory.add_file(
            file_path, embed_fn=self._get_embedding
        )
        self._sync_router_external_flag()
        return count

    def load_directory(self, dir_path: str, extensions: Optional[List[str]] = None) -> int:
        """加载目录下所有文档到外部记忆(RAG)"""
        count = self.external_memory.add_directory(
            dir_path, embed_fn=self._get_embedding, extensions=extensions
        )
        self._sync_router_external_flag()
        return count

    def _process_memory_after_response(
        self, user_input: str, response: str
    ):
        """
        回复生成后的记忆处理 (Titans 的核心流程)

        1. 计算惊奇度
        2. 根据惊奇度决定是否写入长期记忆
        3. 周期性巩固到持久记忆

        优化: Ollama后端并行计算 input/output embedding,
              复用 mean(emb_in, emb_out) 作为 combined embedding,
              减少 HTTP 调用 4→2 次。
        """
        combined_text = f"用户: {user_input}\n助手: {response}"

        if self._backend == "ollama":
            # 并行获取 input + output 嵌入 (2次HTTP → 并发)
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_in = pool.submit(self._get_embedding, user_input)
                fut_out = pool.submit(self._get_embedding, response)
                emb_in = fut_in.result()
                emb_out = fut_out.result()
            # 惊奇度直接使用已有嵌入
            surprise = self._compute_surprise_heuristic(
                user_input, response, emb_in=emb_in, emb_out=emb_out
            )
            # 复用: combined ≈ mean(in, out), 免去第3次 HTTP
            embedding = ((emb_in + emb_out) / 2.0)
        else:
            surprise = self._compute_surprise_from_loss(user_input, response)
            embedding = self._get_embedding(combined_text)

        # 3. 尝试写入长期记忆（由惊奇度门控）
        self.long_term_memory.write(
            content=combined_text,
            embedding=embedding.squeeze(0),
            surprise_score=surprise,
            metadata={
                "turn": self.turn_count,
                "user_input": user_input[:100],
            }
        )

        # 4. 分析是否有需要持久化的信息
        self._try_persist_important_info(user_input, response, embedding, surprise)

        # 5. 周期性巩固
        if self.turn_count % self.config.persistent_memory.consolidation_interval == 0:
            self._consolidate_memories()

    def _try_persist_important_info(
        self,
        user_input: str,
        response: str,
        embedding: torch.Tensor,
        surprise: float
    ):
        """
        分析对话，尝试提取和持久化重要信息

        检测规则:
        - 用户偏好（"我喜欢..."、"我不喜欢..."）
        - 关键事实（"我叫..."、"我住在..."）
        - 重要指令（"请记住..."、"以后..."）
        """
        # 使用模块级触发词常量（避免每次调用重建列表）

        category = None
        for trigger in _PREFERENCE_TRIGGERS:
            if trigger in user_input:
                category = "preference"
                break
        if category is None:
            for trigger in _FACT_TRIGGERS:
                if trigger in user_input:
                    category = "fact"
                    break
        if category is None:
            for trigger in _INSTRUCTION_TRIGGERS:
                if trigger in user_input:
                    category = "instruction"
                    break

        # 如果惊奇度很高且包含触发词，持久化
        if category and surprise >= self.config.persistent_memory.importance_threshold * 0.5:
            self.persistent_memory.add(
                content=user_input,
                category=category,
                importance=max(surprise, 0.7),
                embedding=embedding.squeeze(0),
                source="conversation",
                metadata={"turn": self.turn_count}
            )
            logger.info(f"自动持久化: category={category}, content={user_input[:50]}...")

        # 非常高的惊奇度也持久化
        elif surprise >= self.config.persistent_memory.importance_threshold:
            self.persistent_memory.add(
                content=f"用户: {user_input}",
                category="general",
                importance=surprise,
                embedding=embedding.squeeze(0),
                source="conversation",
                metadata={"turn": self.turn_count}
            )

    def _consolidate_memories(self):
        """
        记忆巩固: 将长期记忆中的重要条目推送到持久记忆

        模拟人类睡眠中的记忆巩固过程。
        """
        logger.info("开始记忆巩固...")

        ltm_stats = self.long_term_memory.get_stats()
        if ltm_stats["num_entries"] == 0:
            return

        # 找到长期记忆中重要性最高的条目
        important_entries = [
            e for e in self.long_term_memory.entries
            if e.importance >= self.config.persistent_memory.importance_threshold
            and e.access_count >= 2  # 至少被检索过2次
        ]

        consolidated = 0
        for entry in important_entries:
            if entry.embedding is not None:
                self.persistent_memory.add(
                    content=entry.content,
                    category="general",
                    importance=entry.importance,
                    embedding=entry.embedding.to(self.device),
                    source="consolidation",
                    metadata={"original_surprise": entry.surprise_score}
                )
                consolidated += 1

        if consolidated > 0:
            logger.info(f"记忆巩固完成: {consolidated} 条记忆从长期→持久")

    def chat(self, user_input: str) -> str:
        """
        主对话接口

        完整的记忆管理流程:
        1. 接收用户输入
        2. 检索相关记忆
        3. 构建带记忆上下文的 prompt
        4. LLM 生成回复
        5. 后处理记忆（惊奇度评估、写入、巩固）

        Args:
            user_input: 用户输入文本

        Returns:
            助手回复
        """
        self.turn_count += 1
        start_time = time.time()

        logger.info(f"\n{'='*50}")
        logger.info(f"轮次 {self.turn_count}: {user_input[:80]}...")
        logger.info(f"{'='*50}")

        try:
            # 1. 添加用户消息到工作记忆
            overflow = self.working_memory.add_message("user", user_input)

            # 如果有溢出的消息，写入长期记忆 (中等惊奇度 0.4)
            # 说明: 溢出消息已离开工作记忆窗口，给予默认中等重要性
            if overflow:
                for msg in overflow:
                    emb = self._get_embedding(msg.content)
                    self.long_term_memory.write(
                        content=f"{msg.role}: {msg.content}",
                        embedding=emb.squeeze(0),
                        surprise_score=0.4,  # 溢出消息给中等惊奇度
                        metadata={"source": "working_memory_overflow"}
                    )

            # 2. 检索相关记忆
            memory_context = self._retrieve_memories(user_input)

            # 3. 构建上下文
            context_messages = self.working_memory.get_context_messages(
                memory_context=memory_context
            )

            # 4. 生成回复
            response = self._generate_response(context_messages)

            # 5. 将回复添加到工作记忆
            self.working_memory.add_message("assistant", response)

            # 6. 后处理记忆
            self._process_memory_after_response(user_input, response)

            elapsed = time.time() - start_time
            logger.info(f"回复生成完成 ({elapsed:.2f}s)")

            return response

        except Exception as e:
            logger.error(f"对话处理异常 (turn={self.turn_count}): {e}", exc_info=True)
            # 确保工作记忆状态一致（如果已添加 user 但未添加 assistant）
            return f"抱歉，处理过程中出现错误: {e}"

    def get_status(self) -> Dict[str, Any]:
        """获取智能体全量状态，供 API 和快照采集使用"""
        if self._backend == "ollama":
            model_name = self.config.ollama.chat_model
        else:
            model_name = self.config.model.model_name
        return {
            "turn_count": self.turn_count,
            "device": str(self.device),
            "backend": self._backend,
            "model": model_name,
            "embedding_cache": self._embedding_cache.get_stats(),
            "working_memory": self.working_memory.get_stats(),
            "long_term_memory": self.long_term_memory.get_stats(),
            "persistent_memory": self.persistent_memory.get_stats(),
            "external_memory": self.external_memory.get_stats(),
            "memory_router": self.memory_router.get_route_stats(),
        }

    def print_status(self):
        """打印状态信息"""
        status = self.get_status()
        print("\n" + "=" * 60)
        print("📊 智能体状态")
        print("=" * 60)
        print(f"  轮次: {status['turn_count']}")
        print(f"  设备: {status['device']}")
        print(f"  模型: {status['model']}")
        print(f"\n  📋 工作记忆:")
        for k, v in status['working_memory'].items():
            print(f"    {k}: {v}")
        print(f"\n  🧠 长期记忆:")
        for k, v in status['long_term_memory'].items():
            print(f"    {k}: {v}")
        print(f"\n  💾 持久记忆:")
        for k, v in status['persistent_memory'].items():
            print(f"    {k}: {v}")
        print(f"\n  📚 外部记忆(RAG):")
        for k, v in status['external_memory'].items():
            print(f"    {k}: {v}")
        print(f"\n  🚦 记忆路由:")
        for k, v in status['memory_router'].items():
            print(f"    {k}: {v}")
        print(f"\n  ⚡ 嵌入缓存:")
        for k, v in status['embedding_cache'].items():
            print(f"    {k}: {v}")
        print("=" * 60 + "\n")

    def save_all(self):
        """保存所有记忆状态"""
        self.persistent_memory.flush()
        self.external_memory._save_index()
        logger.info("所有记忆已保存")

    def clear_all(self):
        """清空所有记忆"""
        self.working_memory.clear()
        self.long_term_memory.clear()
        self.persistent_memory.clear()
        self.external_memory.clear()
        self._embedding_cache.clear()
        self.memory_router.set_has_external_data(False)
        self.turn_count = 0
        logger.info("所有记忆已清空")
