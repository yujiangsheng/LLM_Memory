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

import logging
import math
import time
import torch
import torch.nn.functional as F
from typing import Optional, List, Dict, Any, Tuple

from transformers import AutoModelForCausalLM, AutoTokenizer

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
_PREFERENCE_TRIGGERS = (
    "我喜欢", "我不喜欢", "我偏好", "我讨厌", "我更喜欢",
    "我习惯", "对我来说", "我觉得", "我认为",
)
_FACT_TRIGGERS = (
    "我叫", "我是", "我住在", "我的工作", "我在",
    "我今年", "我的名字", "我来自",
)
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

        # 2. 加载 LLM
        self._load_model()

        # 3. 初始化四层记忆 + 路由器
        self._init_memories()

        # 4. 嵌入向量缓存 (LRU，避免重复前向传播)
        self._embedding_cache = EmbeddingCache(
            max_size=self.config.embedding_cache_size
        )

        # 5. 设置系统提示词
        self.working_memory.set_system_prompt(self.config.system_prompt)

        logger.info("✓ 记忆管理智能体初始化完成")

    def _load_model(self):
        """加载 Qwen2.5-7B-Instruct 模型和分词器"""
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
        hidden_size = self.model.config.hidden_size
        logger.info(f"模型 hidden_size: {hidden_size}")
        # 更新长期记忆配置维度
        self.config.long_term_memory.memory_dim = hidden_size

    def _init_memories(self):
        """初始化四层记忆 + 路由器"""
        hidden_size = self.model.config.hidden_size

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

    @torch.no_grad()
    def _get_embedding(self, text: str) -> torch.Tensor:
        """
        使用 LLM 的隐藏层获取文本嵌入（带 LRU 缓存）

        对超过 embedding_max_length 的长文本采用分段 mean-pooling:
          1. 将 token 序列按 chunk_size 分段（重叠 10%）
          2. 每段取最后一层隐藏状态的 mean-pool
          3. 对所有段的嵌入求均值，得到全局语义表示

        短文本直接取 last-token embedding（与原逻辑一致）。
        """
        # 先查缓存
        cached = self._embedding_cache.get(text)
        if cached is not None:
            return cached.to(self.device)

        max_len = self.config.model.embedding_max_length  # 默认 2048
        chunk_size = max_len
        overlap = max_len // 10  # 10% 重叠

        # tokenize 整段文本（不截断）
        full_ids = self.tokenizer.encode(text, add_special_tokens=False)

        if len(full_ids) <= max_len:
            # ---- 短文本：直接编码 ----
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_len,
            ).to(self.device)
            outputs = self.model(**inputs, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]
            embedding = last_hidden[:, -1, :].detach().float()
        else:
            # ---- 长文本：分段 mean-pool ----
            embeddings = []
            start = 0
            while start < len(full_ids):
                end = min(start + chunk_size, len(full_ids))
                chunk_ids = full_ids[start:end]
                input_ids = torch.tensor([chunk_ids], device=self.device)
                attn_mask = torch.ones_like(input_ids)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    output_hidden_states=True,
                )
                last_hidden = outputs.hidden_states[-1]  # [1, seq, hidden]
                # mean-pool over seq dim
                chunk_emb = last_hidden.mean(dim=1).detach().float()  # [1, hidden]
                embeddings.append(chunk_emb)

                if end >= len(full_ids):
                    break
                start += chunk_size - overlap

            # 多段均值融合
            embedding = torch.stack(embeddings, dim=0).mean(dim=0)  # [1, hidden]
            logger.debug(
                f"长文本分段嵌入: {len(full_ids)} tokens → "
                f"{len(embeddings)} 段 (chunk={chunk_size})"
            )

        # 写入缓存
        self._embedding_cache.put(text, embedding)
        return embedding

    @torch.no_grad()
    def _compute_surprise_from_loss(
        self, input_text: str, generated_text: str
    ) -> float:
        """
        基于 Titans 的惊奇度计算

        核心思想: 使用模型对信息的预测 loss 衡量惊奇度。
        如果模型对某段文本的预测 loss 高，说明这段信息对模型来说是"意外的"/新奇的。

        公式: surprise = sigmoid(loss - baseline)
        """
        try:
            # 拼接上下文和回复
            combined = f"{input_text}\n{generated_text}"
            inputs = self.tokenizer(
                combined,
                return_tensors="pt",
                truncation=True,
                max_length=self.config.model.embedding_max_length
            ).to(self.device)

            outputs = self.model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss.item()

            # 归一化到 [0, 1] 区间
            # 使用 sigmoid 函数，baseline loss 约 2-3
            surprise = 1.0 / (1.0 + math.exp(-(loss - 2.5)))

            logger.debug(f"惊奇度计算: loss={loss:.3f}, surprise={surprise:.3f}")
            return surprise
        except Exception as e:
            logger.warning(f"惊奇度计算失败: {e}")
            return 0.5  # 默认中等惊奇度

    @torch.no_grad()
    def _generate_response(self, messages: List[dict]) -> str:
        """使用 LLM 生成回复"""
        # 使用 Qwen 的 chat template
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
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

        # 只取新生成的 token
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

        return response.strip()

    @torch.no_grad()
    def _summarize_messages(self, raw_text: str) -> str:
        """
        使用 LLM 生成高密度对话摘要

        被注入到 WorkingMemory 作为摘要回调。
        接受最多 12000 字符输入，输出限制 500 tokens。

        Args:
            raw_text: 需要摘要的原始对话文本

        Returns:
            压缩后的摘要文本
        """
        # 按模型能力裁切输入 (留空间给系统提示和生成)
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
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=500,
            temperature=0.3,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.1,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        summary = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return summary.strip()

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
            llm_classify_fn=self._classify_query,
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
        """
        messages = MemoryRouter.build_classify_prompt(query)
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=10,
                temperature=0.1,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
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
        """
        # 1. 计算惊奇度
        surprise = self._compute_surprise_from_loss(user_input, response)

        # 2. 获取嵌入
        combined_text = f"用户: {user_input}\n助手: {response}"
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

            # 如果有溢出的消息，也写入长期记忆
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
        """获取智能体状态"""
        return {
            "turn_count": self.turn_count,
            "device": str(self.device),
            "model": self.config.model.model_name,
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
