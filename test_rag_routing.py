"""
四层记忆 + 智能路由 集成测试
==============================
测试:
1. 外部记忆(RAG): 文档加载、分块、检索
2. 记忆路由器: 关键词路由、自动选择记忆源
3. 协同工作: 路由器根据任务选择不同记忆组合
"""

import sys
import os
import time
import logging

from config import AgentConfig
from agent import MemoryAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("test")

# ── 测试文档 ──────────────────────────────────────────────

TITANS_DOC = """
Titans: Learning to Memorize at Test Time
==========================================
Google Research, 2025

Abstract:
Titans propose a new architecture with three memory modules
that work together to process long sequences efficiently.

1. Core Module (Short-term / Attention):
   - Standard attention mechanism for precise, short-range dependencies.
   - Context window is limited (e.g., 4096 tokens).

2. Long-term Neural Memory Module:
   - A neural network that learns to memorize and forget at test time.
   - Uses surprise-driven gating: information with high prediction loss
     (i.e., "surprising") is written more strongly into memory.
   - Memory update rule:
     M(t+1) = M(t) - α * forget_gate * M(t) + η * surprise_gate * k * v^T
   - Supports momentum-based updates for stability.

3. Persistent Memory Module:
   - A set of learnable parameters that encode task-specific priors.
   - These are input-independent and shared across all inputs.
   - Similar to prompt tuning / prefix parameters.

MAC Architecture (Memory as a Context):
   Combines the three modules by treating long-term and persistent memory
   outputs as additional context tokens for the core attention module.

Key Results:
   - Achieves state-of-the-art on language modeling with 2M+ context.
   - Outperforms Transformers, Mamba, and DeltaNet on needle-in-haystack.
   - Neural memory module can be plugged into existing architectures.
"""

PYTORCH_DOC = """
PyTorch Distributed Training Guide
====================================

DataParallel (DP):
   - Single machine, multiple GPUs.
   - Simple API: model = nn.DataParallel(model)
   - Bottleneck at gather step on master GPU.

DistributedDataParallel (DDP):
   - Multi-machine, multi-GPU.
   - Each process has its own model replica.
   - Uses NCCL backend for gradient all-reduce.
   - Command: torchrun --nproc_per_node=4 train.py

FSDP (Fully Sharded Data Parallel):
   - Shards model parameters, gradients, and optimizer states.
   - Reduces memory footprint compared to DDP.
   - Best for training very large models (7B+ params).
   - API: model = FSDP(model, sharding_strategy=ShardingStrategy.FULL_SHARD)

Key Tips:
   - Always use DDP over DP for performance.
   - Use gradient checkpointing for memory savings.
   - Mixed precision (AMP) with bfloat16 for speed.
   - Pin memory in DataLoader for faster GPU transfer.
"""


def separator(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def phase_header(phase: int, total: int, desc: str):
    print(f"\n{'─'*60}")
    print(f"  阶段 {phase}/{total}: {desc}")
    print(f"{'─'*60}")


def chat_and_show(agent: MemoryAgent, msg: str, label: str = "") -> str:
    tag = f" [{label}]" if label else ""
    print(f"\n👤 用户{tag}: {msg}")
    t0 = time.time()
    resp = agent.chat(msg)
    dt = time.time() - t0
    print(f"🤖 助手 ({dt:.1f}s): {resp}")
    return resp


def show_route_stats(agent):
    rs = agent.memory_router.get_route_stats()
    print(f"\n🚦 路由统计: {rs}")


def main():
    separator("四层记忆 + 智能路由 集成测试")

    config = AgentConfig()
    config.working_memory.max_turns = 12
    config.persistent_memory.consolidation_interval = 5
    config.log_level = "WARNING"

    print("加载模型中...")
    agent = MemoryAgent(config)

    total_phases = 5
    results = {}

    # ═══════════════════════════════════════════════════════
    # 阶段1: 加载文档到 RAG
    # ═══════════════════════════════════════════════════════
    phase_header(1, total_phases, "加载文档到外部记忆(RAG)")

    n1 = agent.load_document(TITANS_DOC, source="titans_paper.txt")
    n2 = agent.load_document(PYTORCH_DOC, source="pytorch_guide.txt")
    print(f"  Titans 论文: {n1} chunks")
    print(f"  PyTorch 指南: {n2} chunks")

    rag_stats = agent.external_memory.get_stats()
    results["phase1_rag_load"] = rag_stats["total_chunks"] > 0
    print(f"  RAG 总计: {rag_stats['total_chunks']} chunks, {rag_stats['num_sources']} sources")
    print(f"  ✅ RAG 加载: {'通过' if results['phase1_rag_load'] else '❌ 失败'}")

    # ═══════════════════════════════════════════════════════
    # 阶段2: 建立个人信息 (应路由到 persistent)
    # ═══════════════════════════════════════════════════════
    phase_header(2, total_phases, "建立个人信息 → 测试路由到持久记忆")

    chat_and_show(agent, "你好，我叫李明，我是一名机器学习研究员。", "身份")
    chat_and_show(agent, "我喜欢用PyTorch和Jax，不太习惯TensorFlow。", "偏好")
    chat_and_show(agent, "请记住，回复要简洁。", "指令")

    show_route_stats(agent)
    rs = agent.memory_router.get_route_stats()
    results["phase2_personal_route"] = rs.get("by_query_type", {}).get("personal", 0) > 0
    print(f"  ✅ 个人信息路由: {'通过' if results['phase2_personal_route'] else '❌ 失败'}")

    # ═══════════════════════════════════════════════════════
    # 阶段3: 技术问题 → 应路由到 external (RAG)
    # ═══════════════════════════════════════════════════════
    phase_header(3, total_phases, "技术问题 → 测试路由到外部记忆(RAG)")

    r1 = chat_and_show(agent, "解释一下 Titans 论文中的 MAC 架构是什么？", "知识-Titans")
    results["phase3_titans_rag"] = any(
        kw in r1 for kw in ["MAC", "Memory", "Context", "memory", "context", "记忆"]
    )
    print(f"  ✅ Titans RAG 检索: {'通过' if results['phase3_titans_rag'] else '❌ 失败'}")

    r2 = chat_and_show(agent, "PyTorch 中 FSDP 和 DDP 有什么区别？", "知识-PyTorch")
    results["phase3_pytorch_rag"] = any(
        kw in r2 for kw in ["FSDP", "DDP", "shard", "Shard", "分片", "梯度"]
    )
    print(f"  ✅ PyTorch RAG 检索: {'通过' if results['phase3_pytorch_rag'] else '❌ 失败'}")

    show_route_stats(agent)

    # ═══════════════════════════════════════════════════════
    # 阶段4: 回忆测试 → 应路由到 persistent + longterm
    # ═══════════════════════════════════════════════════════
    phase_header(4, total_phases, "回忆个人信息 → 路由到持久+长期记忆")

    r3 = chat_and_show(agent, "还记得我叫什么吗？我是做什么的？", "回忆")
    results["phase4_recall_name"] = "李明" in r3
    results["phase4_recall_job"] = any(kw in r3 for kw in ["机器学习", "研究员", "ML"])
    print(f"  ✅ 姓名回忆: {'通过' if results['phase4_recall_name'] else '❌ 失败'}")
    print(f"  ✅ 职业回忆: {'通过' if results['phase4_recall_job'] else '❌ 失败'}")

    r4 = chat_and_show(agent, "我之前说过喜欢用什么框架？", "回忆偏好")
    results["phase4_recall_pref"] = any(
        kw in r4 for kw in ["PyTorch", "Jax", "JAX", "pytorch", "jax"]
    )
    print(f"  ✅ 偏好回忆: {'通过' if results['phase4_recall_pref'] else '❌ 失败'}")

    show_route_stats(agent)

    # ═══════════════════════════════════════════════════════
    # 阶段5: 混合查询 + 路由统计
    # ═══════════════════════════════════════════════════════
    phase_header(5, total_phases, "混合查询 + 最终验证")

    # 闲聊 → casual
    chat_and_show(agent, "谢谢你！", "闲聊")

    # 文档详情查询 → external
    chat_and_show(agent, "论文中的 surprise gate 公式是什么？", "文档查询")

    agent.print_status()
    show_route_stats(agent)

    # 验证路由多样性
    rs_final = agent.memory_router.get_route_stats()
    route_types = set(rs_final.get("by_query_type", {}).keys())
    results["phase5_route_diversity"] = len(route_types) >= 3
    print(f"  路由类型覆盖: {route_types}")
    print(f"  ✅ 路由多样性 (≥3种): {'通过' if results['phase5_route_diversity'] else '❌ 失败'}")

    # 验证 external 被使用
    mem_used = rs_final.get("by_memory_used", {})
    results["phase5_external_used"] = mem_used.get("external", 0) > 0
    print(f"  ✅ 外部记忆被路由使用: {'通过' if results['phase5_external_used'] else '❌ 失败'}")

    # ═══════════════════════════════════════════════════════
    # 总结
    # ═══════════════════════════════════════════════════════
    separator("测试结果总结")

    all_tests = {
        "RAG 文档加载": results.get("phase1_rag_load", False),
        "个人信息路由": results.get("phase2_personal_route", False),
        "Titans RAG 检索": results.get("phase3_titans_rag", False),
        "PyTorch RAG 检索": results.get("phase3_pytorch_rag", False),
        "姓名回忆 (路由)": results.get("phase4_recall_name", False),
        "职业回忆 (路由)": results.get("phase4_recall_job", False),
        "偏好回忆 (路由)": results.get("phase4_recall_pref", False),
        "路由多样性 (≥3种)": results.get("phase5_route_diversity", False),
        "外部记忆被使用": results.get("phase5_external_used", False),
    }

    passed = 0
    for name, ok in all_tests.items():
        status = "✅ 通过" if ok else "❌ 失败"
        print(f"  {status}  {name}")
        if ok:
            passed += 1

    total = len(all_tests)
    print(f"\n  总计: {passed}/{total} 通过")
    print(f"  总对话轮数: {agent.turn_count}")

    if passed == total:
        print("\n🎉 所有测试通过！四层记忆 + 智能路由运作正常。")
    elif passed >= total * 0.7:
        print("\n⚠️  大部分测试通过，部分功能可能需要调优。")
    else:
        print("\n❌ 多项测试失败，需要检查。")

    return passed >= total * 0.7


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
