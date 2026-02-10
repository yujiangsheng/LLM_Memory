"""
长上下文记忆系统测试 (四层记忆 + 路由)
==========================================
测试目标:
1. 工作记忆: 滑动窗口压缩是否正常工作
2. 长期记忆: 惊奇度门控写入、检索是否正确
3. 持久记忆: 自动检测偏好/事实、跨轮次检索、持久化存储
4. 外部记忆: RAG 文档加载与检索
5. 记忆路由: 自动选择最优记忆源
6. 记忆协同: 长对话后仍能回忆早期信息
"""

import sys
import time
import logging

from config import AgentConfig
from agent import MemoryAgent

# 设置日志 - 关键信息
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("test")


def separator(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def phase_header(phase: int, total: int, desc: str):
    print(f"\n{'─'*60}")
    print(f"  阶段 {phase}/{total}: {desc}")
    print(f"{'─'*60}")


def chat_and_show(agent: MemoryAgent, msg: str, turn_label: str = ""):
    """发送消息并显示回复"""
    label = f" [{turn_label}]" if turn_label else ""
    print(f"\n👤 用户{label}: {msg}")
    t0 = time.time()
    response = agent.chat(msg)
    elapsed = time.time() - t0
    print(f"🤖 助手 ({elapsed:.1f}s): {response}")
    return response


def show_memory_stats(agent: MemoryAgent, label: str = ""):
    """显示记忆状态"""
    stats = agent.get_status()
    wm = stats["working_memory"]
    ltm = stats["long_term_memory"]
    pm = stats["persistent_memory"]
    em = stats["external_memory"]
    ec = stats.get("embedding_cache", {})
    print(f"\n📊 记忆状态 {label}:")
    print(f"  工作记忆: {wm['num_messages']} 条消息, "
          f"~{wm.get('est_tokens', '?')} tokens, "
          f"摘要={'有' if wm['has_summary'] else '无'}")
    print(f"  长期记忆: {ltm['active_slots']}/{ltm['total_slots']} 槽位, "
          f"{ltm['num_entries']} 条目, 平均惊奇度={ltm['avg_surprise']:.3f}")
    print(f"  持久记忆: {pm['total_entries']} 条目, 类别={pm['categories']}")
    print(f"  外部记忆: {em['total_chunks']} chunks, {em['num_sources']} 来源")
    if ec:
        print(f"  嵌入缓存: 大小={ec.get('cache_size',0)}, 命中率={ec.get('hit_rate','N/A')}")


def main():
    separator("Titans 四层记忆系统 - 长上下文压力测试")

    # 配置: 缩小工作记忆窗口以更快触发压缩
    config = AgentConfig()
    config.working_memory.max_turns = 10  # 10条消息就触发压缩（5轮对话）
    config.working_memory.summary_threshold = 8
    config.persistent_memory.consolidation_interval = 5  # 每5轮巩固
    config.log_level = "WARNING"  # 减少日志噪音

    print("配置: 工作记忆窗口=10条消息(~5轮), 巩固间隔=5轮")
    print("加载模型中...")

    agent = MemoryAgent(config)
    show_memory_stats(agent, "(初始)")

    total_phases = 5
    results = {}

    # =========================================================
    # 阶段1: 建立用户身份和偏好 (触发持久记忆)
    # =========================================================
    phase_header(1, total_phases, "建立用户身份和偏好 → 测试持久记忆写入")

    chat_and_show(agent, "你好！我叫张伟，我今年28岁，住在上海浦东。", "身份")
    chat_and_show(agent, "我是一名算法工程师，在一家AI创业公司工作。", "职业")
    chat_and_show(agent, "我喜欢用PyTorch和JAX做研究，不太喜欢TensorFlow。", "偏好")
    chat_and_show(agent, "请记住，我讨厌冗长的解释，回复要简洁精炼。", "指令")

    show_memory_stats(agent, "(阶段1结束)")

    # 检查持久记忆
    pm_ctx = agent.persistent_memory.get_persistent_context()
    results["phase1_persist"] = "preference" in str(agent.persistent_memory.get_stats()["categories"])
    print(f"\n✅ 持久记忆检查: {'通过' if results['phase1_persist'] else '❌ 失败'}")
    if pm_ctx:
        print(f"  持久记忆内容:\n{pm_ctx}")

    # =========================================================
    # 阶段2: 填充工作记忆直到溢出 (测试工作记忆压缩)
    # =========================================================
    phase_header(2, total_phases, "大量对话 → 测试工作记忆压缩和长期记忆写入")

    filler_topics = [
        "解释一下Transformer中Multi-Head Attention的计算复杂度。",
        "对比一下RNN和Transformer在序列建模上的优缺点。",
        "Titans论文提出的神经长期记忆模块，和传统KV-cache有什么本质区别？",
        "Flash Attention是怎么优化注意力计算的？它的IO复杂度是多少？",
        "LoRA微调和全量微调相比，在什么场景下更有优势？",
        "Mixture of Experts架构的路由机制是怎么工作的？",
        "解释一下KV-cache在自回归生成中的作用和内存开销。",
    ]

    for i, topic in enumerate(filler_topics):
        chat_and_show(agent, topic, f"填充-{i+1}")

    show_memory_stats(agent, "(阶段2结束)")

    # 检查工作记忆是否触发了压缩
    wm_stats = agent.working_memory.get_stats()
    results["phase2_compress"] = wm_stats["has_summary"] or wm_stats["num_messages"] <= 10
    print(f"\n✅ 工作记忆压缩检查: {'通过' if results['phase2_compress'] else '❌ 失败'}")
    print(f"  当前消息数: {wm_stats['num_messages']}, 摘要: {'有' if wm_stats['has_summary'] else '无'}")

    # 检查长期记忆是否有写入
    ltm_stats = agent.long_term_memory.get_stats()
    results["phase2_ltm_write"] = ltm_stats["active_slots"] > 0
    print(f"✅ 长期记忆写入检查: {'通过' if results['phase2_ltm_write'] else '❌ 失败'}")
    print(f"  活跃槽位: {ltm_stats['active_slots']}, 条目: {ltm_stats['num_entries']}")

    # =========================================================
    # 阶段3: 测试记忆检索 - 回忆早期信息
    # =========================================================
    phase_header(3, total_phases, "回忆早期信息 → 测试长期记忆和持久记忆检索")

    # 这些问题考验是否还能记得早期信息（已被压缩出工作记忆）
    r1 = chat_and_show(agent, "你还记得我叫什么名字吗？我住在哪里？", "回忆-身份")
    results["phase3_recall_name"] = "张伟" in r1
    print(f"  ✅ 姓名回忆: {'通过 ✓' if results['phase3_recall_name'] else '❌ 失败'}")

    r2 = chat_and_show(agent, "我之前说过我喜欢用什么框架？不喜欢什么？", "回忆-偏好")
    results["phase3_recall_pref"] = "PyTorch" in r2 or "JAX" in r2 or "pytorch" in r2.lower()
    print(f"  ✅ 偏好回忆: {'通过 ✓' if results['phase3_recall_pref'] else '❌ 失败'}")

    r3 = chat_and_show(agent, "我的职业是什么？在哪里工作？", "回忆-职业")
    results["phase3_recall_job"] = "算法" in r3 or "工程师" in r3 or "AI" in r3
    print(f"  ✅ 职业回忆: {'通过 ✓' if results['phase3_recall_job'] else '❌ 失败'}")

    show_memory_stats(agent, "(阶段3结束)")

    # =========================================================
    # 阶段4: 继续更多对话后再次测试 (深度压力测试)
    # =========================================================
    phase_header(4, total_phases, "继续大量对话后再次回忆 → 深度压力测试")

    more_topics = [
        "RLHF训练中PPO算法的关键超参数有哪些？",
        "DPO相比RLHF有什么优势？损失函数是什么形式？",
        "解释一下Mamba模型的选择性状态空间机制。",
        "Ring Attention和Sequence Parallelism有什么区别？",
        "推理加速中，Speculative Decoding的基本原理是什么？",
    ]

    for i, topic in enumerate(more_topics):
        chat_and_show(agent, topic, f"深度-{i+1}")

    # 再次测试回忆
    r4 = chat_and_show(agent, "回顾一下，我的名字、年龄、城市、职业分别是什么？", "深度回忆")
    recall_items = sum([
        "张伟" in r4,
        "28" in r4,
        "上海" in r4 or "浦东" in r4,
        "算法" in r4 or "工程师" in r4 or "AI" in r4,
    ])
    results["phase4_deep_recall"] = recall_items
    print(f"  ✅ 深度回忆: {recall_items}/4 项信息回忆成功")

    show_memory_stats(agent, "(阶段4结束)")

    # =========================================================
    # 阶段5: 加载RAG文档 + 验证路由 + 持久化
    # =========================================================
    phase_header(5, total_phases, "RAG文档加载 + 路由验证 + 持久化存储")

    # 加载测试文档到外部记忆
    test_doc = (
        "Mamba 模型技术细节\n"
        "====================\n"
        "Mamba 是一种基于选择性状态空间模型 (Selective SSM) 的序列模型。\n"
        "它的核心创新在于：\n"
        "1. 选择性机制: 不同于传统SSM的固定参数，Mamba的参数(B, C, delta)\n"
        "   是输入依赖的，能动态选择关注哪些信息。\n"
        "2. 硬件感知算法: 使用扫描 (scan) 操作替代卷积，\n"
        "   并利用GPU SRAM实现高效并行。\n"
        "3. 线性时间复杂度: O(N) 的序列处理，优于Transformer的 O(N^2)。\n"
        "Mamba-2 进一步将选择性SSM与注意力机制统一为SSD框架。\n"
    )
    n_chunks = agent.load_document(test_doc, source="mamba_tech.txt")
    print(f"  RAG 加载: {n_chunks} chunks")
    results["phase5_rag_load"] = n_chunks > 0

    # 用 RAG 知识回答问题
    r_rag = chat_and_show(agent, "根据文档资料，Mamba模型的选择性机制具体是指什么？", "RAG查询")
    results["phase5_rag_retrieve"] = any(
        kw in r_rag for kw in ["选择", "SSM", "输入", "参数", "动态", "selective"]
    )
    print(f"  ✅ RAG 检索: {'通过' if results['phase5_rag_retrieve'] else '❌ 失败'}")

    # 验证路由统计
    rs = agent.memory_router.get_route_stats()
    route_types = set(rs.get("by_query_type", {}).keys())
    results["phase5_route_diversity"] = len(route_types) >= 3
    print(f"  路由类型: {route_types}")
    print(f"  ✅ 路由多样性 (≥3种): {'通过' if results['phase5_route_diversity'] else '❌ 失败'}")

    # 手动触发保存
    agent.save_all()

    # 检查磁盘文件
    import os
    import json
    storage_dir = agent.persistent_memory.config.storage_dir
    memory_file = os.path.join(storage_dir, agent.persistent_memory.config.memory_file)
    embedding_file = os.path.join(storage_dir, agent.persistent_memory.config.embedding_file)

    results["phase5_file_exists"] = os.path.exists(memory_file)
    results["phase5_emb_exists"] = os.path.exists(embedding_file)

    print(f"  持久记忆文件: {'✅ 存在' if results['phase5_file_exists'] else '❌ 不存在'}")
    print(f"  嵌入文件: {'✅ 存在' if results['phase5_emb_exists'] else '❌ 不存在'}")

    if os.path.exists(memory_file):
        with open(memory_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"  持久记忆条目数: {len(data)}")
        for eid, entry in list(data.items())[:5]:
            print(f"    [{entry['category']}] {entry['content'][:60]}...")

    # 检查长期记忆摘要
    ltm_summary = agent.long_term_memory.get_memory_summary()
    print(f"\n  长期记忆摘要:\n{ltm_summary}")

    show_memory_stats(agent, "(最终)")

    # =========================================================
    # 测试总结
    # =========================================================
    separator("测试结果总结")

    all_tests = {
        "持久记忆写入 (偏好/事实/指令)": results.get("phase1_persist", False),
        "工作记忆压缩 (滑动窗口)": results.get("phase2_compress", False),
        "长期记忆写入 (惊奇度门控)": results.get("phase2_ltm_write", False),
        "姓名回忆 (记忆检索)": results.get("phase3_recall_name", False),
        "偏好回忆 (记忆检索)": results.get("phase3_recall_pref", False),
        "职业回忆 (记忆检索)": results.get("phase3_recall_job", False),
        f"深度回忆 ({results.get('phase4_deep_recall', 0)}/4)": results.get("phase4_deep_recall", 0) >= 2,
        "RAG 文档加载": results.get("phase5_rag_load", False),
        "RAG 知识检索": results.get("phase5_rag_retrieve", False),
        "记忆路由多样性 (≥3种)": results.get("phase5_route_diversity", False),
        "持久记忆落盘": results.get("phase5_file_exists", False),
        "嵌入向量落盘": results.get("phase5_emb_exists", False),
    }

    passed = 0
    for test_name, result in all_tests.items():
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {status}  {test_name}")
        if result:
            passed += 1

    total = len(all_tests)
    print(f"\n  总计: {passed}/{total} 通过")
    print(f"  总对话轮数: {agent.turn_count}")

    if passed == total:
        print("\n🎉 所有测试通过！四层记忆 + 智能路由在长上下文下正常运作。")
    elif passed >= total * 0.7:
        print("\n⚠️  大部分测试通过，部分功能可能需要调优。")
    else:
        print("\n❌ 多项测试失败，需要检查记忆系统。")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
