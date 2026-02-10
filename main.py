"""
LLM 记忆管理智能体 - 主入口
================================
基于 Google Titans 思想的四层记忆管理系统

Author: Jiangsheng Yu
Maintainer: Jiangsheng Yu

使用方法:
    python main.py                          # 交互式对话
    python main.py --demo                   # 运行演示
    python main.py --load-docs ./docs       # 加载文档到RAG
    python main.py --status                 # 查看状态
    python main.py --clear                  # 清空所有记忆
"""

import argparse
import os
import sys
import signal
import logging

from config import AgentConfig, ModelConfig
from agent import MemoryAgent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Titans 风格 LLM 记忆管理智能体"
    )
    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen2.5-7B-Instruct",
        help="模型名称或路径 (默认: Qwen/Qwen2.5-7B-Instruct)"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="运行演示对话"
    )
    parser.add_argument(
        "--status", action="store_true",
        help="查看记忆状态"
    )
    parser.add_argument(
        "--clear", action="store_true",
        help="清空所有记忆"
    )
    parser.add_argument(
        "--load-docs", type=str, default=None,
        help="加载文档目录到外部记忆(RAG)"
    )
    parser.add_argument(
        "--no-llm-routing", action="store_true",
        help="禁用 LLM 意图路由，仅用关键词快速路由"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=512,
        help="最大生成 token 数"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7,
        help="生成温度"
    )
    parser.add_argument(
        "--no-gpu", action="store_true",
        help="禁用 GPU"
    )
    parser.add_argument(
        "--no-mps", action="store_true",
        help="禁用 MPS"
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别"
    )
    return parser.parse_args()


def build_config(args) -> AgentConfig:
    """从命令行参数构建配置"""
    config = AgentConfig()
    config.model.model_name = args.model
    config.model.max_new_tokens = args.max_tokens
    config.model.temperature = args.temperature
    config.device.prefer_gpu = not args.no_gpu
    config.device.prefer_mps = not args.no_mps
    config.log_level = args.log_level
    if hasattr(args, 'no_llm_routing') and args.no_llm_routing:
        config.memory_router.enable_llm_routing = False
    return config


def print_banner():
    """打印欢迎信息"""
    banner = r"""
╔══════════════════════════════════════════════════════════╗
║            🧠 Titans 记忆管理智能体 🧠                  ║
║                                                          ║
║  基于 Google Titans 论文的四层记忆架构                   ║
║  ┌───────┐ ┌───────┐ ┌───────┐ ┌───────┐              ║
║  │工作记忆│ │长期记忆│ │持久记忆│ │外部记忆│              ║
║  │ (Core) │ │(Neural)│ │(Params)│ │ (RAG)  │              ║
║  └───────┘ └───────┘ └───────┘ └───────┘              ║
║              │ 记忆路由器 │                              ║
║                                                          ║
║  特性:                                                   ║
║  · 智能记忆路由 - 自动选择最优记忆源                  ║
║  · 惊奇度驱动的记忆写入 (Surprise-gated)                ║
║  · RAG 外部知识库检索                                  ║
║  · 跨会话持久记忆 (Persistent Memory)                   ║
╚══════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_help():
    """打印帮助信息"""
    print("""
📌 命令列表:
  /status    - 查看记忆状态
  /memory    - 查看长期记忆摘要
  /persist   - 查看持久记忆
  /rag       - 查看外部记忆(文档)状态
  /load <路径> - 加载文件/目录到外部记忆
  /route     - 查看记忆路由统计
  /clear     - 清空所有记忆
  /save      - 保存所有记忆
  /help      - 显示此帮助
  /quit      - 退出
""")


def run_demo(agent: MemoryAgent):
    """运行演示对话"""
    print("\n🎮 运行演示对话...\n")

    demo_conversations = [
        "你好！我叫小明，我是一名Python开发者。",
        "我喜欢用PyTorch做深度学习项目。",
        "请记住，每次回复我时用简洁的技术风格。",
        "能帮我解释一下 Transformer 中的注意力机制吗？",
        "说说 Titans 论文的核心创新是什么？",
        "还记得我叫什么名字吗？我是做什么的？",
    ]

    for i, msg in enumerate(demo_conversations, 1):
        print(f"\n{'─'*50}")
        print(f"👤 用户 [{i}/{len(demo_conversations)}]: {msg}")
        print(f"{'─'*50}")

        response = agent.chat(msg)
        print(f"🤖 助手: {response}")

    # 打印最终状态
    agent.print_status()


def interactive_chat(agent: MemoryAgent):
    """交互式对话循环"""
    print_banner()
    print_help()

    # 优雅退出
    def signal_handler(sig, frame):
        print("\n\n💾 正在保存记忆...")
        agent.save_all()
        print("👋 再见！")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    while True:
        try:
            user_input = input("\n👤 你: ").strip()

            if not user_input:
                continue

            # 处理命令
            if user_input.startswith("/"):
                cmd = user_input.lower()
                if cmd == "/quit" or cmd == "/exit":
                    print("\n💾 正在保存记忆...")
                    agent.save_all()
                    print("👋 再见！")
                    break
                elif cmd == "/status":
                    agent.print_status()
                elif cmd == "/memory":
                    print("\n" + agent.long_term_memory.get_memory_summary())
                elif cmd == "/persist":
                    ctx = agent.persistent_memory.get_persistent_context()
                    if ctx:
                        print(f"\n{ctx}")
                    else:
                        print("\n持久记忆为空。")
                elif cmd == "/clear":
                    confirm = input("⚠️  确定清空所有记忆？(y/N): ").strip().lower()
                    if confirm == "y":
                        agent.clear_all()
                        print("✓ 所有记忆已清空")
                elif cmd == "/save":
                    agent.save_all()
                    print("✓ 所有记忆已保存")
                elif cmd == "/help":
                    print_help()
                elif cmd == "/rag":
                    stats = agent.external_memory.get_stats()
                    print(f"\n📚 外部记忆(RAG): {stats['total_chunks']} chunks")
                    if stats['sources']:
                        for src, cnt in stats['sources'].items():
                            print(f"  {src}: {cnt} chunks")
                    else:
                        print("  无文档。使用 /load <路径> 加载。")
                elif cmd == "/route":
                    rs = agent.memory_router.get_route_stats()
                    print(f"\n🚦 路由统计:")
                    for k, v in rs.items():
                        print(f"  {k}: {v}")
                elif cmd.startswith("/load "):
                    path = user_input[6:].strip()
                    if not path:
                        print("用法: /load <文件或目录路径>")
                    else:
                        if os.path.isdir(path):
                            n = agent.load_directory(path)
                            print(f"✓ 已加载目录 {path} ({n} chunks)")
                        elif os.path.isfile(path):
                            n = agent.load_file(path)
                            print(f"✓ 已加载文件 {path} ({n} chunks)")
                        else:
                            print(f"❌ 路径不存在: {path}")
                else:
                    print(f"未知命令: {cmd}，输入 /help 查看帮助")
                continue

            # 正常对话
            print("\n🤖 助手: ", end="", flush=True)
            response = agent.chat(user_input)
            print(response)

        except KeyboardInterrupt:
            print("\n\n💾 正在保存记忆...")
            agent.save_all()
            print("👋 再见！")
            break
        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.error(f"错误: {e}", exc_info=True)
            print(f"\n❌ 发生错误: {e}")


def main():
    args = parse_args()
    config = build_config(args)

    # 初始化智能体
    try:
        agent = MemoryAgent(config)
    except Exception as e:
        print(f"\n❌ 智能体初始化失败: {e}")
        print("请检查模型路径和设备配置。")
        sys.exit(1)

    # 加载文档 (如果指定了)
    if args.load_docs:
        if os.path.isdir(args.load_docs):
            n = agent.load_directory(args.load_docs)
            print(f"✓ 已加载目录 {args.load_docs} ({n} chunks)")
        elif os.path.isfile(args.load_docs):
            n = agent.load_file(args.load_docs)
            print(f"✓ 已加载文件 {args.load_docs} ({n} chunks)")
        else:
            print(f"❌ 路径不存在: {args.load_docs}")

    if args.status:
        agent.print_status()
    elif args.clear:
        agent.clear_all()
        print("✓ 所有记忆已清空")
    elif args.demo:
        run_demo(agent)
    else:
        interactive_chat(agent)


if __name__ == "__main__":
    main()
