"""
LLM 记忆管理智能体 - Web 前端服务器
====================================
基于 Flask 的可视化前端，实时展示四层记忆工作状态。

Author: Jiangsheng Yu

架构说明:
    Flask 应用启动时立即展示加载中页面，MemoryAgent 在后台线程中初始化。
    所有 /api/* 端点通过 _require_agent() 守卫，未就绪时返回 202。
    agent 调用通过 _agent_lock 互斥锁保护，确保线程安全。

使用方法:
    python web_server.py                         # 默认启动
    python web_server.py --port 8080             # 指定端口
    python web_server.py --no-llm-routing        # 禁用 LLM 路由
    python web_server.py --load-docs ./docs      # 预加载文档
"""

import argparse
import logging
import os
import sys
import time
from functools import wraps
from threading import Lock, Thread

from flask import Flask, jsonify, render_template, request
from stress_test import StressTestRunner, generate_message

logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder="templates")

# ── 全局状态 ──────────────────────────────────────────
# 注意: 以下全局变量由后台线程和 Flask 请求线程共享。
# _agent 的读写必须持有 _agent_lock。
# _loading / _load_error / _load_progress 由加载线程单向写入，
# Flask 线程只读，无竞争。
_agent = None  # MemoryAgent, 加载完成后设置
_agent_lock = Lock()
_chat_history: list = []  # 前端展示用的对话历史
_loading = True  # 模型是否正在加载
_load_error: str = None  # 加载失败的错误信息
_load_progress: str = "正在初始化..."  # 加载进度文本

# 压力测试
_stress_runner: StressTestRunner = None
_stress_thread: Thread = None


def _require_agent(f):
    """装饰器: 检查智能体是否就绪，未就绪时返回 JSON 错误响应"""
    @wraps(f)
    def wrapper(*args, **kwargs):
        if _load_error:
            return jsonify({"loading": False, "error": f"模型加载失败: {_load_error}"}), 503
        if _loading or _agent is None:
            return jsonify({"loading": True, "progress": _load_progress}), 202
        return f(*args, **kwargs)
    return wrapper


# ── 页面路由 ────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


# ── API: 状态查询 ──────────────────────────────────────

@app.route("/api/status")
@_require_agent
def api_status():
    """获取智能体全量状态"""
    with _agent_lock:
        status = _agent.get_status()
    return jsonify(status)


@app.route("/api/working-memory")
@_require_agent
def api_working_memory():
    """工作记忆详情"""
    with _agent_lock:
        stats = _agent.working_memory.get_stats()
        recent = [
            {"role": m.role, "content": m.content[:500]}
            for m in _agent.working_memory.get_recent_messages(20)
        ]
        summary = _agent.working_memory._summary_buffer or ""
        archival = _agent.working_memory._archival_buffer or ""
    return jsonify({
        "stats": stats,
        "recent_messages": recent,
        "summary_preview": summary[:1000],
        "archival_preview": archival[:500],
    })


@app.route("/api/long-term-memory")
@_require_agent
def api_long_term_memory():
    """长期记忆详情"""
    with _agent_lock:
        stats = _agent.long_term_memory.get_stats()
        summary_text = _agent.long_term_memory.get_memory_summary()
        entries = []
        sorted_entries = sorted(
            _agent.long_term_memory.entries,
            key=lambda e: e.importance, reverse=True
        )
        for e in sorted_entries[:50]:
            entries.append({
                "content": e.content[:200],
                "surprise_score": round(e.surprise_score, 3),
                "importance": round(e.importance, 3),
                "access_count": e.access_count,
                "created_at": e.created_at,
            })
    return jsonify({
        "stats": stats,
        "summary": summary_text,
        "entries": entries,
    })


@app.route("/api/persistent-memory")
@_require_agent
def api_persistent_memory():
    """持久记忆详情"""
    with _agent_lock:
        stats = _agent.persistent_memory.get_stats()
        context = _agent.persistent_memory.get_persistent_context()
        entries = []
        for entry in _agent.persistent_memory.retrieve_all():
            entries.append({
                "id": entry.id,
                "content": entry.content[:300],
                "category": entry.category,
                "importance": round(entry.importance, 3),
            })
    return jsonify({
        "stats": stats,
        "context": context,
        "entries": entries[:100],
    })


@app.route("/api/external-memory")
@_require_agent
def api_external_memory():
    """外部记忆 (RAG) 详情"""
    with _agent_lock:
        stats = _agent.external_memory.get_stats()
    return jsonify({"stats": stats})


@app.route("/api/router")
@_require_agent
def api_router():
    """记忆路由器统计"""
    with _agent_lock:
        stats = _agent.memory_router.get_route_stats()
    return jsonify({"stats": stats})


@app.route("/api/cache")
@_require_agent
def api_cache():
    """嵌入缓存统计"""
    with _agent_lock:
        stats = _agent._embedding_cache.get_stats()
    return jsonify({"stats": stats})


# ── API: 对话 ──────────────────────────────────────────

@app.route("/api/chat", methods=["POST"])
@_require_agent
def api_chat():
    """发送对话消息"""
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "缺少 message 字段"}), 400

    user_msg = data["message"].strip()
    if not user_msg:
        return jsonify({"error": "消息不能为空"}), 400

    start = time.time()
    with _agent_lock:
        response = _agent.chat(user_msg)
        status = _agent.get_status()
    elapsed = round(time.time() - start, 2)

    record = {
        "user": user_msg,
        "assistant": response,
        "turn": status["turn_count"],
        "elapsed": elapsed,
    }
    _chat_history.append(record)

    return jsonify({
        "response": response,
        "turn": status["turn_count"],
        "elapsed": elapsed,
        "status": status,
    })


@app.route("/api/chat-history")
def api_chat_history():
    """获取对话历史"""
    return jsonify({"history": _chat_history})


# ── API: 操作 ──────────────────────────────────────────

@app.route("/api/save", methods=["POST"])
@_require_agent
def api_save():
    """保存所有记忆"""
    with _agent_lock:
        _agent.save_all()
    return jsonify({"ok": True, "message": "所有记忆已保存"})


@app.route("/api/clear", methods=["POST"])
@_require_agent
def api_clear():
    """清空所有记忆"""
    with _agent_lock:
        _agent.clear_all()
    _chat_history.clear()
    return jsonify({"ok": True, "message": "所有记忆已清空"})


@app.route("/api/load-file", methods=["POST"])
@_require_agent
def api_load_file():
    """加载文件到 RAG"""
    data = request.get_json()
    if not data or "path" not in data:
        return jsonify({"error": "缺少 path 字段"}), 400

    path = data["path"].strip()
    if not path:
        return jsonify({"error": "路径不能为空"}), 400

    # 确保路径存在且在合理范围内
    abs_path = os.path.abspath(path)
    if not os.path.exists(abs_path):
        return jsonify({"error": f"路径不存在: {abs_path}"}), 404

    with _agent_lock:
        if os.path.isdir(abs_path):
            n = _agent.load_directory(abs_path)
            return jsonify({"ok": True, "message": f"已加载目录 ({n} chunks)"})
        elif os.path.isfile(abs_path):
            n = _agent.load_file(abs_path)
            return jsonify({"ok": True, "message": f"已加载文件 ({n} chunks)"})

    return jsonify({"error": "无效路径"}), 400


# ── API: 压力测试 ──────────────────────────────────────

def _run_stress_test():
    """
    压力测试后台线程入口

    流程:
      1. 开启 agent 压力测试快速模式
      2. 循环生成随机消息 + 调用 agent.chat()
      3. 每轮记录响应时间，定期采集记忆快照
      4. 完成后关闭快速模式、标记 finished

    快照频率: 最多 200 个快照 (total_rounds / 200 轮一次)
    """
    global _stress_runner
    runner = _stress_runner
    runner.running = True
    runner.start_time = time.time()

    snapshot_interval = max(1, runner.total_rounds // 200)  # 最多200个快照
    # 前10轮每轮都记录快照，确保曲线尽早可见
    early_threshold = min(10, runner.total_rounds)

    try:
        # 启用压力测试快速模式
        with _agent_lock:
            _agent.set_stress_mode(True)

        for i in range(runner.total_rounds):
            if not runner.running:
                break  # 被停止
            while runner.paused:
                time.sleep(0.1)
                if not runner.running:
                    break

            runner.current_round = i + 1
            msg = generate_message()

            t0 = time.time()
            try:
                with _agent_lock:
                    _agent.chat(msg["content"])
                elapsed_chat = time.time() - t0
                runner.record_response(msg["type"], elapsed_chat, True)
            except Exception as e:
                elapsed_chat = time.time() - t0
                runner.record_response(msg["type"], elapsed_chat, False)
                logger.warning(f"压力测试 round {i+1} 错误: {e}")

            runner.elapsed = time.time() - runner.start_time

            # 每隔 snapshot_interval 轮或首轮/末轮记录快照（前10轮每轮都记录）
            if i < early_threshold or (i + 1) % snapshot_interval == 0 or i == runner.total_rounds - 1:
                try:
                    with _agent_lock:
                        status = _agent.get_status()
                    runner.record_snapshot(status)
                except Exception:
                    pass

    except Exception as e:
        runner.error = str(e)
        logger.error(f"压力测试异常: {e}", exc_info=True)
    finally:
        # 关闭压力测试快速模式
        with _agent_lock:
            _agent.set_stress_mode(False)
        runner.running = False
        runner.finished = True
        runner.elapsed = time.time() - runner.start_time
        logger.info(f"压力测试完成: {runner.current_round}/{runner.total_rounds} "
                     f"轮, 耗时 {runner.elapsed:.1f}s")


@app.route("/api/stress-test/start", methods=["POST"])
@_require_agent
def api_stress_start():
    """启动压力测试"""
    global _stress_runner, _stress_thread
    if _stress_runner and _stress_runner.running:
        return jsonify({"error": "测试已在运行中"}), 409

    data = request.get_json() or {}
    total = min(max(int(data.get("rounds", 10000)), 1), 100000)

    _stress_runner = StressTestRunner(total_rounds=total)
    _stress_thread = Thread(target=_run_stress_test, daemon=True)
    _stress_thread.start()

    return jsonify({"ok": True, "message": f"压力测试启动: {total} 轮"})


@app.route("/api/stress-test/stop", methods=["POST"])
def api_stress_stop():
    """停止压力测试"""
    if _stress_runner and _stress_runner.running:
        _stress_runner.running = False
        # 关闭快速模式
        if _agent:
            with _agent_lock:
                _agent.set_stress_mode(False)
        return jsonify({"ok": True, "message": "正在停止..."})
    return jsonify({"error": "没有正在运行的测试"}), 404


@app.route("/api/stress-test/pause", methods=["POST"])
def api_stress_pause():
    """暂停/恢复压力测试"""
    if _stress_runner and _stress_runner.running:
        _stress_runner.paused = not _stress_runner.paused
        state = "已暂停" if _stress_runner.paused else "已恢复"
        return jsonify({"ok": True, "message": state, "paused": _stress_runner.paused})
    return jsonify({"error": "没有正在运行的测试"}), 404


@app.route("/api/stress-test/status")
def api_stress_status():
    """获取压力测试状态"""
    if _stress_runner is None:
        return jsonify({"running": False, "finished": False, "current_round": 0})
    return jsonify(_stress_runner.get_status())


# ── 启动 ───────────────────────────────────────────────

def _load_agent_background(args):
    """
    后台线程加载智能体

    将 MemoryAgent 初始化放在 daemon 线程中，
    使 Flask 服务能立即响应用户请求（展示加载进度页面）。
    """
    global _agent, _loading, _load_error, _load_progress
    try:
        from agent import MemoryAgent
        from config import build_config_from_args

        _load_progress = "正在构建配置..."
        config = build_config_from_args(args)

        if args.backend == "ollama":
            _load_progress = f"正在连接 Ollama ({args.ollama_chat_model})..."
        else:
            _load_progress = f"正在加载模型 {args.model.split('/')[-1]}...(可能需要几分钟)"
        logger.info(f"后台加载模型: {args.model}")
        agent = MemoryAgent(config)

        if args.load_docs:
            _load_progress = f"正在加载文档 {args.load_docs}..."
            abs_path = os.path.abspath(args.load_docs)
            if os.path.isdir(abs_path):
                n = agent.load_directory(abs_path)
                logger.info(f"预加载目录 {abs_path} ({n} chunks)")
            elif os.path.isfile(abs_path):
                n = agent.load_file(abs_path)
                logger.info(f"预加载文件 {abs_path} ({n} chunks)")

        with _agent_lock:
            _agent = agent
        _loading = False
        logger.info("✓ 智能体加载完成，前端已就绪")
        print("\n✅ 模型加载完成！前端已完全就绪。\n")

    except Exception as e:
        _load_error = str(e)
        _loading = False
        logger.error(f"智能体加载失败: {e}", exc_info=True)


def parse_args():
    parser = argparse.ArgumentParser(description="LLM 记忆智能体 Web 前端")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--backend", type=str, default="ollama",
                        choices=["ollama", "transformers"],
                        help="模型后端: ollama (快速) 或 transformers (本地权重)")
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434",
                        help="Ollama 服务地址")
    parser.add_argument("--ollama-chat-model", type=str, default="qwen2.5:7b-instruct",
                        help="Ollama 对话模型")
    parser.add_argument("--ollama-embed-model", type=str, default="nomic-embed-text",
                        help="Ollama 嵌入模型")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--no-llm-routing", action="store_true")
    parser.add_argument("--load-docs", type=str, default=None)
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--debug", action="store_true", help="Flask 调试模式")
    return parser.parse_args()


def main():
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # 后台线程加载模型，Flask 立即启动
    loader = Thread(target=_load_agent_background, args=(args,), daemon=True)
    loader.start()

    backend_label = f"Ollama ({args.ollama_chat_model})" if args.backend == "ollama" else f"Transformers ({args.model})"
    print(f"\n🌐 前端地址: http://{args.host}:{args.port}")
    print(f"   后端: {backend_label}")
    print("   (模型正在后台加载，页面可立即访问)\n")
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
