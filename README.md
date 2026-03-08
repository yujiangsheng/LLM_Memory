# 🧠 Titans 风格 LLM 记忆管理智能体

基于 [Google Titans 论文](https://arxiv.org/abs/2501.00663) 的**四层记忆 + 智能路由**架构，支持 **Ollama**（推荐）和 **Transformers** 双后端。

## 目录

- [架构概览](#架构概览)
- [快速开始](#快速开始)
- [使用方法](#使用方法)
- [Web 可视化前端](#web-可视化前端)
- [压力测试](#压力测试)
- [API 参考](#api-参考)
- [配置指南](#配置指南)
- [性能基准](#性能基准)
- [项目结构](#项目结构)
- [记忆流转过程](#记忆流转过程)
- [参考文献](#参考文献)

## 架构概览

```
┌───────────────────────────────────────────────────────────┐
│                      Memory Agent                          │
│                                                            │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  │
│  │  Working  │  │ Long-Term│  │Persistent│  │ External  │  │
│  │  Memory   │  │  Memory  │  │  Memory  │  │  Memory   │  │
│  │  (Core)   │  │ (Neural) │  │ (Params) │  │  (RAG)    │  │
│  └─────┬─────┘  └─────┬────┘  └─────┬────┘  └─────┬────┘  │
│        │              │              │              │       │
│        └──────────────┼──────────────┼──────────────┘       │
│                       ▼                                     │
│              ┌─────────────────┐                            │
│              │   记忆路由器     │ ← 关键词 + LLM 意图分类   │
│              └────────┬────────┘                            │
│                       ▼                                     │
│              ┌─────────────────┐                            │
│              │  Qwen2.5-7B-    │                            │
│              │  Instruct       │                            │
│              └─────────────────┘                            │
└───────────────────────────────────────────────────────────┘
```

### 四层记忆说明

| 记忆层 | 对应 Titans | 特点 | 默认容量 |
|--------|-------------|------|----------|
| **工作记忆** | Core (Attention) | 当前对话上下文窗口，精确但有限，超限自动摘要压缩 | ~20 轮对话 |
| **长期记忆** | Long-term Neural Memory | 惊奇度门控的神经记忆，带可学习遗忘门 | 256 slots |
| **持久记忆** | Persistent Memory | 跨会话的固定知识参数 + 显式 JSON 持久存储 | 1000 条 + 16 tokens |
| **外部记忆** | — (RAG 扩展) | 文档知识库，向量检索，动态增删 | 5000 chunks |

### 记忆路由器

智能体根据查询意图**自动选择最优的记忆组合**，而非每次都全量检索。

| 查询类型 | 命中规则 | 推荐记忆源 |
|----------|----------|------------|
| personal | "我叫"、"我是"… | 持久 + 长期 |
| preference | "我喜欢"、"我偏好"… | 持久 |
| recall | "还记得"、"之前说过"… | 持久 + 长期 + 外部 |
| document | "论文"、"文档"… | 外部 |
| knowledge | "解释"、"什么是"、"区别"… | 外部 + 长期 |
| casual | "你好"、"谢谢"… | 仅工作记忆 |

路由采用**两级策略**：关键词快速匹配（零开销，优先匹配更长的关键词）→ LLM 意图分类（仅在关键词未命中时触发，轻量推理 max_new_tokens=10）。

### Titans 核心机制

1. **惊奇度驱动写入 (Surprise-gated Writing)**: 使用模型预测 loss 衡量信息新奇度，超过阈值才写入长期记忆
2. **可学习的遗忘 (Learnable Forgetting)**: 遗忘门控制旧记忆的指数衰减
3. **动量更新 (Momentum Update)**: 使用过去梯度的指数移动平均稳定记忆写入
4. **记忆巩固 (Consolidation)**: 周期性地将高重要性的长期记忆推送到持久记忆

### 性能优化

- **嵌入 LRU 缓存**: 避免对相同文本重复执行嵌入计算
- **并行嵌入 (ThreadPoolExecutor)**: Ollama 后端下 input/output embedding 并发请求
- **合并冗余嵌入**: 使用 mean(emb_in, emb_out) 替代单独的 combined_text 嵌入 (4次 HTTP → 2次)
- **压力测试快速模式**: 关闭 LLM 路由 + 缩短生成长度 (512→128 tokens)
- **向量化去重**: 持久记忆去重使用批量矩阵运算替代逐条比较
- **嵌入矩阵缓存**: 外部记忆检索时复用预构建的向量矩阵

## 快速开始

### 环境要求

- Python ≥ 3.9
- PyTorch ≥ 2.1.0
- macOS / Linux / Windows (支持 CUDA > MPS > CPU 自动选择)

### 安装依赖

```bash
pip install -r requirements.txt
```

### Ollama 后端（推荐）

Ollama 后端启动速度快、资源占用低，适合日常使用。

1. 安装 [Ollama](https://ollama.com/)
2. 拉取模型：
   ```bash
   ollama pull qwen2.5:7b-instruct     # 对话模型 (~4.7GB)
   ollama pull nomic-embed-text         # 嵌入模型 (~274MB, dim=768)
   ```
3. 启动后即可使用（默认后端为 ollama）

### Transformers 后端

需要额外安装依赖（首次加载需下载 ~14GB 模型权重）：
```bash
pip install transformers accelerate sentencepiece protobuf
```

## 使用方法

### 交互式对话 (CLI)
```bash
python main.py                   # 默认启动
python main.py --demo            # 运行 6 轮预设演示对话
python main.py --status          # 查看记忆状态
python main.py --clear           # 清空所有记忆
python main.py --load-docs ./docs  # 预加载文档到 RAG
```

### 交互命令

| 命令 | 说明 |
|------|------|
| `/status` | 查看四层记忆 + 缓存状态 |
| `/memory` | 查看长期记忆摘要 |
| `/persist` | 查看持久记忆内容 |
| `/rag` | 查看外部记忆 (RAG) 状态 |
| `/load <路径>` | 加载文件/目录到外部记忆 |
| `/route` | 查看记忆路由统计 |
| `/save` | 手动保存记忆 |
| `/clear` | 清空所有记忆 |
| `/help` | 显示帮助 |
| `/quit` | 退出 |

## Web 可视化前端

```bash
python web_server.py                                     # Ollama (默认 http://127.0.0.1:8080)
python web_server.py --port 9000                         # 指定端口
python web_server.py --backend transformers               # 使用 transformers 后端
python web_server.py --ollama-chat-model qwen2.5:14b      # 指定 Ollama 模型
python web_server.py --load-docs ./docs                   # 预加载文档
```

前端功能 (8 个标签页):

| 标签页 | 功能 |
|--------|------|
| 📊 总览 | 四层记忆状态、路由统计、嵌入缓存命中率 |
| 📋 工作记忆 | 消息列表、Token 用量、摘要预览 |
| 🧠 长期记忆 | 槽位利用率、记忆条目按重要性排序 |
| 💾 持久记忆 | 分类统计、持久上下文、条目浏览 |
| 📚 外部记忆 | RAG chunk 统计、文档来源、在线加载文档 |
| 🚦 路由 | 路由方法/查询类型/记忆源调用统计 |
| 💬 对话 | 内置聊天窗口 + 实时侧栏状态更新 |
| 💥 压力测试 | 自动化对话测试 + 实时记忆演变曲线 |

## 压力测试

通过 Web 前端「💥 压力测试」标签页启动，可模拟最多 100,000 轮对话。

### 消息类型分布

| 类型 | 权重 | 目标记忆层 |
|------|------|-----------|
| 个人信息 (personal) | 15% | 持久记忆 |
| 偏好表达 (preference) | 15% | 持久记忆 |
| 知识问答 (knowledge) | 20% | 长期 + 外部记忆 |
| 回忆测试 (recall) | 15% | 全层检索 |
| 指令记忆 (instruction) | 10% | 持久记忆 |
| 闲聊 (casual) | 15% | 仅工作记忆 |
| 复杂推理 (reasoning) | 10% | 全层检索 |

### 实时观察指标

- 工作记忆 Token 增长与压缩周期
- 长期记忆槽位写入和利用率
- 持久记忆条目变化
- 响应时间、RPS 及 ETA
- 记忆演变曲线 (Canvas 实时绘制)

## API 参考

Web 前端 REST API 列表 (`Content-Type: application/json`):

### 状态查询

| 方法 | 端点 | 说明 |
|------|------|------|
| GET | `/api/status` | 智能体全量状态 |
| GET | `/api/working-memory` | 工作记忆详情 (消息列表/摘要) |
| GET | `/api/long-term-memory` | 长期记忆条目 (按重要性排序) |
| GET | `/api/persistent-memory` | 持久记忆条目 + 持久上下文 |
| GET | `/api/external-memory` | 外部记忆 (RAG) 统计 |
| GET | `/api/router` | 记忆路由器调用统计 |
| GET | `/api/cache` | 嵌入缓存命中率 |
| GET | `/api/chat-history` | 对话历史列表 |

### 操作

| 方法 | 端点 | Body | 说明 |
|------|------|------|------|
| POST | `/api/chat` | `{"message": "..."}` | 发送对话消息 |
| POST | `/api/save` | — | 保存所有记忆到磁盘 |
| POST | `/api/clear` | — | 清空所有记忆 |
| POST | `/api/load-file` | `{"path": "..."}` | 加载文件/目录到 RAG |

### 压力测试

| 方法 | 端点 | Body | 说明 |
|------|------|------|------|
| POST | `/api/stress-test/start` | `{"rounds": 10000}` | 启动压力测试 |
| POST | `/api/stress-test/stop` | — | 停止测试 |
| POST | `/api/stress-test/pause` | — | 暂停/恢复 |
| GET | `/api/stress-test/status` | — | 获取测试进度和统计 |

> 所有 API 在智能体未加载完成时返回 `202 {"loading": true, "progress": "..."}`。

## 配置指南

所有配置通过 `config.py` 中的 dataclass 管理，以下是关键参数:

### 后端选择 (`AgentConfig`)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `backend` | `"ollama"` | `"ollama"` 或 `"transformers"` |
| `system_prompt` | 记忆助手提示词 | LLM 系统角色设定 |
| `memory_injection_budget` | 8192 | 记忆注入最大 token 数 |
| `dynamic_budget` | True | 自动计算记忆预算 |

### Ollama 配置 (`OllamaConfig`)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `base_url` | `http://localhost:11434` | Ollama 服务地址 |
| `chat_model` | `qwen2.5:7b-instruct` | 对话模型名称 |
| `embedding_model` | `nomic-embed-text` | 嵌入模型名称 |
| `embedding_dim` | 768 | 嵌入向量维度 |
| `num_predict` | 512 | 最大生成 token 数 |
| `temperature` | 0.7 | 采样温度 |

### 记忆容量

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `working_memory.max_turns` | 20 | 工作记忆最大轮次 |
| `long_term_memory.num_memory_slots` | 256 | 长期记忆槽位数 |
| `persistent_memory.max_entries` | 1000 | 持久记忆最大条目数 |
| `external_memory.max_chunks` | 5000 | RAG 最大文档块数 |

## 性能基准

在 Apple M2 MacBook Pro 上使用 Ollama 后端 (`qwen2.5:7b-instruct` + `nomic-embed-text`) 的测试结果:

| 模式 | 平均响应时间 | 说明 |
|------|-------------|------|
| 普通对话 | ~3.5s | 完整记忆路由 + LLM 推理 |
| 压力测试 (优化前) | ~7.0s/轮 | 4次嵌入 HTTP + LLM 路由 |
| 压力测试 (优化后) | ~1.8s/轮 | 2次并行嵌入 + 关键词路由 + 短生成 |
| 优化加速比 | **3.9x** | |

### 优化策略

1. **合并冗余嵌入**: 4次 HTTP → 2次, 复用 mean(emb_in, emb_out)
2. **并行嵌入**: ThreadPoolExecutor 并发请求 Ollama
3. **压力测试模式**: 关闭 LLM 路由 (节省 ~1.5s), num_predict 512→128
4. **嵌入 LRU 缓存**: 多轮对话中相同文本直接命中缓存

## 设备优先级

```
GPU (CUDA) → MPS (Apple Silicon) → CPU
```

## 项目结构

```
LLM_Memory/
├── main.py                      # CLI 主入口 (交互式对话/演示/状态查看)
├── web_server.py                # Flask Web 前端 (8 标签页可视化仪表盘)
├── stress_test.py               # 压力测试引擎 (7 类消息生成 + 指标采集)
├── agent.py                     # 记忆管理智能体核心 (四层记忆 + 路由编排)
├── config.py                    # 全局配置 (9 个 dataclass, 所有参数集中管理)
├── device.py                    # 计算设备选择 (CUDA > MPS > CPU)
├── utils.py                     # 共享工具 (嵌入 LRU 缓存 / token 估算)
├── requirements.txt             # Python 依赖
├── templates/
│   └── index.html               # Web 单页仪表盘 (8 标签页)
├── memory/
│   ├── __init__.py              # 包入口 (架构图 + 组件导出)
│   ├── working_memory.py        # 工作记忆: 滑动窗口 + 两级摘要压缩
│   ├── long_term_memory.py      # 长期记忆: Titans 惊奇度门控 + 遗忘门
│   ├── persistent_memory.py     # 持久记忆: JSON 持久化 + 可学习参数
│   ├── external_memory.py       # 外部记忆: RAG 文档分块 + 向量检索
│   └── memory_router.py         # 记忆路由器: 关键词 + LLM 两级路由
├── data/
│   ├── persistent_memory/       # 持久记忆存储 (运行时生成)
│   └── external_memory/         # RAG 索引存储 (运行时生成)
└── test_long_context.py         # 四层记忆集成测试
```

## 记忆流转过程

```
用户输入
    │
    ├──→ 加入工作记忆 (上下文窗口)
    │
    ├──→ 记忆路由器 (关键词/LLM分类)
    │         │
    │         ├── personal/recall  → 检索 持久记忆 + 长期记忆
    │         ├── knowledge/tech   → 检索 外部记忆 + 长期记忆
    │         ├── document         → 检索 外部记忆
    │         ├── preference       → 检索 持久记忆
    │         └── casual           → 仅工作记忆
    │
    ├──→ 合并记忆上下文 → 注入 LLM prompt
    │
    ├──→ LLM 生成回复
    │
    └──→ 后处理
              │
              ├── 计算惊奇度 (prediction loss)
              ├── 高惊奇度 → 写入长期记忆 (Titans surprise gate)
              ├── 检测到偏好/事实/指令 → 写入持久记忆
              └── 周期性巩固: 长期记忆 → 持久记忆
```

## 参考文献

- [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663) — Google Research, 2025
- [Qwen2.5 Technical Report](https://qwenlm.github.io/blog/qwen2.5/) — Alibaba Cloud
- [Ollama](https://ollama.com/) — 本地大模型部署平台
- [nomic-embed-text](https://ollama.com/library/nomic-embed-text) — 轻量嵌入模型 (768 维)

## 作者

**Jiangsheng Yu** — 作者 & 维护者

## 许可证

本项目采用 [MIT License](LICENSE) 开源。
