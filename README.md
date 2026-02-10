# 🧠 Titans 风格 LLM 记忆管理智能体

基于 [Google Titans 论文](https://arxiv.org/abs/2501.00663) 的**四层记忆 + 智能路由**架构，使用 **Qwen2.5-7B-Instruct** 作为基座模型。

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

| 记忆层 | 对应 Titans | 特点 | 容量 |
|--------|-------------|------|------|
| **工作记忆** | Core (Attention) | 当前对话上下文窗口，精确但有限 | ~20 轮对话 |
| **长期记忆** | Long-term Neural Memory | 惊奇度门控的神经记忆，可学习遗忘 | 256 slots |
| **持久记忆** | Persistent Memory | 跨会话的固定知识参数 + 显式存储 | 1000 条 + 16 tokens |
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

- **嵌入 LRU 缓存**: 避免对相同文本重复执行 LLM 前向传播，多轮对话中显著减少推理开销
- **向量化查重**: 持久记忆去重使用批量矩阵运算替代逐条比较
- **嵌入矩阵缓存**: 外部记忆检索时复用预构建的向量矩阵，数据变更时自动失效
- **摘要缓冲区上限**: 工作记忆的历史摘要自动截断，防止无限增长
- **路由历史上限**: 路由器历史记录自动截断到最近 1000 条

## 设备优先级

```
GPU (CUDA) → MPS (Apple Silicon) → CPU
```

## 安装

```bash
pip install -r requirements.txt
```

## 使用方法

### 交互式对话
```bash
python main.py
```

### 运行演示
```bash
python main.py --demo
```

### 加载文档到 RAG
```bash
python main.py --load-docs ./docs          # 加载目录
python main.py --load-docs ./paper.txt      # 加载单文件
```

### 自定义参数
```bash
python main.py --model Qwen/Qwen2.5-7B-Instruct \
               --max-tokens 1024 \
               --temperature 0.8 \
               --no-llm-routing \
               --log-level DEBUG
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

## 项目结构

```
LLM_Memory/
├── main.py                      # 主入口 (交互式对话/演示)
├── agent.py                     # 记忆管理智能体核心 (四层记忆 + 路由集成)
├── config.py                    # 配置文件 (所有 dataclass 配置)
├── device.py                    # 设备选择 (GPU > MPS > CPU)
├── utils.py                     # 共享工具 (嵌入缓存、token估算)
├── memory/
│   ├── __init__.py
│   ├── working_memory.py        # 工作记忆 (对话上下文窗口)
│   ├── long_term_memory.py      # 长期记忆 (Titans 惊奇度门控神经记忆)
│   ├── persistent_memory.py     # 持久记忆 (跨会话存储 + Titans 参数)
│   ├── external_memory.py       # 外部记忆 (RAG 文档知识库)
│   └── memory_router.py         # 记忆路由器 (关键词 + LLM 意图分类)
├── data/
│   ├── persistent_memory/       # 持久记忆存储 (自动创建)
│   └── external_memory/         # RAG 索引存储 (自动创建)
├── test_long_context.py         # 长上下文压力测试
├── test_rag_routing.py          # RAG + 路由集成测试
├── requirements.txt
└── README.md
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

## 参考

- [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663) — Google Research, 2025
- [Qwen2.5 Technical Report](https://qwenlm.github.io/blog/qwen2.5/) — Alibaba Cloud

## 作者

**Jiangsheng Yu** — 作者 & 维护者

## 许可证

本项目采用 [MIT License](LICENSE) 开源。
