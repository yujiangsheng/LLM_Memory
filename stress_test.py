"""
压力测试对话生成器
==================
生成多样化的对话消息，覆盖所有记忆层和路由类型，
用于对记忆智能体进行大规模压力测试。

消息类型分布:
- 个人信息 (personal): 15%  → 触发持久记忆写入
- 偏好表达 (preference): 15% → 触发持久记忆写入
- 知识问答 (knowledge): 20% → 长期记忆 + 外部记忆
- 回忆测试 (recall): 15%   → 测试记忆检索能力
- 指令记忆 (instruction): 10% → 持久记忆写入
- 闲聊 (casual): 15%       → 仅工作记忆
- 复杂推理 (reasoning): 10% → 全记忆源
"""

import random
import time
from typing import List, Generator

# ── 对话模板 ────────────────────────────────────────────

PERSONAL_MESSAGES = [
    "我叫{name}，今年{age}岁",
    "我是一名{job}",
    "我住在{city}",
    "我的家乡是{hometown}",
    "我毕业于{university}",
    "我有{n}年工作经验了",
    "我的手机号是{phone}",
    "我的生日是{birthday}",
    "我的邮箱是{email}",
    "我家里养了一只{pet}",
    "我最近{recent_event}",
    "我的英文名是{english_name}",
    "我在{company}工作",
    "我的专业是{major}",
    "我有一个{family}",
]

PREFERENCE_MESSAGES = [
    "我喜欢{food}",
    "我不喜欢{dislike}",
    "我偏好使用{tool}",
    "我更喜欢{preference_a}而不是{preference_b}",
    "对我来说，{value}最重要",
    "我觉得{opinion}",
    "我习惯在{time}工作",
    "我认为{tech}是最好的技术",
    "我讨厌{hate}",
    "我最喜欢的颜色是{color}",
    "我喜欢读{genre}类型的书",
    "我喜欢{hobby}这个爱好",
    "我偏好{style}的代码风格",
    "我觉得{movie}是一部好电影",
    "我喜欢{season}这个季节",
]

KNOWLEDGE_MESSAGES = [
    "什么是{concept}？",
    "请解释一下{topic}",
    "{tech_a}和{tech_b}有什么区别？",
    "{concept}的原理是什么？",
    "如何实现{algorithm}？",
    "为什么要使用{pattern}设计模式？",
    "{framework}有哪些优缺点？",
    "请介绍{theory}理论",
    "{protocol}协议是如何工作的？",
    "如何优化{optimization}？",
    "{language}语言有什么特点？",
    "解释一下{ml_concept}",
    "{database}和{database2}哪个更适合{scenario}？",
    "什么是{arch}架构？",
    "如何实现{feature}功能？",
]

RECALL_MESSAGES = [
    "你还记得我叫什么名字吗？",
    "我之前说过我喜欢什么？",
    "你记得我的职业吗？",
    "我之前提到过什么偏好？",
    "你记得我住在哪里吗？",
    "我上次说的{topic}相关内容是什么？",
    "你还记得我让你记住的事情吗？",
    "之前我们讨论过什么技术话题？",
    "我之前的工作经验是多少年来着？",
    "你还记得我说的关于{recall_topic}的事吗？",
    "我之前问过你什么问题？",
    "你能总结一下我们之前的对话吗？",
    "我上次提到的那个项目叫什么？",
    "你记得我的爱好是什么吗？",
    "我之前说我在哪家公司工作？",
]

INSTRUCTION_MESSAGES = [
    "请记住，我需要你{instruction}",
    "记住以后回答时要{style}",
    "帮我记住这个：{memory_item}",
    "以后请用{language_pref}回答",
    "不要忘记我说的{important_thing}",
    "永远记住我的偏好是{pref}",
    "以后请叫我{nickname}",
    "请记住我对{topic}的看法是{opinion}",
    "帮我记住{date}有一个{event}",
    "以后在讨论{topic}时请注意{note}",
]

CASUAL_MESSAGES = [
    "你好！",
    "今天天气怎么样？",
    "谢谢你的帮助",
    "你能做什么？",
    "讲个笑话吧",
    "早上好！",
    "晚安",
    "你觉得今天过得怎么样？",
    "有什么有趣的事吗？",
    "你好，我想聊聊天",
    "最近有什么新闻吗？",
    "你会唱歌吗？",
    "帮我算一下{math}",
    "今天是什么日子？",
    "你有什么建议吗？",
]

REASONING_MESSAGES = [
    "如果{condition}，那么{result}应该怎么处理？",
    "请分析{scenario}的利弊",
    "在{context}的背景下，如何选择{choice_a}和{choice_b}？",
    "请帮我规划一个{plan}的方案",
    "如何从{state_a}迁移到{state_b}？",
    "请设计一个{system}系统",
    "如何解决{problem}这个问题？",
    "在{constraint}的限制下，最优解是什么？",
    "请评估{approach}这个方案的可行性",
    "如何平衡{tradeoff_a}和{tradeoff_b}？",
]

# ── 填充词库 ────────────────────────────────────────────

_NAMES = ["张三", "李四", "王五", "赵六", "小明", "小红", "小华", "小李", "大壮", "阿杰"]
_AGES = list(range(20, 55))
_JOBS = ["软件工程师", "数据科学家", "产品经理", "设计师", "教师", "研究员",
         "前端开发", "后端开发", "全栈工程师", "算法工程师", "架构师", "运维工程师",
         "项目经理", "测试工程师", "AI研究员", "大数据工程师"]
_CITIES = ["北京", "上海", "深圳", "杭州", "广州", "成都", "南京", "武汉",
           "西安", "苏州", "合肥", "重庆", "长沙", "青岛", "厦门"]
_UNIVERSITIES = ["清华大学", "北京大学", "浙江大学", "复旦大学", "中科大", "上海交大",
                 "南京大学", "华中科大", "西安交大", "哈工大", "中山大学"]
_COMPANIES = ["阿里", "腾讯", "字节跳动", "百度", "华为", "小米", "美团",
              "京东", "滴滴", "携程", "网易", "快手", "拼多多"]
_FOODS = ["火锅", "川菜", "日料", "意面", "牛排", "寿司", "麻辣烫",
          "烧烤", "海鲜", "咖啡", "奶茶", "水果", "素食"]
_HOBBIES = ["编程", "跑步", "读书", "弹吉他", "画画", "游泳", "爬山",
            "摄影", "旅行", "打篮球", "下棋", "钓鱼", "烹饪"]
_TECHS = ["Python", "Rust", "Go", "TypeScript", "Java", "C++", "Kotlin",
          "Swift", "Scala", "Elixir", "Julia", "Haskell", "Zig"]
_CONCEPTS = ["Transformer", "注意力机制", "反向传播", "梯度下降", "强化学习",
             "生成对抗网络", "分布式系统", "微服务", "事件驱动架构",
             "RAFT共识算法", "CAP定理", "ACID事务", "向量数据库",
             "知识图谱", "联邦学习", "模型蒸馏", "LoRA微调",
             "RAG检索增强生成", "MoE混合专家", "Chain-of-Thought"]
_TOPICS = ["机器学习", "深度学习", "自然语言处理", "计算机视觉", "推荐系统",
           "数据库设计", "系统设计", "网络安全", "云计算", "区块链",
           "量子计算", "边缘计算", "操作系统", "编译原理", "计算机网络"]
_FRAMEWORKS = ["PyTorch", "TensorFlow", "React", "Vue", "Django", "FastAPI",
               "Spring Boot", "Kubernetes", "Docker", "Redis"]
_DATABASES = ["MySQL", "PostgreSQL", "MongoDB", "Redis", "Elasticsearch",
              "ClickHouse", "TiDB", "Neo4j", "Cassandra", "DynamoDB"]
_COLORS = ["蓝色", "绿色", "紫色", "黑色", "白色", "红色", "黄色", "橙色"]
_SEASONS = ["春天", "夏天", "秋天", "冬天"]
_PETS = ["猫", "狗", "兔子", "仓鼠", "金鱼", "鹦鹉", "乌龟"]
_MAJORS = ["计算机科学", "软件工程", "人工智能", "数学", "物理", "电子工程",
           "通信工程", "自动化", "数据科学", "信息安全"]


def _fill_template(template: str) -> str:
    """用随机词填充模板中的 {placeholder}"""
    result = template
    replacements = {
        "name": random.choice(_NAMES),
        "age": str(random.choice(_AGES)),
        "job": random.choice(_JOBS),
        "city": random.choice(_CITIES),
        "hometown": random.choice(_CITIES),
        "university": random.choice(_UNIVERSITIES),
        "n": str(random.randint(1, 20)),
        "phone": f"1{random.randint(30,99)}{random.randint(1000,9999)}{random.randint(1000,9999)}",
        "birthday": f"{random.randint(1,12)}月{random.randint(1,28)}日",
        "email": f"{random.choice(_NAMES)}@example.com",
        "pet": random.choice(_PETS),
        "recent_event": random.choice(["换了新工作", "搬了家", "买了新电脑", "开始学习Rust", "完成了一个大项目"]),
        "english_name": random.choice(["Jack", "Alice", "Bob", "Emma", "David", "Sarah", "Tom", "Lisa"]),
        "company": random.choice(_COMPANIES),
        "major": random.choice(_MAJORS),
        "family": random.choice(["女儿", "儿子", "妹妹", "弟弟"]),
        "food": random.choice(_FOODS),
        "dislike": random.choice(["加班", "开会", "写文档", "香菜", "苦瓜", "早起"]),
        "tool": random.choice(["VS Code", "Neovim", "JetBrains", "Emacs", "iTerm2"]),
        "preference_a": random.choice(["函数式编程", "静态类型", "NoSQL", "Mac"]),
        "preference_b": random.choice(["面向对象", "动态类型", "SQL", "Windows"]),
        "value": random.choice(["代码质量", "工作效率", "团队协作", "学习成长", "工作生活平衡"]),
        "opinion": random.choice(["AI会改变世界", "开源很重要", "最好的代码是简单的代码",
                                   "测试驱动开发很有用", "持续学习是关键"]),
        "time": random.choice(["早上", "深夜", "下午", "周末"]),
        "tech": random.choice(_TECHS),
        "hate": random.choice(["Bug", "内存泄漏", "回调地狱", "加班"]),
        "color": random.choice(_COLORS),
        "genre": random.choice(["科幻", "技术", "历史", "悬疑", "哲学"]),
        "hobby": random.choice(_HOBBIES),
        "style": random.choice(["PEP8", "Google", "Airbnb", "简洁"]),
        "movie": random.choice(["星际穿越", "盗梦空间", "黑客帝国", "她", "银翼杀手2049"]),
        "season": random.choice(_SEASONS),
        "concept": random.choice(_CONCEPTS),
        "topic": random.choice(_TOPICS),
        "tech_a": random.choice(_TECHS),
        "tech_b": random.choice(_TECHS),
        "algorithm": random.choice(["B+树", "快排", "A*搜索", "KMP算法", "拓扑排序", "并查集"]),
        "pattern": random.choice(["策略", "工厂", "观察者", "单例", "装饰器"]),
        "framework": random.choice(_FRAMEWORKS),
        "theory": random.choice(["信息论", "博弈论", "混沌理论", "图论", "概率论"]),
        "protocol": random.choice(["TCP", "HTTP/3", "gRPC", "WebSocket", "QUIC"]),
        "optimization": random.choice(["SQL查询", "系统延迟", "内存占用", "并发性能", "启动速度"]),
        "language": random.choice(_TECHS),
        "ml_concept": random.choice(_CONCEPTS),
        "database": random.choice(_DATABASES),
        "database2": random.choice(_DATABASES),
        "scenario": random.choice(["高并发读写", "实时分析", "全文搜索", "图关系查询"]),
        "arch": random.choice(["微服务", "事件驱动", "CQRS", "六边形", "Clean"]),
        "feature": random.choice(["实时通知", "全文搜索", "权限控制", "缓存", "日志收集"]),
        "recall_topic": random.choice(_TOPICS),
        "instruction": random.choice(["用简洁的方式回答", "多给出代码示例", "考虑性能因素", "关注安全性"]),
        "language_pref": random.choice(["中文", "英文", "专业术语", "通俗易懂的语言"]),
        "memory_item": random.choice(["我的项目截止日期是下周五", "我的服务器IP是192.168.1.1",
                                       "我用的是M2 MacBook Pro", "我的Python版本是3.11"]),
        "important_thing": random.choice(["我对代码风格的要求", "我的技术栈偏好", "项目的核心需求"]),
        "pref": random.choice(["简洁代码", "详细注释", "类型标注", "函数式风格"]),
        "nickname": random.choice(["老板", "同学", "朋友", "师兄"]),
        "date": f"{random.randint(1,12)}月{random.randint(1,28)}日",
        "event": random.choice(["会议", "面试", "发布日", "代码评审", "技术分享"]),
        "note": random.choice(["安全性", "性能", "可维护性", "向后兼容"]),
        "math": random.choice(["123 * 456", "2^10", "1024 / 8", "sqrt(144)", "15! 的值"]),
        "condition": random.choice(["数据量超过1亿", "延迟要求低于10ms", "预算有限", "团队只有3人"]),
        "result": random.choice(["数据库选型", "架构设计", "技术栈选择", "部署方案"]),
        "context": random.choice(["创业公司", "大型企业", "高并发场景", "实时系统"]),
        "choice_a": random.choice(["微服务", "自研框架", "云原生", "Serverless"]),
        "choice_b": random.choice(["单体架构", "开源方案", "传统部署", "容器化"]),
        "plan": random.choice(["技术迁移", "系统重构", "团队扩张", "新产品开发"]),
        "state_a": random.choice(["单体应用", "MySQL", "Python 2", "本地部署"]),
        "state_b": random.choice(["微服务", "PostgreSQL", "Python 3", "K8s 集群"]),
        "system": random.choice(["推荐系统", "搜索引擎", "实时监控", "日志分析", "聊天系统"]),
        "problem": random.choice(["OOM", "死锁", "数据不一致", "性能瓶颈", "安全漏洞"]),
        "constraint": random.choice(["成本有限", "时间紧迫", "人力不足", "兼容旧系统"]),
        "approach": random.choice(["重写", "渐进式迁移", "引入新框架", "外包"]),
        "tradeoff_a": random.choice(["性能", "安全性", "开发速度", "可维护性"]),
        "tradeoff_b": random.choice(["成本", "易用性", "灵活性", "代码简洁"]),
    }
    for key, value in replacements.items():
        result = result.replace("{" + key + "}", value)
    return result


# 消息类型及权重
# 权重设计依据: knowledge(20%) 占最高，测试记忆检索能力；
# reasoning(10%) 和 instruction(10%) 占最低，属于低频但重要的场景；
# 其余类型均匀分布在 15%，保证各记忆层均被覆盖。
_MESSAGE_TYPES = [
    ("personal",    PERSONAL_MESSAGES,    0.15),
    ("preference",  PREFERENCE_MESSAGES,  0.15),
    ("knowledge",   KNOWLEDGE_MESSAGES,   0.20),
    ("recall",      RECALL_MESSAGES,      0.15),
    ("instruction", INSTRUCTION_MESSAGES, 0.10),
    ("casual",      CASUAL_MESSAGES,      0.15),
    ("reasoning",   REASONING_MESSAGES,   0.10),
]

_TYPE_NAMES = [t[0] for t in _MESSAGE_TYPES]
_TYPE_TEMPLATES = [t[1] for t in _MESSAGE_TYPES]
_TYPE_WEIGHTS = [t[2] for t in _MESSAGE_TYPES]


def generate_message() -> dict:
    """生成一条随机对话消息"""
    idx = random.choices(range(len(_MESSAGE_TYPES)), weights=_TYPE_WEIGHTS, k=1)[0]
    msg_type = _TYPE_NAMES[idx]
    template = random.choice(_TYPE_TEMPLATES[idx])
    content = _fill_template(template)
    return {"type": msg_type, "content": content}


def generate_messages(count: int) -> Generator[dict, None, None]:
    """生成指定数量的对话消息"""
    for _ in range(count):
        yield generate_message()


class StressTestRunner:
    """
    压力测试运行器（在后台线程中运行）

    负责统计和跟踪压力测试的执行状态和性能指标。
    由 web_server 在后台线程中驱动，通过 get_status() 向前端汇报进度。

    统计指标:
        - by_type: 各消息类型（personal/preference/knowledge/...）的调用次数
        - response_times: 最近 100 条响应耗时（滑动窗口，用于计算移动平均）
        - memory_snapshots: 每隔 total_rounds/200 轮采集一次四层记忆快照，
          供前端绘制记忆演变曲线

    线程安全:
        本类自身不加锁。调用方（web_server._run_stress_test）通过
        _agent_lock 保护 agent.chat() 调用，本类仅做统计读写，
        running / paused 标志由主线程和后台线程通过简单赋值同步。
    """

    def __init__(self, total_rounds: int = 10000):
        self.total_rounds = total_rounds
        self.current_round = 0
        self.running = False
        self.paused = False
        self.finished = False
        self.error = None
        self.start_time = 0.0
        self.elapsed = 0.0

        # 统计指标
        self.stats = {
            "total_messages": 0,
            "by_type": {},         # 按消息类型统计
            "response_times": [],  # 最近100条响应时间
            "avg_response_time": 0.0,
            "min_response_time": float("inf"),
            "max_response_time": 0.0,
            "errors": 0,
            "memory_snapshots": [],  # 每100轮记录一次记忆快照
        }

    def get_status(self) -> dict:
        """获取当前测试状态，供前端 /api/stress-test/status 轮询"""
        progress = self.current_round / max(self.total_rounds, 1) * 100
        rps = 0.0
        if self.elapsed > 0:
            rps = self.current_round / self.elapsed

        return {
            "running": self.running,
            "paused": self.paused,
            "finished": self.finished,
            "error": self.error,
            "total_rounds": self.total_rounds,
            "current_round": self.current_round,
            "progress": round(progress, 1),
            "elapsed": round(self.elapsed, 1),
            "rounds_per_second": round(rps, 3),
            "avg_response_time": round(self.stats["avg_response_time"], 2),
            "min_response_time": round(self.stats["min_response_time"], 2)
                if self.stats["min_response_time"] < float("inf") else 0,
            "max_response_time": round(self.stats["max_response_time"], 2),
            "errors": self.stats["errors"],
            "by_type": dict(self.stats["by_type"]),
            "memory_snapshots": self.stats["memory_snapshots"][-50:],
        }

    def record_response(self, msg_type: str, elapsed: float, success: bool):
        """记录单次响应的耗时和成功/失败状态，更新滑动窗口统计"""
        self.stats["total_messages"] += 1
        self.stats["by_type"][msg_type] = self.stats["by_type"].get(msg_type, 0) + 1

        if success:
            self.stats["response_times"].append(elapsed)
            if len(self.stats["response_times"]) > 100:
                self.stats["response_times"] = self.stats["response_times"][-100:]
            self.stats["avg_response_time"] = (
                sum(self.stats["response_times"]) / len(self.stats["response_times"])
            )
            self.stats["min_response_time"] = min(self.stats["min_response_time"], elapsed)
            self.stats["max_response_time"] = max(self.stats["max_response_time"], elapsed)
        else:
            self.stats["errors"] += 1

    def record_snapshot(self, agent_status: dict):
        """从 agent.get_status() 中提取四层记忆关键指标，追加到快照列表"""
        snapshot = {
            "round": self.current_round,
            "elapsed": round(self.elapsed, 1),
            "wm_messages": agent_status.get("working_memory", {}).get("num_messages", 0),
            "wm_tokens": agent_status.get("working_memory", {}).get("est_tokens", 0),
            "wm_compress": agent_status.get("working_memory", {}).get("compress_count", 0),
            "ltm_entries": agent_status.get("long_term_memory", {}).get("num_entries", 0),
            "ltm_active": agent_status.get("long_term_memory", {}).get("active_slots", 0),
            "ltm_util": agent_status.get("long_term_memory", {}).get("memory_utilization", 0),
            "ltm_surprise": agent_status.get("long_term_memory", {}).get("avg_surprise", 0),
            "pm_entries": agent_status.get("persistent_memory", {}).get("total_entries", 0),
            "ext_chunks": agent_status.get("external_memory", {}).get("total_chunks", 0),
            "cache_hits": agent_status.get("embedding_cache", {}).get("hits", 0),
            "cache_misses": agent_status.get("embedding_cache", {}).get("misses", 0),
        }
        self.stats["memory_snapshots"].append(snapshot)
