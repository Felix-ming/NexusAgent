# Memory Retrieval Optimization - 技术设计文档

## 文档信息

| 项目 | 内容 |
|------|------|
| 版本 | v1.0 |
| 日期 | 2026-03-23 |
| 作者 | NexusAgent Team |
| 状态 | Draft |

---

## 1. 背景与问题分析

### 1.1 当前架构

NexusAgent 的记忆系统采用三层架构：

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Memory System Architecture                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐              │
│   │   decay.py  │   │  updater.py │   │  prompt.py  │              │
│   │ 衰减引擎    │   │ 更新编排    │   │ 格式化注入  │              │
│   └─────────────┘   └─────────────┘   └─────────────┘              │
│          │                 │                 │                      │
│          └─────────────────┼─────────────────┘                      │
│                            ▼                                        │
│                    ┌─────────────┐                                  │
│                    │ memory.json │                                  │
│                    │  持久化存储  │                                  │
│                    └─────────────┘                                  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 1.2 当前检索流程

```
用户对话 → format_memory_for_injection()
                │
                ├── 1. 按 decay score 排序 facts
                │
                ├── 2. 取 top-k facts（受 token 限制）
                │
                └── 3. 格式化为 <memory> XML 注入 system prompt
```

### 1.3 问题分析

| 问题 | 描述 | 影响 |
|------|------|------|
| **无相关性筛选** | 只按 decay score 排序，不考虑当前对话内容 | 注入不相关 facts，浪费 token |
| **语义鸿沟** | "爬虫" ≠ "spider" ≠ "web scraping" | 相关 facts 可能被漏掉 |
| **类别无区分** | 所有 facts 同等对待 | 代码问题可能注入学习目标等不相关 facts |

#### 问题示例

```
场景: 用户说 "帮我写个 login API"

当前行为:
┌────────────────────────────────────────────────────────────────────┐
│ 注入的 Facts (按 decay score 排序)                                 │
├────────────────────────────────────────────────────────────────────┤
│ 1. "用户正在学习 Rust" (score: 0.85) ← 不相关                      │
│ 2. "用户住在上海" (score: 0.80) ← 不相关                           │
│ 3. "用户偏好 TypeScript" (score: 0.75) ← 相关但排在后面            │
│ 4. "用户喜欢 RESTful 风格" (score: 0.70) ← 相关但排在后面          │
└────────────────────────────────────────────────────────────────────┘

期望行为:
┌────────────────────────────────────────────────────────────────────┐
│ 注入的 Facts (按相关性 + decay 排序)                               │
├────────────────────────────────────────────────────────────────────┤
│ 1. "用户偏好 TypeScript" ← 相关 (技术栈)                           │
│ 2. "用户喜欢 RESTful 风格" ← 相关 (API 风格)                       │
│ 3. "用户是全栈开发者" ← 相关 (开发背景)                            │
│ 4. "用户正在学习 Rust" ← 不相关，排在后面                          │
└────────────────────────────────────────────────────────────────────┘
```

---

## 2. 解决方案设计

### 2.1 方案选型

| 方案 | 复杂度 | 依赖 | 效果 | NexusAgent 适用性 |
|------|--------|------|------|-----------------|
| **A: 增强关键词** | ⭐ | 无 | ⭐⭐ | 基础优化 |
| **B: 混合匹配** | ⭐⭐ | 无 | ⭐⭐⭐⭐ | ✅ 推荐 |
| **C: 向量匹配** | ⭐⭐⭐ | sentence-transformers | ⭐⭐⭐⭐⭐ | 可选升级 |
| **D: 向量数据库** | ⭐⭐⭐⭐ | chromadb/milvus | ⭐⭐⭐⭐⭐ | 过度设计 |

**选择**: 方案 B（混合匹配），原因：
1. 无额外依赖，部署简单
2. NexusAgent facts 数量 < 100，混合匹配足够
3. 可后续升级到向量匹配

### 2.2 混合匹配架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                    混合匹配检索架构                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   用户输入: "帮我写个 login API"                                    │
│       │                                                             │
│       ▼                                                             │
│   ┌─────────────────────────────────────────────────────────────┐   │
│   │                    关键词提取层                              │   │
│   │                                                             │   │
│   │   1. 分词 (中英文)                                          │   │
│   │   2. 过滤停用词                                              │   │
│   │   3. 同义词扩展                                              │   │
│   │                                                             │   │
│   │   输出: ["login", "api", "auth", "rest", "写"]              │   │
│   └─────────────────────────────────────────────────────────────┘   │
│       │                                                             │
│       ▼                                                             │
│   ┌─────────────────────────────────────────────────────────────┐   │
│   │                    场景识别层                                │   │
│   │                                                             │   │
│   │   根据关键词判断当前场景:                                     │   │
│   │   - 代码编写: "写", "实现", "开发", "implement"             │   │
│   │   - 问题调试: "bug", "错误", "fix", "debug"                 │   │
│   │   - 技术咨询: "哪个", "比较", "vs", "区别"                  │   │
│   │   - 学习相关: "学习", "怎么", "如何", "tutorial"            │   │
│   │                                                             │   │
│   │   输出: scene = "code_writing"                              │   │
│   └─────────────────────────────────────────────────────────────┘   │
│       │                                                             │
│       ▼                                                             │
│   ┌─────────────────────────────────────────────────────────────┐   │
│   │                    综合评分层                                │   │
│   │                                                             │   │
│   │   对每个 fact 计算:                                         │   │
│   │                                                             │   │
│   │   score = w1 * keyword_score      # 关键词匹配度            │   │
│   │         + w2 * category_score     # 类别相关性              │   │
│   │         + w3 * decay_score        # 衰减分数                │   │
│   │                                                             │   │
│   │   默认权重: w1=0.5, w2=0.3, w3=0.2                         │   │
│   └─────────────────────────────────────────────────────────────┘   │
│       │                                                             │
│       ▼                                                             │
│   ┌─────────────────────────────────────────────────────────────┐   │
│   │                    排序输出层                                │   │
│   │                                                             │   │
│   │   1. 按 score 降序排序                                      │   │
│   │   2. 过滤 score < threshold 的 facts                        │   │
│   │   3. 保证最少返回 min_facts 条                               │   │
│   │   4. 格式化注入 system prompt                               │   │
│   └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 3. 详细设计

### 3.1 关键词提取层

#### 3.1.1 分词策略

```python
# 中英文混合分词
def tokenize(text: str) -> list[str]:
    tokens = []

    # 英文单词 (2+ 字母)
    english = re.findall(r"[a-zA-Z]{2,}", text.lower())
    tokens.extend(english)

    # 中文词汇 (2+ 字符)
    chinese = re.findall(r"[\u4e00-\u9fff]{2,}", text)
    tokens.extend(chinese)

    # 技术术语 (驼峰、下划线、连字符)
    tech_terms = re.findall(r"[a-zA-Z]+[_\-][a-zA-Z]+", text)
    tokens.extend(tech_terms.lower() for tech_terms in tech_terms)

    return tokens
```

#### 3.1.2 同义词词典

```python
# 技术领域同义词词典
TECH_SYNONYMS = {
    # === 编程语言 ===
    "python": ["python", "py", "python3", "pip", "django", "flask"],
    "typescript": ["typescript", "ts", "tsx", "tsc"],
    "javascript": ["javascript", "js", "jsx", "node", "nodejs"],
    "rust": ["rust", "rustlang", "cargo", "rs"],
    "go": ["go", "golang", "go语言"],
    "java": ["java", "jdk", "jvm", "spring"],
    "c++": ["cpp", "c++", "cplusplus"],

    # === Web 开发 ===
    "api": ["api", "rest", "restful", "graphql", "endpoint", "接口"],
    "frontend": ["frontend", "前端", "ui", "web", "client"],
    "backend": ["backend", "后端", "server", "服务端"],
    "database": ["database", "db", "数据库", "sql", "mysql", "postgres"],

    # === 认证相关 ===
    "login": ["login", "signin", "登录", "登陆", "auth", "authentication"],
    "register": ["register", "signup", "注册", "注册"],
    "password": ["password", "pwd", "密码", "口令"],

    # === 爬虫相关 ===
    "爬虫": ["爬虫", "spider", "crawler", "scraping", "爬取", "抓取"],

    # === 开发动作 ===
    "写": ["写", "编写", "实现", "开发", "implement", "write", "code"],
    "调试": ["调试", "debug", "修复", "fix", "解决", "排错"],
    "测试": ["测试", "test", "testing", "单元测试", "unittest"],

    # === 代码风格 ===
    "简洁": ["简洁", "简单", "clean", "minimal", "精简"],
    "优雅": ["优雅", "elegant", "beautiful", "规范"],
}

def expand_keywords(keywords: list[str]) -> list[str]:
    """扩展关键词到同义词集合"""
    expanded = set()
    for kw in keywords:
        expanded.add(kw)
        for key, synonyms in TECH_SYNONYMS.items():
            if kw in synonyms:
                expanded.update(synonyms)
    return list(expanded)
```

#### 3.1.3 停用词表

```python
# 中英文停用词
STOP_WORDS = {
    # English
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "i", "you", "he", "she", "it", "we", "they", "my", "your",
    "this", "that", "these", "those", "what", "which", "who",
    "and", "but", "or", "if", "then", "because", "as", "of", "at",
    "by", "for", "with", "about", "from", "to", "in", "out", "on",
    "get", "got", "make", "made", "go", "going", "come", "coming",
    "want", "like", "know", "think", "say", "tell", "ask", "try",

    # 中文
    "的", "是", "在", "了", "和", "与", "或", "也", "都", "就",
    "这", "那", "有", "没", "不", "会", "能", "要", "想", "把",
    "我", "你", "他", "她", "它", "们", "什么", "怎么", "为什么",
    "可以", "一下", "一个", "一些", "这种", "那种", "已经", "还是",
    "如果", "但是", "因为", "所以", "然后", "接着", "帮我", "请",
}
```

### 3.2 场景识别层

#### 3.2.1 场景定义

```python
class SceneType(Enum):
    """用户对话场景类型"""
    CODE_WRITING = "code_writing"      # 代码编写
    DEBUGGING = "debugging"            # 问题调试
    TECH_CONSULT = "tech_consult"      # 技术咨询
    LEARNING = "learning"              # 学习相关
    GENERAL = "general"                # 通用对话

# 场景特征词
SCENE_INDICATORS = {
    SceneType.CODE_WRITING: [
        "写", "编写", "实现", "开发", "创建", "生成", "implement",
        "write", "create", "build", "develop", "代码", "函数", "api"
    ],
    SceneType.DEBUGGING: [
        "bug", "错误", "fix", "debug", "修复", "解决", "问题",
        "报错", "异常", "不工作", "crash", "fail", "失败"
    ],
    SceneType.TECH_CONSULT: [
        "哪个", "比较", "vs", "区别", "对比", "选择", "哪个好",
        "difference", "compare", "which", "better", "推荐"
    ],
    SceneType.LEARNING: [
        "学习", "怎么", "如何", "教程", "入门", "tutorial",
        "learn", "how", "guide", "开始", "基础"
    ],
}

def detect_scene(context: str) -> SceneType:
    """检测当前对话场景"""
    context_lower = context.lower()

    scores = {}
    for scene, indicators in SCENE_INDICATORS.items():
        score = sum(1 for ind in indicators if ind in context_lower)
        scores[scene] = score

    # 返回得分最高的场景，默认 GENERAL
    best_scene = max(scores, key=scores.get)
    return best_scene if scores[best_scene] > 0 else SceneType.GENERAL
```

#### 3.2.2 场景与 Fact 类别映射

```python
# 不同场景下，各类别 fact 的权重加成
SCENE_CATEGORY_BOOST = {
    SceneType.CODE_WRITING: {
        "preference": 1.5,   # 技术偏好很重要
        "knowledge": 1.3,    # 技术知识相关
        "context": 1.0,      # 背景信息一般
        "behavior": 1.0,     # 行为习惯一般
        "goal": 0.7,         # 学习目标不太相关
    },
    SceneType.DEBUGGING: {
        "preference": 1.2,
        "knowledge": 1.5,    # 技术知识很重要
        "context": 1.0,
        "behavior": 1.0,
        "goal": 0.5,
    },
    SceneType.TECH_CONSULT: {
        "preference": 1.5,   # 偏好很重要
        "knowledge": 1.3,
        "context": 1.0,
        "behavior": 0.8,
        "goal": 0.7,
    },
    SceneType.LEARNING: {
        "preference": 1.0,
        "knowledge": 1.3,
        "context": 0.8,
        "behavior": 0.8,
        "goal": 1.5,         # 学习目标很重要
    },
    SceneType.GENERAL: {
        "preference": 1.0,
        "knowledge": 1.0,
        "context": 1.0,
        "behavior": 1.0,
        "goal": 1.0,
    },
}
```

### 3.3 综合评分层

#### 3.3.1 评分公式

```
final_score = w_keyword * keyword_score
            + w_category * category_score
            + w_decay * decay_score

其中:
- keyword_score: 关键词匹配度 [0, 1]
- category_score: 类别相关性 [0, 1]
- decay_score: 衰减分数 [0, 1]

默认权重:
- w_keyword = 0.5  (关键词匹配最重要)
- w_category = 0.3 (类别相关性次之)
- w_decay = 0.2    (衰减分数保底)
```

#### 3.3.2 关键词匹配分数计算

```python
def calculate_keyword_score(fact: dict, expanded_keywords: list[str]) -> float:
    """计算关键词匹配分数"""

    fact_content = fact.get("content", "").lower()
    if not fact_content:
        return 0.0

    # 计算匹配的关键词数量
    matches = sum(1 for kw in expanded_keywords if kw in fact_content)

    if matches == 0:
        return 0.0

    # 匹配比例
    match_ratio = matches / len(expanded_keywords)

    # 多匹配加成
    if matches >= 3:
        match_ratio *= 1.5
    elif matches >= 2:
        match_ratio *= 1.2

    return min(1.0, match_ratio)
```

#### 3.3.3 类别相关性分数计算

```python
def calculate_category_score(fact: dict, scene: SceneType) -> float:
    """计算类别相关性分数"""

    category = fact.get("category", "context")
    boost = SCENE_CATEGORY_BOOST.get(scene, {}).get(category, 1.0)

    # 将 boost 转换为 [0, 1] 范围的分数
    # boost: 0.5 ~ 1.5 → score: 0.33 ~ 1.0
    score = (boost - 0.5) / 1.0
    return max(0.0, min(1.0, score))
```

### 3.4 配置项设计

```python
# memory_config.py 新增配置项

class RetrievalConfig(BaseModel):
    """检索优化配置"""

    # 是否启用混合匹配
    hybrid_matching_enabled: bool = True

    # 评分权重
    keyword_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    category_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    decay_weight: float = Field(default=0.2, ge=0.0, le=1.0)

    # 过滤阈值
    min_relevance_score: float = Field(default=0.1, ge=0.0, le=1.0)
    min_facts_to_inject: int = Field(default=3, ge=1, le=10)

    # 关键词配置
    max_keywords: int = Field(default=20, ge=5, le=50)
    enable_synonym_expansion: bool = True
```

---

## 4. 接口设计

### 4.1 核心接口

```python
# memory/retrieval.py

def retrieve_relevant_facts(
    memory_data: dict[str, Any],
    current_context: str,
    max_facts: int = 15,
    config: RetrievalConfig | None = None,
) -> list[dict[str, Any]]:
    """检索与当前上下文相关的 facts

    Args:
        memory_data: 完整的 memory 数据
        current_context: 当前用户输入/对话上下文
        max_facts: 最多返回的 facts 数量
        config: 检索配置

    Returns:
        按相关性排序的 facts 列表
    """
    pass

def format_memory_with_relevance(
    memory_data: dict[str, Any],
    current_context: str,
    max_tokens: int = 2000,
    config: RetrievalConfig | None = None,
) -> tuple[str, list[str]]:
    """格式化记忆用于注入（带相关性筛选）

    Args:
        memory_data: 完整的 memory 数据
        current_context: 当前用户输入
        max_tokens: 最大 token 数
        config: 检索配置

    Returns:
        (格式化的记忆字符串, 注入的 fact IDs)
    """
    pass
```

### 4.2 集成点

```python
# 方式 1: 在 _get_memory_context 中使用（推荐）
def _get_memory_context(current_messages: list) -> str:
    current_context = extract_last_user_message(current_messages)
    memory_content, fact_ids = format_memory_with_relevance(
        memory_data,
        current_context=current_context,  # 传入当前上下文
        max_tokens=config.max_injection_tokens,
    )
    ...

# 方式 2: 在 middleware 中动态注入
class RelevantMemoryMiddleware(AgentMiddleware):
    def before_model(self, state, runtime):
        # 根据当前消息动态注入相关记忆
        ...
```

---

## 5. 测试策略

### 5.1 单元测试

```python
# tests/test_memory_retrieval.py

class TestKeywordExtraction:
    def test_english_keywords(self):
        """英文关键词提取"""
        keywords = _extract_keywords("Help me write a Python API")
        assert "python" in keywords
        assert "api" in keywords

    def test_chinese_keywords(self):
        """中文关键词提取"""
        keywords = _extract_keywords("帮我写个爬虫脚本")
        assert "爬虫" in keywords
        assert "脚本" in keywords

    def test_mixed_keywords(self):
        """中英混合关键词提取"""
        keywords = _extract_keywords("用 Python 写个 login API")
        assert "python" in keywords
        assert "login" in keywords
        assert "api" in keywords


class TestSynonymExpansion:
    def test_python_synonyms(self):
        """Python 同义词扩展"""
        expanded = expand_keywords(["python"])
        assert "py" in expanded
        assert "python3" in expanded

    def test_login_synonyms(self):
        """登录同义词扩展"""
        expanded = expand_keywords(["login"])
        assert "auth" in expanded
        assert "登录" in expanded


class TestSceneDetection:
    def test_code_writing_scene(self):
        """代码编写场景检测"""
        scene = detect_scene("帮我写个登录接口")
        assert scene == SceneType.CODE_WRITING

    def test_debugging_scene(self):
        """调试场景检测"""
        scene = detect_scene("这个 bug 怎么修")
        assert scene == SceneType.DEBUGGING

    def test_learning_scene(self):
        """学习场景检测"""
        scene = detect_scene("怎么学习 Rust")
        assert scene == SceneType.LEARNING


class TestScoring:
    def test_keyword_score_calculation(self):
        """关键词分数计算"""
        fact = {"content": "用户偏好 TypeScript 开发"}
        keywords = ["typescript", "开发"]
        score = calculate_keyword_score(fact, keywords)
        assert score > 0

    def test_category_score_for_code_scene(self):
        """代码场景下类别分数"""
        fact = {"category": "preference", "content": "..."}
        score = calculate_category_score(fact, SceneType.CODE_WRITING)
        assert score > 0.5  # preference 在代码场景有权重加成


class TestEndToEnd:
    def test_retrieve_relevant_facts(self):
        """端到端检索测试"""
        memory_data = {
            "facts": [
                {"id": "1", "content": "用户偏好 TypeScript", "category": "preference"},
                {"id": "2", "content": "用户住在上海", "category": "context"},
                {"id": "3", "content": "用户正在学习 Rust", "category": "goal"},
            ]
        }

        context = "帮我写个 TypeScript 项目"
        facts = retrieve_relevant_facts(memory_data, context)

        # TypeScript 偏好应该排在前面
        assert facts[0]["id"] == "1"
```

### 5.2 集成测试

```python
# tests/test_memory_injection_integration.py

class TestMemoryInjection:
    def test_injection_with_relevance(self):
        """带相关性的记忆注入"""
        # 模拟真实场景
        memory_data = load_test_memory()
        context = "帮我用 TypeScript 写个 REST API"

        result, fact_ids = format_memory_with_relevance(
            memory_data,
            current_context=context,
        )

        # 验证注入的内容包含相关 facts
        assert "TypeScript" in result or "typescript" in result.lower()

    def test_injection_token_limit(self):
        """Token 限制测试"""
        memory_data = create_large_memory(100)  # 100 条 facts
        context = "写代码"

        result, fact_ids = format_memory_with_relevance(
            memory_data,
            current_context=context,
            max_tokens=500,
        )

        # 验证 token 限制生效
        assert _count_tokens(result) <= 500
```

---

## 6. 实施计划

### 6.1 阶段划分

| 阶段 | 内容 | 工作量 | 优先级 |
|------|------|--------|--------|
| **Phase 1** | 关键词提取 + 同义词扩展 | 2h | P0 |
| **Phase 2** | 场景识别 + 类别权重 | 2h | P0 |
| **Phase 3** | 综合评分 + 排序 | 2h | P0 |
| **Phase 4** | 配置项 + 测试 | 2h | P1 |
| **Phase 5** | 文档 + Code Review | 1h | P1 |

### 6.2 文件变更

| 文件 | 变更类型 | 说明 |
|------|----------|------|
| `memory/retrieval.py` | 新增 | 检索优化核心逻辑 |
| `memory/prompt.py` | 修改 | 集成检索优化 |
| `config/memory_config.py` | 修改 | 新增配置项 |
| `tests/test_memory_retrieval.py` | 新增 | 单元测试 |

---

## 7. 后续优化方向

### 7.1 短期（1-2 周）

- [ ] 收集用户反馈，调整同义词词典
- [ ] 优化场景识别准确率
- [ ] 添加更多测试用例

### 7.2 中期（1-2 月）

- [ ] 引入轻量级向量匹配（sentence-transformers）
- [ ] 支持用户自定义同义词
- [ ] 添加检索效果监控

### 7.3 长期（3+ 月）

- [ ] 考虑引入向量数据库（如 facts 数量 > 500）
- [ ] 支持多模态记忆（图片、文件）
- [ ] 个性化检索权重学习

---

## 8. 附录

### 8.1 完整同义词词典

见 [TECH_SYNONYMS](#312-同义词词典)

### 8.2 参考资料

- [Mem0: Memory Architecture](https://docs.mem0.ai/)
- [Zep: Knowledge Graph Memory](https://www.getzep.com/docs)
- [Letta/MemGPT: Hierarchical Memory](https://letta.com/)

---

## 9. 变更记录

| 版本 | 日期 | 变更内容 |
|------|------|----------|
| v1.0 | 2026-03-23 | 初始版本 |
