"""Memory retrieval optimization with hybrid matching.

This module implements a hybrid matching approach for memory retrieval:
- Keyword extraction with synonym expansion
- Scene detection for context-aware retrieval
- Combined scoring: keyword (50%) + category (30%) + decay (20%)
"""

import re
from enum import Enum
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from src.config.memory_config import MemoryConfig


class SceneType(Enum):
    """User conversation scene types."""

    CODE_WRITING = "code_writing"
    DEBUGGING = "debugging"
    TECH_CONSULT = "tech_consult"
    LEARNING = "learning"
    GENERAL = "general"


# ---------------------------------------------------------------------------
# Synonym Dictionary
# ---------------------------------------------------------------------------

# Technical domain synonym dictionary
TECH_SYNONYMS: dict[str, list[str]] = {
    # Programming languages
    "python": ["python", "py", "python3", "pip", "django", "flask"],
    "typescript": ["typescript", "ts", "tsx", "tsc"],
    "javascript": ["javascript", "js", "jsx", "node", "nodejs"],
    "rust": ["rust", "rustlang", "cargo", "rs"],
    "go": ["go", "golang", "go语言"],
    "java": ["java", "jdk", "jvm", "spring"],
    "c++": ["cpp", "c++", "cplusplus"],
    # Web development
    "api": ["api", "rest", "restful", "graphql", "endpoint", "接口"],
    "frontend": ["frontend", "前端", "ui", "web", "client"],
    "backend": ["backend", "后端", "server", "服务端"],
    "database": ["database", "db", "数据库", "sql", "mysql", "postgres"],
    # Authentication
    "login": ["login", "signin", "登录", "登陆", "auth", "authentication"],
    "register": ["register", "signup", "注册"],
    "password": ["password", "pwd", "密码", "口令"],
    # Web scraping
    "爬虫": ["爬虫", "spider", "crawler", "scraping", "爬取", "抓取"],
    # Development actions
    "写": ["写", "编写", "实现", "开发", "implement", "write", "code"],
    "调试": ["调试", "debug", "修复", "fix", "解决", "排错"],
    "测试": ["测试", "test", "testing", "单元测试", "unittest"],
    # Code style
    "简洁": ["简洁", "简单", "clean", "minimal", "精简"],
    "优雅": ["优雅", "elegant", "beautiful", "规范"],
}

# Scene indicator keywords
SCENE_INDICATORS: dict[SceneType, list[str]] = {
    SceneType.CODE_WRITING: [
        "写",
        "编写",
        "实现",
        "开发",
        "创建",
        "生成",
        "implement",
        "write",
        "create",
        "build",
        "develop",
        "代码",
        "函数",
        "api",
    ],
    SceneType.DEBUGGING: [
        "bug",
        "错误",
        "fix",
        "debug",
        "修复",
        "解决",
        "问题",
        "报错",
        "异常",
        "不工作",
        "crash",
        "fail",
        "失败",
    ],
    SceneType.TECH_CONSULT: [
        "哪个",
        "比较",
        "vs",
        "区别",
        "对比",
        "选择",
        "哪个好",
        "difference",
        "compare",
        "which",
        "better",
        "推荐",
    ],
    SceneType.LEARNING: [
        "学习",
        "怎么",
        "如何",
        "教程",
        "入门",
        "tutorial",
        "learn",
        "how",
        "guide",
        "开始",
        "基础",
    ],
}

# Scene-category boost weights
SCENE_CATEGORY_BOOST: dict[SceneType, dict[str, float]] = {
    SceneType.CODE_WRITING: {
        "preference": 1.5,
        "knowledge": 1.3,
        "context": 1.0,
        "behavior": 1.0,
        "goal": 0.7,
    },
    SceneType.DEBUGGING: {
        "preference": 1.2,
        "knowledge": 1.5,
        "context": 1.0,
        "behavior": 1.0,
        "goal": 0.5,
    },
    SceneType.TECH_CONSULT: {
        "preference": 1.5,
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
        "goal": 1.5,
    },
    SceneType.GENERAL: {
        "preference": 1.0,
        "knowledge": 1.0,
        "context": 1.0,
        "behavior": 1.0,
        "goal": 1.0,
    },
}

# Stop words for keyword filtering
STOP_WORDS: frozenset[str] = frozenset([
    # English
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "shall", "can", "need", "dare",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
    "us", "them", "my", "your", "his", "its", "our", "their",
    "this", "that", "these", "those", "what", "which", "who", "whom",
    "when", "where", "why", "how", "all", "each", "every", "both",
    "few", "more", "most", "other", "some", "any", "no", "not",
    "only", "own", "same", "so", "than", "too", "very", "just",
    "and", "but", "or", "if", "then", "because", "as", "of", "at",
    "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "once", "here", "there", "all", "such",
    "get", "got", "getting", "make", "made", "making", "go", "going",
    "come", "coming", "take", "taking", "give", "giving", "use", "using",
    "want", "wanted", "like", "liked", "know", "knew", "think", "thought",
    "say", "said", "tell", "told", "ask", "asked", "try", "tried",
    "help", "helped", "let", "put", "keep", "kept", "feel", "felt",
    "me", "him", "her", "us", "them", "myself", "yourself", "itself",
    # Chinese
    "的", "是", "在", "了", "和", "与", "或", "也", "都", "就",
    "这", "那", "有", "没", "不", "会", "能", "要", "想", "把",
    "我", "你", "他", "她", "它", "们", "我们", "你们", "他们",
    "什么", "怎么", "为什么", "哪里", "哪个", "如何", "多少",
    "可以", "一下", "一个", "一些", "这种", "那种", "这样", "那样",
    "已经", "还是", "如果", "但是", "因为", "所以", "然后", "接着",
    "帮我", "请", "麻烦", "能否", "是否", "有没有",
])


def _get_retrieval_config(config: "MemoryConfig | None" = None) -> "MemoryConfig":
    """Get retrieval configuration, falling back to global memory config."""
    if config is not None:
        return config
    from src.config.memory_config import get_memory_config

    return get_memory_config()


# ---------------------------------------------------------------------------
# Keyword Extraction
# ---------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """Tokenize text into keywords (English + Chinese + tech terms).

    Args:
        text: Input text to tokenize.

    Returns:
        List of lowercase tokens.
    """
    tokens: list[str] = []

    # English words (2+ letters)
    english_words = re.findall(r"[a-zA-Z]{2,}", text.lower())
    tokens.extend(english_words)

    # Chinese character sequences (2+ chars)
    chinese_words = re.findall(r"[\u4e00-\u9fff]{2,}", text)
    tokens.extend(chinese_words)

    # Tech terms with separators (camelCase, snake_case, kebab-case)
    tech_terms = re.findall(r"[a-zA-Z]+[_\-][a-zA-Z]+", text)
    tokens.extend(term.lower() for term in tech_terms)

    return tokens


def expand_keywords(keywords: list[str], synonym_dict: dict[str, list[str]] | None = None) -> list[str]:
    """Expand keywords to include synonyms.

    Args:
        keywords: List of original keywords.
        synonym_dict: Optional custom synonym dictionary.

    Returns:
        Expanded list of keywords including synonyms.
    """
    if synonym_dict is None:
        synonym_dict = TECH_SYNONYMS

    expanded = set()
    for kw in keywords:
        kw_lower = kw.lower()
        expanded.add(kw_lower)
        for key, synonyms in synonym_dict.items():
            if kw_lower in [s.lower() for s in synonyms]:
                expanded.update(s.lower() for s in synonyms)

    return list(expanded)


def extract_keywords(
    text: str,
    min_length: int = 2,
    max_keywords: int = 20,
    expand_synonyms: bool = True,
) -> list[str]:
    """Extract meaningful keywords from text for relevance matching.

    Args:
        text: Input text to extract keywords from.
        min_length: Minimum keyword length.
        max_keywords: Maximum number of keywords to return.
        expand_synonyms: Whether to expand keywords with synonyms.

    Returns:
        List of lowercase keywords sorted by frequency.
    """
    # Tokenize
    tokens = tokenize(text)

    # Filter stop words and count frequency
    word_freq: dict[str, int] = {}
    for word in tokens:
        if word not in STOP_WORDS and len(word) >= min_length:
            word_freq[word] = word_freq.get(word, 0) + 1

    # Sort by frequency and take top keywords
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    keywords = [word for word, _ in sorted_words[:max_keywords]]

    # Expand with synonyms if enabled
    if expand_synonyms and keywords:
        keywords = expand_keywords(keywords)

    return keywords


# ---------------------------------------------------------------------------
# Scene Detection
# ---------------------------------------------------------------------------


def detect_scene(context: str) -> SceneType:
    """Detect the current conversation scene type.

    Args:
        context: Current conversation context.

    Returns:
        Detected SceneType (defaults to GENERAL if no match).
    """
    context_lower = context.lower()

    scores: dict[SceneType, int] = {}
    for scene, indicators in SCENE_INDICATORS.items():
        score = sum(1 for ind in indicators if ind in context_lower)
        scores[scene] = score

    # Return highest scoring scene, default to GENERAL
    best_scene = max(scores, key=scores.get)
    return best_scene if scores[best_scene] > 0 else SceneType.GENERAL


# ---------------------------------------------------------------------------
# Scoring Functions
# ---------------------------------------------------------------------------


def calculate_keyword_score(fact: dict[str, Any], expanded_keywords: list[str]) -> float:
    """Calculate keyword matching score for a fact.

    Args:
        fact: Fact dictionary with 'content' field.
        expanded_keywords: List of expanded keywords.

    Returns:
        Keyword score (0.0 to 1.0).
    """
    if not expanded_keywords:
        return 1.0  # No keywords means no filtering

    fact_content = fact.get("content", "").lower()
    if not fact_content:
        return 0.0

    # Count keyword matches
    matches = sum(1 for kw in expanded_keywords if kw.lower() in fact_content)

    if matches == 0:
        return 0.0

    # Match ratio
    match_ratio = matches / len(expanded_keywords)

    # Multi-match boost
    if matches >= 3:
        match_ratio *= 1.5
    elif matches >= 2:
        match_ratio *= 1.2

    return min(1.0, match_ratio)


def calculate_category_score(fact: dict[str, Any], scene: SceneType) -> float:
    """Calculate category relevance score for a fact.

    Args:
        fact: Fact dictionary with 'category' field.
        scene: Current conversation scene type.

    Returns:
        Category score (0.0 to 1.0).
    """
    category = fact.get("category", "context")
    boost = SCENE_CATEGORY_BOOST.get(scene, {}).get(category, 1.0)

    # Convert boost (0.5 ~ 1.5) to score (0.0 ~ 1.0)
    # boost 1.0 = score 0.5, boost 1.5 = score 1.0, boost 0.5 = score 0.0
    score = (boost - 0.5) / 1.0
    return max(0.0, min(1.0, score))


def calculate_decay_score(fact: dict[str, Any]) -> float:
    """Get decay score for a fact.

    Args:
        fact: Fact dictionary with optional 'decay' field.

    Returns:
        Decay score (0.0 to 1.0).
    """
    decay_data = fact.get("decay", {})
    if decay_data:
        return decay_data.get("currentScore", fact.get("confidence", 0.5))
    return fact.get("confidence", 0.5)


def calculate_combined_score(
    fact: dict[str, Any],
    expanded_keywords: list[str],
    scene: SceneType,
    config: "MemoryConfig | None" = None,
) -> float:
    """Calculate combined relevance score for a fact.

    Formula:
        score = w_keyword * keyword_score + w_category * category_score + w_decay * decay_score

    Args:
        fact: Fact dictionary.
        expanded_keywords: Expanded keywords from current context.
        scene: Current conversation scene.
        config: Memory configuration with retrieval settings.

    Returns:
        Combined score (0.0 to 1.0).
    """
    config = _get_retrieval_config(config)

    keyword_score = calculate_keyword_score(fact, expanded_keywords)
    category_score = calculate_category_score(fact, scene)
    decay_score = calculate_decay_score(fact)

    return (
        config.retrieval_keyword_weight * keyword_score
        + config.retrieval_category_weight * category_score
        + config.retrieval_decay_weight * decay_score
    )


# ---------------------------------------------------------------------------
# Main Retrieval Functions
# ---------------------------------------------------------------------------


def retrieve_relevant_facts(
    memory_data: dict[str, Any],
    current_context: str,
    max_facts: int = 15,
    config: "MemoryConfig | None" = None,
) -> list[dict[str, Any]]:
    """Retrieve facts relevant to the current context.

    Args:
        memory_data: Complete memory data dictionary.
        current_context: Current user input/conversation context.
        max_facts: Maximum number of facts to return.
        config: Memory configuration with retrieval settings.

    Returns:
        List of relevant facts sorted by combined score.
    """
    config = _get_retrieval_config(config)

    if not config.retrieval_hybrid_enabled:
        # Fall back to decay-only sorting
        facts = memory_data.get("facts", [])
        return sorted(facts, key=calculate_decay_score, reverse=True)[:max_facts]

    # Extract keywords from context
    keywords = extract_keywords(
        current_context,
        max_keywords=config.retrieval_max_keywords,
        expand_synonyms=config.retrieval_synonym_expansion,
    )

    # Detect scene
    scene = detect_scene(current_context)

    # Get all facts
    facts = memory_data.get("facts", [])
    if not facts:
        return []

    # Calculate scores for each fact
    scored_facts: list[tuple[dict[str, Any], float]] = []
    for fact in facts:
        score = calculate_combined_score(fact, keywords, scene, config)
        scored_facts.append((fact, score))

    # Sort by score descending
    scored_facts.sort(key=lambda x: x[1], reverse=True)

    # Filter by minimum relevance score
    filtered_facts = [
        (fact, score) for fact, score in scored_facts
        if score >= config.retrieval_min_score
    ]

    # Ensure minimum facts are returned
    if len(filtered_facts) < config.retrieval_min_facts:
        # Fall back to top facts by decay score
        filtered_facts = scored_facts[:max(config.retrieval_min_facts, max_facts)]

    # Return top facts
    return [fact for fact, _ in filtered_facts[:max_facts]]


def format_memory_with_relevance(
    memory_data: dict[str, Any],
    current_context: str,
    max_tokens: int = 2000,
    config: "MemoryConfig | None" = None,
) -> tuple[str, list[str]]:
    """Format memory for injection with relevance-based retrieval.

    This function combines the hybrid retrieval with the existing formatting
    logic to provide context-aware memory injection.

    Args:
        memory_data: Complete memory data dictionary.
        current_context: Current user input/conversation context.
        max_tokens: Maximum tokens for the formatted output.
        config: Memory configuration with retrieval settings.

    Returns:
        Tuple of (formatted memory string, list of injected fact IDs).
    """
    from src.agents.memory.prompt import _count_tokens

    config = _get_retrieval_config(config)

    if not memory_data:
        return "", []

    sections: list[str] = []
    injected_fact_ids: list[str] = []

    # Format user context (always included)
    user_data = memory_data.get("user", {})
    if user_data:
        user_sections: list[str] = []

        work_ctx = user_data.get("workContext", {})
        if work_ctx.get("summary"):
            user_sections.append(f"Work: {work_ctx['summary']}")

        personal_ctx = user_data.get("personalContext", {})
        if personal_ctx.get("summary"):
            user_sections.append(f"Personal: {personal_ctx['summary']}")

        top_of_mind = user_data.get("topOfMind", {})
        if top_of_mind.get("summary"):
            user_sections.append(f"Current Focus: {top_of_mind['summary']}")

        if user_sections:
            sections.append("User Context:\n" + "\n".join(f"- {s}" for s in user_sections))

    # Format history (always included)
    history_data = memory_data.get("history", {})
    if history_data:
        history_sections: list[str] = []

        recent = history_data.get("recentMonths", {})
        if recent.get("summary"):
            history_sections.append(f"Recent: {recent['summary']}")

        earlier = history_data.get("earlierContext", {})
        if earlier.get("summary"):
            history_sections.append(f"Earlier: {earlier['summary']}")

        if history_sections:
            sections.append("History:\n" + "\n".join(f"- {s}" for s in history_sections))

    # Retrieve relevant facts
    relevant_facts = retrieve_relevant_facts(
        memory_data,
        current_context,
        max_facts=15,
        config=config,
    )

    # Format facts
    if relevant_facts:
        fact_lines: list[str] = []
        for f in relevant_facts:
            fact_lines.append(f"- [{f.get('category', 'context')}] {f.get('content', '')}")
            fact_id = f.get("id", "")
            if fact_id:
                injected_fact_ids.append(fact_id)

        if fact_lines:
            sections.append("Key Facts:\n" + "\n".join(fact_lines))

    if not sections:
        return "", []

    result = "\n\n".join(sections)

    # Truncate to token limit
    token_count = _count_tokens(result)
    if token_count > max_tokens:
        char_per_token = len(result) / token_count
        target_chars = int(max_tokens * char_per_token * 0.95)
        result = result[:target_chars] + "\n..."
        # Keep only fact IDs that appear in truncated result
        injected_fact_ids = [fid for fid in injected_fact_ids if fid and fid in result]

    return result, injected_fact_ids
