# Nexus Backend

Nexus 是一个基于 LangGraph 的 AI 超级代理，具有沙箱执行、持久记忆和可扩展的工具集成。后端使 AI 代理能够执行代码、浏览网络、管理文件、将任务委托给子代理，并在隔离的、每线程环境中跨对话保留上下文。

---

## 架构

```
                        ┌──────────────────────────────────────┐
                        │          Nginx (Port 2026)           │
                        │      Unified reverse proxy           │
                        └───────┬──────────────────┬───────────┘
                                │                  │
              /api/langgraph/*  │                  │  /api/* (other)
                                ▼                  ▼
               ┌────────────────────┐  ┌────────────────────────┐
               │ LangGraph Server   │  │   Gateway API (8001)   │
               │    (Port 2024)     │  │   FastAPI REST         │
               │                    │  │                        │
               │ ┌────────────────┐ │  │ Models, MCP, Skills,   │
               │ │  Lead Agent    │ │  │ Memory, Uploads,       │
               │ │  ┌──────────┐  │ │  │ Artifacts              │
               │ │  │Middleware│  │ │  └────────────────────────┘
               │ │  │  Chain   │  │ │
               │ │  └──────────┘  │ │
               │ │  ┌──────────┐  │ │
               │ │  │  Tools   │  │ │
               │ │  └──────────┘  │ │
               │ │  ┌──────────┐  │ │
               │ │  │Subagents │  │ │
               │ │  └──────────┘  │ │
               │ └────────────────┘ │
               └────────────────────┘
```

**请求路由** (通过 Nginx)：
- `/api/langgraph/*` → LangGraph Server - 代理交互、线程、流式传输
- `/api/*` (其他) → Gateway API - 模型、MCP、技能、记忆、制品、上传
- `/` (非 API) → 前端 - Next.js Web 界面

---

## 核心组件

### 主导代理

单个 LangGraph 代理 (`lead_agent`) 是运行时入口点，通过 `make_lead_agent(config)` 创建。它结合了：

- **动态模型选择**，支持思考和视觉
- **中间件链** 用于横切关注点 (9 个中间件)
- **工具系统**，包括沙箱、MCP、社区和内置工具
- **子代理委托** 用于并行任务执行
- **系统提示**，包含技能注入、记忆上下文和工作目录指导

### 中间件链

中间件按严格顺序执行，每个处理特定关注点：

| # | 中间件 | 用途 |
|---|--------|------|
| 1 | **ThreadDataMiddleware** | 为每个线程创建隔离目录（工作区、上传、输出） |
| 2 | **UploadsMiddleware** | 将新上传的文件注入对话上下文 |
| 3 | **SandboxMiddleware** | 获取用于代码执行的沙箱环境 |
| 4 | **SummarizationMiddleware** | 当接近 token 限制时减少上下文（可选） |
| 5 | **TodoListMiddleware** | 在计划模式下跟踪多步骤任务（可选） |
| 6 | **TitleMiddleware** | 在第一次交换后自动生成对话标题 |
| 7 | **MemoryMiddleware** | 将对话排队以进行异步记忆提取 |
| 8 | **ViewImageMiddleware** | 为支持视觉的模型注入图像数据（条件性） |
| 9 | **ClarificationMiddleware** | 拦截澄清请求并中断执行（必须是最后一个） |

### 沙箱系统

每线程隔离执行，具有虚拟路径转换：

- **抽象接口**：`execute_command`、`read_file`、`write_file`、`list_dir`
- **提供商**：`LocalSandboxProvider`（文件系统）和 `AioSandboxProvider`（Docker，在 community/ 中）
- **虚拟路径**：`/mnt/user-data/{workspace,uploads,outputs}` → 线程特定的物理目录
- **技能路径**：`/mnt/skills` → `nexus/skills/` 目录
- **工具**：`bash`、`ls`、`read_file`、`write_file`、`str_replace`

### 子代理系统

异步任务委托，支持并发执行：

- **内置代理**：`general-purpose`（完整工具集）和 `bash`（命令专家）
- **并发**：每轮最多 3 个子代理，15 分钟超时
- **执行**：带状态跟踪和 SSE 事件的后台线程池
- **流程**：代理调用 `task()` 工具 → 执行器在后台运行子代理 → 轮询完成 → 返回结果

### 记忆系统

由 LLM 驱动的跨对话持久上下文保留：

- **自动提取**：分析对话以获取用户上下文、事实和偏好
- **结构化存储**：用户上下文（工作、个人、首要）、历史和置信度评分事实
- **去抖动更新**：批量更新以最小化 LLM 调用（可配置等待时间）
- **系统提示注入**：将顶级事实和上下文注入代理提示
- **存储**：带 mtime 基于缓存失效的 JSON 文件

### 工具生态系统

| 类别 | 工具 |
|------|------|
| **沙箱** | `bash`、`ls`、`read_file`、`write_file`、`str_replace` |
| **内置** | `present_files`、`ask_clarification`、`view_image`、`task`（子代理） |
| **社区** | Tavily（网络搜索）、Jina AI（网络获取）、Firecrawl（抓取）、DuckDuckGo（图像搜索） |
| **MCP** | 任何模型上下文协议服务器（stdio、SSE、HTTP 传输） |
| **技能** | 通过系统提示注入的领域特定工作流程 |

### 网关 API

FastAPI 应用程序提供用于前端集成的 REST 端点：

| 路由 | 用途 |
|------|------|
| `GET /api/models` | 列出可用的 LLM 模型 |
| `GET/PUT /api/mcp/config` | 管理 MCP 服务器配置 |
| `GET/PUT /api/skills` | 列出和管理技能 |
| `POST /api/skills/install` | 从 `.skill` 存档安装技能 |
| `GET /api/memory` | 检索记忆数据 |
| `POST /api/memory/reload` | 强制重新加载记忆 |
| `GET /api/memory/config` | 记忆配置 |
| `GET /api/memory/status` | 组合配置 + 数据 |
| `POST /api/threads/{id}/uploads` | 上传文件（自动将 PDF/PPT/Excel/Word 转换为 Markdown） |
| `GET /api/threads/{id}/uploads/list` | 列出上传的文件 |
| `GET /api/threads/{id}/artifacts/{path}` | 提供生成的制品 |

---

## 快速开始

### 先决条件

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) 包管理器
- 所选 LLM 提供商的 API 密钥

### 安装

```bash
cd nexus

# 复制配置文件
cp config.example.yaml config.yaml

# 安装后端依赖
cd backend
make install
```

### 配置

编辑项目根目录中的 `config.yaml`：

```yaml
models:
  - name: gpt-4o
    display_name: GPT-4o
    use: langchain_openai:ChatOpenAI
    model: gpt-4o
    api_key: $OPENAI_API_KEY
    supports_thinking: false
    supports_vision: true
```

设置您的 API 密钥：

```bash
export OPENAI_API_KEY="your-api-key-here"
```

### 运行

**完整应用**（从项目根目录）：

```bash
make dev  # 启动 LangGraph + 网关 + 前端 + Nginx
```

访问：http://localhost:2026

**仅后端**（从后端目录）：

```bash
# 终端 1：LangGraph 服务器
make dev

# 终端 2：网关 API
make gateway
```

直接访问：LangGraph 在 http://localhost:2024，网关在 http://localhost:8001

---

## 项目结构

```
backend/
├── src/
│   ├── agents/                  # 代理系统
│   │   ├── lead_agent/         # 主导代理（工厂、提示）
│   │   ├── middlewares/        # 9 个中间件组件
│   │   ├── memory/             # 记忆提取和存储
│   │   └── thread_state.py    # ThreadState 架构
│   ├── gateway/                # FastAPI 网关 API
│   │   ├── app.py             # 应用程序设置
│   │   └── routers/           # 6 个路由模块
│   ├── sandbox/                # 沙箱执行
│   │   ├── local/             # 本地文件系统提供商
│   │   ├── sandbox.py         # 抽象接口
│   │   ├── tools.py           # bash、ls、读/写/字符串替换
│   │   └── middleware.py      # 沙箱生命周期
│   ├── subagents/              # 子代理委托
│   │   ├── builtins/          # general-purpose、bash 代理
│   │   ├── executor.py        # 后台执行引擎
│   │   └── registry.py        # 代理注册表
│   ├── tools/builtins/         # 内置工具
│   ├── mcp/                    # MCP 协议集成
│   ├── models/                 # 模型工厂
│   ├── skills/                 # 技能发现和加载
│   ├── config/                 # 配置系统
│   ├── community/              # 社区工具和提供商
│   ├── reflection/             # 动态模块加载
│   └── utils/                  # 实用工具
├── docs/                       # 文档
├── tests/                      # 测试套件
├── langgraph.json              # LangGraph 服务器配置
├── pyproject.toml              # Python 依赖
├── Makefile                    # 开发命令
└── Dockerfile                  # 容器构建
```

---

## 配置

### 主配置 (`config.yaml`)

放置在项目根目录。以 `$` 开头的配置值解析为环境变量。

关键部分：
- `models` - LLM 配置，包含类路径、API 密钥、思考/视觉标志
- `tools` - 工具定义，包含模块路径和组
- `tool_groups` - 逻辑工具分组
- `sandbox` - 执行环境提供商
- `skills` - 技能目录路径
- `title` - 自动标题生成设置
- `summarization` - 上下文摘要设置
- `subagents` - 子代理系统（启用/禁用）
- `memory` - 记忆系统设置（启用、存储、去抖动、事实限制）

### 扩展配置 (`extensions_config.json`)

单个文件中的 MCP 服务器和技能状态：

```json
{
  "mcpServers": {
    "github": {
      "enabled": true,
      "type": "stdio",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": {"GITHUB_TOKEN": "$GITHUB_TOKEN"}
    }
  },
  "skills": {
    "pdf-processing": {"enabled": true}
  }
}
```

### 环境变量

- `NEXUS_CONFIG_PATH` - 覆盖 config.yaml 位置
- `NEXUS_EXTENSIONS_CONFIG_PATH` - 覆盖 extensions_config.json 位置
- 模型 API 密钥：`OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`DEEPSEEK_API_KEY` 等
- 工具 API 密钥：`TAVILY_API_KEY`、`GITHUB_TOKEN` 等

---

## 开发

### 命令

```bash
make install    # 安装依赖
make dev        # 运行 LangGraph 服务器（端口 2024）
make gateway    # 运行网关 API（端口 8001）
make lint       # 运行 linter（ruff）
make format     # 格式化代码（ruff）
```

### 代码风格

- **Linter/Formatter**：`ruff`
- **行长度**：240 字符
- **Python**：3.12+ 带类型提示
- **引号**：双引号
- **缩进**：4 空格

### 测试

```bash
uv run pytest
```

---

## 技术栈

- **LangGraph** (1.0.6+) - 代理框架和多代理编排
- **LangChain** (1.2.3+) - LLM 抽象和工具系统
- **FastAPI** (0.115.0+) - 网关 REST API
- **langchain-mcp-adapters** - 模型上下文协议支持
- **agent-sandbox** - 沙箱代码执行
- **markitdown** - 多格式文档转换
- **tavily-python** / **firecrawl-py** - 网络搜索和抓取

---

## 文档

- [配置指南](docs/CONFIGURATION.md)
- [架构详情](docs/ARCHITECTURE.md)
- [API 参考](docs/API.md)
- [文件上传](docs/FILE_UPLOAD.md)
- [路径示例](docs/PATH_EXAMPLES.md)
- [上下文摘要](docs/summarization.md)
- [计划模式](docs/plan_mode_usage.md)
- [设置指南](docs/SETUP.md)

---

## 许可证

请参阅项目根目录中的 [LICENSE](../LICENSE) 文件。

## 贡献

请参阅 [CONTRIBUTING.md](CONTRIBUTING.md) 了解贡献指南。