# Nexus - AI Agent Harness 运行时平台

Nexus 是一个 **AI Agent Harness 运行时平台**，区别于传统框架需从零搭建，Nexus 提供沙箱执行、三层渐进式压缩、跨会话记忆与子代理编排等开箱即用的基础设施，让 Agent 从"能对话"到"能持续工作"。支持 MCP 工具集成、中间件扩展与技能热插拔，企业可快速构建代码研发、数据分析等垂直场景智能体。

## 快速开始

### 配置

1. **克隆 Nexus 仓库**

   ```bash
   git clone [仓库地址]
   cd [项目目录]
   ```

2. **生成本地配置文件**

   从项目根目录运行：

   ```bash
   make config
   ```

   此命令根据提供的示例模板创建本地配置文件。

3. **配置您首选的模型**

   编辑 `config.yaml` 并至少定义一个模型：

   ```yaml
   models:
     - name: gpt-4                       # 内部标识符
       display_name: GPT-4               # 人类可读名称
       use: langchain_openai:ChatOpenAI  # LangChain 类路径
       model: gpt-4                      # API 的模型标识符
       api_key: $OPENAI_API_KEY          # API 密钥（推荐：使用环境变量）
       max_tokens: 4096                  # 每个请求的最大 tokens
       temperature: 0.7                  # 采样温度
   ```

4. **设置已配置模型的 API 密钥**

   选择以下方法之一：

- 选项 A：编辑项目根目录中的 `.env` 文件（推荐）

   ```bash
   TAVILY_API_KEY=your-tavily-api-key
   OPENAI_API_KEY=your-openai-api-key
   # 根据需要添加其他提供商密钥
   ```

- 选项 B：在 shell 中导出环境变量

   ```bash
   export OPENAI_API_KEY=your-openai-api-key
   ```

- 选项 C：直接编辑 `config.yaml`（不推荐用于生产环境）

   ```yaml
   models:
     - name: gpt-4
       api_key: your-actual-api-key-here  # 替换占位符
   ```

### 运行应用

#### 选项 1：Docker（推荐）

使用一致环境的最快方法：

1. **初始化并启动**：
   ```bash
   make docker-init    # 拉取沙箱镜像（仅一次或镜像更新时）
   make docker-start   # 启动服务（从 config.yaml 自动检测沙箱模式）
   ```

2. **访问**：http://localhost:2026

#### 选项 2：本地开发

如果您 prefer 在本地运行服务：

1. **检查先决条件**：
   ```bash
   make check  # 验证 Node.js 22+、pnpm、uv、nginx
   ```

2. **（可选）预拉取沙箱镜像**：
   ```bash
   # 如果使用 Docker/基于容器的沙箱，推荐执行
   make setup-sandbox
   ```

3. **启动服务**：
   ```bash
   make dev
   ```

4. **访问**：http://localhost:2026

## 核心功能

### 技能与工具

技能是使 Nexus 几乎可以做任何事情的核心。

标准 Agent 技能是一个结构化的能力模块 — 一个 Markdown 文件，定义工作流程、最佳实践和对支持资源的引用。Nexus 内置了研究、报告生成、幻灯片创建、网页、图像和视频生成等技能。但真正的力量在于可扩展性：添加您自己的技能，替换内置技能，或将它们组合成复合工作流程。

技能是渐进式加载的 — 仅在任务需要时加载，而不是一次性全部加载。这保持了上下文窗口的精简，使 Nexus 即使在对 token 敏感的模型上也能很好地工作。

工具遵循相同的理念。Nexus 配备了核心工具集 — 网络搜索、网络获取、文件操作、bash 执行 — 并通过 MCP 服务器和 Python 函数支持自定义工具。可以替换任何东西，添加任何东西。

```
# 沙箱容器内的路径
/mnt/skills/public
├── research/SKILL.md
├── report-generation/SKILL.md
├── slide-creation/SKILL.md
├── web-page/SKILL.md
└── image-generation/SKILL.md

/mnt/skills/custom
└── your-custom-skill/SKILL.md      ← 您的自定义技能
```

### 子代理

复杂任务很少能一次性完成。Nexus 会将它们分解。

主导代理可以动态生成子代理 — 每个子代理都有自己的作用域上下文、工具和终止条件。子代理在可能的情况下并行运行，报告结构化结果，主导代理将所有内容合成为连贯的输出。

这就是 Nexus 处理需要数分钟到数小时的任务的方式：一个研究任务可能会扩展为十几个子代理，每个子代理探索不同的角度，然后收敛为单个报告 — 或网站 — 或带有生成视觉效果的幻灯片。一个运行时平台，多个执行能力。

### 沙箱与文件系统

Nexus 不仅仅是谈论做事。它有自己的执行环境。

每个任务都在一个隔离的 Docker 容器中运行，该容器具有完整的文件系统 — 技能、工作区、上传、输出。代理读取、写入和编辑文件。它执行 bash 命令和代码。它查看图像。所有内容都在沙箱中，可审计，会话之间零污染。

这就是具有工具访问权限的聊天机器人与具有实际执行环境的代理之间的区别。

```
# 沙箱容器内的路径
/mnt/user-data/
├── uploads/          ← 您的文件
├── workspace/        ← 代理的工作目录
└── outputs/          ← 最终成果
```

### 上下文工程

**隔离的子代理上下文**：每个子代理在自己隔离的上下文中运行。这意味着子代理将无法看到主导代理或其他子代理的上下文。这对于确保子代理能够专注于手头的任务而不被主导代理或其他子代理的上下文分散注意力非常重要。

**摘要**：在会话中，Nexus 积极管理上下文 — 总结完成的子任务，将中间结果卸载到文件系统，压缩不再立即相关的内容。这让它在长时间、多步骤的任务中保持敏锐，而不会超出上下文窗口。

### 跨会话记忆

大多数代理在对话结束的那一刻就会忘记一切。Nexus 会记住。

跨会话，Nexus 构建关于您的个人资料、偏好和积累知识的持久记忆。您使用它的次数越多，它对您的了解就越多 — 您的写作风格、您的技术栈、您的重复工作流程。记忆存储在本地，由您控制。

### 三层渐进式压缩

Nexus 实现了三层上下文压缩机制：
- **微压缩**：实时压缩工具执行结果，用简洁占位符替换冗长输出
- **自动压缩**：当上下文 token 数超过阈值时触发，生成结构化摘要
- **主动压缩**：模型可自主触发压缩，在开始新任务前清理上下文

这种机制有效控制了 token 消耗，降低了 API 调用成本，同时保持了关键信息的完整性。

## 推荐模型

Nexus 是模型无关的 — 它可以与任何实现 OpenAI 兼容 API 的 LLM 一起工作。也就是说，它在支持以下功能的模型上表现最佳：

- **长上下文窗口**（100k+ tokens）用于深度研究和多步骤任务
- **推理能力**用于自适应规划和复杂分解
- **多模态输入**用于图像理解和视频理解
- **强大的工具使用**用于可靠的函数调用和结构化输出

## 文档

- [贡献指南](CONTRIBUTING.md) - 开发环境设置和工作流程
- [配置指南](backend/docs/CONFIGURATION.md) - 设置和配置说明
- [架构概述](backend/CLAUDE.md) - 技术架构细节
- [后端架构](backend/README.md) - 后端架构和 API 参考

## 贡献

我们欢迎贡献！请参阅 [CONTRIBUTING.md](CONTRIBUTING.md) 了解开发设置、工作流程和指南。

## 许可证

本项目是开源的，可在 [MIT 许可证](./LICENSE) 下使用。

## 鸣谢

Nexus 建立在开源社区的令人难以置信的工作之上。我们对所有项目和贡献者深表感谢，他们的努力使 Nexus 成为可能。确实，我们站在巨人的肩膀上。

我们要向以下项目致以诚挚的感谢，感谢它们的宝贵贡献：

- **[LangChain](https://github.com/langchain-ai/langchain)**：他们出色的框架为我们的 LLM 交互和链提供动力，实现了无缝集成和功能。
- **[LangGraph](https://github.com/langchain-ai/langgraph)**：他们对多代理编排的创新方法在实现 Nexus 复杂工作流程方面发挥了重要作用。

这些项目体现了开源协作的变革力量，我们很自豪能够在它们的基础上构建。