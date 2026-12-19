# NexusAgent 项目简历亮点

> 项目：基于 LangGraph 的 AI Super Agent 框架
> 技术栈：Python / LangGraph / FastAPI / Docker / Kubernetes / MCP

---

## 亮点一：并发子代理执行引擎

**一句话描述**：设计双层线程池架构实现子任务并发执行，支持实时进度推送和强制限流

**技术细节**：
- 使用 `ThreadPoolExecutor` 分离调度（3 workers）和执行（3 workers）职责
- 通过 LangGraph `stream_writer` 实现 SSE 实时进度推送（task_started/running/completed）
- 在中间件 `after_model` 阶段强制截断超出 `MAX_CONCURRENT=3` 的并发调用
- 15 分钟超时保护，防止子代理无限运行

**量化成果**：
- 最大并发子代理数：3
- 默认超时：15 分钟
- 事件类型：5 种状态推送

**面试话术**：
> "我实现了一个支持并发的子代理执行引擎。使用双层线程池分离调度和执行，通过 LangGraph 的 stream writer 推送实时进度。关键设计是在中间件层强制截断超出限制的并发调用——比 prompt 指令更可靠。"

---

## 亮点二：多层沙箱隔离系统（支持 K8s）

**一句话描述**：设计 Provider Pattern 抽象沙箱接口，无缝支持 Docker 和 Kubernetes 两种部署模式

**技术细节**：
- 三层缓存策略：进程内缓存 → 文件锁 + 状态存储 → 后端发现
- `LocalContainerBackend`：自动检测 Docker / Apple Container
- `RemoteSandboxBackend`：通过 Provisioner 动态创建 Pod + NodePort Service
- 虚拟路径系统：Agent 看到 `/mnt/user-data/`，底层映射到线程隔离目录

**代码示例**：
```python
def _create_backend(self) -> SandboxBackend:
    if provisioner_url:
        return RemoteSandboxBackend(provisioner_url)
    return LocalContainerBackend(image, port, ...)
```

**面试话术**：
> "沙箱系统使用 Provider Pattern 抽象生命周期管理，支持 Docker 和 K8s 无缝切换。设计了三层缓存保证跨进程一致性：进程内缓存实现微秒级访问，文件锁保证多进程安全，后端发现支持容器重启后的自动恢复。"

---

## 亮点三：LLM 驱动的长期记忆系统

**一句话描述**：设计分层记忆结构和防抖更新机制，实现跨会话的用户上下文持久化

**技术细节**：
- 三层记忆结构：实时关注（topOfMind）、月度历史、长期背景
- 防抖队列：30 秒窗口内同一会话的消息合并处理，减少 LLM 调用
- 原子写入：临时文件 + rename，保证并发安全
- tiktoken 精确计数：注入时自动截断到 2000 Token 预算内

**量化成果**：
- 防抖窗口：30 秒
- 事实存储上限：100 条
- Token 预算：2000

**面试话术**：
> "记忆系统将用户信息分为三层，每层有不同的更新频率。使用防抖队列收集对话，30 秒内的消息会合并处理。注入到系统提示时用 tiktoken 精确计算 Token 并自动截断，确保不超过预算。"

---

## 亮点四：11 环中间件责任链架构

**一句话描述**：设计责任链模式的中间件系统，处理 Agent 执行流程中的横切关注点

**技术细节**：
- 11 个中间件严格顺序执行：线程目录 → 沙箱获取 → 上下文压缩 → 记忆更新 → ...
- `DanglingToolCallMiddleware`：自动修复用户中断导致的悬挂工具调用
- `SubagentLimitMiddleware`：在 `after_model` 阶段强制截断超限并发
- 支持动态组合（Plan Mode、Vision、Subagent 按需启用）

**关键代码**：
```python
middlewares = [
    ThreadDataMiddleware(),          # 1
    SandboxMiddleware(),             # 3
    DanglingToolCallMiddleware(),    # 4 - 修复悬挂调用
    SubagentLimitMiddleware(),       # 10 - 强制限流
    ...
]
```

**面试话术**：
> "Agent 执行流程有大量横切关注点，我用责任链模式拆成 11 个中间件。其中 DanglingToolCallMiddleware 处理用户中断导致的悬挂调用，自动注入占位消息；SubagentLimitMiddleware 在 after_model 阶段截断超限并发——这些边界情况的处理体现了系统的健壮性。"

---

## 亮点五：MCP 工具动态加载与热更新

**一句话描述**：实现 MCP 协议工具的动态加载，支持配置热更新和多传输协议

**技术细节**：
- 基于 mtime 的缓存失效：配置文件修改后自动重新加载
- 多传输协议：stdio（本地命令）、SSE、HTTP（远程服务）
- 懒加载 + 全局缓存：工具首次使用时初始化，后续从缓存读取
- 工具复用：主代理和子代理共享同一份工具缓存

**面试话术**：
> "MCP 工具系统支持动态加载和热更新。通过追踪配置文件的 mtime，当 Gateway API 修改配置后，LangGraph Server 会自动检测失效并重新加载。系统支持 stdio、SSE、HTTP 三种协议，可以连接本地工具或远程 MCP 服务。"

---

## 简历版本（精简）

### 版本 A：详细版（适合技术简历）

```
NexusAgent - 基于 LangGraph 的 AI Super Agent 框架

技术栈：Python / LangGraph / FastAPI / Docker / Kubernetes / MCP

核心贡献：

1. 【并发子代理执行引擎】
   设计双层线程池架构（3 调度 + 3 执行），通过 SSE 实现任务进度实时推送。
   在中间件层强制截断超限并发调用（MAX=3），比 prompt 限制更可靠。
   支持 15 分钟超时保护。

2. 【多层沙箱隔离系统】
   使用 Provider Pattern 抽象沙箱接口，无缝支持 Docker 和 Kubernetes。
   设计三层缓存策略（进程内 → 文件锁 → 后端发现）保证跨进程一致性。
   实现虚拟路径系统，Agent 看到统一路径，底层映射到线程隔离目录。

3. 【LLM 驱动的长期记忆系统】
   设计分层记忆结构（实时/月度/长期），不同更新频率和长度限制。
   使用 30 秒防抖队列合并对话，减少 LLM 调用次数。
   tiktoken 精确计数 + 自动截断，确保注入不超过 2000 Token 预算。

4. 【11 环中间件责任链】
   设计责任链模式处理横切关注点（沙箱、压缩、记忆、并发控制等）。
   DanglingToolCallMiddleware 自动修复用户中断导致的悬挂工具调用。
   SubagentLimitMiddleware 在 after_model 阶段强制限流。

5. 【MCP 工具动态加载】
   实现基于 mtime 的缓存失效机制，配置修改后自动热更新。
   支持 stdio/SSE/HTTP 三种传输协议，连接本地或远程 MCP 服务。
   懒加载 + 全局缓存，主代理和子代理共享工具实例。
```

### 版本 B：精简版（适合一页简历）

```
NexusAgent - AI Super Agent 框架
────────────────────────────────────────────────────────────
• 并发子代理引擎：双层线程池 + SSE 实时推送 + 中间件强制限流
• K8s 沙箱隔离：Provider Pattern + 三层缓存 + 虚拟路径系统
• 长期记忆系统：LLM 驱动 + 30s 防抖 + tiktoken 精确计数
• 中间件责任链：11 环处理横切关注点，包含悬挂调用修复
• MCP 动态加载：mtime 热更新 + stdio/SSE/HTTP 多协议
```

---

## 面试高频问题准备

### Q1: 为什么要用双层线程池？
> 单层线程池的问题是：如果所有线程都在执行子代理（可能运行几分钟），新任务无法被调度。双层设计让调度线程可以快速接收任务，执行线程负责实际的 Agent 运行，互不阻塞。

### Q2: 三层缓存的一致性怎么保证？
> Layer 1 是进程内 dict，最快但进程隔离；Layer 2 用文件锁（fcntl.flock）保证同一台机器上的多进程互斥；Layer 3 是后端发现，通过 K8s API 或 Docker API 查询容器是否存活。三层配合实现了"快速访问 + 跨进程安全 + 容错恢复"。

### Q3: 防抖队列的 30 秒是怎么确定的？
> 这是可配置的参数。30 秒是一个平衡点：太短（如 5 秒）可能用户还在连续发消息，导致多次更新；太长（如 5 分钟）用户可能已经离开，记忆更新延迟太久。实际可以根据业务场景调整。

### Q4: DanglingToolCall 是什么场景产生的？
> 当用户中断对话（如点击停止按钮）时，LLM 可能已经生成了 tool_calls，但还没有对应的 ToolMessage 响应。LangGraph 要求每条 AIMessage 的 tool_calls 都有匹配的 ToolMessage，否则会报格式错误。我的中间件检测这种情况并自动注入占位消息。

### Q5: MCP 和直接调用 API 有什么区别？
> MCP 是 Anthropic 推动的标准协议，提供了统一的工具描述格式和调用接口。好处是：1）工具可以跨 Agent 系统复用；2）支持多种传输协议；3）社区生态（如 MCP.so）提供现成工具。直接调用 API 则是自定义实现，复用性差。

---

*文档生成时间：2026-03-19*
