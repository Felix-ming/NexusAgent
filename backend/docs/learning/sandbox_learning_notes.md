# 沙箱机制学习笔记

> 学习日期：2026-03-17
> 学习来源：NexusAgent 项目 Day 6

---

## 一、沙箱是什么？

**定义**：沙箱是一个隔离的命令执行环境，让 Agent 能够安全地执行 bash 命令、读写文件，而不影响宿主系统。

```
┌─────────────────────────────────────────────────────────────────┐
│                     Agent（主代理）                             │
│                          ↓                                      │
│                    bash 工具调用                                │
│                          ↓                                      │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │                     沙箱环境                                ││
│  │  - 执行命令                                                 ││
│  │  - 读写文件                                                 ││
│  │  - 隔离在特定目录下                                         ││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
```

---

## 二、核心概念

### 2.1 Provider Pattern（提供者模式）

```
┌─────────────────────────────────────────────────────────────────┐
│  Sandbox（抽象类）                                              │
│  - execute_command(command) → str                               │
│  - read_file(path) → str                                        │
│  - write_file(path, content)                                    │
│  - list_dir(path) → list[str]                                   │
└─────────────────────────────────────────────────────────────────┘
                              ↑
                              │ 实现
          ┌───────────────────┴───────────────────┐
          │                                       │
┌─────────────────────┐             ┌─────────────────────┐
│  LocalSandbox       │             │  AioSandbox         │
│  (本地文件系统)      │             │  (Docker 容器)      │
└─────────────────────┘             └─────────────────────┘
```

**好处**：
- 解耦：Agent 不需要知道沙箱的具体实现
- 可扩展：可以轻松添加新的沙箱类型
- 灵活：开发用 Local，生产用 Docker

### 2.2 虚拟路径系统

Agent 看到的路径 vs 实际物理路径：

| 虚拟路径（Agent 视角） | 物理路径（实际位置） |
|------------------------|----------------------|
| `/mnt/user-data/workspace/` | `.nexus-agent/threads/{thread_id}/user-data/workspace/` |
| `/mnt/user-data/uploads/` | `.nexus-agent/threads/{thread_id}/user-data/uploads/` |
| `/mnt/user-data/outputs/` | `.nexus-agent/threads/{thread_id}/user-data/outputs/` |
| `/mnt/skills/` | `nexus-agent/skills/` |

**路径转换函数** (`tools.py`)：

```python
def replace_virtual_path(path: str, thread_data) -> str:
    """将虚拟路径转换为物理路径"""
    path_mapping = {
        "workspace": thread_data.get("workspace_path"),
        "uploads": thread_data.get("uploads_path"),
        "outputs": thread_data.get("outputs_path"),
    }
    # ... 转换逻辑
```

### 2.3 为什么要用虚拟路径？

| 原因 | 说明 |
|------|------|
| **隔离性** | 每个会话有独立目录，不会互相干扰 |
| **可移植性** | Agent 只需要知道 `/mnt/user-data/xxx`，不关心物理路径 |
| **安全性** | Agent 只能访问特定目录，无法访问系统其他位置 |
| **一致性** | 本地开发和 Docker 部署使用相同的虚拟路径 |

---

## 三、沙箱工具

沙箱提供 5 个核心工具：

| 工具 | 作用 | 示例 |
|------|------|------|
| `bash` | 执行命令 | `python script.py` |
| `ls` | 列出目录 | `ls /mnt/user-data/workspace` |
| `read_file` | 读取文件 | `read_file /mnt/user-data/uploads/data.xlsx` |
| `write_file` | 写入文件 | `write_file /mnt/user-data/outputs/result.md` |
| `str_replace` | 替换文件内容 | `str_replace path old_str new_str` |

**bash 工具执行流程**：

```python
@tool("bash")
def bash_tool(runtime, description, command):
    sandbox = ensure_sandbox_initialized(runtime)

    # 如果是本地沙箱，转换虚拟路径
    if is_local_sandbox(runtime):
        command = replace_virtual_paths_in_command(command, thread_data)

    return sandbox.execute_command(command)
```

---

## 四、目录结构

```
.nexus-agent/
├── memory.json                              # 记忆存储
└── threads/
    └── {thread_id}/                         # 每个会话独立
        └── user-data/
            ├── workspace/                   # Agent 工作目录
            │   └── .data-analysis-cache/   # 技能缓存
            ├── uploads/                     # 用户上传的文件
            │   └── sales.xlsx
            └── outputs/                     # Agent 生成的输出
                └── report.md
```

---

## 五、两种沙箱模式对比

| 特性 | Local Sandbox | Aio Sandbox (Docker) |
|------|--------------|----------------------|
| **执行环境** | 本地文件系统 | Docker 容器 |
| **路径处理** | 需要转换虚拟路径 | 路径直接挂载，无需转换 |
| **隔离级别** | 进程级 | 容器级（更强） |
| **适用场景** | 开发环境 | 生产环境 |
| **资源开销** | 低 | 较高 |

---

## 六、面试问答准备

### Q1: 为什么用虚拟路径？

```
1. 隔离性：每个会话有独立目录，数据互不干扰
2. 可移植性：同一套代码可运行在本地和 Docker
3. 安全性：限制 Agent 只能访问特定目录
4. 一致性：Agent 不需要关心底层实现
```

### Q2: Provider Pattern 有什么好处？

```
1. 解耦：Agent 与沙箱实现分离
2. 可扩展：轻松添加新的沙箱类型
3. 灵活：开发用 Local，生产用 Docker
4. 测试友好：可以 Mock 沙箱进行测试
```

### Q3: 如何保证沙箱隔离性？

```
1. 虚拟路径：Agent 只能看到 /mnt/user-data/ 下的内容
2. 线程级目录：每个会话有独立的 user-data 目录
3. 路径校验：防止路径穿越攻击（检查 .. 和特殊字符）
4. Docker 可选：生产环境可用容器级隔离
```

---

## 七、代码位置速查

| 文件 | 作用 |
|------|------|
| `src/sandbox/sandbox.py` | 沙箱抽象接口 |
| `src/sandbox/tools.py` | 沙箱工具（bash, ls, read_file, write_file, str_replace） |
| `src/sandbox/sandbox_provider.py` | 沙箱提供者（获取/释放沙箱） |
| `src/sandbox/local/local_sandbox_provider.py` | 本地沙箱实现 |
| `src/config/paths.py` | 路径配置（虚拟路径前缀等） |

---

## 八、总结

```
沙箱系统 = 隔离的命令执行环境

核心设计：
├── Provider Pattern：抽象沙箱接口，支持多种实现
├── 虚拟路径：隔离、可移植、安全
├── 5 个工具：bash, ls, read_file, write_file, str_replace
└── 会话隔离：每个 thread 有独立目录
```

---

## 九、与 Skills 的关系

```
┌─────────────────────────────────────────────────────────────────┐
│  Skills（技能）                                                 │
│  - 提示词：告诉 Agent 怎么做                                    │
│  - 脚本：实际执行分析工作的代码                                 │
│                                                                 │
│  执行方式：Agent 调用 bash 工具 → 沙箱执行脚本                  │
│                                                                 │
│  沙箱不知道 skills 的存在，只是被动执行命令                     │
└─────────────────────────────────────────────────────────────────┘
```

---

*学习笔记完成*
