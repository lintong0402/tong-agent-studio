# tong-agent-studio

> 一个从零搭建、可持续迭代的 AI Agent 实验工坊。
> 目标不是跑通一个 demo，而是把「能跑的 demo」一步步演进成「能部署的工程」。

基于 **LangGraph + LangChain + DeepSeek + FastAPI + SQLite**，按版本逐步补齐状态管理、工具调用、检索增强、语音交互与设备控制能力。

公众号：**桐向朝阳** ｜ 作者：林桐

---

## 这个项目想解决什么

网上大量的 Agent 教程止步于「调通一次大模型接口」，但真实工程里会遇到另外一堆问题：

- 多轮对话的状态怎么存？进程重启后还能不能续上？
- 图编排和普通链式调用差在哪？什么时候必须上图？
- 模型自己决定调工具，调完还要不要再调一轮——这个循环什么时候能停？
- 一个只在 notebook 里能跑的东西，怎么变成有 HTTP 接口、能容器化部署的服务？

这个仓库把这些问题一个个拆开、落到代码里，每一步都有对应的提交记录和说明。**它是学习路径的产物，不是教程的复制品。**

---

## 架构

v0.2 的图有了分叉和环，不再是一条直线：

```
        Client（/demo 页面 或 curl / Swagger）
                     │  POST /chat/react  {thread_id, user_input}
                     ▼
        ┌────────────────────────────┐
        │   FastAPI  src/main.py     │
        └────────────┬───────────────┘
                     ▼
   ┌─────────────────────────────────────────────┐
   │  LangGraph  StateGraph（循环 + 条件边）      │
   │                                             │
   │      START ──▶ agent ──┐                    │
   │                ▲  │    │ 无 tool_calls       │
   │     tools ◀────┘  │    └──────────▶ END     │
   │       │           │ 超轮次                  │
   │       └───────────┴────────▶ force_answer ─▶ END
   │                                             │
   │  agent        ：问模型，拿 tool_calls        │
   │  tools        ：ToolNode 执行（官方预制节点）│
   │  force_answer ：禁用工具，用已有结果收口     │
   └──────────────────┬──────────────────────────┘
                      │  messages（add_messages 累加）
                      ▼
        ┌────────────────────────────┐
        │  ChatOpenAI → DeepSeek     │  bind_tools(TOOLS)
        └──────────────┬─────────────┘
                       ▼
        ┌────────────────────────────┐
        │  SqliteSaver（checkpoint）  │  data/checkpoints/langgraph.db
        │  按 thread_id 隔离会话      │
        └────────────────────────────┘
```

三个关键设计点：

1. **状态与业务分离**：`ReactState` 只声明 `messages` 和 `rounds`，用 `add_messages` 管理追加语义。存哪儿、存多久由 checkpointer 决定，换后端不用改业务代码。
2. **循环的出口写在路由函数里**，不靠模型自觉。`should_continue` 只看两件事：这轮有没有 `tool_calls`、轮次到没到上限。
3. **会话靠 `thread_id` 隔离**：同一个 `thread_id` 共享历史，不同 `thread_id` 互不干扰。

模型的「世界」只有 `sandbox/` 一个目录，通过四个只读工具访问：`list_dir`、`search_by_name`、`search_by_content`、`read_file`。只读、不越界这两条约束由工具层统一守住，不依赖提示词。

---

## 当前进度

**v0.2 —— ReAct 工具调用（当前）**

| 能力 | 状态 |
|---|---|
| LangGraph 图编排（v0.1 直线图 + v0.2 循环图） | ✅ |
| DeepSeek 接入，换模型只改 `.env` | ✅ |
| 工具调用：`bind_tools` + `ToolNode` + 条件边 + 轮次上限 + 兜底轮 | ✅ |
| 只读文件工具与路径边界防护 | ✅ |
| 上下文窗口裁剪与对话配对修复 | ✅ |
| 前端演示页 `/demo`，可见每轮工具调用轨迹 | ✅ |
| 日志、SQLite checkpoint、Docker 一键部署 | ✅ |
| 流式输出 / RAG | ❌ 见 Roadmap |

**下一步：v0.3 流式输出**——把 `graph.invoke` 换成 `astream_events`，边跑边推。

---

## Roadmap

| 版本 | 目标 | 关键技术点 | 状态 |
|---|---|---|---|
| v0.1 | 最小可运行链路 | `StateGraph` 单节点编排、`add_messages`、DeepSeek 接入、`SqliteSaver` 按 `thread_id` 持久化、FastAPI `/chat`、Docker 部署 | ✅ |
| v0.2 | 工具调用（ReAct） | `bind_tools`、`ToolNode`、条件边、轮次上限与兜底、只读文件工具与路径边界、上下文窗口、演示页 | ✅ |
| v0.3 | 流式输出 | `astream_events`、SSE、`curl -N` 验证 | 下一步 |
| v0.4 | 知识库问答（RAG） | 文档切分、embedding、向量库、检索封装为工具 | 计划中 |
| v0.5 | 人工介入与可恢复执行 | `interrupt`、断点续跑、durable execution | 计划中 |
| v0.6 | 记忆完善 | 会话摘要压缩、长期记忆 | 计划中 |
| v0.7 | 正式界面 | 会话管理、历史回放、多 thread 切换 | 计划中 |
| v0.8 | 语音交互 | ASR / TTS 接入，语音转文本后进同一张图 | 计划中 |
| v0.9 | 设备控制 | 结构化指令 → 硬件动作，Agent 输出落到真实世界 | 计划中 |
| v1.0 | 可交付形态 | Postgres 存储、鉴权、多 worker、可观测性 | 计划中 |

### 为什么是这个顺序

**1. 工具调用排在第二个，因为它决定这张图有没有「形状」。**

v0.1 的图是 `START → chat → END`，一条直线，本质上和一个普通 HTTP 接口没有区别。加上条件边和循环之后，才第一次出现「模型自己决定下一步走哪」——这是 Agent 与链式调用的分水岭。没有这一层，后面的检索、语音、设备控制都只是在往直线上挂节点。

**2. 流式排在第三个，因为它是调试工具，不是展示功能。**

调工具调用时，如果只拿得到最终响应，就无法判断模型选了哪个工具、参数传对没有。`astream_events` 能暴露 `on_tool_start` / `on_tool_end` 这类中间事件，先有可观测性，再调复杂逻辑。它本身成本也低：主要工作在服务端，FastAPI 用 `StreamingResponse` 包一层 SSE 即可。

**3. RAG 排在流式之后，因为检索得先能看见过程。**

RAG 的本质是「把检索结果当工具返回」，失败模式和文件工具一样：搜不到、搜太多、搜错。等轨迹能看清每一步之后再上 RAG，调的是参数；反过来先上，调的是猜。

> **执行说明**：只锁最近两个版本（v0.3、v0.4），再往后的版本保留为方向而不是承诺——技术栈会变，优先级也会变，写死太远的计划反而会绑住手脚。

---

## 技术选型

**为什么是 LangGraph，而不是纯 LangChain Chain？**

`Chain` 是线性的：A → B → C，适合一次性的处理流水线。Agent 的本质是**循环和分支**——模型决定要不要调工具、调完要不要再来一轮、什么条件下结束。这类控制流用图表达是天然的：节点是动作，边是条件。而且 LangGraph 把状态变成显式、可持久化的东西，Chain 的状态活在内存里，进程一停就没了。

**为什么是 DeepSeek？**

OpenAI 兼容协议。换模型只改三个环境变量，代码零改动；中文表达和成本也适合个人项目长期迭代。

**为什么 checkpoint 先用 SQLite？**

零运维。单文件、无服务、本地就能跑，适合验证阶段。代价是并发写入弱，所以 Roadmap 里规划了向 Postgres 迁移。

**为什么 FastAPI？**

同步函数自动进线程池、Pydantic 做请求校验、自带 OpenAPI 文档。对一个要快速验证接口形态的项目，几乎没有更省事的选择。

---

## 快速开始

### 准备演示数据（必需）

`sandbox/` 是 Agent 能看到的文件根目录，内容**不进版本库**（clone 下来是空目录）。跑一次脚本重建：

```bash
python3 scripts/make_demo_sandbox.py
```

会生成 8 个文件，覆盖列目录、按名搜、按内容搜、读文件四类演示。

### 方式一：Docker（推荐）

```bash
cp .env.example .env     # 填入 DEEPSEEK_API_KEY
docker compose up -d --build
```

打开 <http://localhost:8000/demo> 就是演示页。

> 国内拉取 `python:3.11-slim` 常超时，建议先在 Docker Desktop → Settings → Docker Engine 配置镜像加速：
>
> ```json
> "registry-mirrors": ["https://docker.m.daocloud.io", "https://docker.1ms.run"]
> ```

### 方式二：本地运行

环境要求：Python 3.11+

```bash
git clone https://github.com/lintong0402/tong-agent-studio.git
cd tong-agent-studio

python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # 填入 DEEPSEEK_API_KEY

PYTHONPATH=. uvicorn src.main:app --reload
```

> **关于 `PYTHONPATH=.`**：脚本和包不在同一层目录时，Python 找不到 `app` 包。也可以在 IDE 里把项目标记为 Sources Root。

---

## 接口

| 接口 | 说明 |
|---|---|
| `POST /chat` | v0.1 直连版本，不调工具。契约已冻结，用来对照「有图」和「没图」的差别 |
| `POST /chat/react` | v0.2 主接口。返回 `reply`、`rounds`、`elapsed_ms`、`tool_trace`、完整历史 |
| `GET /tools` | 列出四个工具的名称与描述，确认模型看到的是什么 |
| `GET /demo` | 单文件演示页，可展开每轮工具调用 |

```bash
curl -X POST http://localhost:8000/chat/react -H "Content-Type: application/json" \
  -d '{"thread_id":"demo","user_input":"找出文件名包含 config 的文件"}'
```

---

## 数据与持久化

checkpoint 落在 `data/checkpoints/langgraph.db`（不入库）。SQLite 里只有两张表：`checkpoints`（状态快照，靠 `parent_checkpoint_id` 串成链）和 `writes`（节点执行中的中间写入）。

`checkpoint` 列是 msgpack 序列化的 BLOB，用数据库工具打开是乱码，这是正常的。要看对话内容用自带工具：

```bash
PYTHONPATH=. python scripts/inspect_checkpoints.py           # 列出所有线程
PYTHONPATH=. python scripts/inspect_checkpoints.py demo      # 看某个线程的消息
PYTHONPATH=. python scripts/inspect_checkpoints.py demo -v   # 连同 checkpoint 历史
```

---

## 测试

```bash
docker compose run --rm agent python tests/test_tools.py        # 工具层 16 条
docker compose run --rm agent python tests/test_react_graph.py  # 图与上下文 14 条
```

两组都是纯离线用例，不调模型。端到端场景（真调模型）在 `scripts/e2e_react.py`。

---

## 已知限制

1. **无鉴权**：所有接口完全开放，只能在内网或本地使用。
2. **无流式输出**：需要等模型完整生成才返回，首字延迟高。
3. **上下文只裁剪不压缩**：超过上限丢最旧的消息，被丢的信息不会进摘要。
4. **SQLite 全局单连接**：并发写入可能 `database is locked`，当前仅适合单 worker、低并发。
5. **兜底轮不重试**：`force_answer` 只跑一次，模型这一刻出错就只能原样返回。
6. **演示页不持久化 `thread_id`**：刷新即新会话。

---

## 目录结构

```
tong-agent-studio/
├── src/
│   ├── config.py              # 环境变量与各上限
│   ├── logging_conf.py        # 日志初始化
│   ├── db.py                  # checkpointer（SQLite）
│   ├── main.py                # FastAPI 入口
│   ├── static/demo.html       # 单文件演示页
│   ├── tools/                 # 四个只读工具、错误码、路径边界
│   └── workflow/
│       ├── state.py           # v0.1 AgentState
│       ├── nodes.py           # v0.1 单节点
│       ├── builder.py         # v0.1 直线图（/chat）
│       └── react/             # v0.2：state / prompts / context / nodes / builder
├── tests/                     # 工具层与图测试
├── scripts/                   # 演示数据、端到端验证、checkpoint 查看
├── data/                      # 运行时数据（不入库）
├── logs/                      # 运行日志（不入库）
├── sandbox/                   # Agent 可读的文件根目录（只读挂载，不入库）
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── requirements.in            # 直接依赖（人工维护）
└── requirements.txt           # 全量锁定（自动生成）
```

---

## License

本项目基于 [MIT License](LICENSE) 开源。

```
Copyright (c) 2026 Lin Tong
```

可以自由使用、修改、分发，包括商业用途，只需保留原始版权声明。

---

如果这个项目对你有帮助，欢迎 Star。有想一起做实验的方向，可以开 Issue 讨论。
