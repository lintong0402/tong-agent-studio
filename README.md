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
- 一个只在 notebook 里能跑的东西，怎么变成有 HTTP 接口、能容器化部署的服务？
- 换模型、换存储、加工具，代码要改多少？

这个仓库把这些问题一个个拆开、落到代码里，每一步都有对应的提交记录和说明。**它是学习路径的产物，不是教程的复制品。**

---

## 架构

```
                 Client
        （curl / Swagger / 后续演示界面）
                     │
                     │ POST /chat  {thread_id, user_input}
                     ▼
        ┌────────────────────────────┐
        │   FastAPI  src/main.py     │
        └────────────┬───────────────┘
                     │  graph.invoke(state, config)
                     ▼
        ┌────────────────────────────┐
        │  LangGraph  StateGraph     │
        │                            │
        │   START ──▶ chat ──▶ END   │
        └────────────┬───────────────┘
                     │  AgentState.messages（add_messages 累加）
                     ▼
        ┌────────────────────────────┐
        │  ChatOpenAI → DeepSeek     │  src/workflow/nodes.py
        └────────────┬───────────────┘
                     │
                     ▼
        ┌────────────────────────────┐
        │  SqliteSaver（checkpoint）  │  data/checkpoints/langgraph.db
        │  按 thread_id 隔离会话      │
        └────────────────────────────┘
```

三个关键设计点：

1. **状态与业务分离**：`AgentState` 只声明 `messages`，用 `add_messages` reducer 管理追加语义（它还会按消息 id 做去重替换，不是无脑 append）。
2. **节点无状态**：`chat_node` 拿到完整 state、返回增量、不碰存储。存哪儿、存多久，由 checkpointer 决定，换后端不用改业务代码。
3. **会话靠 `thread_id` 隔离**：同一个 `thread_id` 共享历史，不同 `thread_id` 互不干扰。这是多用户/多会话的基础。

---

## 当前进度

**v0.1 —— 最小可运行链路（当前）**

| 能力 | 状态 | 说明 |
|---|---|---|
| LangGraph 图编排 | ✅ | 单节点 `chat`，单入口 |
| DeepSeek 接入 | ✅ | 走 OpenAI 兼容协议，换模型只改 `.env` |
| SQLite checkpoint | ✅ | 会话跨进程持久化 |
| HTTP 接口 | ✅ | `POST /chat` + 自动 Swagger |
| Docker 部署 | ✅ | 一键构建启动，数据卷挂载 |
| checkpoint 查看工具 | ✅ | `scripts/inspect_checkpoints.py` |
| 工具调用 / RAG / 流式输出 | ❌ | 见 Roadmap |

**下一步：v0.2 工具调用（ReAct）**——让模型自己决定要不要调工具、调完是否再来一轮。

---

## Roadmap

| 版本 | 目标 | 关键技术点 | 状态 |
|---|---|---|---|
| v0.1 | 最小可运行链路 | `StateGraph` 单节点编排、`AgentState` + `add_messages`、DeepSeek 接入、`SqliteSaver` 按 `thread_id` 持久化、FastAPI `/chat`、Docker 部署 | ✅ 已完成 |
| v0.2 | 工具调用（ReAct） | `bind_tools`、`ToolNode`、条件边、循环终止判断 | 进行中 |
| v0.3 | 流式输出 | `astream_events`、SSE、`curl -N` 验证 | 计划中 |
| v0.4 | 知识库问答（RAG） | 文档切分、embedding、向量库、检索封装为工具 | 计划中 |
| v0.5 | 人工介入与可恢复执行 | `interrupt`、断点续跑、durable execution | 计划中 |
| v0.6 | 记忆完善 | 会话摘要压缩、长期记忆 | 计划中 |
| v0.7 | 演示界面 | Chainlit / Gradio（纯 Python，不写前端） | 计划中 |
| v0.8 | 语音交互 | ASR / TTS 接入，语音转文本后进同一张图 | 计划中 |
| v0.9 | 设备控制 | 结构化指令 → 硬件动作，Agent 输出落到真实世界 | 计划中 |
| v1.0 | 可交付形态 | Postgres 存储、鉴权、多 worker、可观测性 | 计划中 |

### 为什么是这个顺序

**1. 工具调用排在第二个，因为它决定这张图有没有"形状"。**

v0.1 的图是 `START → chat → END`，一条直线，本质上和一个普通 HTTP 接口没有区别。加上条件边和循环之后，才第一次出现"模型自己决定下一步走哪"——这是 Agent 与链式调用的分水岭。没有这一层，后面的检索、语音、设备控制都只是在往直线上挂节点。

**2. 流式排在第三个，因为它是调试工具，不是展示功能。**

调工具调用时，如果只拿得到最终响应，就无法判断模型选了哪个工具、参数传对没有。`astream_events` 能暴露 `on_tool_start` / `on_tool_end` 这类中间事件，先有可观测性，再调复杂逻辑。它本身实现成本也很低：主要工作在服务端，FastAPI 用 `StreamingResponse` 包一层 SSE 即可，消费方只是被动接收。

**3. 前端排到 v0.7，因为它是"壳"，而且接口还会变。**

v0.2 到 v0.5 每一版都会改动 `/chat` 的响应结构（工具调用要返回 tool_calls，流式要改成 SSE，人工介入要返回 interrupt 状态）。此时写前端，等于每加一个后端能力就重写一次界面。而面试和分享场景真正被看的是**图怎么编排、状态怎么流动、工具怎么调度**，不是页面美观度。

需要图形界面时有两条零前端成本的路径：开发期用 LangGraph 自带的 Studio 做单步调试（可视化图、逐节点看 state 变化），演示期用 Chainlit（`pip install chainlit`，几十行 Python 就能出完整聊天界面，流式逐字渲染是内置的）。自研前端放到 v1.0 之后，甚至永远不做。

> **执行说明**：只锁最近两个版本（v0.2、v0.3），再往后的版本保留为方向而不是承诺——技术栈会变，优先级也会变，写死太远的计划反而会绑住手脚。

进度会同步到公众号「桐向朝阳」的实践记录里。

---

## 技术选型

**为什么是 LangGraph，而不是纯 LangChain Chain？**

`Chain` 是线性的：A → B → C，适合一次性的处理流水线。Agent 的本质是**循环和分支**——模型决定要不要调工具、调完要不要再来一轮、什么条件下结束。这类控制流用 `Chain` 表达会非常别扭，用图表达则是天然的：节点是动作，边是条件。

而且 LangGraph 把「状态」变成了显式的、可持久化的东西。这是 Chain 做不到的：Chain 的状态活在内存里，进程一停就没了。

**为什么是 DeepSeek？**

OpenAI 兼容协议。这意味着换模型只改三个环境变量，代码零改动——`ChatOpenAI` 指向任何兼容端点都能用。同时中文表达和成本更适合个人项目长期迭代。

**为什么 checkpoint 先用 SQLite？**

零运维。单文件、无服务、本地就能跑，适合验证阶段。代价是并发写入弱（见「已知限制」），所以 Roadmap 里明确规划了向 Postgres 迁移。

**为什么 FastAPI？**

同步函数自动进线程池、Pydantic 做请求校验、自带 OpenAPI 文档。对一个要快速验证接口形态的项目，几乎没有更省事的选择。

---

## 快速开始

### 先准备演示数据（两种方式都要）

`sandbox/` 里的内容**不进版本库**（它是给 Agent 看的假数据，不是源码），clone 下来是空目录。跑一次脚本重建：

```bash
python3 scripts/make_demo_sandbox.py
```

生成 8 个文件，含一个 7000 行 / 314KB 的大日志，覆盖列目录、按名搜、按内容搜、读文件四类演示。

### 方式一：本地运行

环境要求：Python 3.11+

```bash
git clone https://github.com/lintong0402/tong-agent-studio.git
cd tong-agent-studio

python3.11 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# 编辑 .env，填入你的 DeepSeek API Key
```

先验证图链路（不启服务）：

```bash
PYTHONPATH=. python scripts/test_graph.py
```

再启动 HTTP 服务：

```bash
PYTHONPATH=. uvicorn src.main:app --reload
```

打开 <http://localhost:8000/docs> 即可在浏览器里调试。

> **关于 `PYTHONPATH=.`**：脚本和包不在同一层目录时，Python 找不到 `app` 包。也可以把项目标记为 Sources Root（PyCharm），或装成包，二选一。

### 方式二：Docker

```bash
cp .env.example .env
# 填入 API Key

docker compose up -d --build

# 日志：文件与控制台各一份
tail -f logs/app.log          # 宿主机直接看（推荐）
docker compose logs -f        # 容器标准输出
```

> 国内拉取 `python:3.11-slim` 常超时，建议先在 Docker Desktop → Settings → Docker Engine 配置镜像加速：
>
> ```json
> "registry-mirrors": ["https://docker.m.daocloud.io", "https://docker.1ms.run"]
> ```

---

## 接口

### `POST /chat`

请求：

```json
{
  "thread_id": "user-001",
  "user_input": "用一句话介绍 LangGraph"
}
```

响应：

```json
{
  "messages": [
    { "type": "human", "content": "用一句话介绍 LangGraph" },
    { "type": "ai", "content": "LangGraph 是一个用图结构编排…的框架。" }
  ]
}
```

`messages` 返回的是**该 thread 的完整历史**，不只是本轮回复。

### 会话记忆验证

用同一个 `thread_id` 连发两次：

```bash
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"thread_id":"demo","user_input":"用一句话介绍 LangGraph"}'

curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"thread_id":"demo","user_input":"我刚才问了你什么？"}'
```

第二次能正确复述第一次的问题，说明 checkpoint 生效。

---

## 数据与持久化

checkpoint 数据落在 `data/checkpoints/langgraph.db`（已在 `.gitignore` 中，不进仓库）。

> **`sandbox/` 是只读沙箱，不是代码执行沙箱。** 它是 Agent 能读到的文件根目录，以 `:ro` 挂载进容器，路径不允许逃逸。内容不进仓库，由 `scripts/make_demo_sandbox.py` 生成。

SQLite 里只有两张表：

| 表 | 作用 |
|---|---|
| `checkpoints` | 每次状态快照，`parent_checkpoint_id` 串成链，支持回溯 |
| `writes` | 节点执行过程中的中间写入 |

**注意：`checkpoint` 列是 msgpack 序列化的 BLOB，用数据库工具打开是乱码，这是正常的。**

要看懂对话内容，用仓库自带工具：

```bash
PYTHONPATH=. python scripts/inspect_checkpoints.py              # 列出所有线程
PYTHONPATH=. python scripts/inspect_checkpoints.py demo         # 看某个线程的消息
PYTHONPATH=. python scripts/inspect_checkpoints.py demo -v      # 连同 checkpoint 历史
```

这个工具也解释了一个常见困惑：**为什么同一个 thread 里会出现多条一模一样的用户消息？** 因为 LangGraph 先把输入写进 checkpoint 再执行节点，如果节点执行失败（比如 API Key 无效），输入已经落盘且不会回滚，重试就会叠加。

---

## 已知限制

诚实记录当前版本的问题，这也是下一步的改进清单：

1. **全局单连接**：`builder.py` 中 SQLite 连接在模块加载时创建并被所有请求共享，并发写入可能 `database is locked`。当前仅适合单 worker、低并发。
2. **历史全量发送**：每次调用都把整个 `messages` 发给模型，长会话 token 成本线性增长，尚未做窗口裁剪或摘要压缩。
3. **无鉴权**：`/chat` 完全开放，只能在内网或本地使用。
4. **无流式输出**：需要等模型完整生成才返回，首字延迟高。
5. **checkpoint 在容器内为 bind mount**：适合单机，不适合多副本部署。

---

## 目录结构

```
tong-agent-studio/
├── src/
│   ├── config.py              # 环境变量与路径初始化
│   ├── main.py                # FastAPI 入口（应用对象名为 app）
│   └── workflow/
│       ├── state.py           # AgentState 定义
│       ├── nodes.py           # 节点实现
│       └── builder.py         # 图构建与编译
├── scripts/
│   ├── test_graph.py          # 命令行验证图链路
│   └── inspect_checkpoints.py # checkpoint 内容查看
├── docs/
│   └── docker-notes.md        # Docker 配置详解与命令速查
├── data/checkpoints/          # 运行时数据（不入库）
├── logs/                      # 应用日志 app.log（映射到容器 /app/logs，内容不入库）
├── sandbox/                   # Agent 可读的文件根目录（只读挂载，内容不入库）
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── LICENSE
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
