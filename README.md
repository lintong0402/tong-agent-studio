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
        Client（/demo、/demo/stream 页面 或 curl / Swagger）
                              │
      ┌───────────────────────┴──────────────────────────┐
      │ POST /chat/react                 POST /chat/react/stream
      │ 等全部算完再返回                  边算边推（SSE 事件流）
      ▼                                                  ▼
   ┌─────────────────────────────────────────────────────────┐
   │                 FastAPI  src/main.py                    │
   └───────────────────┬──────────────────────┬──────────────┘
                       │ invoke               │ astream_events
                       ▼                      ▼
   ┌─────────────────────────────────────────────────────────┐
   │  LangGraph  StateGraph（同一张图，两种执行方式）         │
   │                                                         │
   │      START ──▶ agent ──┐                                │
   │                ▲  │    │ 无 tool_calls                   │
   │     tools ◀────┘  │    └──────────▶ END                  │
   │       │           │ 超轮次                               │
   │       └───────────┴────────▶ force_answer ─▶ END         │
   │                                                         │
   │  agent        ：问模型，拿 tool_calls                    │
   │  tools        ：ToolNode 执行（官方预制节点）            │
   │  force_answer ：禁用工具，用已有结果收口                 │
   └───────────────────┬─────────────────────────────────────┘
                       │  messages（add_messages 累加）
                       ▼
        ┌────────────────────────────┐
        │  ChatOpenAI → DeepSeek     │  bind_tools(TOOLS)
        └──────────────┬─────────────┘
                       ▼
        ┌────────────────────────────────────────────┐
        │  checkpointer → data/checkpoints/langgraph.db
        │  SqliteSaver      ← 一次性路径（同步）
        │  AsyncSqliteSaver ← 流式路径（异步）
        │  两者读同一文件、同一张表，同一 thread_id 互通
        └────────────────────────────────────────────┘
```

四个关键设计点：

1. **状态与业务分离**：`ReactState` 只声明 `messages` 和 `rounds`，用 `add_messages` 管理追加语义。存哪儿、存多久由 checkpointer 决定，换后端不用改业务代码。
2. **循环的出口写在路由函数里**，不靠模型自觉。`should_continue` 只看两件事：这轮有没有 `tool_calls`、轮次到没到上限。
3. **会话靠 `thread_id` 隔离**：同一个 `thread_id` 共享历史，不同 `thread_id` 互不干扰。
4. **同一张图，两条出口**：`invoke` 和 `astream_events` 跑的是同一份图定义、同一套工具、同一个 thread 历史，区别只在执行方式。老接口 `/chat/react` 一行没改，留作对照组——流式出问题时能立刻判断是"图的问题"还是"流的问题"。

模型的「世界」只有 `sandbox/` 一个目录，通过四个只读工具访问：`list_dir`、`search_by_name`、`search_by_content`、`read_file`。只读、不越界这两条约束由工具层统一守住，不依赖提示词。

> **v0.3 的一个实测结论**：`ttft_ms` 在 1067~1764ms 之间，其中约 900ms 花在两次模型调用上，真正"生成答案"只有 200ms 左右。所以流式并没有让等待变短，**它让等待变得可见**——工具条、垫话、逐字输出填的是那 900ms。

---

## 当前进度

**v0.3 —— 流式输出（当前）**

| 能力 | 状态 |
|---|---|
| v0.1 / v0.2 的全部能力（图编排、ReAct 工具调用、只读文件工具、checkpoint、Docker） | ✅ |
| SSE 流式输出：`astream_events` + `StreamingResponse` | ✅ |
| 七类事件：`start` / `token` / `round_end` / `tool_start` / `tool_end` / `done` / `error` | ✅ |
| 60ms 时间窗合并，事件数比逐 chunk 推送少一个数量级（实测 token 间隔 61~65ms） | ✅ |
| 预置垫话：工具轮补一句过渡语，只进事件流、不进 `messages` | ✅ |
| 每条事件带 `t_ms` / `epoch_ms`，能定位时间花在哪一段 | ✅ |
| 独立流式页面 `/demo/stream`（老页面 `/demo` 零改动，留作对照组） | ✅ |
| 知识库问答 / 语义检索 | ❌ 见 Roadmap |

**下一步：v0.4 语义检索**——让 Agent 能回答"意思相近但字面不同"的问题。现在四个工具全是字面匹配，问「那个超时配置在哪个文件」它得先猜关键词。

---

## Roadmap

| 版本 | 目标 | 关键技术点 | 状态 |
|---|---|---|---|
| v0.1 | 最小可运行链路 | `StateGraph` 单节点编排、`add_messages`、DeepSeek 接入、`SqliteSaver` 按 `thread_id` 持久化、FastAPI `/chat`、Docker 部署 | ✅ |
| v0.2 | 工具调用（ReAct） | `bind_tools`、`ToolNode`、条件边、轮次上限与兜底、只读文件工具与路径边界、上下文窗口、演示页 | ✅ |
| v0.3 | 流式输出 | `astream_events`、SSE 七类事件、60ms 时间窗合并、预置垫话、事件时间戳 | ✅ |
| v0.4 | 语义检索（RAG 第一步） | 文档切分、embedding、余弦相似度检索、检索封装为工具、与关键词检索的对照实验 | 下一步 |
| v0.5 | 检索质量 | rerank、混合检索（关键词 + 向量）、评估集与召回率 | 计划中 |
| v0.6 | 人工介入与可恢复执行 | `interrupt`、断点续跑、durable execution | 计划中 |
| v0.7 | 记忆完善 | 会话摘要压缩、长期记忆 | 计划中 |
| v0.8 | 正式界面 | 会话管理、历史回放、多 thread 切换 | 计划中 |
| v0.9 | 语音交互 | ASR / TTS 接入，语音转文本后进同一张图 | 计划中 |
| v1.0 | 可交付形态 | Postgres 存储、鉴权、多 worker、可观测性 | 计划中 |

设备控制（结构化指令 → 硬件动作）保留为 v1.0 之后的探索方向，不进版本承诺。

### 为什么是这个顺序

**1. 工具调用排在第二个，因为它决定这张图有没有「形状」。**

v0.1 的图是 `START → chat → END`，一条直线，本质上和一个普通 HTTP 接口没有区别。加上条件边和循环之后，才第一次出现「模型自己决定下一步走哪」——这是 Agent 与链式调用的分水岭。没有这一层，后面的检索、语音、设备控制都只是在往直线上挂节点。

**2. 流式排在第三个，因为它是调试工具，不是展示功能。**

调工具调用时，如果只拿得到最终响应，就无法判断模型选了哪个工具、参数传对没有。`astream_events` 能暴露 `on_tool_start` / `on_tool_end` 这类中间事件，先有可观测性，再调复杂逻辑。v0.3 做下来也验证了这一点：加上事件时间戳之后，"慢在哪一段"从猜变成了读数。

**3. 语义检索排在流式之后，因为检索得先能看见过程。**

检索的本质是「把查到的片段当工具结果返回」，失败模式和文件工具一模一样：搜不到、搜太多、搜错。等轨迹能看清每一步之后再上检索，调的是参数；反过来先上，调的是猜。

而且现在有了天然对照组：v0.2 的 `search_by_content` 就是关键词匹配。同一个问题喂给两套检索，**哪一类问题关键词失效、向量能不能补上**——这正是 v0.4 要回答的问题。

### v0.4 的两个判断

写在这里，是为了以后不反复论证。

**判断一：先不引入向量库，用 numpy 暴力算余弦相似度。**

`sandbox/` 的文档切完大概几百到一两千个 chunk，这个量级下一次全量余弦相似度是毫秒级——一个 `(n, d) @ (d,)` 的矩阵乘就够了。Chroma / Qdrant 的收益要等到几万 chunk 或需要并发写时才出现，而当下付出的代价是镜像变大、多一个持久化目录、多一套 API。

向量库留到 v0.5：那时要做"同一份数据、两套实现"的对比，换的成本和收益都能量化，而不是凭"业界都这么干"。

**判断二：先做对照实验，不先调参。**

v0.4 的产出不是"能检索了"，而是"**关键词检索和向量检索各自在哪类问题上失效**"。所以先准备一组问题（10 条左右），同一批问题分别喂 `search_by_content` 和 `search_docs`，记录命中与不命中。

没有这组数据，后面调 chunk size、调 `top_k` 全是凭手感；有了它，每次改动都能说"召回从 6/10 到 9/10"。

**一个待定的技术点**：DeepSeek 没有 embedding 接口，向量得从别处来。候选是云端 API（BAAI/bge-m3 之类，有免费额度）和本地模型（`sentence-transformers`，但会把镜像撑大不少）。按"低成本 + 可切换"的原则，v0.4 倾向先走云端 API，把 embedding 调用封在一个函数里，将来换本地只改这一处。

> **执行说明**：只锁最近两个版本（v0.4、v0.5），再往后的版本保留为方向而不是承诺——技术栈会变，优先级也会变，写死太远的计划反而会绑住手脚。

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

打开 <http://localhost:8000/demo> 是一次性演示页，<http://localhost:8000/demo/stream> 是流式版。两个页面可以对照着看：同一个问题，一边等 1.5 秒后整段出现，一边先出"思考中"、再出工具条、再逐字吐字。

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
| `POST /chat/react/stream` | v0.3 流式接口。SSE，七类事件，边算边推；请求体与 `/chat/react` 完全相同 |
| `GET /tools` | 列出四个工具的名称与描述，确认模型看到的是什么 |
| `GET /demo` | 单文件演示页，可展开每轮工具调用 |
| `GET /demo/stream` | v0.3 流式演示页，逐字输出 + 工具状态条，与 `/demo` 并存 |

```bash
curl -X POST http://localhost:8000/chat/react -H "Content-Type: application/json" \
  -d '{"thread_id":"demo","user_input":"找出文件名包含 config 的文件"}'
```

流式接口用 `curl -N` 看（`-N` 关掉 curl 自己的输出缓冲，否则只能看到最后一次性吐出来）：

```bash
curl -N -X POST http://localhost:8000/chat/react/stream \
  -H "Content-Type: application/json" \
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

# 流式冒烟：真调模型，打印整条 SSE 事件流
docker compose run --rm agent python tests/smoke_stream.py
```

前两组是纯离线用例，不调模型。流式冒烟和 `scripts/e2e_react.py` 会真调模型，需要有 API key 和网络。

`smoke_stream.py` 可以带一个 `thread_id` 参数，用来验证同一会话的第二轮能读回历史。

> 这三个命令跑的是**镜像里的代码**。改了 `src/` 之后要么 `docker compose up -d --build` 重建，要么临时挂载 —— `-v "$PWD/src:/app/src:ro"` —— 否则测的还是旧代码，容易得出"改了没效果"的结论。

---

## 已知限制

1. **无鉴权**：所有接口完全开放，只能在内网或本地使用。
2. **上下文只裁剪不压缩**：超过上限丢最旧的消息，被丢的信息不会进摘要。
3. **SQLite 有两份 saver 指向同一个文件**：`/chat/react` 用同步 `SqliteSaver`，流式用 `AsyncSqliteSaver`。两者的读写是同一张表，同一 thread 能互通，但两个连接同时写可能 `database is locked`。开 WAL 能缓解，会动 v0.2 的 `db.py`，留到后续版本。
4. **心跳只有配置，没有接线**：`STREAM_HEARTBEAT_S` 和 `sse_comment()` 都在，但流循环里还没有触发点。当前是 uvicorn 直连、没有反代，静默不会被断，所以先留着；加 Nginx 之前必须补上。
5. **流式接口的 200 不等于成功**：响应头在建流时就发出去了，之后出错只能发 `error` 事件。前端必须同时处理"收到 `error`"和"没收到 `done` 就 EOF"两种情况。
6. **兜底轮不重试**：`force_answer` 只跑一次，模型这一刻出错就只能原样返回。
7. **演示页不持久化 `thread_id`**：刷新即新会话。

---

## 目录结构

```
tong-agent-studio/
├── src/
│   ├── config.py              # 环境变量与各上限（含 STREAM_* 三项）
│   ├── logging_conf.py        # 日志初始化
│   ├── db.py                  # checkpointer（同步 SQLite）
│   ├── main.py                # FastAPI 入口
│   ├── static/
│   │   ├── demo.html          # v0.2 演示页（冻结，留作对照）
│   │   └── demo-stream.html   # v0.3 流式演示页
│   ├── stream/                # v0.3：流式输出
│   │   ├── sse.py             #   SSE 编码（事件行 + 空行）
│   │   ├── emitter.py         #   事件翻译：astream_events → 七类业务事件
│   │   └── checkpoint.py      #   异步图（AsyncSqliteSaver 懒加载单例）
│   ├── tools/                 # 四个只读工具、错误码、路径边界
│   └── workflow/
│       ├── state.py           # v0.1 AgentState
│       ├── nodes.py           # v0.1 单节点
│       ├── builder.py         # v0.1 直线图（/chat）
│       └── react/             # v0.2：state / prompts / context / nodes / builder
├── tests/                     # 工具层、图、流式冒烟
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
