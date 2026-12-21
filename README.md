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
- 一个只在 notebook 里能跑的东西，怎么变成有 HTTP 接口、能容器化部署、**出问题能查** 的服务？

这个仓库把这些问题一个个拆开、落到代码里，每一步都有对应的提交记录和说明。**它是学习路径的产物，不是教程的复制品。**

---

## 架构

v0.2 的图有了分叉和环，不再是一条直线：

```
                 Client（/demo 页面 或 curl / Swagger）
                              │
                              │ POST /chat/react  {thread_id, user_input}
                              ▼
                 ┌────────────────────────────┐
                 │   FastAPI  src/main.py     │
                 └──────────────┬─────────────┘
                                │ graph.invoke({messages, rounds:0}, thread_id)
                                ▼
        ┌───────────────────────────────────────────────┐
        │  LangGraph  StateGraph（循环 + 条件边）        │
        │                                               │
        │        START ──▶ agent ──┐                    │
        │                  ▲  │    │ 无 tool_calls       │
        │       tools ◀────┘  │    └──────────▶ END     │
        │         │           │ 超轮次                  │
        │         └───────────┴────────▶ force_answer ─▶ END
        │                                               │
        │   agent        ：问模型，拿 tool_calls         │
        │   tools        ：ToolNode 执行（官方预制节点）  │
        │   force_answer ：禁用工具，用已有结果收口       │
        └──────────────┬────────────────────────────────┘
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

四个关键设计点：

1. **状态与业务分离**：`ReactState` 只声明 `messages` 和 `rounds`，用 `add_messages` reducer 管理追加语义（它还会按消息 id 做去重替换，不是无脑 append）。
2. **节点无状态**：节点拿到完整 state、返回增量、不碰存储。存哪儿、存多久，由 checkpointer 决定，换后端不用改业务代码。
3. **循环的出口写在路由函数里**，不靠模型自觉。`should_continue` 只看两件事：这轮有没有 `tool_calls`、`rounds` 到没到上限。`recursion_limit` 是最后一道熔断（触发即抛异常），不承担正常终止职责。
4. **会话靠 `thread_id` 隔离**：同一个 `thread_id` 共享历史，不同 `thread_id` 互不干扰。

---

## 当前进度

**v0.2 —— ReAct 工具调用（当前）**

| 能力 | 状态 | 说明 |
|---|---|---|
| LangGraph 图编排 | ✅ | v0.1 单节点链路保留在 `/chat`，v0.2 新图走 `/chat/react` |
| DeepSeek 接入 | ✅ | 走 OpenAI 兼容协议，换模型只改 `.env` |
| 工具调用（ReAct） | ✅ | `bind_tools` + `ToolNode` + 条件边 + 轮次上限 + 兜底轮 |
| 只读文件工具 | ✅ | `list_dir` / `search_by_name` / `search_by_content` / `read_file` |
| 路径边界防护 | ✅ | `WorkspaceGuard` 拦截 `..`、绝对路径、符号链接逃逸；容器内 `sandbox:ro` |
| 上下文窗口 | ✅ | 发送前裁剪到 `MAX_CONTEXT_MESSAGES`，并修复被切断的调用/回执配对 |
| 前端演示页 | ✅ | `/demo` 单文件页面，可看每轮工具调用轨迹 |
| 日志可观测性 | ✅ | 文件 + 控制台双出口，日志落到宿主机 `logs/app.log` |
| SQLite checkpoint | ✅ | 会话跨进程持久化 |
| Docker 部署 | ✅ | 一键构建启动，数据/日志/沙箱三个卷 |
| 流式输出 / RAG | ❌ | 见 Roadmap |

**下一步：v0.3 流式输出**——把 `graph.invoke` 换成 `astream_events`，边跑边推。

---

## 工具层：四个只读工具

Agent 能看到的「世界」就是 `sandbox/` 这一个目录，四类动作：

| 工具 | 作用 | 典型参数 |
|---|---|---|
| `list_dir` | 列目录（有深度上限，跳过 `.git`/`node_modules` 等） | `{"path": ".", "depth": 1}` |
| `search_by_name` | 按文件名关键词搜（大小写不敏感） | `{"keyword": "config", "path": "."}` |
| `search_by_content` | 按文件内容搜，返回命中行号与上下文 | `{"keyword": "LangGraph", "path": "."}` |
| `read_file` | 读文本文件（有字节数与行数上限） | `{"path": "notes/docker.md"}` |

设计上的三个取舍：

- **只读，不提供 write / delete / move**。演示阶段最有价值的是「能不能找对东西」，写操作会把风险和责任一起引入。
- **失败返回错误码，不抛异常**。统一 9 个错误码（`E_PATH_ESCAPE`、`E_NOT_FOUND`、`E_NOT_TEXT`、`E_TOO_LARGE`、`E_DEPTH_LIMIT`…），模型能读懂并换路子，日志也好聚合。
- **工具描述只写「能做什么」，边界写进系统提示词**。工具描述是给模型判断「该不该调」用的，写长了会被忽略。

> 想自己加工具：在 `src/tools/file_tools.py` 写函数 → 加到同文件末尾的 `TOOLS` 列表 → 同步 `src/tools/__init__.py` 的 import 和 `__all__`。三处少改一处，`import *` 会直接报 `AttributeError`。

---

## 日志：出问题第一个看的地方

默认双出口，容器里同时打 stdout 和文件；文件通过卷映射到宿主机。

```bash
tail -f logs/app.log        # 宿主机直接看（推荐）
docker compose logs -f      # 容器标准输出
```

格式是固定四段：`时间 | 级别 | 模块 | 消息`。一次完整的三轮 ReAct 长这样：

```
2026-12-21 09:15:24 | INFO | httpx            | HTTP Request: POST https://api.deepseek.com/chat/completions "HTTP/1.1 200 OK"
2026-12-21 09:15:25 | INFO | agent.react      | agent 第 1 轮 | 上下文(1 条 | 用户) | 请求工具 ['search_by_name', 'search_by_content']
2026-12-21 09:15:25 | INFO | agent.tools      | tool=search_by_name args={'keyword': 'config', 'path': '.'} ok=True elapsed=2ms
2026-12-21 09:15:25 | INFO | agent.tools      | tool=search_by_content args={'keyword': 'LangGraph', 'path': '.'} ok=True elapsed=5ms
2026-12-21 09:15:26 | INFO | agent.react      | agent 第 2 轮 | 上下文(4 条 | 用户 | AI要工具[search_by_name,search_by_content] | 工具结果[search_by_name] | 工具结果[search_by_content]) | 请求工具 无
2026-12-21 09:15:26 | INFO | agent.api        | react 完成 | thread=demo-xxx rounds=2 tools=2 elapsed=1808ms
```

`上下文(...)` 这段是**发给模型的那份序列**，不是数据库里的全量历史，读法：

| 片段 | 含义 |
|---|---|
| `4 条` | 这次真正发出去的消息数（**不含 system prompt**） |
| `用户` | 用户提问 |
| `AI要工具[x,y]` | 模型这一轮要调 x 和 y（一次开两张票） |
| `工具结果[x]` / `工具结果[x 失败]` | 工具 x 的回执，失败会标出来 |
| `AI回答` | 这一轮不要工具，循环结束 |

括号只是**字段边界**：日志用 `|` 分字段，上下文内部也用 `|` 分消息，不加括号就分不清上下文在哪结束。

三个可调的环境变量（写在 `.env` 或命令行前置）：

| 变量 | 默认 | 用途 |
|---|---|---|
| `LOG_TO_CONSOLE` | `true` | 设 `false` 就只留文件，`docker compose logs` 立刻变干净 |
| `LOG_LEVEL` | `INFO` | 设 `DEBUG` 看更细的过程 |
| `MAX_ROUNDS` | `5` | 压到 `1` 就能压测兜底轮：`MAX_ROUNDS=1 docker compose up -d --build` |

---

## 踩过的坑

真实调试的记录，每一条都有日志或测试作证。这部分是 v0.2 的主要工作量所在——**能跑**和**能持续跑**之间隔着它们。

| # | 症状 | 根因 | 修法 |
|---|---|---|---|
| 1 | 同一个会话连问三句，第三句返回「工具调用轮次已达上限」 | `rounds` 用了 `Annotated[int, operator.add]`，在 checkpoint 里跨提问累加，`MAX_ROUNDS=5` 变成「会话总额度」 | 去掉 reducer 改普通 `int`，节点返回绝对值，每次请求传 `rounds: 0` |
| 2 | 前端工具轨迹里混着上一轮的调用 | 轨迹提取扫了整段历史 | 按最后一条 `HumanMessage` 截断，只看本轮 |
| 3 | 兜底轮当次 200，同一个 thread 再问一句就 400 | `force_answer` 临时补的 `ToolMessage` 只放进返回值的一半，没写回 state，历史里留下「有票没回执」 | 返回 `[*filled, resp]`，并在 `agent` 入口加自愈修补（补齐回执、丢弃孤儿回执） |
| 4 | 兜底时用户看到 `<｜｜DSML｜｜> calls>` 这类标记 | `tool_choice="none"` 让模型输出了伪工具语法 | 兜底轮干脆**不 bind_tools**，改用提示词显式声明「本轮工具已停用」 |
| 5 | `MAX_ROUNDS=1` 压测「没生效」 | `docker-compose.yml` 只透传了 `LOG_LEVEL`，命令行变量进不了容器 | 补 `MAX_ROUNDS` / `MAX_CONTEXT_MESSAGES` 透传 |
| 6 | 两个任务的提问，模型多跑了整整一轮 | 工具本身大小写不敏感，但提示词没说，模型用小写又搜了一遍 | 提示词加第 7 条：同一目标不换写法重试，并把「多一轮 = 用户多等一秒」写进代价里。实测 `rounds` 3→2，耗时 2733ms→1808ms |
| 7 | 页面上的工具结果被截断，没有省略号 | 后端 `content[:160]` 硬切，前端也没提示 | 后端补 `detail/chars/truncated` 字段，前端三行折叠 + 「展开全文」 |
| 8 | 日志看出问题，但日志本身看不懂 | 摘要写成 `Human AI→[x] Tool Tool`：符号没定义、看不出哪个回执属于哪张票 | 改成自解释写法 `用户 / AI要工具[x] / 工具结果[x]`，并给上下文加括号 |
| 9 | 容器日志不知道在哪 | 应用只打 stdout，Docker Desktop 在 Mac 上跑在 Linux VM 里，`/var/lib/docker` 在宿主机根本不存在 | 日志落文件 + `./logs:/app/logs` 卷映射，宿主机 `tail -f` |
| 10 | `docker compose up` 报 `no configuration file provided` | 终端停在 `~`，不在项目根目录 | `cd` 到 `docker-compose.yml` 所在目录再执行 |

---

## Roadmap

| 版本 | 目标 | 关键技术点 | 状态 |
|---|---|---|---|
| v0.1 | 最小可运行链路 | `StateGraph` 单节点编排、`AgentState` + `add_messages`、DeepSeek 接入、`SqliteSaver` 按 `thread_id` 持久化、FastAPI `/chat`、Docker 部署 | ✅ 已完成 |
| v0.2 | 工具调用（ReAct） | `bind_tools`、`ToolNode`、条件边、轮次上限与兜底、只读文件工具与路径边界、上下文窗口与配对修复、日志双出口、演示页 | ✅ 已完成 |
| v0.3 | 流式输出 | `astream_events`、SSE、`curl -N` 验证；顺带引入请求级 `trace_id` | 下一步 |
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

调工具调用时，如果只拿得到最终响应，就无法判断模型选了哪个工具、参数传对没有。`astream_events` 能暴露 `on_tool_start` / `on_tool_end` 这类中间事件，先有可观测性，再调复杂逻辑。它本身实现成本也很低：主要工作在服务端，FastAPI 用 `StreamingResponse` 包一层 SSE 即可。

**3. RAG 排在流式之后，因为检索得先能看见过程。**

RAG 的本质是「把检索结果当工具返回」，它的失败模式和文件工具一模一样：搜不到、搜太多、搜错。等流式和轨迹能看清每一步之后再上 RAG，调的是参数；反过来先上，调的是猜。

> **执行说明**：只锁最近两个版本（v0.3、v0.4），再往后的版本保留为方向而不是承诺——技术栈会变，优先级也会变，写死太远的计划反而会绑住手脚。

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

### 准备演示数据（必需）

`sandbox/` 里的内容**不进版本库**（它是给 Agent 看的假数据，不是源码），clone 下来是空目录。跑一次脚本重建：

```bash
python3 scripts/make_demo_sandbox.py
```

生成 8 个文件，含一个 7000 行 / 314KB（322000 字节）的大日志，覆盖列目录、按名搜、按内容搜、读文件四类演示，专门为「多意图提问」「搜不到要如实说」这些用例准备。

### 方式一：Docker（推荐）

```bash
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY

docker compose up -d --build
```

打开 <http://localhost:8000/demo> 就是演示页。

> **`no configuration file provided`** 通常是终端没在项目根目录。`cd` 到 `docker-compose.yml` 所在目录再执行。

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

> **关于 `PYTHONPATH=.`**：脚本和包不在同一层目录时，Python 找不到 `app` 包。也可以把项目标记为 Sources Root（PyCharm），或装成包，二选一。

---

## 接口

### `POST /chat/react`（v0.2）

请求：

```json
{
  "thread_id": "demo-001",
  "user_input": "请帮我做两个任务：1.找出所有文件名包含 config 的文件；2.找出内容包含 LangGraph 的文件"
}
```

响应：

```json
{
  "thread_id": "demo-001",
  "reply": "任务 1：demo/config.yml、projects/alpha/config.yml、projects/beta/config.yml……",
  "rounds": 2,
  "elapsed_ms": 1808,
  "tool_trace": [
    {
      "round": 1,
      "name": "search_by_name",
      "args": { "keyword": "config", "path": "." },
      "ok": true,
      "summary": "{\"keyword\": \"config\", \"matches\": [...",
      "detail": "（完整结果，前端展开时用）",
      "chars": 386,
      "truncated": false
    }
  ],
  "messages": ["…该 thread 的完整历史…"]
}
```

- `rounds`：本次提问实际跑了几轮 ReAct 循环（**不含**上一句的历史）
- `tool_trace`：只包含本轮调用；`summary` 是 160 字预览，`detail` 是完整结果（上限 `MAX_TRACE_DETAIL`，默认 4000 字符）
- `messages`：完整历史，方便前端做「重新渲染整段对话」

### `POST /chat`（v0.1，已冻结）

不调工具的直连版本，用来对照「有图」和「没图」的差别。契约不再改动。

```bash
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"thread_id":"demo","user_input":"用一句话介绍 LangGraph"}'
```

### `GET /tools`

列出四个工具的 name 和 description（第一行）。调提示词之前先用它确认「模型看到的描述」到底是什么——描述写错，模型就会调错工具。

### `GET /demo`

单文件演示页：提问、看回复、展开每轮工具调用。`thread_id` 每次刷新随机生成。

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

## 测试

```bash
# 工具层：16 条，纯离线
docker compose run --rm -e SANDBOX_ROOT=/app/sandbox \
  -v "$PWD/src:/app/src:ro" -v "$PWD/tests:/app/tests:ro" -v "$PWD/sandbox:/app/sandbox:ro" \
  agent python tests/test_tools.py

# 图与上下文：14 条，纯离线（不调模型）
docker compose run --rm -e SANDBOX_ROOT=/app/sandbox \
  -v "$PWD/src:/app/src:ro" -v "$PWD/tests:/app/tests:ro" -v "$PWD/sandbox:/app/sandbox:ro" \
  agent python tests/test_react_graph.py

# 端到端：5 个场景，真调模型（约 2~3 分钱）
docker compose run --rm -e SANDBOX_ROOT=/app/sandbox \
  -v "$PWD/src:/app/src:ro" -v "$PWD/sandbox:/app/sandbox:ro" \
  agent python scripts/e2e_react.py
```

最后一组覆盖了「同一个 thread 连问四句」「搜不到要如实说」「多意图并行」这些只有跑起来才会暴露的场景，坑 #1、#3、#6 都是从这里抓到并回归验证的。

---

## 已知限制

诚实记录当前版本的问题，这也是下一步的改进清单：

1. **无鉴权**：所有接口完全开放，只能在内网或本地使用。
2. **无流式输出**：需要等模型完整生成才返回，首字延迟高。
3. **上下文只裁剪不压缩**：超过 `MAX_CONTEXT_MESSAGES` 就丢最旧的，被丢的信息不会进摘要。长会话里「第一句问过什么」会真的消失。
4. **全局单连接**：`db.py` 中 SQLite 连接在模块加载时创建并被所有请求共享，并发写入可能 `database is locked`。当前仅适合单 worker、低并发。
5. **兜底轮没有重试**：`force_answer` 只跑一次，模型这一刻抽风就只能把抽风的话返回给用户。
6. **演示页不持久化 `thread_id`**：刷新即新会话，没有 localStorage。
7. **checkpoint 在容器内为 bind mount**：适合单机，不适合多副本部署。

---

## 目录结构

```
tong-agent-studio/
├── src/
│   ├── config.py              # 环境变量与路径初始化（含各上限）
│   ├── logging_conf.py        # 日志双出口：文件 + 控制台
│   ├── db.py                  # checkpointer（SQLite）
│   ├── main.py                # FastAPI 入口：/chat、/chat/react、/tools、/demo
│   ├── static/demo.html       # 单文件演示页
│   ├── tools/
│   │   ├── __init__.py        # 工具出口：TOOLS 与 __all__
│   │   ├── errors.py          # 9 个错误码与文案
│   │   ├── guard.py           # WorkspaceGuard：路径边界
│   │   └── file_tools.py      # 四个只读工具实现
│   └── workflow/
│       ├── state.py           # v0.1 AgentState
│       ├── nodes.py           # v0.1 单节点
│       ├── builder.py         # v0.1 直线图（/chat 使用）
│       └── react/
│           ├── state.py       # ReactState（messages + rounds）
│           ├── prompts.py     # 系统提示词（7 条规则）与兜底后缀
│           ├── context.py     # 上下文裁剪、配对修复、日志摘要
│           ├── nodes.py       # agent / force_answer / should_continue
│           └── builder.py     # ReAct 图组装
├── tests/
│   ├── test_tools.py          # 16 条
│   └── test_react_graph.py    # 14 条
├── scripts/
│   ├── test_graph.py          # 命令行验证 v0.1 链路
│   ├── check_tool_calling.py  # 单独验证模型会不会调工具
│   ├── e2e_react.py           # 5 个端到端场景
│   ├── make_demo_sandbox.py   # 生成演示数据
│   └── inspect_checkpoints.py # checkpoint 内容查看
├── data/                      # 运行时数据（不入库）
├── logs/                      # app.log，映射容器 /app/logs（内容不入库）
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
