import logging
import time
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel

from src.logging_conf import setup_logging

# 日志必须在其他模块打日志之前初始化，否则会漏掉启动阶段的输出
setup_logging()

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from src.tools import TOOLS  # noqa: E402
from src.config import MAX_TRACE_DETAIL  # noqa: E402
from src.workflow.builder import graph  # noqa: E402  v0.1 原图，保持不动
from src.workflow.react.builder import react_graph  # noqa: E402  v0.2 ReAct 图
from src.stream.emitter import translate  # noqa: E402  v0.3 事件翻译
from src.stream.checkpoint import get_stream_graph  # noqa: E402  v0.3 异步 checkpointer
from src.stream.sse import sse_event  # noqa: E402  v0.3 SSE 编码

logger = logging.getLogger("agent.api")

app = FastAPI(title="Tong Agent Studio")

DEMO_PAGE = Path(__file__).parent / "static" / "demo.html"
DEMO_STREAM_PAGE = Path(__file__).parent / "static" / "demo-stream.html"


class ChatReq(BaseModel):
    thread_id: str
    user_input: str


# ---------------------------------------------------------------- v0.1 接口
@app.post("/chat")
def chat(req: ChatReq):
    """v0.1 原接口：单节点 workflow，不调工具。

    故意一行不改：第 1 篇文章里的 curl 示例必须永远有效，
    同时它也是第 2 篇文章的对照组（同一个问题，v0.1 答不对）。
    """
    config = {"configurable": {"thread_id": req.thread_id}}
    result = graph.invoke({"messages": [("user", req.user_input)]}, config=config)
    return {"messages": result["messages"]}


# ---------------------------------------------------------------- v0.2 接口
@app.post("/chat/react")
def chat_react(req: ChatReq):
    """v0.2 新接口：ReAct 循环 + 工具调用。

    与 /chat 的区别只有一条：模型可以自己决定调工具，并且会循环到信息够用为止。
    """
    started = time.perf_counter()

    config = {
        "configurable": {"thread_id": req.thread_id},
        # 图级别熔断：每次 agent→tools 循环算 2 步，15 足够覆盖 5 轮
        # 真正的终止判断在 should_continue 里，这里只是保险
        "recursion_limit": 15,
    }

    result = react_graph.invoke(
        # rounds=0 是关键：每次请求都从头计轮次。
        # 不加这一行，rounds 会跨提问累计（上一次聊天用掉的轮次，下一次接着算），
        # 问到第三四个问题时就会直接触发兜底，工具根本不执行。
        {"messages": [("user", req.user_input)], "rounds": 0},
        config=config,
    )

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    messages = result["messages"]
    tool_trace = extract_tool_trace(messages)
    reply = _last_reply(messages)
    rounds = result.get("rounds", 0)

    logger.info(
        "react 完成 | thread=%s rounds=%d tools=%d elapsed=%dms",
        req.thread_id,
        rounds,
        len(tool_trace),
        elapsed_ms,
    )

    return {
        "thread_id": req.thread_id,
        "reply": reply,
        "tool_trace": tool_trace,
        "rounds": rounds,
        "elapsed_ms": elapsed_ms,
        "messages": [_brief(m) for m in messages],
    }


def _stamp(data: dict[str, Any], t0: float) -> dict[str, Any]:
    """给事件补时间，排查"慢在哪一段"时靠它。

    t_ms     —— 距建流的毫秒偏移。用 monotonic 算差值，系统被校时时不会倒退成负数。
    epoch_ms —— 服务端发出时刻的绝对时间（1970 年起的毫秒）。
                刻意不用 "2026-12-24 17:25:17" 这种本地时间字符串：容器默认 TZ 是 UTC，
                打出来比宿主机的 CST 慢 8 小时，排查时会被这个假象带偏。
                epoch 与时区无关，前端 new Date(epoch_ms) 自己转本地时区。
    """
    return {
        **data,
        "t_ms": int((time.monotonic() - t0) * 1000),
        "epoch_ms": int(time.time() * 1000),
    }


@app.post("/chat/react/stream")
async def chat_react_stream(req: ChatReq) -> StreamingResponse:
    """v0.3：同一张图，边跑边说。

    与 /chat/react 的区别只有一条：不等整张图跑完，产生一点发一点。
    图、工具、提示词全部不动（BR-S01），所以出问题时能拿 /chat/react 当对照组。

    返回类型是 StreamingResponse 而不是 dict：状态码和响应头在函数返回时就定了，
    之后只能往 body 里追加，改不了状态（BR-S04）。
    """
    config = {
        "configurable": {"thread_id": req.thread_id},
        "recursion_limit": 15,
    }

    # rounds=0 不能漏：每次请求都从头计轮次。不加会跨提问累计，
    # 问到第三四个问题时直接触发兜底，工具根本不执行
    payload = {
        "messages": [("user", req.user_input)],
        "rounds": 0,
    }

    async def body() -> AsyncIterator[str]:
        # 零点取在这里而不是模块级：每个请求都要有自己的 t0，
        # 放在模块级会变成"从服务启动算起"，第二个请求的 t_ms 就从几十万开始
        t0 = time.monotonic()
        try:
            # 为什么不是模块级的 react_graph：那是同步 saver，astream_events
            # 会调 aget_tuple 直接抛异常（见 src/stream/checkpoint.py 的说明）
            graph = await get_stream_graph()
            async for name, data in translate(graph, payload, config):
                yield sse_event(name, _stamp(data, t0))
        except Exception as e:  # noqa: BLE001
            # 响应头已经发出去了，改不了状态码，只能靠事件报错（BR-S04）
            logger.exception("流式中断")
            yield sse_event(
                "error", _stamp({"code": "GRAPH_ERROR", "message": str(e)}, t0)
            )

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            # 当前直连没有反代，这行是预留：将来加 Nginx 不关 buffering 会整段缓冲
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/tools")
def list_tools():
    """调试用：确认模型看到的工具描述到底是什么。描述写错，模型就会调错工具。"""
    return [
        {"name": t.name, "description": (t.description or "").split("\n")[0]}
        for t in TOOLS
    ]


# ---------------------------------------------------------------- 演示页
@app.get("/")
def index():
    return RedirectResponse(url="/demo")


@app.get("/demo")
def demo():
    """单文件演示页：浏览器直接打开就能聊，能看到工具调用轨迹。

    不是正式前端，但足够截图和录屏。等 v0.3 上 SSE 再换正经前端。
    """
    if not DEMO_PAGE.exists():
        return {"detail": "演示页缺失：src/static/demo.html"}
    return FileResponse(DEMO_PAGE)


@app.get("/demo/stream")
def demo_stream():
    """流式演示页。老页面 /demo 原样保留，用来做对照组。"""
    if not DEMO_STREAM_PAGE.exists():
        return {"detail": "演示页缺失：src/static/demo-stream.html"}
    return FileResponse(DEMO_STREAM_PAGE)


# ---------------------------------------------------------------- 工具函数
def _last_reply(messages):
    """取最后一条不带 tool_calls 的 AI 消息，就是给用户看的回答。"""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            return msg.content
    return ""


def _brief(msg):
    """压缩消息，避免响应体里塞满 response_metadata。"""
    item = {
        "type": getattr(msg, "type", type(msg).__name__),
        "content": msg.content if isinstance(msg.content, str) else str(msg.content),
    }
    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls:
        item["tool_calls"] = tool_calls
    return item


def extract_tool_trace(messages):
    """从 messages 反解「本轮」工具调用轨迹。

    不改 state：AIMessage 里带着 tool_calls，ToolMessage 里带着 tool_call_id，
    按 id 配对就能还原全过程。这样 state 保持干净。

    只看最后一条 HumanMessage 之后的消息：state 里存的是整个 thread 的历史，
    不截断的话，第三问的回复里会显示前两问调用过的工具（真实踩过）。
    """
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            messages = messages[i + 1 :]
            break

    pending = {}
    trace = []

    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                pending[tc.get("id")] = {
                    "name": tc.get("name"),
                    "args": tc.get("args") or {},
                }
        elif isinstance(msg, ToolMessage):
            info = pending.pop(msg.tool_call_id, {})
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            trace.append(
                {
                    "round": len(trace) + 1,
                    "name": info.get("name") or getattr(msg, "name", ""),
                    "args": info.get("args", {}),
                    "ok": '"error"' not in content,
                    # summary 只给一行预览（前端默认折叠显示），detail 给全文供展开。
                    # 只给 summary 会在 160 字符处硬切，JSON 从中间断掉，看起来像 bug。
                    "summary": content[:160].replace("\n", " ") + ("…" if len(content) > 160 else ""),
                    "detail": content[:MAX_TRACE_DETAIL],
                    "chars": len(content),
                    "truncated": len(content) > MAX_TRACE_DETAIL,
                }
            )

    return trace
