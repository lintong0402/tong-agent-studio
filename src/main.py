import logging
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel

from src.logging_conf import setup_logging

# 日志必须在其他模块打日志之前初始化，否则会漏掉启动阶段的输出
setup_logging()

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from src.tools import TOOLS  # noqa: E402
from src.config import MAX_TRACE_DETAIL  # noqa: E402
from src.workflow.builder import graph  # noqa: E402  v0.1 原图，保持不动
from src.workflow.react.builder import react_graph  # noqa: E402  v0.2 ReAct 图

logger = logging.getLogger("agent.api")

app = FastAPI(title="Tong Agent Studio")

DEMO_PAGE = Path(__file__).parent / "static" / "demo.html"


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
