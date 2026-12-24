"""把 graph.astream_events 的原始事件，翻译成前端能直接用的业务事件。

这一层刻意不碰 HTTP：输入是图的事件流，输出是 (事件名, 数据字典) 二元组。
好处是能单测——喂一串假事件进去断言输出序列，不用起服务。
"""

import time
from typing import AsyncIterator

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import Runnable

from src.config import MAX_TRACE_DETAIL, STREAM_FLUSH_MS, STREAM_NUDGE

# ---------------- 预置垫话 ----------------
# 工具执行要 1~3 秒，是全流程最长的静默。模型这轮通常不说话（需要工具时
# content 是空串），用户就盯着一个不动的屏幕，补一句过渡语把空白填上。
#
# 按工具名分开写："我读一下"比"我查一下"更贴切，说错了会显得系统没搞清
# 自己在干嘛。表里没有的工具走兜底。
#
# 文案只描述动作、不承诺时间（"马上就好""请稍等 3 秒"都会翻车）。
NUDGE_BY_TOOL = {
    "list_dir": "我看一下目录…",
    "search_by_name": "我按文件名找一下…",
    "search_by_content": "我搜一下内容…",
    "read_file": "我读一下…",
}
NUDGE_DEFAULT = "我查一下…"


def pick_nudge(has_tools: bool, round_has_text: bool, msg: AIMessage) -> str | None:
    """工具轮且这轮一个字都没说过时，返回一句垫话；否则 None。

    只产出一个事件字段，不写进 messages——模型永远不知道自己"说过"这句，
    历史、reply、trace 里都不会有它。

    两个条件缺一不可：
      - 不要工具的轮不需要垫话（那一轮的话本身就是要显示的正文）
      - 模型自己已经说了过渡语，就别复读一遍
    """
    if not (STREAM_NUDGE and has_tools and not round_has_text):
        return None
    calls = getattr(msg, "tool_calls", None) or []
    name = calls[0].get("name") if calls else None
    return NUDGE_BY_TOOL.get(name, NUDGE_DEFAULT)


async def translate(
    graph: Runnable,
    payload: dict,
    config: dict,
) -> AsyncIterator[tuple[str, dict]]:
    """产出 (事件名, 数据字典)。

    graph 标 Runnable 而不是 CompiledStateGraph：我们只用 astream_events，
    那是所有 Runnable 都有的方法。标得更窄就等于把这一层绑死在 LangGraph 上。
    """

    started = time.perf_counter()
    ttft_ms = None          # Time To First Token 第一个 token 的时刻，只记一次

    round_no = 0            # 已经结束的模型轮数
    round_has_text = False  # 本轮有没有押出过字（垫话判定用，见 pick_nudge）
    buf = ""                # token 缓冲：攒够时间窗再发，不逐字发
    buf_round = 0           # 缓冲里的文字属于第几轮
    last_flush = time.perf_counter()

    reply_parts: list[str] = []       # 只收"结论轮"的文本
    trace: list[dict] = []            # 工具轨迹，字段必须与 /chat/react 一致
    tool_meta: dict[str, dict] = {}   # run_id -> {round, name, args}

    # 让前端知道连接真的建立了。图还没启动、模型还没被调用，这一行就已经发出去了
    yield ("start", {"thread_id": config["configurable"]["thread_id"]})

    async for event in graph.astream_events(payload, config=config, version="v2"):
        kind = event["event"]
        node = event["metadata"].get("langgraph_node")

        # ---------------- 模型正在吐字 ----------------
        if kind == "on_chat_model_stream":
            text = event["data"]["chunk"].content
            if not text:
                continue        # 要工具的那一轮，content 是空字符串

            # 只记第一次。这个分支每轮都会进来，覆盖了 ttft 就变成总时长，
            # 看不出流式真正改善了什么
            if ttft_ms is None:
                ttft_ms = int((time.perf_counter() - started) * 1000)

            if not buf:
                buf_round = round_no + 1
            buf += text
            round_has_text = True   # 出过字了，这轮就不补垫话

            # 时间窗合并：攒够 STREAM_FLUSH_MS 再发一次，不逐字发。
            # last_flush 必须在发完就更新——漏了会退化成"每来一个字发一次"，
            # 事件数涨十倍，页面反而更抖
            time_diff_ms = (time.perf_counter() - last_flush) * 1000
            if time_diff_ms >= STREAM_FLUSH_MS:
                yield ("token", {"round": buf_round, "text": buf})
                buf = ""
                last_flush = time.perf_counter()

        # ---------------- 这一轮的模型调用结束 ----------------
        elif kind == "on_chat_model_end":
            # 只认这两个节点。图里以后可能多出别的用模型的节点（总结、改写、
            # judge），不筛会把它们也算成一轮，rounds 直接错
            node_ok = node == "agent" or node == "force_answer"
            if not node_ok:
                continue

            # 这一轮还有没发完的字，先补发，再宣布轮次结束
            if buf:
                yield ("token", {"round": buf_round, "text": buf})
                buf = ""

            round_no += 1
            msg = event["data"]["output"]

            # 从聚合后的完整消息读 tool_calls，不要去解析 stream 里的
            # tool_call_chunks——流式下工具参数是分片到达的，自己拼容易漏
            has_tools = bool(getattr(msg, "tool_calls", None))

            # 不需要工具的轮才是结论；要工具的轮是过程，不进 reply
            if not has_tools:
                reply_parts.append(msg.content or "")

            # 垫话：要工具、且这轮模型一个字没说，才补一句。
            # 它只挂在本事件上，不写进 messages / reply / trace
            nudge = pick_nudge(has_tools, round_has_text, msg)

            yield ("round_end", {
                "round": round_no,
                "has_tools": has_tools,
                "nudge": nudge,
            })

            # 这一轮结束，垫话判定的状态归零；漏了会导致下一轮该补也不补
            round_has_text = False

        # ---------------- 工具开始 ----------------
        elif kind == "on_tool_start":
            # 这个事件没有 langgraph_node，轮次得自己推算：上一段
            # on_chat_model_end 里 round_no 已经 +1 过了，工具此刻就属于第 round_no 轮。
            # tool_meta 的 key 必须用 run_id 不能用工具名——并行调两个同名工具
            # 时会互相覆盖
            info = {"round": round_no, "name": event["name"], "args": event["data"].get("input")}
            tool_meta[event["run_id"]] = info

            yield ("tool_start", {"id": event["run_id"], **info})

        # ---------------- 工具结束 ----------------
        elif kind == "on_tool_end":
            out = event["data"].get("output")
            content = out.content if isinstance(out, ToolMessage) else str(out)
            content = content if isinstance(content, str) else str(content)

            # 取不到元信息时兜底：至少别让整条流崩掉
            info = tool_meta.pop(
                event["run_id"],
                {"round": round_no, "name": event["name"], "args": {}},
            )

            # 字段与 v0.2 的 /chat/react 完全一致，两个页面才能对比。
            # round 是"本轮第几个工具"，不是第几轮。
            #
            # ok 的判断带双引号：工具失败时返回的是 {"error": {...}} 这段 JSON 文本，
            # 裸 "error" in content 会被成功结果里的 error.log 之类的文件名误判。
            #
            # summary 必须压成一行：原始结果里全是换行，直接截 160 字符会变成
            # 一段断行的碎片，前端看起来像 bug。
            item = {
                "round":  len(trace) + 1,
                "name": info["name"],
                "args": info["args"] or {},
                "ok": '"error"' not in content,
                "summary": content[:160].replace("\n", " ") + ("…" if len(content) > 160 else ""),
                "detail": content[:MAX_TRACE_DETAIL],
                "chars":  len(content),
                "truncated": len(content) > MAX_TRACE_DETAIL,
            }
            trace.append(item)

            # 中间事件只带摘要，全文留到 done
            yield ("tool_end", {
                "id": event["run_id"],
                "name": item["name"],
                "ok": item["ok"],
                "summary": item["summary"],
                "chars": item["chars"],
                "truncated": item["truncated"],
            })

    # 循环结束：可能还有最后一段文字没发出去
    if buf:
        yield ("token", {"round": buf_round, "text": buf})

    yield ("done", {
        "reply": "".join(reply_parts).strip(),
        "tool_trace": trace,
        "rounds": round_no,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
        "ttft_ms": ttft_ms,
    })
