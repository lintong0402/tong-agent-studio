"""上下文窗口裁剪。

为什么需要它：
    messages 用 add_messages 累加，一个 thread 聊得越久越长。每轮 ReAct 循环都会
    把全量历史重新发给模型，所以长度直接决定 token 成本和响应延迟。

LangGraph 没有内置的"超过 N 条自动删"，需要自己控制。这里选的是「发送时裁剪」：
    state 里仍保留全量（历史可回看），只在调模型前取最近 N 条。

一个必须处理的坑：
    AIMessage(tool_calls=[...]) 和它对应的 ToolMessage 是严格配对的。
    如果从中间切断，只留下 ToolMessage 而没有发起它的 AIMessage，OpenAI 兼容接口
    会直接返回 400，不是降级。所以裁剪后必须修复配对边界。
"""

import logging
from typing import List

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

logger = logging.getLogger("agent.context")


def window_messages(messages: List, max_messages: int = 40) -> List:
    """取最近的 max_messages 条，并修复对话边界。"""
    if not messages:
        return []
    if len(messages) <= max_messages:
        return list(messages)

    window = list(messages[-max_messages:])

    # 1) 开头如果是 ToolMessage，说明发起它的 AIMessage 被截掉了 → 丢掉，
    #    否则配对断裂，接口报 400
    dropped = 0
    while window and isinstance(window[0], ToolMessage):
        window.pop(0)
        dropped += 1

    # 2) 尽量从一条 HumanMessage 开始，保证「问题 → 回答」的完整性
    for idx, msg in enumerate(window):
        if isinstance(msg, HumanMessage):
            dropped += idx
            window = window[idx:]
            break

    # 3) 兜底：如果开头的 AIMessage 带 tool_calls，而它后面的 ToolMessage 还在，
    #    这对是完整的，可以保留；但若开头仍是 ToolMessage（极端情况），继续丢
    while window and isinstance(window[0], ToolMessage):
        window.pop(0)
        dropped += 1

    logger.info(
        "上下文裁剪：原 %d 条 → 保留 %d 条，丢弃 %d 条",
        len(messages),
        len(window),
        dropped,
    )
    return window


def repair_dangling_tool_calls(messages: List) -> tuple:
    """修补「有票没回执」的断裂：返回 (修好的列表, 新补的 ToolMessage)。

    什么情况下历史会断：
        1. 走到 force_answer 但补位的 ToolMessage 没写回 state（本 bug 案发现场）
        2. 请求中途异常，AIMessage 已落库、工具还没跑
    断一次，之后**每一次**提问都会 400，因为这个 thread 的历史再也拼不完整了。
    state 是持久化的，框架不会替你修历史——只能自己在下一次请求前扫一遍。

    配对规则（三步）：
        1. 看到调用 → 入队
        2. 看到回执 → 在队里就销账，不在队里就丢（孤儿）
        3. 队里还剩东西（遇到下一条消息、或走到结尾）→ 补一条「未执行」

    同时处理反向脏数据：孤儿 ToolMessage（找不到对应的票）直接丢掉。
    """
    fixed: List = []   # 修好之后能直接发给模型的完整序列
    added: List = []   # 本次补出来的回执（fixed 的子集，调用方要写回 state）
    pending: List[str] = []   # 欠账清单：已开票、还没回执的 tool_call_id

    def _fill():
        """把欠账全部补成「未执行」回执，然后清空。"""
        for cid in pending:
            # 写明「并未运行」：否则模型会拿空结果编“我已经查过了”
            msg = ToolMessage(
                content="[未执行] 这条工具调用没有回执（对话中断或轮次超限），该工具并未运行。",
                tool_call_id=cid,
            )
            fixed.append(msg)
            added.append(msg)
        pending.clear()

    for msg in messages:
        if isinstance(msg, ToolMessage):
            # 对应调用不在历史里（被裁掉或丢了）→ 孤儿回执，留着必 400
            if msg.tool_call_id not in pending:
                continue
            #如果有tool类型的消息，即与上一条AI Message匹配，这时要清空pending,并追加进fixed
            pending.remove(msg.tool_call_id)
            fixed.append(msg)
            continue

        # 还没销账就来了下一条消息，说明上一批票不会再有回执，下面的逻辑只针对AI message类型
        if pending:
            _fill()
        fixed.append(msg)
        for tc in getattr(msg, "tool_calls", None) or []:
            pending.append(tc.get("id"))

    _fill()   # 结尾悬空：force_answer 那一刻最常见

    if added:
        logger.warning("修补消息序列：补齐 %d 条回执 %s", len(added), [m.tool_call_id for m in added])
    return fixed, added


def describe(messages: List) -> str:
    """把消息列表压成一行摘要，用于日志调试。

    只拼 "N 条 | 用户 | ..."，"上下文" 和外面那对括号由调用方加（nodes.py 的 "上下文(%s)"），
    用来圈定字段边界——日志本身也用 | 分字段，没有括号看不出上下文到哪结束。

    完整日志长这样（3 轮 ReAct 的最终上下文）：
        上下文(8 条 | 用户 | AI要工具[search_by_content] | 工具结果[search_by_content]
              | AI要工具[read_file,read_file] | 工具结果[read_file] | 工具结果[read_file] | AI回答)

    为什么这么写：
        旧格式是 "Human AI→[x] Tool Tool"，只看得到"有个工具回来了"，看不出是哪个；
        而且 → 这个符号没在图例里定义，读日志的人得先猜。
        现在每个工具结果都带上名字，一眼能看出"哪张票、哪张回执"配上了。
        AI回答 = 这一轮不要工具，循环到此结束。
    """
    parts = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            tcs = msg.tool_calls or []
            if tcs:
                parts.append("AI要工具[" + ",".join(tc.get("name", "?") for tc in tcs) + "]")
            else:
                parts.append("AI回答")
        elif isinstance(msg, ToolMessage):
            name = getattr(msg, "name", "") or "?"
            failed = '"error"' in str(msg.content)
            parts.append(f"工具结果[{name}{' 失败' if failed else ''}]")
        elif isinstance(msg, HumanMessage):
            parts.append("用户")
        else:
            parts.append(type(msg).__name__.replace("Message", ""))
    return f"{len(messages)} 条 | " + " | ".join(parts)
