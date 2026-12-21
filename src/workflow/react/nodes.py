"""ReAct 图的节点。

学习建议：先读一遍，不要急着填。看完去设计文档 §3.3 的活动图，对着图想清楚
"我从这个节点出发，下一步可能去哪里"，然后再动手。

验收标准（填完后自测，全部通过才算完成）：
    1. 问「今天几号」之外的任何文件问题，日志里必须出现 tool=xxx 的行
    2. 完成一次「按内容找文件」的任务，日志里 agent round 出现 ≥ 2 次
    3. 用 ../../etc/passwd 提问，回答是拒绝，且不是 500
    4. 模型不再需要工具时，图能自然结束，不进入死循环
"""

import logging

from langchain_core.messages import SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END
from src.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    MAX_CONTEXT_MESSAGES,
    MAX_ROUNDS,
)
from src.tools import TOOLS
from src.workflow.react.context import (
    describe,
    repair_dangling_tool_calls,
    window_messages,
)
from src.workflow.react.prompts import FORCE_ANSWER_SUFFIX, SYSTEM_PROMPT
from src.workflow.react.state import ReactState

logger = logging.getLogger("agent.react")

llm = ChatOpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
    model=DEEPSEEK_MODEL,
    temperature=0,
)


def agent_node(state: ReactState) -> dict:
    """思考节点：带着工具清单问模型，它可能直接回答，也可能要求调工具。"""

    window = window_messages(state.get("messages", []), MAX_CONTEXT_MESSAGES)
    # 防御脏历史：旧版本留下的「有票没回执」序列会让这次调用直接 400，现场修
    window, _ = repair_dangling_tool_calls(window)
    msgs = [SystemMessage(content=SYSTEM_PROMPT), *window]

    # ====================================
    # 让模型知道「有这些工具可用」。
    #
    # 现在这行没有绑定工具，模型根本不知道 tools 存在，永远不会返回 tool_calls，
    # 图会直接走到 END——表现就是"看起来正常，但从不查文件"。
    # ============================================

    model = llm.bind_tools(TOOLS)

    resp = model.invoke(msgs)

    tool_calls = getattr(resp, "tool_calls", None) or []
    # 上下文(...) 的括号只是字段边界：日志用 | 分字段，describe() 内部也用 | 分消息
    logger.info(
        "agent 第 %d 轮 | 上下文(%s) | 请求工具 %s",
        state.get("rounds", 0) + 1,
        describe(window),
        [tc.get("name") for tc in tool_calls] or "无",
    )

    # rounds 返回绝对值（不是 +1）：state 里这个字段没有 reducer，
    # 后写覆盖前写。用 operator.add 会让它跨整个 thread 累加，导致第二个问题就开始扣余量。
    return {"messages": [resp], "rounds": state.get("rounds", 0) + 1}


def should_continue(state: ReactState) -> str:
    """条件边：决定下一步去哪。这是整个 ReAct 循环的"大脑"。

    返回值只能是三者之一：
        "tools"     → 去执行工具，然后再回到 agent
        "force_answer" → 轮次用完，强制收尾
        END         → 模型已经给出回答，结束
    """

    # ====================================
    # 实现循环终止判断。判据见设计文档 §3.5。
    #
    # 需要处理的三种情况（按顺序判断）：
    #   1) 最后一条 AIMessage 没有 tool_calls
    #        → 说明模型已经回答完毕，返回 END
    #   2) 有 tool_calls，且 state["rounds"] < MAX_ROUNDS
    #        → 返回 "tools"，继续循环
    #   3) 有 tool_calls，但 state["rounds"] >= MAX_ROUNDS
    #        → 返回 "force_answer"，强制收尾，防止死循环
    #
    # 提示：
    #   - state["messages"][-1] 是最后一条消息
    #   - 判断工具调用用 getattr(msg, "tool_calls", None)
    #   - END 需要从 langgraph.graph 导入
    #   - 注意 rounds 可能不存在（旧的 checkpoint），用 state.get("rounds", 0)
    #
    # 常见错误（自己踩过才有印象，先别看）：
    #   - 用正则匹配回答文本里有没有"工具"二字 → 不可靠
    #   - 忘了第 3 种情况 → 模型反复调工具时无限循环，直到请求超时
    # ============================================

    last_message = state["messages"][-1]
    if not getattr(last_message, "tool_calls", None) :
        return END
    elif state.get("rounds", 0) < MAX_ROUNDS:
        return "tools"
    else:
        return "force_answer"


def force_answer_node(state: ReactState) -> dict:
    """兜底节点：轮次用完了，但不许再调工具，让它用手上的信息把话说圆。

    ================== 这里有个必踩的坑 ==================
    进到本节点的唯一条件是「rounds >= MAX_ROUNDS 且最后一条 AIMessage 带 tool_calls」。
    也就是说，messages 的最后一条是一个带 tool_calls、却没有任何 ToolMessage 回应的
    AIMessage——因为轮次刚到上限时，我们没放它去 tools 节点执行。

    而 OpenAI 协议（DeepSeek 兼容）有硬约束：带 tool_calls 的 assistant 消息，
    后面必须跟齐每一个 tool_call_id 对应的 tool 消息，少一个就 400：

        An assistant message with 'tool_calls' must be followed by tool messages
        responding to each tool_call_id

    所以这里若直接 invoke，兜底节点自己会先崩。而且只有「模型真的顽固调了 5 轮」
    这种难任务才踩得到——简单演示碰不到，一上强度就 500。这类 bug 最贵。

    修法：给每个悬空的 tool_call_id 补一条「未执行」的 ToolMessage，再调模型。
    一举两得：
        1. 协议合规——每个 id 都有回应，不会 400
        2. 不骗模型——明确告诉它「这个工具没跑」，否则它会拿着空结果编造「我已经查过了」

    ============ 第二层坑：补位必须写回 state（r7 修）============
    最初只把补位的 ToolMessage 塞进本地 msgs 发给模型，return 的只有 resp。
    当次请求 200，看起来修好了——但 state 里那张票依然悬空，
    **下一次**在同 thread 提问时，残缺历史重新发给模型，直接 400 / HTTP 500。
    「当次不炸、下次才炸」是最难排查的一类。所以这里把补的几条一起返回。
    =============================================================
    """

    window = window_messages(state.get("messages", []), MAX_CONTEXT_MESSAGES)
    window, filled = repair_dangling_tool_calls(window)
    msgs = [
        SystemMessage(content=SYSTEM_PROMPT + FORCE_ANSWER_SUFFIX),
        *window,
    ]

    # 不 bind_tools（原来是 bind_tools(tool_choice="none")）：
    # DeepSeek 对 tool_choice="none" 支持得不好——工具清单摆在面前又不让调，
    # 它会把 tool_call 写成正文里的伪语法（<｜｜DSML｜｜> calls> ...）直接漏给用户。
    # 干脆不传工具清单：它没有可模仿的对象，也没工具可调。
    model = llm

    logger.warning("触发兜底：rounds=%s，强制收尾", state.get("rounds", 0))
    if filled:
        logger.warning(
            "兜底前补齐 %d 个未执行的 tool_call: %s",
            len(filled),
            [m.tool_call_id for m in filled],
        )

    resp = model.invoke(msgs)
    # filled 必须跟着 resp 一起进 state：否则这个 thread 下一次提问必 400
    return {"messages": [*filled, resp]}
