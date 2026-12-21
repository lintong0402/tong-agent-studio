"""ReAct 图的状态定义。

与 v0.1 的 AgentState 相比，只多了一个 rounds 字段：
    messages 用 add_messages（去重、归一、支持删除）
    rounds   是本轮的轮次计数，由 agent 节点返回绝对值（不用 reducer）

---- 为什么 rounds 不用 operator.add（踩过的坑，别改回去）----
    最初写的是 Annotated[int, operator.add]，节点返回 1，图负责累加。
    看起来优雅，但语义错了：**operator.add 是跨整个 thread 累加的**，
    于是 MAX_ROUNDS=5 变成了"这个会话总共只能跑 5 轮"，
    而不是"每次提问最多 5 轮"。真实表现：前两问正常，第三问刚发出就被
    should_continue 判定超限，直接进 force_answer，工具一次都没执行。

    现在改为普通 int：agent 节点 return state["rounds"] + 1（绝对值），
    每次请求由 /chat/react 传入 rounds=0 重置——语义回到"本轮"。
"""

from typing import Annotated

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class ReactState(TypedDict):
    messages: Annotated[list, add_messages]
    rounds: int  # 本轮已跑过的 agent 次数；每次请求由入口置 0
