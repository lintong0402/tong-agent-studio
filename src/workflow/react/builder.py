"""ReAct 图的组装。

图结构（对照设计文档 §3.3 的活动图）：

        START
          │
          ▼
       ┌──────┐  有 tool_calls 且未超轮次
       │agent │──────────────┐
       └──────┘              ▼
          │ 无 tool_calls  ┌───────┐
          │                │ tools │
          │                └───────┘
          │                    │
          │                    └──► 回到 agent
          │ 超轮次
          ▼
     ┌───────────┐
     │ force_answer │ ──► END
     └───────────┘
          │
          ▼
         END
"""

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from src.db import memory
from src.tools import TOOLS
from src.workflow.react.nodes import agent_node, force_answer_node, should_continue
from src.workflow.react.state import ReactState


def build_react_graph(checkpointer=None):
    """组装编译 ReAct 图。

    checkpointer 默认 None 时用 src/db.py 的同步单例，这是 /chat/react 的路径。
    流式接口必须传一个异步 checkpointer 进来（见 src/stream/checkpoint.py）：
    astream_events 走异步执行，会调 aget_tuple，同步 SqliteSaver 没有这个方法。
    图结构、节点、边、提示词全部与 checkpointer 无关，所以换 saver 不影响行为。
    """
    builder = StateGraph(ReactState)

    # 三个节点：思考 / 执行工具 / 兜底
    builder.add_node("agent", agent_node)
    # ToolNode 是官方预制节点，不是我们的代码：取最后一条 AIMessage 的 tool_calls，
    # 按 name 找到 TOOLS 里的函数执行，再把结果包成带 tool_call_id 的 ToolMessage。
    # 真正的文件操作在 file_tools.py 里（日志也打在那），这里只是一层壳。
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("force_answer", force_answer_node)

    builder.add_edge(START, "agent")

    # 条件边：从 agent 出来往哪走，由 should_continue 的返回值决定
    # 字典的 key 是函数返回值，value 是目标节点——两者必须对得上，
    # 少写一个 key，运行时就会报 "Branch not found"
    builder.add_conditional_edges(
        "agent",
        should_continue,# 是一个routingFunction，返回值是下一个node的name
        {
            "tools": "tools",
            "force_answer": "force_answer",
            END: END,
        },
    )

    # 工具执行完，回到 agent 继续判断——这一条边就是"循环"
    builder.add_edge("tools", "agent")
    builder.add_edge("force_answer", END)

    # recursion_limit 在 invoke 时传入（见 main.py），这里不设：
    # 它是图级别的熔断，触发时抛异常；真正的终止条件写在 should_continue 里
    return builder.compile(checkpointer=checkpointer or memory)


react_graph = build_react_graph()
