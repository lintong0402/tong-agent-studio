from langgraph.graph import StateGraph,START, END

from langgraph.checkpoint.sqlite import SqliteSaver
from src.workflow.state import AgentState
from src.workflow.nodes import chat_node
from src.config import CHECKPOINT_DB_PATH
import sqlite3

# 构建 Agent 工作流图，状态定义为 AgentState
builder = StateGraph(AgentState)


# 注册节点：节点名称为 "chat"，执行逻辑是 chat_node 函数
builder.add_node("chat", chat_node)

builder.add_edge(START, "chat")
# 设置工作流的入口节点，流程从 chat 节点开始执行
#builder.set_entry_point("chat")

builder.add_edge("chat", END)

# 持久化 checkpoint
# 新建 sqlite 连接，传给 SqliteSaver，拿到合法 saver 实例
conn = sqlite3.connect(CHECKPOINT_DB_PATH, check_same_thread=False)
memory = SqliteSaver(conn)
graph = builder.compile(checkpointer=memory)
