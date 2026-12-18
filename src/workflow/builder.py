from langgraph.graph import StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver
from src.workflow.state import AgentState
from src.workflow.nodes import chat_node
from src.config import CHECKPOINT_DB_PATH
import sqlite3

builder = StateGraph(AgentState)

builder.add_node("chat", chat_node)
builder.set_entry_point("chat")

# 持久化 checkpoint
# 新建 sqlite 连接，传给 SqliteSaver，拿到合法 saver 实例
conn = sqlite3.connect(CHECKPOINT_DB_PATH, check_same_thread=False)
memory = SqliteSaver(conn)
graph = builder.compile(checkpointer=memory)
