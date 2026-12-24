"""流式接口专用的第二份图：同一个 builder，换一个异步 checkpointer。

为什么不能复用 src/db.py 里的 memory：
    SqliteSaver 是同步实现，只有 get_tuple / put 这些同步方法。
    graph.astream_events 是异步执行，LangGraph 在异步路径上会调 aget_tuple，
    同步 saver 没有，直接抛 The SqliteSaver does not support async methods。

    反过来也不行：AsyncSqliteSaver 不支持同步 invoke。所以两份必须并存：
        /chat/react        -> react_graph   同步 saver + invoke
        /chat/react/stream -> stream_graph  异步 saver + astream_events

    两个 saver 指向同一个 sqlite 文件，表结构一致（都是 langgraph 的
    checkpoints 表），所以同一个 thread_id 在两边读到的是同一份历史。

为什么懒加载而不是在模块里直接建：
    aiosqlite.connect 是协程，必须在事件循环里 await。模块导入时没有循环，
    写不成模块级单例。第一次请求时建，之后复用。

为什么加锁：
    两个请求同时进来、都发现 _graph 是 None，会各建一个连接（await 会让出控制权）。
    双重检查锁保证只建一次。
"""

import asyncio

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph

from src.config import CHECKPOINT_DB_PATH
from src.workflow.react.builder import build_react_graph

_graph: CompiledStateGraph | None = None
_lock = asyncio.Lock()


async def get_stream_graph() -> CompiledStateGraph:
    """返回绑定了异步 checkpointer 的图，进程内只建一次。"""
    global _graph
    if _graph is not None:
        return _graph

    async with _lock:
        if _graph is None:
            conn = await aiosqlite.connect(CHECKPOINT_DB_PATH)
            # 不主动 close：连接要活到进程结束。
            # 要说严谨，应该在 FastAPI 的 lifespan 里关；当前单进程、单连接，
            # 进程退出时由 OS 回收，先把复杂度留在这一层之外。
            _graph = build_react_graph(checkpointer=AsyncSqliteSaver(conn))

    return _graph
