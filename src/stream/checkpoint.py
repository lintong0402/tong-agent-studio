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
_conn: aiosqlite.Connection | None = None
_lock = asyncio.Lock()


async def get_stream_graph() -> CompiledStateGraph:
    """返回绑定了异步 checkpointer 的图，进程内只建一次。"""
    global _graph, _conn
    if _graph is not None:
        return _graph

    async with _lock:
        if _graph is None:
            # 连接要活到进程结束，所以留在模块变量里而不是函数局部
            _conn = await aiosqlite.connect(CHECKPOINT_DB_PATH)
            _graph = build_react_graph(checkpointer=AsyncSqliteSaver(_conn))

    return _graph


async def close_stream_graph() -> None:
    """关掉懒加载的连接，只给一次性脚本用。

    服务进程不需要调（它本来就该活到进程结束）。但脚本需要：
    aiosqlite 连接背后带一个后台线程，不 close 的话 Python 进程不会退出，
    表现就是"日志里已经打出 done 了，命令行却一直卡着不返回"。
    """
    global _graph, _conn
    if _conn is not None:
        await _conn.close()
    _conn = None
    _graph = None
