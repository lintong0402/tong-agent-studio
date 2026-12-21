"""checkpoint 存储的单例。

为什么单独抽出来：
    v0.1 的 builder 里自己 new 了一个连接。v0.2 又多一张图要用 checkpointer，
    如果每处都新建连接，同一个 sqlite 文件会被多个连接抢锁。

    这里做成模块级单例，两张图共用同一个 saver。v0.1 的 builder 暂不改动
    （保持第 1 篇文章里的代码与讲解仍然对应），后续可以平滑迁移过来。
"""

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from src.config import CHECKPOINT_DB_PATH

# check_same_thread=False：FastAPI 的同步接口可能在不同线程里调用
conn = sqlite3.connect(CHECKPOINT_DB_PATH, check_same_thread=False)

memory = SqliteSaver(conn)
