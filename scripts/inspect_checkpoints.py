"""查看 LangGraph 的 sqlite checkpoint 内容。

用法：
    PYTHONPATH=. python scripts/inspect_checkpoints.py              # 列出所有线程
    PYTHONPATH=. python scripts/inspect_checkpoints.py test-001     # 看某个线程的消息
    PYTHONPATH=. python scripts/inspect_checkpoints.py test-001 -v  # 连同 checkpoint 历史一起看
"""

import sqlite3
import sys

from langgraph.checkpoint.sqlite import SqliteSaver

from src.config import CHECKPOINT_DB_PATH


def list_threads(saver):
    """列出所有线程、消息条数和最后一条 checkpoint 时间。"""
    rows = saver.list(None)
    seen = {}
    for tup in rows:
        tid = tup.config["configurable"]["thread_id"]
        msgs = tup.checkpoint.get("channel_values", {}).get("messages", [])
        item = seen.setdefault(tid, {"count": 0, "ts": None})
        # list() 按时间倒序，第一次遇到的就是最新的
        if item["count"] == 0:
            item["count"] = len(msgs)
            item["ts"] = tup.checkpoint.get("ts")

    print(f"{'thread_id':<40} {'消息数':<6} 最后更新")
    print("-" * 78)
    for tid, item in seen.items():
        print(f"{tid:<40} {item['count']:<6} {item['ts']}")
    return list(seen)


def show_thread(saver, thread_id, verbose=False):
    """打印某线程当前状态里的消息。"""
    cfg = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    tup = saver.get_tuple(cfg)
    if tup is None:
        print(f"线程 {thread_id} 不存在")
        return

    msgs = tup.checkpoint.get("channel_values", {}).get("messages", [])
    print(f"线程 {thread_id}  共 {len(msgs)} 条消息  checkpoint_id={tup.config['configurable'].get('checkpoint_id')}")
    print("-" * 78)
    for i, m in enumerate(msgs):
        content = m.content if isinstance(m.content, str) else str(m.content)
        content = content.replace("\n", " ")
        print(f"[{i}] {m.type:<6} {content[:120]}")

    if verbose:
        print("\ncheckpoint 历史（每次节点执行/输入都会留一条）：")
        print("-" * 78)
        for i, h in enumerate(saver.list(cfg)):
            c = h.config["configurable"]
            n = len(h.checkpoint.get("channel_values", {}).get("messages", []))
            print(f"{i:<3} {c.get('checkpoint_id'):<40} 消息数={n}  {h.checkpoint.get('ts')}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    verbose = "-v" in sys.argv

    conn = sqlite3.connect(f"file:{CHECKPOINT_DB_PATH}?mode=ro", uri=True, check_same_thread=False)
    saver = SqliteSaver(conn)

    if args:
        show_thread(saver, args[0], verbose=verbose)
    else:
        list_threads(saver)

    conn.close()


if __name__ == "__main__":
    main()
