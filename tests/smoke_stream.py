"""流式冒烟：直接驱动 translate，不经过 HTTP，看事件流的真实顺序。

跑法（在项目根目录）：
    docker compose run --rm agent python tests/smoke_stream.py [thread_id]

不传 thread_id 时用时间戳，保证每次都是干净的新会话——否则模型会读到历史，
跳过工具调用，就测不到 tool_start / tool_end 那一段。
"""

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.stream.checkpoint import close_stream_graph, get_stream_graph  # noqa: E402
from src.stream.emitter import translate  # noqa: E402


async def main(thread_id: str) -> None:
    try:
        graph = await get_stream_graph()
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 15}
        payload = {"messages": [("user", "sandbox 下有哪些目录")], "rounds": 0}

        async for name, data in translate(graph, payload, config):
            text = json.dumps(data, ensure_ascii=False)
            # done 要全量看（ttft/elapsed/trace 字段名都在这），其余截断
            print(f"[{name}] {text if name == 'done' else text[:260]}", flush=True)
    finally:
        # 不关连接的话，脚本跑完进程也不退：aiosqlite 的后台线程还活着
        await close_stream_graph()


if __name__ == "__main__":
    tid = sys.argv[1] if len(sys.argv) > 1 else f"sse-{int(time.time())}"
    print(f"thread_id = {tid}", flush=True)
    asyncio.run(main(tid))
