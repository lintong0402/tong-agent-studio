"""SSE 编码：把一条业务事件变成浏览器能解析的文本。

一个 SSE 事件的样子（注意最后一个空行，它就是分隔符）：

    event: token
    data: {"round":2,"text":"找到"}
    <空行>

为什么用空行分隔而不是 JSON 数组、长度前缀？因为 SSE 是基于文本行的协议。
行式协议天生能承受"半截数据"——收到半行就留着等下一行，这一点直接决定了
前端解析必须用 buffer 拼（见 demo-stream.html 里的解析循环）。
"""

import json
from typing import Any


def sse_event(name: str, data: dict[str, Any]) -> str:
    """一条事件 = event 行 + data 行 + 一个空行。

    ensure_ascii=False 不能省：
        默认值会把中文转成 \\u627e\\u5230 这种转义，浏览器能解，但 curl -N 调试时
        满屏都是反斜杠，根本看不出模型说了什么。调试体验也是功能的一部分。
    """
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {name}\ndata: {payload}\n\n"


def sse_comment(text: str = "ping") -> str:
    """注释行，用于心跳。

    浏览器会忽略以 ":" 开头的行。它的作用不是给前端看，是给中间的代理看：
    长时间没有数据流过，有些代理会主动断开连接。

    本项目目前直连 uvicorn，用不上；留着是因为只有三行，而事后补要改部署。
    """
    return f": {text}\n\n"
