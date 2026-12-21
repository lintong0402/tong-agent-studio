"""ReAct 图测试（对应设计文档 §5.1 实测记录）。

**不需要 API Key、不花钱、不联网**：`should_continue` 是纯函数，
`force_answer_node` 用假的 llm 替身验证消息是否补齐。

两种跑法：
    pytest tests/test_react_graph.py
    python tests/test_react_graph.py          # 不装 pytest 也能跑
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langgraph.graph import END  # noqa: E402

import src.workflow.react.nodes as nodes  # noqa: E402
from src.config import MAX_ROUNDS  # noqa: E402
from src.workflow.react.nodes import should_continue  # noqa: E402

# 一条"模型要求调两个工具"的 AIMessage
TWO_CALLS = [
    {"name": "search_by_content", "args": {"keyword": "timeout"}, "id": "call_a"},
    {"name": "search_by_name", "args": {"keyword": "config"}, "id": "call_b"},
]


def _state(messages, rounds=None):
    """构造 state；rounds=None 表示这个字段不存在（模拟旧 checkpoint）。"""
    st = {"messages": messages}
    if rounds is not None:
        st["rounds"] = rounds
    return st


# ---------- should_continue：三个出口 ----------

def test_end_when_no_tool_calls_empty_list():
    """真实情况：模型没调工具时，tool_calls 是 []，不是 None。

    这是最容易写错的一条——用 `is None` 判断会让 END 出口永远进不去，
    模型答完了还被推去跑工具，一次对话白烧 6 次调用。
    """
    st = _state([HumanMessage(content="hi"), AIMessage(content="答完了", tool_calls=[])], rounds=1)
    assert should_continue(st) == END


def test_end_when_no_tool_calls_none():
    """tool_calls 为 None 时也要走 END。"""
    st = _state([AIMessage(content="答完了")], rounds=1)
    assert should_continue(st) == END


def test_tools_when_under_limit():
    """没到上限就继续查。"""
    st = _state([AIMessage(content="", tool_calls=TWO_CALLS)], rounds=1)
    assert should_continue(st) == "tools"


def test_force_answer_when_limit_reached():
    """到上限强制收尾，防死循环。"""
    st = _state([AIMessage(content="", tool_calls=TWO_CALLS)], rounds=MAX_ROUNDS)
    assert should_continue(st) == "force_answer"


def test_rounds_missing_falls_back_to_zero():
    """旧 checkpoint 里没有 rounds 字段，不能 KeyError。"""
    st = _state([AIMessage(content="", tool_calls=TWO_CALLS)])
    assert should_continue(st) == "tools"


def test_return_values_are_legal_edge_keys():
    """返回值必须是 builder 里注册过的 key，否则运行时报 Branch not found。"""
    from src.workflow.react.builder import react_graph

    legal = set(react_graph.get_graph().nodes) | {END}
    cases = [
        _state([AIMessage(content="x", tool_calls=[])], rounds=1),
        _state([AIMessage(content="", tool_calls=TWO_CALLS)], rounds=1),
        _state([AIMessage(content="", tool_calls=TWO_CALLS)], rounds=MAX_ROUNDS),
    ]
    for st in cases:
        got = should_continue(st)
        assert got in legal, f"返回 {got!r} 不在已注册节点里：{legal}"


# ---------- 图结构 ----------

def test_graph_structure():
    """节点齐全、6 条边与设计一致。"""
    from src.workflow.react.builder import react_graph

    g = react_graph.get_graph()
    assert {"agent", "tools", "force_answer"} <= set(g.nodes), g.nodes

    edges = {(e.source, e.target) for e in g.edges}
    expected = {
        ("__start__", "agent"),
        ("agent", END),              # 条件边出口
        ("agent", "tools"),          # 条件边出口
        ("agent", "force_answer"),   # 条件边出口
        ("tools", "agent"),
        ("force_answer", END),
    }
    assert expected <= edges, f"缺边：{expected - edges}"


# ---------- force_answer_node：补齐悬空 ToolMessage ----------

class _FakeModel:
    def __init__(self):
        self.seen = None

    def invoke(self, msgs):
        self.seen = msgs
        return AIMessage(content="兜底回答")


class _FakeLLM:
    """替身：记录 bind_tools 的参数，并把收到的消息留给断言检查。"""

    def __init__(self):
        self.model = _FakeModel()
        self.bind_kwargs = None

    def bind_tools(self, tools, **kwargs):
        self.bind_kwargs = kwargs
        return self.model

    def invoke(self, msgs):  # 兜底轮直接 llm.invoke，不经过 bind_tools
        return self.model.invoke(msgs)


class _PatchedLLM:
    """临时替换 nodes.llm，离开 with 块自动还原。"""

    def __init__(self):
        self.fake = _FakeLLM()

    def __enter__(self):
        self._original = nodes.llm
        nodes.llm = self.fake
        return self.fake

    def __exit__(self, *exc):
        nodes.llm = self._original
        return False


def test_force_answer_disables_tools_cleanly():
    """兜底轮不能 bind_tools。

    原写法 bind_tools(tool_choice="none")：DeepSeek 对此支持不好，工具清单摆在
    面前又不让调，它会把 tool_call 写成正文伪语法（`<｜｜DSML｜｜> calls>`）漏给用户。
    压测方式：MAX_ROUNDS=1 起服务问一句要查文件的话。
    """
    st = _state([HumanMessage(content="找 timeout"), AIMessage(content="", tool_calls=TWO_CALLS)], rounds=MAX_ROUNDS)
    with _PatchedLLM() as fake:
        nodes.force_answer_node(st)

    assert fake.bind_kwargs is None, f"兜底轮不该再绑工具：{fake.bind_kwargs}"
    assert "不能再调用任何工具" in fake.model.seen[0].content, "要显式告知工具已停用"


def test_force_answer_fills_every_pending_tool_call():
    """核心：每个悬空 tool_call_id 都要补一条 ToolMessage，否则 API 400。

    背景见设计文档 §3.5.1。
    """
    st = _state([HumanMessage(content="找 timeout"), AIMessage(content="", tool_calls=TWO_CALLS)], rounds=MAX_ROUNDS)
    with _PatchedLLM() as fake:
        out = nodes.force_answer_node(st)
        sent = fake.model.seen

    filled = {m.tool_call_id for m in sent if isinstance(m, ToolMessage)}
    assert filled == {"call_a", "call_b"}, f"补齐的 id 不对：{filled}"

    for m in sent:
        if isinstance(m, ToolMessage):
            assert "[未执行]" in m.content, f"要如实告知工具没跑，实际：{m.content}"

    # 补位的消息必须一起写回 state。只发不存 → 当次 200、下一次同 thread 提问 400。
    persisted = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert {m.tool_call_id for m in persisted} == {"call_a", "call_b"}, f"没写回 state：{out['messages']}"


def test_repair_dangling_mid_history():
    """悬空在历史中间（旧版本留下的脏数据）：后续每次提问都会 400，必须能自愈。"""
    from src.workflow.react.context import repair_dangling_tool_calls

    msgs = [
        HumanMessage(content="找 retry_timeout"),
        AIMessage(content="", tool_calls=TWO_CALLS),
        AIMessage(content="抱歉，没搜到"),          # ← 中间断了，没有 ToolMessage
        HumanMessage(content="再找一次"),
    ]
    fixed, added = repair_dangling_tool_calls(msgs)
    assert len(added) == 2, [m.tool_call_id for m in added]
    assert fixed[2].tool_call_id == "call_a" and fixed[3].tool_call_id == "call_b"


def test_repair_drops_orphan_tool_message():
    """只有回执没有票（裁剪后残留）：留着同样 400，要丢掉。"""
    from src.workflow.react.context import repair_dangling_tool_calls

    msgs = [
        HumanMessage(content="hi"),
        ToolMessage(content="{}", tool_call_id="ghost", name="list_dir"),
        AIMessage(content="答完了"),
    ]
    fixed, added = repair_dangling_tool_calls(msgs)
    assert not added
    assert [m.type for m in fixed] == ["human", "ai"], [m.type for m in fixed]


def test_force_answer_without_pending_does_not_add_tool_message():
    """没有悬空调用时不能凭空塞 ToolMessage——那会让消息序列非法。"""
    st = _state([HumanMessage(content="你好"), AIMessage(content="答完了")], rounds=MAX_ROUNDS)
    with _PatchedLLM() as fake:
        out = nodes.force_answer_node(st)
        sent = fake.model.seen

    assert not any(isinstance(m, ToolMessage) for m in sent)
    assert out["messages"][0].content == "兜底回答"


# ---------- 工具轨迹只算本轮 ----------

def test_tool_trace_only_current_turn():
    """第三问的回复里不能出现前两问调用过的工具（真踩过的 bug）。

    state 里存的是整个 thread 的历史，extract_tool_trace 必须从最后一条
    HumanMessage 之后开始扫，否则前端「工具调用」区会越滚越长。
    """
    from src.main import extract_tool_trace

    msgs = [
        HumanMessage(content="第一问"),
        AIMessage(content="", tool_calls=[{"name": "list_dir", "args": {}, "id": "a"}]),
        ToolMessage(content="{}", tool_call_id="a", name="list_dir"),
        AIMessage(content="答完了"),
        HumanMessage(content="第二问"),
        AIMessage(content="", tool_calls=[{"name": "search_by_content", "args": {}, "id": "b"}]),
        ToolMessage(content="{}", tool_call_id="b", name="search_by_content"),
    ]
    trace = extract_tool_trace(msgs)
    assert len(trace) == 1, f"应该是 1 条（只算本轮），实际 {len(trace)}：{[t['name'] for t in trace]}"
    assert trace[0]["name"] == "search_by_content", trace


# ---------- 工具轨迹的展示字段 ----------

def test_tool_trace_keeps_full_detail():
    """summary 只给一行预览，detail 必须给全文。

    只回 summary（截 160 字符）会让页面上 JSON 从中间断掉，看起来像 bug。
    """
    from src.main import extract_tool_trace

    long_json = '{"matches": [' + ", ".join(f'{{"path": "f{i}.yml"}}' for i in range(40)) + "]}"
    msgs = [
        HumanMessage(content="找 config"),
        AIMessage(content="", tool_calls=[{"name": "search_by_name", "args": {}, "id": "x"}]),
        ToolMessage(content=long_json, tool_call_id="x", name="search_by_name"),
    ]
    trace = extract_tool_trace(msgs)[0]

    assert trace["summary"].endswith("…"), "预览要显式标出被截断"
    assert len(trace["summary"]) <= 161, len(trace["summary"])
    assert trace["chars"] == len(long_json)
    assert trace["detail"] == long_json[:4000], "全文（上限内）必须原样返回"
    assert trace["detail"].endswith("]}"), "不能从 JSON 中间切断"


# ---------- 独立运行入口 ----------

def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except AssertionError as exc:
            print(f"[FAIL] {name}\n       {exc}")
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] {name}\n        {type(exc).__name__}: {exc}")

    print("-" * 60)
    print(f"{passed}/{len(tests)} 通过")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    sys.exit(main())
