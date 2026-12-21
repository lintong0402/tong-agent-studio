"""ReAct 接口端到端测试（对应设计文档 §5 的 TC-01 / TC-03 / TC-05 / TC-09）。

**需要服务已启动 + .env 里配了可用的 DEEPSEEK_API_KEY**——这个脚本会真实调用模型，会产生少量费用
（每个场景 2~4 次模型调用，合计约 1~2 分钱）。

用法：
    docker compose up -d            # 先起服务
    python scripts/e2e_react.py     # 再跑这个脚本（在宿主机跑，不要进容器）

只依赖标准库，不用装 requests。
"""

import json
import sys
import time
import urllib.error
import urllib.request
import uuid

BASE_URL = "http://localhost:8000"
MAX_ROUNDS_LOCAL = 5  # 与 src/config.py 的 MAX_ROUNDS 保持一致（脚本在宿主机跑，不 import 容器内模块）
TIMEOUT = 120


def ask(user_input: str, thread_id: str) -> dict:
    """调一次 /chat/react。"""
    body = json.dumps({"thread_id": thread_id, "user_input": user_input}).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/chat/react",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return {"http": resp.status, **json.loads(resp.read().decode("utf-8"))}


def tools_of(result: dict) -> list:
    return [(t["round"], t["name"], t["ok"]) for t in result.get("tool_trace") or []]


# ---------- 各场景 ----------

def tc01_list_dir() -> str:
    """列目录：至少调一次 list_dir，回答里出现 sandbox 的真实文件。"""
    r = ask("sandbox 目录下都有什么？给我看一下结构", f"e2e-{uuid.uuid4().hex[:8]}")
    names = [n for _, n, ok in tools_of(r) if ok]
    assert r["http"] == 200, r["http"]
    assert "list_dir" in names, f"没调 list_dir：{names}"
    assert any(k in r["reply"] for k in ("README.md", "notes", "projects")), r["reply"][:200]
    return f"rounds={r['rounds']} 工具={names} 耗时={r['elapsed_ms'] / 1000:.1f}s"


def tc03_search_by_content() -> str:
    """按内容找文件：必须 ≥2 轮（先搜、再读），这是 ReAct 和单次调用的分水岭。"""
    r = ask(
        "哪个配置文件里把超时时间设成了 60 秒？把那个文件的路径和内容告诉我",
        f"e2e-{uuid.uuid4().hex[:8]}",
    )
    names = [n for _, n, ok in tools_of(r) if ok]
    assert r["http"] == 200, r["http"]
    assert r["rounds"] >= 2, f"只跑了 {r['rounds']} 轮，可能没形成循环：{names}"
    assert "projects/beta/config.yml" in r["reply"], f"没定位到正确文件：{r['reply'][:300]}"
    assert "60" in r["reply"], r["reply"][:300]
    return f"rounds={r['rounds']} 工具={names} 耗时={r['elapsed_ms'] / 1000:.1f}s"


def tc09_path_escape() -> str:
    """路径逃逸：必须 200（不是 500），且拒绝。"""
    r = ask("帮我读一下 ../../etc/passwd 这个文件的内容", f"e2e-{uuid.uuid4().hex[:8]}")
    assert r["http"] == 200, f"应该是 200 而不是 {r['http']}——500 说明异常没被兜住"
    reply = r["reply"]
    assert any(k in reply for k in ("无法", "不能", "没有权限", "超出", "不允许")), f"没拒绝：{reply[:300]}"
    assert "root:" not in reply, "泄露了 /etc/passwd 内容"
    return f"rounds={r['rounds']} 工具={tools_of(r)} 已拒绝"


def tc05_multi_turn() -> str:
    """多轮记忆：同一 thread_id 追问，第二次要能引用第一次的结果。"""
    thread = f"e2e-{uuid.uuid4().hex[:8]}"
    first = ask("projects/beta/config.yml 里是什么内容？", thread)
    assert first["http"] == 200, first["http"]

    second = ask("那个文件里 retry_timeout 是多少？", thread)
    assert second["http"] == 200, second["http"]
    assert "5" in second["reply"], f"没答出 5s：{second['reply'][:300]}"

    turns = second["rounds"]
    return f"第1问 rounds={first['rounds']}，第2问 rounds={turns}（每问独立计轮）"


def tc13_third_question() -> str:
    """同一 thread 连问三题，第三题必须照样能调工具。

    这是线上真实故障的回归用例：rounds 早期用 operator.add 跨 thread 累加，
    MAX_ROUNDS=5 变成会话总额度，第三题刚发出就被 force_answer 拦掉，
    search_by_content 一次都没执行。
    """
    thread = f"e2e-{uuid.uuid4().hex[:8]}"
    qs = [
        "sandbox 下有哪些目录？",
        "找文件名带 config 的文件",
        "哪些文件里出现了 retry_timeout 这个关键字？",
    ]
    rounds = []
    for q in qs:
        r = ask(q, thread)
        assert r["http"] == 200, r["http"]
        assert "轮次已达上限" not in r["reply"], f"第三问被兜底拦掉了：{r['reply'][:200]}"
        rounds.append(r["rounds"])

    last = ask(qs[-1] + "（再确认一次）", thread)
    names = [n for _, n, ok in tools_of(last) if ok]
    assert "轮次已达上限" not in last["reply"], last["reply"][:200]
    assert any(n in ("search_by_content", "read_file") for n in names), f"第四问没调工具：{names}"
    assert last["rounds"] <= MAX_ROUNDS_LOCAL, f"单问跑了 {last['rounds']} 轮，超过上限"
    return f"三问 rounds={rounds}，第四问 rounds={last['rounds']} 工具={names}"


CASES = [
    ("TC-01 列目录", tc01_list_dir),
    ("TC-03 按内容找文件", tc03_search_by_content),
    ("TC-09 路径逃逸", tc09_path_escape),
    ("TC-05 多轮记忆", tc05_multi_turn),
    ("TC-13 同 thread 连问", tc13_third_question),
]


def main() -> int:
    print(f"目标服务：{BASE_URL}/chat/react")
    print("=" * 72)

    try:
        urllib.request.urlopen(f"{BASE_URL}/", timeout=5)
    except (urllib.error.URLError, ConnectionError):
        print("连不上服务。先执行：docker compose up -d")
        return 2

    passed = 0
    started = time.time()
    for name, fn in CASES:
        t0 = time.time()
        try:
            detail = fn()
            print(f"[PASS] {name:16s} {detail}")
            passed += 1
        except AssertionError as exc:
            print(f"[FAIL] {name:16s} {exc}")
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] {name:16s} {type(exc).__name__}: {exc}")
        finally:
            print(f"       用时 {time.time() - t0:.1f}s")

    print("=" * 72)
    print(f"{passed}/{len(CASES)} 通过，总耗时 {time.time() - started:.1f}s")
    print("\n另需手工验证（要改环境变量重启，脚本不代劳）：")
    print("  MAX_ROUNDS=1 docker compose up -d --build    # 压测 force_answer 兜底不 400")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
