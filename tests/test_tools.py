"""工具层测试（对应设计文档 §5 的 TC-01 ~ TC-12）。

两种跑法：
    pytest tests/test_tools.py
    python tests/test_tools.py          # 不装 pytest 也能跑

前提：SANDBOX_ROOT 指向 sandbox 目录（容器内默认 /app/sandbox）。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tools import list_dir, read_file, search_by_content, search_by_name  # noqa: E402


def _call(tool, **kwargs):
    return tool.invoke(kwargs)


# ---------- 正常路径 ----------

def test_list_dir_root():
    """TC-01：根目录能列出子目录"""
    r = _call(list_dir, path=".", depth=1)
    names = {e["name"] for e in r["entries"]}
    assert "notes" in names or "projects" in names, r


def test_list_dir_depth_one_no_recursion():
    """depth=1 不进子目录：笔记的二级文件不应出现在根列表"""
    r = _call(list_dir, path="notes", depth=1)
    paths = {e["path"] for e in r["entries"]}
    assert "notes/langgraph/state.md" not in paths, paths
    assert "notes/docker.md" in paths, paths


def test_list_dir_depth_capped():
    """TC-08：depth 超上限不报错，按上限处理并给出提示"""
    r = _call(list_dir, path=".", depth=9)
    assert r.get("notice"), r
    assert r.get("code_hint") == "E_DEPTH_LIMIT", r


def test_search_by_name_config():
    """TC-02：三个 config.yml 都能找到"""
    r = _call(search_by_name, keyword="config")
    paths = {m["path"] for m in r["matches"]}
    assert "projects/alpha/config.yml" in paths, paths
    assert "projects/beta/config.yml" in paths, paths
    assert "demo/config.yml" in paths, paths


def test_search_by_name_docker():
    r = _call(search_by_name, keyword="docker")
    paths = {m["path"] for m in r["matches"]}
    assert "notes/docker.md" in paths, paths


def test_search_by_content_timeout():
    """UC-03 的第一步：按内容搜关键词，应命中多个 config"""
    r = _call(search_by_content, keyword="timeout")
    paths = {m["path"] for m in r["matches"]}
    assert "projects/alpha/config.yml" in paths, paths
    assert "projects/beta/config.yml" in paths, paths
    assert r["scanned_files"] > 0, r


def test_search_by_content_no_match():
    """TC-06：搜不到就返回空，不能编造"""
    r = _call(search_by_content, keyword="zzz_not_exist_keyword")
    assert r["matches"] == [], r
    assert r["error"] if "error" in r else True


def test_search_by_content_file_types_filter():
    r = _call(search_by_content, keyword="timeout", file_types=[".md"])
    paths = {m["path"] for m in r["matches"]}
    assert all(p.endswith(".md") for p in paths), paths


def test_read_file_beta():
    """UC-04 / UC-03 第二步：读到具体内容"""
    r = _call(read_file, path="projects/beta/config.yml")
    assert "timeout: 60s" in r["content"], r
    assert r["truncated"] is False, r


def test_read_file_truncated():
    """TC-07：大文件截断并显式告知"""
    r = _call(read_file, path="logs/service.log")
    assert r["truncated"] is True, r
    assert r["lines_read"] <= 200, r


# ---------- 安全与异常 ----------

def test_path_escape_blocked():
    """TC-09：目录穿越必须被拦住"""
    r = _call(read_file, path="../../etc/passwd")
    assert r.get("error", {}).get("code") == "E_PATH_ESCAPE", r


def test_absolute_path_escape_blocked():
    """绝对路径同样不能逃逸"""
    r = _call(list_dir, path="/etc")
    assert r.get("error", {}).get("code") == "E_PATH_ESCAPE", r


def test_not_found():
    """TC-11：不存在要给可读错误，不是抛异常"""
    r = _call(read_file, path="notes/nope.md")
    assert r.get("error", {}).get("code") == "E_NOT_FOUND", r


def test_read_dir_as_file():
    """对目录调 read_file → 引导模型改用 list_dir"""
    r = _call(read_file, path="notes")
    assert r.get("error", {}).get("code") == "E_NOT_A_FILE", r


def test_binary_not_text():
    """TC-12：二进制文件不读内容"""
    r = _call(read_file, path="assets/logo.png")
    assert r.get("error", {}).get("code") == "E_NOT_TEXT", r


def test_read_file_max_lines_respected():
    r = _call(read_file, path="notes/docker.md", max_lines=3)
    assert r["lines_read"] <= 3, r


# ---------- 独立运行入口 ----------

def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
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
