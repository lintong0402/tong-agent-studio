"""四个只读文件工具。

设计要点：
    1. 工具签名里不出现「本地」概念（C-03）：叫 read_file，不叫 read_local_file
    2. 一切路径进 guard，一切对外路径用 guard.rel() 转相对（C-02）
    3. 工具出错不抛到图里，返回统一错误结构，让模型自己解释（BR-09）
    4. 每次调用打一行结构化日志（非功能要求：可观测）

---- 建议的阅读顺序（不然容易看晕）----
    第 1 步  看 _run()         —— 四个工具共用的一层"壳"：计时 / 日志 / 异常兜底
    第 2 步  看 list_dir()     —— 最短的一个工具，看清"壳"和"实现"怎么配合
    第 3 步  看 read_file()    —— 里面有上限钳制、二次遍历、截断判定三个知识点
    第 4 步  看 search_by_content() —— 最复杂，重点是"每文件只给 3 条命中"

---- 一个必须先知道的概念：@tool 装饰器到底做了什么 ----
    LangChain 的 @tool 会从函数里抽两样东西交给模型：
        1. 函数名 + 参数类型  → 变成 JSON Schema（模型据此填参数）
        2. docstring          → 变成工具描述（模型据此决定"要不要用这个工具"）
    也就是说，**docstring 不是给人看的注释，是给模型看的说明书**。
    这也是为什么每个 docstring 都要写"适合什么场景"，而不只是写参数。
"""

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from langchain_core.tools import tool

from src.config import (
    MAX_DEPTH,
    MAX_FILE_BYTES,
    MAX_FILE_LINES,
    MAX_RESULTS,
    SKIP_DIRS,
    SANDBOX_ROOT,
)
from src.tools.errors import (
    E_BAD_ARGS,
    E_DEPTH_LIMIT,
    E_INTERNAL,
    E_NOT_A_DIR,
    E_NOT_A_FILE,
    E_NOT_TEXT,
    E_TOO_LARGE,
    ToolError,
    err,
)
from src.tools.guard import WorkspaceGuard

logger = logging.getLogger("agent.tools")

# 单例守卫：所有工具共用一份配置。
# 放在模块级而不是每个函数里 new，是为了保证 SANDBOX_ROOT 只有一份真相——
# 否则哪天有人改了一处、忘了另一处，就会出现"这个工具能读到、那个工具读不到"的诡异现象。
guard = WorkspaceGuard(SANDBOX_ROOT, max_depth=MAX_DEPTH, skip_dirs=SKIP_DIRS)


def _fmt_time(path: Path) -> str:
    """把 mtime 改成 "2026-12-21 10:30" 这种模型和人都好读的格式。

    为什么不直接返回时间戳？因为模型看到 1766290200.0 无法判断"这是不是上周改的"。
    stat() 会真的去读磁盘，文件在这期间被删就会抛 OSError，所以整段包了 try。
    """
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    except OSError:
        return ""


def _run(name: str, args: dict, fn):
    """统一包装：计时 + 日志 + 异常降级。**四个工具都从这一层过**。

    为什么需要这么一层？因为没有它，每个工具里都得重复写 try/except/finally，
    而且总有一个人会忘——忘了的结果就是某个工具的异常直接炸到图里，变成 500。

    三层异常处理的分工：
        ToolError  → 业务上**预期内**的失败（路径越界、不是文本文件）。
                     它是我们自己 raise 的，带着错误码，原样转成给模型的提示。
        Exception  → 预期**外**的失败（磁盘满、权限、编码诡异）。
                     一律降级成 E_INTERNAL，绝不让它冒泡到 LangGraph。
        其余都不写   → 因为上面已经 catch 了 Exception，等于全兜住。

    finally 里记日志：不管成功失败都留痕。这是排查"模型为什么乱调工具"的唯一入口——
    看 args 就知道它填了什么参数。
    """
    started = time.perf_counter()  # perf_counter 比 time.time() 更适合测耗时（不受系统时间调整影响）
    ok = True
    try:
        result = fn()  # 真正干活的是调用方传进来的闭包
    except ToolError as exc:
        # 我们主动抛的"业务错误"：把错误码和细节转成结构化返回，模型能读懂
        ok = False
        result = err(exc.code, detail=exc.detail)
    except Exception as exc:  # noqa: BLE001 —— 任何异常都不能让图崩掉
        ok = False
        result = err(E_INTERNAL, detail=f"{type(exc).__name__}: {exc}")
    finally:
        # 一行一条，方便 grep：tool=read_file args={...} ok=False elapsed=3ms
        elapsed = int((time.perf_counter() - started) * 1000)
        logger.info("tool=%s args=%s ok=%s elapsed=%dms", name, args, ok, elapsed)
    return result


@tool
def list_dir(path: str = ".", depth: int = 1) -> dict:
    """列出指定目录下的文件与子目录。

    Args:
        path: 相对于沙箱根目录的路径。默认 "." 表示根目录，不要传绝对路径。
        depth: 递归层数，1 表示只看当前层，最大 4。
    """

    # 这里为什么套一层 _impl 而不直接写函数体？
    # 因为 @tool 装饰的是 list_dir 这个"外壳"，真正逻辑要作为闭包交给 _run() 包起来。
    # 闭包还有个好处：能直接读到 path / depth 参数，不用层层传参。
    def _impl():
        if depth > MAX_DEPTH:
            # 超过上限不报错，而是"按上限处理 + 告诉模型被降级了"。
            # 理由：报错会让模型重试一次更小的值，白烧一轮；降级能直接拿到可用结果。
            effective = MAX_DEPTH
            capped = True
        else:
            effective = max(1, depth)  # 模型可能传 0 或负数，统一抬到 1
            capped = False

        # 关键：**绝对不能**直接 Path(path)。路径必须先过 guard，
        # 由它做 resolve()（解开 ../ 和软链接）再判断是否还在沙箱内。
        # 这一步是路径逃逸防护的唯一入口，绕过它等于没有边界。
        base = guard.resolve(path)
        if not base.is_dir():
            # 注意错误码区分：这里是"路径存在但是个文件"（E_NOT_A_DIR），
            # 和"路径根本不存在"（E_NOT_FOUND）是两回事，模型看到不同提示才能改对参数。
            raise ToolError(E_NOT_A_DIR, f"{path} 不是目录")

        entries = []
        truncated = False
        # iter_entries 只返回 (Path, 是否目录) 二元组，遍历逻辑和过滤规则都封在 guard 里。
        # 它是生成器——找到 20 个就 break，不会先把整个目录树扫完再截断。
        for item, is_dir in guard.iter_entries(base, effective):
            if len(entries) >= MAX_RESULTS:
                truncated = True
                break
            entries.append(
                {
                    "name": item.name,
                    "type": "dir" if is_dir else "file",
                    # guard.rel() 把绝对路径转回相对路径：对外**永不暴露**
                    # /Users/lintong/... 这种宿主路径（既是安全，也是 C-02 的要求）。
                    "path": guard.rel(item),
                    # 目录没有"大小"这个概念，给 0 而不是去算递归总大小（那会很慢）
                    "size": 0 if is_dir else item.stat().st_size,
                    "mtime": _fmt_time(item),
                }
            )

        result = {
            "path": guard.rel(base),
            "entries": entries,
            "total": len(entries),
            # truncated=True 是在告诉模型"还有，但我没全给你"。
            # 少了这个字段，模型会以为"就这些了"，然后给出错误结论。
            "truncated": truncated,
        }
        if capped:
            # 降级也要留痕：notice 给人看，code_hint 给模型看（它能识别出这是被限制了）
            result["notice"] = "递归层数超过上限，已按 4 层处理"
            result["code_hint"] = E_DEPTH_LIMIT
        return result

    # 注意 args 里传的是**原始参数**（不是 effective），日志要记录模型真实填了什么
    return _run("list_dir", {"path": path, "depth": depth}, _impl)


@tool
def search_by_name(keyword: str, path: str = ".") -> dict:
    """按文件名搜索文件（子串匹配，不区分大小写）。

    适合"我知道文件名大概叫什么，但不知道在哪个目录"的场景。

    Args:
        keyword: 文件名关键词，2-50 字符，例如 "docker"、"config"
        path: 搜索起始目录，相对于沙箱根目录
    """

    def _impl():
        # 先做防御性归一化：模型可能传 None、传带空格的字符串。
        # 不先 strip 就判断 `if not keyword`，"   " 会被当成合法关键词，白扫一遍磁盘。
        kw = (keyword or "").strip().lower()
        if not kw:
            raise ToolError(E_BAD_ARGS, "关键词不能为空")

        base = guard.resolve(path)
        matches = []
        truncated = False
        # walk 是"递归遍历所有文件"的生成器（会按 SKIP_DIRS 跳过 .git / node_modules）。
        # 注意：walk 只产出**文件**，不产出目录——这是它和 iter_entries 的核心区别。
        # （这个区别曾经害我写出一个 bug：list_dir 复用了 walk，结果只列文件不列目录。）
        for item in guard.walk(base, MAX_DEPTH):
            if kw in item.name.lower():
                if len(matches) >= MAX_RESULTS:
                    truncated = True
                    break
                matches.append(
                    {
                        "path": guard.rel(item),
                        "name": item.name,
                        "size": item.stat().st_size,
                        "mtime": _fmt_time(item),
                    }
                )
        return {
            "keyword": keyword,
            "matches": matches,
            "total": len(matches),
            "truncated": truncated,
        }

    return _run("search_by_name", {"keyword": keyword, "path": path}, _impl)


@tool
def search_by_content(
    keyword: str, path: str = ".", file_types: Optional[List[str]] = None
) -> dict:
    """在文本文件内容里搜索关键词，返回命中的文件与行号。

    适合"我记得里面写了某个词，但忘了在哪个文件"的场景。
    单文件最多返回 3 条命中，避免把上下文塞满，反而让判断失准。

    Args:
        keyword: 搜索词，2-30 字符，例如 "timeout"
        path: 搜索起始目录，相对于沙箱根目录
        file_types: 限定扩展名，如 [".md", ".py"]；不传表示全部文本文件
    """
    # 这两个上限是"上下文预算"的一部分，不是随便定的数字：
    #   每个文件 3 条 → 一个文件在上下文里最多占 3 行，模型能判断"是不是这个文件"
    #   最多扫 2000 个文件 → 防止在 10 万文件的目录上跑到请求超时
    MAX_HITS_PER_FILE = 3
    MAX_SCANNED_FILES = 2000  # 防止在大目录上跑太久

    def _impl():
        kw = (keyword or "").strip()
        if not kw:
            raise ToolError(E_BAD_ARGS, "关键词不能为空")
        # 大小写不敏感：预先转小写，避免在循环里对每一行重复 .lower()
        kw_lower = kw.lower()
        # 用 set 而不是 list：后面的 `in` 判断是 O(1)，list 是 O(n)
        ext_filter = {e.lower() for e in file_types} if file_types else None

        base = guard.resolve(path)
        matches = []
        scanned = 0  # 记录"真正读过内容的文件数"，用于报告和熔断
        truncated = False

        for item in guard.walk(base, MAX_DEPTH):
            if scanned >= MAX_SCANNED_FILES:
                truncated = True
                break
            # 先按扩展名过滤，再做 is_text() 判断——顺序很重要：
            # 扩展名是纯字符串比较（快），is_text 要读文件头（慢），便宜的判断放前面。
            if ext_filter and item.suffix.lower() not in ext_filter:
                continue
            if not guard.is_text(item):
                continue
            scanned += 1

            hits = []
            try:
                # errors="replace"：遇到坏字节替换成 � 而不是抛 UnicodeDecodeError。
                # 这是我们"目录里有损坏文件也不崩"（TC-12）的实现方式。
                with open(item, "r", encoding="utf-8", errors="replace") as f:
                    # 逐行流式读取：7000 行的日志也不会一次性进内存。
                    # enumerate(f, start=1) 让行号从 1 开始，和编辑器里看到的一致。
                    for line_no, line in enumerate(f, start=1):
                        if kw_lower in line.lower():
                            # text 截到 200 字符：一行可能有 5000 字符（压缩过的 JSON），
                            # 整行塞进上下文不划算，模型看前 200 字就够判断了。
                            hits.append({"line": line_no, "text": line.strip()[:200]})
                            if len(hits) >= MAX_HITS_PER_FILE:
                                break  # 够 3 条就走人，后面的行不再看
            except OSError:
                # 单个文件读不了（权限、被删）不该让整个搜索失败，跳过继续
                continue

            if hits:
                if len(matches) >= MAX_RESULTS:
                    truncated = True
                    break
                # count 是"我给了几条"，不是"文件里一共有几条"——这点在给模型解释时要说清
                matches.append(
                    {"path": guard.rel(item), "count": len(hits), "hits": hits}
                )

        return {
            "keyword": keyword,
            "matches": matches,
            # scanned_files 很有用：搜到 0 条时，模型能据此判断
            # "是真没有" 还是 "根本没扫到文件"（后者说明路径写错了）
            "scanned_files": scanned,
            "total": len(matches),
            "truncated": truncated,
        }

    return _run(
        "search_by_content",
        {"keyword": keyword, "path": path, "file_types": file_types},
        _impl,
    )


@tool
def read_file(path: str, max_lines: int = 200) -> dict:
    """读取文本文件内容。二进制文件只返回元信息，不读内容。

    Args:
        path: 文件路径，相对于沙箱根目录，必须是文件而不是目录
        max_lines: 最多读取的行数，默认 200
    """

    def _impl():
        target = guard.resolve(path)
        if target.is_dir():
            # 和 list_dir 的 E_NOT_A_DIR 正好互为镜像：模型分不清文件和目录时会来回撞
            raise ToolError(E_NOT_A_FILE, f"{path} 是目录")
        if not guard.is_text(target):
            # 二进制文件不读内容，但仍要让它知道"这个文件存在、有多大"
            raise ToolError(E_NOT_TEXT, f"{path} 不是文本文件")

        size = target.stat().st_size
        # 双向钳制：模型可能传 0（太傻）或 10000（想烧光你的额度）。
        # max(1, ...) 保底 1 行，min(..., MAX_FILE_LINES) 封顶。
        # 这类"参数可信度为零"的假设，是工具层的核心防御思想。
        limit = min(max(1, max_lines), MAX_FILE_LINES)

        lines = []
        with open(target, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if len(lines) >= limit:
                    break  # 到上限就停，不会把 322KB 全读进内存
                # rstrip("\n") 去掉行尾换行符，否则 join 回来会多出空行
                lines.append(line.rstrip("\n"))

        total_lines = None
        # 为什么要第二次打开文件数行数？
        # 因为上面只读了 200 行就 break 了，不知道总共有多少行。
        # 而"总共 7000 行、只给你 200 行"这个信息，对模型判断"要不要继续读"至关重要。
        # 代价是多扫一遍文件，但换来的是准确的比例感——值得。
        try:
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                total_lines = sum(1 for _ in f)  # 只计数不留内容，内存恒定
        except OSError:
            pass  # 数不出来就算了，不影响已经读到的内容

        # 两种截断原因要合并成一个标志：
        #   1) 文件本身超过 200KB（字节维度）
        #   2) 行数没读完（行数维度）
        truncated = size > MAX_FILE_BYTES or (
            total_lines is not None and total_lines > len(lines)
        )

        result = {
            "path": guard.rel(target),
            "content": "\n".join(lines),
            "lines_read": len(lines),
            "total_lines": total_lines,
            "size_bytes": size,
            "truncated": truncated,
        }
        if size > MAX_FILE_BYTES:
            # 超字节上限时，除了 truncated 还要给 notice + code_hint：
            # 明确告诉模型"是文件太大，不是你读错了"，避免它反复重试同一个文件。
            result["notice"] = "文件超过 200KB，只读取了部分内容"
            result["code_hint"] = E_TOO_LARGE
        return result

    return _run("read_file", {"path": path, "max_lines": max_lines}, _impl)


# 这个列表就是 agent_node 里 llm.bind_tools(TOOLS) 的入参。
# 顺序不影响功能，但会影响模型选工具的倾向——越靠前越容易被优先考虑。
TOOLS = [list_dir, search_by_name, search_by_content, read_file]
