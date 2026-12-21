"""生成演示用的 sandbox 数据。

为什么需要这个脚本：
    sandbox/ 的内容不进 git（它是"给 Agent 看的假数据"，不是源码）。
    clone 下来后目录是空的，要跑 /demo 就得先有这些文件——这个脚本负责重建。

用法：
    python3 scripts/make_demo_sandbox.py              # 生成到 ./sandbox
    python3 scripts/make_demo_sandbox.py --force      # 覆盖已有文件
    python3 scripts/make_demo_sandbox.py --target /tmp/ws   # 生成到别处（验证用）

生成 8 个文件，覆盖 4 个工具的全部演示场景：
    list_dir          目录结构（含嵌套）
    search_by_name    三个同名 config.yml
    search_by_content timeout 10s / 30s / 60s 三处不同值
    read_file         7000 行 / 314KB 的大日志、20 字节的假 PNG
"""

import argparse
import sys
from pathlib import Path

# ---------- 小文件：内容固定 ----------

README_MD = """# sandbox

这个目录是给 Agent 看的**全部世界**。

- 容器以只读方式挂载它，Agent 不能写、不能删
- 路径不能逃逸到本目录之外
- 换数据源（对象存储挂载点、知识库同步目录）只需改 `SANDBOX_ROOT`

放自己的笔记进来就行，Agent 会按内容去找。
"""

DOCKER_MD = """# Docker 卷挂载笔记

## 为什么需要 volume

容器删除后，容器内的文件系统一起消失。要让数据活下来，必须把宿主机的目录挂进容器。

```yaml
volumes:
  - ./data:/app/data
```

冒号左边是宿主机路径，右边是容器内路径。

## 只读挂载

在末尾加 `:ro`：

```yaml
volumes:
  - ./sandbox:/app/sandbox:ro
```

只读挂载在内核层面生效，容器内进程写不进去。

## 踩过的坑

1. 忘记加 `.dockerignore`，沙箱被打进镜像
2. macOS 上遍历大量小文件很慢，Docker Desktop 的文件共享层是性能瓶颈
3. SQLite 数据库必须挂载，否则每次重建容器会话记忆全丢
"""

STATE_MD = """# LangGraph State 笔记

## add_messages 做了什么

- 把元组 `("user", "hi")` 归一成 HumanMessage
- 按 id 去重替换
- 支持 RemoveMessage 删除

## operator.add 只做拼接

如果误用 `operator.add` 管理 messages，元组会原样留在 state 里，
序列化后变成裸数组：

```json
["user", "今天杭州下雪了吗"]
```

这种脏数据下一次写入时会被 add_messages 自动修复。

## reducer 选型判断

- 列表追加、需要去重与归一 → add_messages
- 纯数值累加（如轮次计数） → operator.add
- 覆盖语义（后写覆盖前写） → 不写 reducer，默认覆盖
"""

ALPHA_YML = """server:
  host: 0.0.0.0
  port: 8080
  timeout: 30s

database:
  url: jdbc:mysql://localhost:3306/alpha
  pool_size: 20
"""

BETA_YML = """server:
  host: 0.0.0.0
  port: 8000
  timeout: 60s

retry:
  max_attempts: 3
  retry_timeout: 5s
"""

DEMO_YML = """timeout: 10s
mode: demo
"""

# 假 PNG：只有 20 字节，够触发 E_NOT_TEXT 就行
LOGO_HEX = "89504e470d0a1a0a0000000d4948445200000001"

# 大日志：7000 行 × 46 字节 = 322000 字节（超过 MAX_FILE_BYTES=200KB）
LOG_LINE = "2026-12-20T10:00:00Z heartbeat ok latency=3ms\n"
LOG_LINES = 7000

FILES = {
    "README.md": README_MD,
    "notes/docker.md": DOCKER_MD,
    "notes/langgraph/state.md": STATE_MD,
    "projects/alpha/config.yml": ALPHA_YML,
    "projects/beta/config.yml": BETA_YML,
    "demo/config.yml": DEMO_YML,
}


def build(target: Path, force: bool) -> int:
    target = target.resolve()
    target.mkdir(parents=True, exist_ok=True)

    created, skipped = 0, 0

    for rel, content in FILES.items():
        path = target / rel
        if path.exists() and not force:
            skipped += 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        created += 1

    log_path = target / "logs/service.log"
    if log_path.exists() and not force:
        skipped += 1
    else:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(LOG_LINE * LOG_LINES, encoding="utf-8")
        created += 1

    png_path = target / "assets/logo.png"
    if png_path.exists() and not force:
        skipped += 1
    else:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        png_path.write_bytes(bytes.fromhex(LOGO_HEX))
        created += 1

    print(f"目标目录：{target}")
    print(f"新建 {created} 个，跳过 {skipped} 个（已存在且未加 --force）")
    print(f"日志大小：{log_path.stat().st_size if log_path.exists() else 0} 字节")

    # 生成完做一次体检，避免"文件有了但内容不对"这种低级返工
    missing = [r for r in list(FILES) + ["logs/service.log", "assets/logo.png"] if not (target / r).exists()]
    if missing:
        print(f"缺少文件：{missing}")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="生成演示用 sandbox 数据")
    parser.add_argument("--target", default="./sandbox", help="生成到哪个目录（默认 ./sandbox）")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的文件")
    args = parser.parse_args()
    return build(Path(args.target), args.force)


if __name__ == "__main__":
    sys.exit(main())
