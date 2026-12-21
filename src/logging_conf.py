"""全局日志配置。

为什么单独一个文件：
    uvicorn 默认的日志格式没有时间戳和模块名，排查"这次请求卡在哪"时不够用。
    这里统一成一张表能看懂的格式，并压掉第三方库的噪声。

往哪写：
    文件：$LOG_DIR/app.log（默认 /app/logs，容器里；宿主机靠 docker-compose 的
          ./logs:/app/logs 映射出来，所以你能直接在 Mac 上 tail -f）
    控制台：stdout（保留，docker compose logs 还能用；出错时那是最先能看到的东西）
    两个出口可用 LOG_TO_FILE / LOG_TO_CONSOLE 单独关掉。

日志会自己轮转：单文件超过 LOG_MAX_BYTES（默认 10MB）就换新文件，最多留 LOG_BACKUP_COUNT 个。

用法：在 main.py 顶部 import 后立刻调用 setup_logging()。
级别通过环境变量 LOG_LEVEL 控制（默认 INFO）。
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_DIR = Path(os.getenv("LOG_DIR", "/app/logs"))
LOG_FILE = LOG_DIR / "app.log"
LOG_TO_FILE = os.getenv("LOG_TO_FILE", "true").lower() in ("1", "true", "yes", "on")
LOG_TO_CONSOLE = os.getenv("LOG_TO_CONSOLE", "true").lower() in ("1", "true", "yes", "on")
LOG_MAX_BYTES = int(os.getenv("LOG_MAX_BYTES", str(10 * 1024 * 1024)))
LOG_BACKUP_COUNT = int(os.getenv("LOG_BACKUP_COUNT", "5"))

# 这些库在 DEBUG 级别会刷屏，且对排查业务问题没帮助
NOISY_LOGGERS = ("httpx", "httpcore", "openai", "urllib3", "asyncio")

# uvicorn 自己会配一套 handler（还设了 propagate=False），不清掉的话
# 它的启动日志和 access 日志只会进 stdout、进不了文件
UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")


def _formatter() -> logging.Formatter:
    return logging.Formatter(
        fmt="%(asctime)s | %(levelname)-5s | %(name)-16s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def setup_logging() -> None:
    formatter = _formatter()
    handlers: list[logging.Handler] = []

    # 文件出口：写不进去不能让服务起不来，降级为只打控制台并留一条告警
    if LOG_TO_FILE:
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(
                LOG_FILE,
                maxBytes=LOG_MAX_BYTES,
                backupCount=LOG_BACKUP_COUNT,
                encoding="utf-8",
            )
            fh.setFormatter(formatter)
            handlers.append(fh)
        except OSError as exc:
            print(f"[logging] 无法写入 {LOG_FILE}（{exc}），退化为仅控制台输出", file=sys.stderr)

    if LOG_TO_CONSOLE:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        handlers.append(ch)

    if not handlers:  # 两个出口都关了：保底留控制台，否则日志彻底消失
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        handlers.append(ch)

    root = logging.getLogger()
    root.handlers.clear()  # 避免 uvicorn 已配置过一遍导致日志重复
    for h in handlers:
        root.addHandler(h)
    root.setLevel(LOG_LEVEL)

    # 让 uvicorn 的日志走我们这套 handler（否则只有 stdout，不在文件里）
    for name in UVICORN_LOGGERS:
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.propagate = True

    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    logging.getLogger("agent").info(
        "日志已初始化 | 级别=%s | 文件=%s | 控制台=%s",
        LOG_LEVEL,
        LOG_FILE if LOG_TO_FILE else "关闭",
        "开" if LOG_TO_CONSOLE else "关",
    )
