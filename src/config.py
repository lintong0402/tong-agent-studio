import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL")

CHECKPOINT_DB_PATH = "./data/checkpoints/langgraph.db"

# 保证 checkpoint 目录存在，避免 clone / 容器首次启动时报 unable to open database file
Path(CHECKPOINT_DB_PATH).parent.mkdir(parents=True, exist_ok=True)

# ---------------- v0.2 工具层配置 ----------------
# Agent 能看到的根目录。换数据源（对象存储挂载点 / 知识库同步目录）只改这一个变量，
# 工具层代码零改动。见设计文档 §2.5.6 C-01。
SANDBOX_ROOT = Path(os.getenv("SANDBOX_ROOT", "/app/sandbox")).resolve()

# 遍历深度上限：macOS 上 Docker 文件共享层遍历很慢（设计文档 BR-02）
MAX_DEPTH = int(os.getenv("MAX_DEPTH", "4"))

# 单文件读取上限
MAX_FILE_BYTES = int(os.getenv("MAX_FILE_BYTES", str(200 * 1024)))
MAX_FILE_LINES = int(os.getenv("MAX_FILE_LINES", "200"))

# 单次工具返回条数上限（BR-05）：限制返回量不是省钱，是提升模型判断质量
MAX_RESULTS = int(os.getenv("MAX_RESULTS", "20"))

# ReAct 最大轮次（BR-06）
MAX_ROUNDS = int(os.getenv("MAX_ROUNDS", "5"))

# 发给模型前保留的最大消息条数（控制 token 与延迟）
# 注意：这不会删除 state 里的历史，只影响"这一轮发给模型多少"
MAX_CONTEXT_MESSAGES = int(os.getenv("MAX_CONTEXT_MESSAGES", "40"))

# 工具轨迹里单条结果回传前端的上限（字符）。只影响页面展示，不影响模型看到的内容
MAX_TRACE_DETAIL = int(os.getenv("MAX_TRACE_DETAIL", "4000"))

# ---------------- v0.3 流式配置 ----------------
# token 合并时间窗（毫秒）：窗口内到达的增量攒成一次事件再发。
# 设 0 就是逐字推送——一次回复能到上千个事件，页面反而更卡。
STREAM_FLUSH_MS = int(os.getenv("STREAM_FLUSH_MS", "60"))

# 心跳间隔（秒）：只发 SSE 注释行，防代理在长时间无数据时断连。
# 当前直连用不上，留着防以后加反代。
STREAM_HEARTBEAT_S = int(os.getenv("STREAM_HEARTBEAT_S", "15"))

# 预置垫话开关：工具执行前若模型这轮一个字没说，补一句"我查一下…"。
# 垫话只进事件流，不进 messages / reply / trace，模型永远不知道自己"说过"。
# 关掉（STREAM_NUDGE=0）能拿到模型的原话，做开/关对比时用。
STREAM_NUDGE = os.getenv("STREAM_NUDGE", "1") == "1"

# 遍历时跳过的目录（BR-03）
SKIP_DIRS = {
    d.strip()
    for d in os.getenv(
        "SKIP_DIRS", ".git,node_modules,.venv,Library,__pycache__"
    ).split(",")
    if d.strip()
}
