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
