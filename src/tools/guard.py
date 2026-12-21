"""路径守卫：全部安全规则的唯一实现点。

设计原则（见设计文档 §4.5）：
    四个工具函数不允许自己拼路径、自己判断权限，一律经过这里。
    以后加第五个工具，安全性自动继承，不会漏。

    这一条比「知道要防目录穿越」重要得多——它证明的是工程结构能力。
"""

import os
from pathlib import Path
from typing import Iterator, Optional, Set

from src.tools.errors import E_NOT_FOUND, E_PATH_ESCAPE, ToolError

# 明确的二进制扩展名：不读内容，只返回元信息
BINARY_EXT = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".ico", ".pdf",
    ".zip", ".gz", ".tar", ".7z", ".jar", ".war", ".class",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".db", ".sqlite",
    ".mp3", ".mp4", ".mov", ".avi", ".wav", ".woff", ".woff2", ".ttf",
}

# 明确的文本扩展名：命中则跳过内容嗅探，直接当文本
TEXT_EXT = {
    ".md", ".markdown", ".txt", ".py", ".js", ".ts", ".tsx", ".jsx",
    ".java", ".go", ".rs", ".rb", ".php", ".sh", ".sql",
    ".json", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".conf",
    ".properties", ".xml", ".html", ".css", ".scss", ".log", ".env",
    ".gradle", ".dockerfile", ".gitignore",
}


class WorkspaceGuard:
    """把「用户给的路径」翻译成「安全的绝对路径」。"""

    def __init__(
        self,
        root: Path,
        max_depth: int = 4,
        skip_dirs: Optional[Set[str]] = None,
    ):
        self.root = Path(root).resolve()
        self.max_depth = max_depth
        self.skip_dirs = skip_dirs or set()

    # ---------- 路径解析：唯一的安全闸门 ----------

    def resolve(self, user_path: str = ".") -> Path:
        """相对路径 → 已校验的绝对路径。

        三道关：
            1. 相对路径一律以 root 为基准拼接
            2. resolve() 解开 ../ 和软链接（关键：软链接也可能指向外面）
            3. is_relative_to 校验最终落点仍在自己的根之下
        """
        raw = (user_path or ".").strip() or "."
        candidate = Path(raw)
        target = candidate if candidate.is_absolute() else self.root / candidate

        try:
            target = target.resolve()
        except OSError:
            raise ToolError(E_NOT_FOUND, f"无法解析路径: {raw}")

        if target != self.root and not target.is_relative_to(self.root):
            raise ToolError(E_PATH_ESCAPE, f"越界路径: {raw}")

        if not target.exists():
            raise ToolError(E_NOT_FOUND, f"路径不存在: {raw}")

        return target

    def rel(self, abs_path: Path) -> str:
        """绝对路径 → 相对路径。

        返回给模型看的一律是相对路径（设计文档 C-02）：
        绝对路径会泄露容器布局，而且换挂载点后语义会变。
        """
        rel = Path(abs_path).resolve().relative_to(self.root).as_posix()
        return rel or "."

    # ---------- 受限遍历 ----------

    def walk(self, base: Path, depth: int = 1) -> Iterator[Path]:
        """在 base 下遍历**文件**，供搜索类工具使用。

        depth=1 表示只看当前层，不进入子目录。
        """
        depth = max(1, min(int(depth), self.max_depth))
        yield from self._walk(base, remaining=depth)

    def _walk(self, current: Path, remaining: int) -> Iterator[Path]:
        try:
            entries = sorted(os.scandir(current), key=lambda e: e.name.lower())
        except (PermissionError, FileNotFoundError):
            return

        for entry in entries:
            path = Path(entry.path)
            if entry.is_dir(follow_symlinks=False):
                if entry.name in self.skip_dirs or entry.name.startswith("."):
                    continue
                if remaining > 1:
                    yield from self._walk(path, remaining - 1)
            elif entry.is_file(follow_symlinks=False):
                yield path

    def iter_entries(self, base: Path, depth: int = 1) -> Iterator[tuple]:
        """在 base 下遍历**目录与文件**，供列表类工具使用。

        为什么单独一个方法：
            walk() 只产出文件——搜索要的是文件，但列表要的是「条目」，目录必须在里面。
            第一版把两者混成一个，结果 list_dir 在根目录下只返回了 README.md，
            看不到 notes / projects。测试用例 test_list_dir_root 抓到了这个 bug。
        """
        depth = max(1, min(int(depth), self.max_depth))
        yield from self._iter_entries(base, remaining=depth)

    def _iter_entries(self, current: Path, remaining: int) -> Iterator[tuple]:
        try:
            entries = sorted(os.scandir(current), key=lambda e: e.name.lower())
        except (PermissionError, FileNotFoundError):
            return

        for entry in entries:
            path = Path(entry.path)
            if entry.is_dir(follow_symlinks=False):
                if entry.name in self.skip_dirs or entry.name.startswith("."):
                    continue
                yield path, True
                if remaining > 1:
                    yield from self._iter_entries(path, remaining - 1)
            elif entry.is_file(follow_symlinks=False):
                yield path, False

    # ---------- 类型判断 ----------

    def is_text(self, path: Path) -> bool:
        """是否当作文本处理。先看扩展名，再看前 4KB 有没有 \\0 字节。"""
        suffix = path.suffix.lower()
        if suffix in BINARY_EXT:
            return False
        if suffix in TEXT_EXT:
            return True
        try:
            with open(path, "rb") as f:
                chunk = f.read(4096)
        except OSError:
            return False
        return b"\x00" not in chunk
