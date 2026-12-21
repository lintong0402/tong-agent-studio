"""工具层出口：对外只暴露 TOOLS 和四个工具函数。"""

from src.tools.file_tools import (
    list_dir,
    read_file,
    search_by_content,
    search_by_name,
)

# 与 file_tools.py 末尾的 TOOLS 重复，改动需同步
TOOLS = [list_dir, search_by_name, search_by_content, read_file]

# 公开接口清单：只影响 `from src.tools import *`，拦不住显式导入（不是 Java 的 private）。
# 作用是声明对外边界，并让 linter 知道这些 import 是有意再导出。
# 注意：TOOLS 里装着这四个函数，不代表 import * 能看到它们——__all__ 列的是“名字”，不是对象。
# 坑：增删工具时，这里和上面的 import 必须同时改，否则 import * 抛 AttributeError。
__all__ = ["TOOLS", "list_dir", "search_by_name", "search_by_content", "read_file"]
