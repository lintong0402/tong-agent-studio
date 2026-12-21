"""工具层的统一错误码。

设计要点（见设计文档 §4.2）：
    错误信息是写「给模型看的话」，不是给程序员看的堆栈。
    模型是根据这段文字决定下一步动作的——文案好坏直接决定 ReAct 是聪明还是乱撞。
"""

E_PATH_ESCAPE = "E_PATH_ESCAPE"
E_NOT_FOUND = "E_NOT_FOUND"
E_NOT_A_DIR = "E_NOT_A_DIR"      # 需要目录，却给了文件（list_dir）
E_NOT_A_FILE = "E_NOT_A_FILE"    # 需要文件，却给了目录（read_file）
E_NOT_TEXT = "E_NOT_TEXT"
E_TOO_LARGE = "E_TOO_LARGE"
E_DEPTH_LIMIT = "E_DEPTH_LIMIT"
E_BAD_ARGS = "E_BAD_ARGS"
E_INTERNAL = "E_INTERNAL"

MESSAGES = {
    E_PATH_ESCAPE: (
        "这个路径超出了允许范围，我只能访问沙箱内的文件。"
        "请改用相对于沙箱根目录的路径，不要使用 ../ 或绝对路径。"
    ),
    E_NOT_FOUND: "这个路径不存在。可以先用 list_dir 看一下当前目录下有什么。",
    E_NOT_A_DIR: "这个路径不是目录，而是一个文件。想读它的内容请改用 read_file。",
    E_NOT_A_FILE: "这个路径不是文件，而是一个目录。想列出目录内容请改用 list_dir。",
    E_NOT_TEXT: "这是二进制文件（图片/压缩包等），无法读取文本内容，只能返回文件大小等元信息。",
    E_TOO_LARGE: "文件过大，只读取了前面一部分，内容可能不完整。",
    E_DEPTH_LIMIT: "递归层数超过上限，已按最大层数处理。可以缩小搜索起点目录。",
    E_BAD_ARGS: "参数不合法：搜索关键词不能为空，请给出一个具体的关键词。",
    E_INTERNAL: "工具执行时发生内部错误，请换一种方式重试，或告知用户稍后再试。",
}


class ToolError(Exception):
    """工具层异常。携带错误码，由工具函数转成统一的错误结构返回给模型。"""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        super().__init__(detail or MESSAGES.get(code, code))


def err(code: str, **extra) -> dict:
    """构造统一错误返回结构。"""
    payload = {
        "error": {
            "code": code,
            "message": MESSAGES.get(code, code),
        }
    }
    if extra:
        payload["error"].update(extra)
    return payload
