"""验证当前模型是否支持 function calling（tool_calls）。

为什么单独写这个脚本：
    ReAct 循环的前提是「模型返回的 AIMessage 里带 tool_calls」。
    如果模型不支持或返回空列表，后面所有条件边、ToolNode 都不会被触发，
    图会直接走 END——表现为「模型正常回答问题，但从不调工具」。

用法：
    python scripts/check_tool_calling.py

退出码：
    0 = 两个用例都拿到正确的 tool_calls
    1 = 不支持 / 参数解析错误 / 调用失败
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()

from langchain_core.tools import tool  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402


@tool
def get_current_date() -> str:
    """返回今天的日期，格式 YYYY-MM-DD。"""
    from datetime import date

    return date.today().isoformat()


@tool
def add_numbers(a: float, b: float) -> float:
    """计算两个数字之和。

    Args:
        a: 第一个加数
        b: 第二个加数
    """
    return a + b


CASES = [
    ("今天几号？", "get_current_date", {}),
    ("37.5 加 12.25 等于多少？", "add_numbers", {"a": 37.5, "b": 12.25}),
]


def build_llm():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL")
    model = os.getenv("DEEPSEEK_MODEL")

    missing = [
        name
        for name, value in [
            ("DEEPSEEK_API_KEY", api_key),
            ("DEEPSEEK_BASE_URL", base_url),
            ("DEEPSEEK_MODEL", model),
        ]
        if not value
    ]
    if missing:
        print(f"[FAIL] .env 缺少配置: {', '.join(missing)}")
        sys.exit(1)

    print(f"模型      : {model}")
    print(f"接口地址  : {base_url}")
    print(f"API Key   : {api_key[:6]}...{api_key[-4:]}（已脱敏）")
    print("-" * 60)

    return ChatOpenAI(api_key=api_key, base_url=base_url, model=model)


def main() -> int:
    llm = build_llm().bind_tools([get_current_date, add_numbers])

    passed = 0
    for idx, (question, expect_name, expect_args) in enumerate(CASES, start=1):
        print(f"[用例 {idx}] 提问：{question}")
        try:
            resp = llm.invoke(question)
        except Exception as exc:  # noqa: BLE001
            print(f"  [FAIL] 调用异常：{type(exc).__name__}: {exc}")
            print()
            continue

        calls = getattr(resp, "tool_calls", None) or []
        print(f"  tool_calls = {calls}")

        if not calls:
            print("  [FAIL] 返回了空 tool_calls —— 模型没有触发工具调用")
            print(f"  模型直接回答的内容：{resp.content!r}")
            print()
            continue

        first = calls[0]
        name_ok = first.get("name") == expect_name
        args_ok = all(
            abs(float(first.get("args", {}).get(k, float("nan"))) - float(v)) < 1e-6
            for k, v in expect_args.items()
        )

        if name_ok and args_ok:
            print(f"  [PASS] 工具名正确，参数解析正确")
            passed += 1
        else:
            print(f"  [FAIL] 期望 {expect_name}{expect_args}，实际 {first.get('name')}{first.get('args')}")
        print()

    print("-" * 60)
    print(f"结果：{passed}/{len(CASES)} 通过")

    if passed == len(CASES):
        print("结论：模型支持 function calling，可以进入 ReAct 实现。")
        return 0

    print("结论：不建议继续。排查顺序：")
    print("  1. 模型名是否支持工具调用（deepseek-chat 支持，deepseek-reasoner 不支持）")
    print("  2. base_url 是否指向 OpenAI 兼容端点")
    print("  3. 换用 qwen / glm / gpt-4o-mini 复测，代码无需改动")
    return 1


if __name__ == "__main__":
    sys.exit(main())
