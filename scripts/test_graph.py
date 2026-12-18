from src.workflow.builder import graph


if __name__ == "__main__":
    thread_config = {"configurable": {"thread_id": "test-001"}}
    res = graph.invoke(
        {"messages": [("user", "你好，简单介绍一下你自己")]},
        config=thread_config
    )
    for msg in res["messages"]:
        print(f"{msg.type}: {msg.content}")
