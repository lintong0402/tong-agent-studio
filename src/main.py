from fastapi import FastAPI, Body
from pydantic import BaseModel
from src.workflow.builder import graph

app = FastAPI(title="Tong Agent Studio")


class ChatReq(BaseModel):
    thread_id: str
    user_input: str


@app.post("/chat")
def chat(req: ChatReq):
    config = {"configurable": {"thread_id": req.thread_id}}
    result = graph.invoke(
        {"messages": [("user", req.user_input)]},
        config=config
    )
    return {
        "messages": result["messages"]
    }
