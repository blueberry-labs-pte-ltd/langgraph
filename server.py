import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

from build import graph


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield


app = FastAPI(title="LangGraph ReAct Agent", lifespan=lifespan)


# ---------- Schemas ----------

class ChatRequest(BaseModel):
    chat_id: str
    message: str


class MessageItem(BaseModel):
    role: str       # "user" | "assistant"
    content: str


class ChatResponse(BaseModel):
    chat_id: str
    output: str
    steps: int
    tool_calls: list[dict]


class HistoryResponse(BaseModel):
    chat_id: str
    messages: list[MessageItem]


# ---------- Endpoints ----------

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    config = {"configurable": {"thread_id": req.chat_id}}
    try:
        result = graph.invoke(
            {
                "messages": [HumanMessage(content=req.message)],
                # Reset per-turn state; messages accumulate via add_messages
                "tool_results": [],
                "steps": 0,
                "done": False,
                "current_tool": None,
                "current_tool_input": None,
                "output": "",
            },
            config=config,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ChatResponse(
        chat_id=req.chat_id,
        output=result["output"],
        steps=result.get("steps", 0),
        tool_calls=result.get("tool_results", []),
    )


@app.get("/chat/{chat_id}/history", response_model=HistoryResponse)
def get_history(chat_id: str):
    config = {"configurable": {"thread_id": chat_id}}
    state = graph.get_state(config)

    if not state or not state.values.get("messages"):
        return HistoryResponse(chat_id=chat_id, messages=[])

    messages = [
        MessageItem(
            role="user" if m.type == "human" else "assistant",
            content=m.content if isinstance(m.content, str) else str(m.content),
        )
        for m in state.values["messages"]
        if m.type in ("human", "ai")
    ]
    return HistoryResponse(chat_id=chat_id, messages=messages)


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
