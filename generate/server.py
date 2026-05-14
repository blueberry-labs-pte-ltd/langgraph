import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

from graph import graph


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield


app = FastAPI(title="Generate Agent", lifespan=lifespan)


# ---------- Schemas ----------

class ChatRequest(BaseModel):
    chat_id: str
    message: str


class ChatResponse(BaseModel):
    chat_id: str
    domain: Optional[str]       # image | docs | video | null
    status: str                 # clarifying | done
    response: str


class MessageItem(BaseModel):
    role: str
    content: str


class HistoryResponse(BaseModel):
    chat_id: str
    messages: list[MessageItem]


# ---------- Endpoints ----------

@app.post("/generate/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    config = {"configurable": {"thread_id": req.chat_id}}
    try:
        result = graph.invoke(
            {
                "messages": [HumanMessage(content=req.message)],
                "domain": None,
                "response": "",
                "status": "clarifying",
            },
            config=config,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ChatResponse(
        chat_id=req.chat_id,
        domain=result.get("domain"),
        status=result.get("status", "clarifying"),
        response=result.get("response", ""),
    )


@app.get("/generate/chat/{chat_id}/history", response_model=HistoryResponse)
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
    port = int(os.environ.get("PORT", "8001"))
    uvicorn.run(app, host="0.0.0.0", port=port)
