from typing import TypedDict, Literal, Annotated, Optional
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class GenerateState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    domain: Optional[Literal["image", "docs", "video"]]  # detected from full history
    response: str
    status: Literal["clarifying", "done"]
