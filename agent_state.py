from typing import TypedDict, Literal, Annotated
from langchain_core.messages import BaseMessage
# from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # add_messages tự động append thay vì overwrite → lịch sử tích lũy qua các lần gọi
    # messages: Annotated[list[BaseMessage], add_messages]
    intent: Literal["weather", "homework", "news", "general"]
    output: str
