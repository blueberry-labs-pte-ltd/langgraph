from typing import TypedDict, Annotated, Optional
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ToolResult(TypedDict):
    tool: str
    input: str
    result: str


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    tool_results: list[ToolResult]
    current_tool: Optional[str]
    current_tool_input: Optional[str]
    steps: int
    output: str
    done: bool
