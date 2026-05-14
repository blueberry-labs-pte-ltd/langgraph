import os
import sqlite3

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from agent_state import AgentState
from nodes import agent_node, tool_node, should_continue

DB_PATH = os.path.join(os.path.dirname(__file__), "checkpoints.db")


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)

    builder.set_entry_point("agent")

    # agent → tools (nếu cần tool) hoặc END (nếu xong)
    builder.add_conditional_edges(
        "agent",
        should_continue,
        {"continue": "tools", "end": END},
    )

    # tools → agent (luôn quay lại agent để xử lý kết quả)
    builder.add_edge("tools", "agent")

    # conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    # checkpointer = SqliteSaver(conn)
    # return builder.compile(checkpointer=checkpointer)
    return builder.compile()


graph = build_graph()
