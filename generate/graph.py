import os
import sys
import sqlite3

sys.path.insert(0, os.path.dirname(__file__))

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
except Exception:
    pass

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

from state import GenerateState
from router import context_router, route_by_domain
from nodes import image_node, docs_node, video_node

DB_PATH = os.path.join(os.path.dirname(__file__), "checkpoints.db")


def build_graph():
    builder = StateGraph(GenerateState)

    builder.add_node("context_router", context_router)
    builder.add_node("image", image_node)
    builder.add_node("docs", docs_node)
    builder.add_node("video", video_node)

    builder.set_entry_point("context_router")

    builder.add_conditional_edges(
        "context_router",
        route_by_domain,
        {
            "image": "image",
            "docs": "docs",
            "video": "video",
            "end": END,      # domain unknown → context_router đã tự trả lời
        },
    )

    builder.add_edge("image", END)
    builder.add_edge("docs", END)
    builder.add_edge("video", END)

    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return builder.compile(checkpointer=checkpointer)


graph = build_graph()
