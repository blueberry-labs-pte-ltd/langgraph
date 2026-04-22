import sqlite3
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from agent_state import AgentState
from routing_logic import intent_router, route_to_node
from nodes import weather_node, homework_node, news_node, general_node

# DB_PATH = "checkpoints.db"


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("intent_router", intent_router)
    builder.add_node("weather", weather_node)
    builder.add_node("homework", homework_node)
    builder.add_node("news", news_node)
    builder.add_node("general", general_node)

    builder.set_entry_point("intent_router")

    builder.add_conditional_edges(
        "intent_router",
        route_to_node,
        {
            "weather": "weather",
            "homework": "homework",
            "news": "news",
            "general": "general",
        }
    )

    builder.add_edge("weather", END)
    builder.add_edge("homework", END)
    builder.add_edge("news", END)
    builder.add_edge("general", END)

    # conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    # checkpointer = SqliteSaver(conn)
    # return builder.compile(checkpointer=checkpointer)
    return builder.compile()


graph = build_graph()
