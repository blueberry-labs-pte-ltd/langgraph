def tool_search(state: AgentState):
    query = state["input"]
    return {
        "output": f"Search result for: {query}"
    }