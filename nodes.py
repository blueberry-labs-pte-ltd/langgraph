from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from agent_state import AgentState

llm = ChatGoogleGenerativeAI(model="gemma-3-1b-it", temperature=0.7)


def weather_node(state: AgentState) -> AgentState:
    response = llm.invoke([
        HumanMessage(content=(
            "Role: Weather assistant. "
            "Answer helpfully using the conversation history. "
            "If you don't have real-time weather data, say so and suggest reliable sources to check."
            f"Question: {state['input']}"
        ))
    ])
    return {"output": response.content}


def homework_node(state: AgentState) -> AgentState:
    response = llm.invoke([
        HumanMessage(content=(
            "Role: Tutor. "
            "Explain step-by-step to help the student understand (not just the final answer). "
            "Use prior messages from the conversation when relevant."
            f"Question: {state['input']}"
        ))
    ])
    return {"output": response.content}


def news_node(state: AgentState) -> AgentState:
    response = llm.invoke([
        HumanMessage(content=(
            "Role: News assistant. "
            "Answer based on your knowledge and provide context. "
            "Remind the user to verify with reputable, up-to-date sources for the latest information."
            f"Question: {state['input']}"
        ))
    ])
    return {"output": response.content}


def general_node(state: AgentState) -> AgentState:
    response = llm.invoke([
        HumanMessage(content=(
            "Role: Helpful assistant. "
            "Respond concisely and usefully. "
            "Use the conversation history to keep answers coherent."
            f"Question: {state['input']}"
        ))
    ])
    return {"output": response.content}
