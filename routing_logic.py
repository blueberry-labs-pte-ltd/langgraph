from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from agent_state import AgentState

llm = ChatGoogleGenerativeAI(model="gemma-3-1b-it", temperature=0)

INTENTS = ["weather", "homework", "news", "general"]

SYSTEM_PROMPT = """You are an intent classifier.
Based on the user's input, classify it into exactly one of the following categories:
- weather: questions about weather, temperature, rain, forecast
- homework: assignments, studying, math problems, writing, coding, calculations
- news: news, current events, headlines
- general: everything else

Return only one word: weather, homework, news, or general. Do not explain."""


def intent_router(state: AgentState) -> AgentState:
    last_human = next(
        (m for m in reversed(state["messages"]) if m.type == "human"),
        None
    )
    user_input = last_human.content if last_human else ""

    response = llm.invoke([
        HumanMessage(content=f"{SYSTEM_PROMPT}\n\nUser input: {user_input}")
    ])
    intent = response.content.strip().lower()
    if intent not in INTENTS:
        intent = "general"
    return {"intent": intent}


def route_to_node(state: AgentState) -> str:
    return state["intent"]
