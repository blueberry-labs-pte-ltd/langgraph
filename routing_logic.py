from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from agent_state import AgentState

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

INTENTS = ["weather", "math", "code", "translate", "summarize", "news", "recipe", "general"]

SYSTEM_PROMPT = """You are an intent classifier. Classify the user's input into exactly one of:
- weather: thời tiết, nhiệt độ, mưa, dự báo / weather, temperature, rain, forecast
- math: toán, tính toán, phương trình, số học / math, calculation, equation, arithmetic
- code: lập trình, code, debug, thuật toán, script / programming, coding, debugging, algorithm
- translate: dịch, chuyển ngữ / translate, translation between languages
- summarize: tóm tắt, tóm lược, rút gọn, tldr / summarize, summary
- news: tin tức, sự kiện, thời sự, headlines / news, current events
- recipe: nấu ăn, công thức, nguyên liệu, món ăn / cooking, recipe, ingredients, food
- general: everything else

Return only one word (the category). Do not explain."""


def intent_router(state: AgentState) -> AgentState:
    last_human = next(
        (m for m in reversed(state["messages"]) if m.type == "human"),
        None,
    )
    user_input = last_human.content if last_human else ""

    response = llm.invoke([
        HumanMessage(content=f"{SYSTEM_PROMPT}\n\nUser input: {user_input}")
    ])
    intent = response.content.strip().lower().split()[0]
    if intent not in INTENTS:
        intent = "general"

    return {"input": user_input, "intent": intent}


def route_to_node(state: AgentState) -> str:
    return state["intent"]
