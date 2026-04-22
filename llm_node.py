from langchain_google_genai import ChatGoogleGenerativeAI

from agent_state import AgentState

llm = ChatGoogleGenerativeAI(model="gemma-3-1b-it", temperature=0.7)

def call_llm(state: AgentState):
    response = llm.invoke(state["input"])
    return {
        "output": response.content
    }