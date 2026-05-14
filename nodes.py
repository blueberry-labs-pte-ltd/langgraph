import json
import re

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, AIMessage

from agent_state import AgentState
from tools import run_tool, TOOLS_DESCRIPTION

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

MAX_STEPS = 8

SYSTEM_PROMPT = f"""Bạn là một AI agent có khả năng sử dụng tools để giải quyết bài toán từng bước.

**Tools có sẵn:**
{TOOLS_DESCRIPTION}

**Quy trình:**
1. Đọc yêu cầu và lịch sử hội thoại
2. Lên kế hoạch giải quyết
3. Gọi tool khi cần tính toán thực tế hoặc chạy code
4. Xem kết quả tool và tiếp tục nếu cần
5. Khi đã có đủ thông tin → đưa ra câu trả lời cuối

**Phản hồi PHẢI là JSON thuần túy, không có markdown, không có text ngoài:**

Khi cần dùng tool:
{{"action": "tool", "tool": "<tên>", "input": "<input>", "reasoning": "<tại sao>"}}

Khi đã xong:
{{"action": "done", "answer": "<câu trả lời đầy đủ cho người dùng>"}}"""


def _format_tool_history(tool_results: list) -> str:
    if not tool_results:
        return ""
    lines = ["\n**Lịch sử tool calls:**"]
    for i, tr in enumerate(tool_results, 1):
        lines.append(f"  [{i}] {tr['tool']}({repr(tr['input'])}) → {tr['result']}")
    return "\n".join(lines)


def agent_node(state: AgentState) -> dict:
    steps = state.get("steps", 0)

    if steps >= MAX_STEPS:
        history = _format_tool_history(state.get("tool_results", []))
        msg = f"Đã đạt giới hạn {MAX_STEPS} bước.{history}"
        return {
            "output": msg,
            "done": True,
            "messages": [AIMessage(content=msg)],
        }

    tool_history = _format_tool_history(state.get("tool_results", []))
    system = SYSTEM_PROMPT + tool_history

    response = llm.invoke([SystemMessage(content=system)] + state["messages"])
    text = response.content.strip()

    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        try:
            parsed = json.loads(match.group()) if match else {}
        except (json.JSONDecodeError, AttributeError):
            parsed = {}

    if parsed.get("action") == "tool" and parsed.get("tool"):
        return {
            "current_tool": parsed["tool"],
            "current_tool_input": parsed.get("input", ""),
            "done": False,
            "steps": steps + 1,
        }

    # action == "done" or fallback
    answer = parsed.get("answer") or text
    return {
        "output": answer,
        "done": True,
        "steps": steps + 1,
        "messages": [AIMessage(content=answer)],
    }


def tool_node(state: AgentState) -> dict:
    name = state.get("current_tool", "")
    tool_input = state.get("current_tool_input", "")
    result = run_tool(name, tool_input)

    tool_results = list(state.get("tool_results", []))
    tool_results.append({"tool": name, "input": tool_input, "result": result})

    return {
        "tool_results": tool_results,
        "current_tool": None,
        "current_tool_input": None,
    }


def should_continue(state: AgentState) -> str:
    if state.get("done") or state.get("steps", 0) >= MAX_STEPS:
        return "end"
    return "continue"
