# LangGraph ReAct Agent

A conversational AI agent built with **LangGraph** that uses the **ReAct** (Reason + Act) pattern to solve tasks step-by-step using tools. Backed by **Gemini 2.5 Flash** and persisted with **SQLite**.

---

## How It Works

### ReAct Loop

Instead of a one-shot LLM call, the agent reasons, picks a tool, observes the result, then reasons again — repeating until it has enough information to answer.

```
User Input
    │
    ▼
┌─────────┐
│  agent  │ ← LLM reasons: do I need a tool or can I answer?
└────┬────┘
     │
     ├── action = "tool" ──→ ┌───────┐
     │                       │ tools │ ← executes the chosen tool
     │                       └───┬───┘
     │                           │ result appended to state
     │◄──────────────────────────┘  (loops back)
     │
     └── action = "done" ──→ END
```

Maximum **8 steps** per turn to prevent infinite loops. If the limit is hit, the agent summarizes what it found so far.

### Tools (`tools.py`)

| Tool | What it does | Example input |
|---|---|---|
| `calculator` | Evaluates math expressions safely (no arbitrary code) | `"2**10 + 3*4"` |
| `python_repl` | Runs Python code in a subprocess (10s timeout) | `"import math; print(math.sqrt(144))"` |
| `get_datetime` | Returns current local date and time | _(any)_ |

### State (`agent_state.py`)

```python
class AgentState(TypedDict):
    messages:           Annotated[list[BaseMessage], add_messages]  # full history
    tool_results:       list[ToolResult]   # [{tool, input, result}] for this turn
    current_tool:       Optional[str]      # tool being called right now
    current_tool_input: Optional[str]
    steps:              int                # how many agent iterations so far
    output:             str                # final answer
    done:               bool
```

`messages` uses `add_messages` — every turn **appends** to history rather than overwriting it, so the agent retains full conversation context across turns.

### Conversation History

History is persisted in `checkpoints.db` (SQLite) via LangGraph's `SqliteSaver`. Each `chat_id` maps to an independent thread — the agent can refer back to earlier messages in the same conversation.

---

## Why Tasks Need Multiple Steps (ReAct in practice)

Single-step tools aren't interesting. The agent shows its value when **step N depends on the result of step N-1**:

```
"Hôm nay ngày mấy? Từ hôm nay đến 31/12/2026 còn bao nhiêu ngày?
Chia cho 7 xem được bao nhiêu tuần và lẻ mấy ngày?"
```

```
Step 1 → get_datetime()           → "Wednesday, 14/05/2026 10:30:00"
Step 2 → python_repl(date diff)   → 231
Step 3 → calculator("231 // 7")   → 33
Step 3 → calculator("231 % 7")    → 0
Done   → "Còn 231 ngày = 33 tuần đúng."
```

The agent **cannot know step 2's input before step 1 runs** — that's what makes it a real loop, not a pipeline.

---

## API (`server.py`)

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/chat` | Send a message |
| `GET` | `/chat/{chat_id}/history` | Get conversation history |
| `GET` | `/health` | Health check |

### POST /chat

**Request:**
```json
{ "chat_id": "user-123", "message": "tính 17^3 rồi kiểm tra có phải số nguyên tố không" }
```

**Response:**
```json
{
  "chat_id": "user-123",
  "output": "17³ = 4913. Kiểm tra: 4913 = 17 × 17 × 17, không phải số nguyên tố.",
  "steps": 2,
  "tool_calls": [
    { "tool": "calculator", "input": "17**3", "result": "4913" },
    { "tool": "python_repl", "input": "...", "result": "False" }
  ]
}
```

### GET /chat/{chat_id}/history

```json
{
  "chat_id": "user-123",
  "messages": [
    { "role": "user",      "content": "tính 17^3 rồi kiểm tra có phải số nguyên tố không" },
    { "role": "assistant", "content": "17³ = 4913. Không phải số nguyên tố..." }
  ]
}
```

### curl examples

```bash
# Send a message
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"chat_id": "user-123", "message": "hôm nay ngày mấy?"}'

# Get history
curl http://localhost:8000/chat/user-123/history

# Health check
curl http://localhost:8000/health
```

---

## Project Structure

```
.
├── agent_state.py    # AgentState TypedDict
├── tools.py          # calculator, python_repl, get_datetime
├── nodes.py          # agent_node, tool_node, should_continue
├── build.py          # StateGraph with ReAct loop + SqliteSaver
├── server.py         # FastAPI server (port 8000)
├── generate/         # Sub-project: context-aware generation agent
├── checkpoints.db    # SQLite — auto-created on first run
├── example.env       # Template for .env
├── requirements.txt
└── langgraph.json    # LangGraph CLI / Studio config
```

---

## Setup

### 1. Environment variables

Copy `example.env` to `.env` and fill in your keys:

```env
GOOGLE_API_KEY="..."

# LangSmith tracing (optional) — get key at smith.langchain.com
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY="..."
LANGCHAIN_PROJECT="langgraph-agent"
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run

```bash
python3 server.py           # port 8000
PORT=8080 python3 server.py # custom port
```

### LangGraph Studio (visual debugger)

```bash
langgraph dev
# Studio: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

Visualize the live graph, step through node states, and replay runs.

---

## Extending the Agent

### Add a new tool

**1. `tools.py`** — implement and register:
```python
def web_search(query: str) -> str:
    # ... call a search API
    return results

TOOLS = {
    "calculator": calculator,
    "python_repl": python_repl,
    "get_datetime": get_datetime,
    "web_search": web_search,   # add here
}
```

**2. `nodes.py`** — update `TOOLS_DESCRIPTION` so the agent knows the tool exists:
```python
TOOLS_DESCRIPTION = """...
- `web_search` — tìm kiếm thông tin trên web. Input: câu query"""
```

No graph changes needed — the agent automatically decides when to use it.

---

## Monitoring with LangSmith

When `LANGCHAIN_TRACING_V2=true`, every request is traced automatically. Each trace shows:

- The full ReAct loop with per-step latency
- Tool inputs and outputs at each step
- Token usage per LLM call

View at [smith.langchain.com](https://smith.langchain.com) under `LANGCHAIN_PROJECT`.
