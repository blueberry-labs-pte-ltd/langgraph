# LangGraph Intent-Routing Agent

A conversational AI agent built with **LangGraph** that automatically classifies user input and routes it to a specialized handler node. Backed by **Google Gemma** and monitored with **LangSmith**.

---

## How It Works

### Overview

Every message passes through two stages — classification then handling:

```
User Input
    │
    ▼
┌─────────────────┐
│  intent_router  │  ← Gemma classifies intent (1 LLM call, temperature=0)
└────────┬────────┘
         │
    ┌────┴──────────────────────────┐
    │          │          │         │
    ▼          ▼          ▼         ▼
┌────────┐ ┌──────────┐ ┌──────┐ ┌─────────┐
│weather │ │ homework │ │ news │ │ general │  ← Specialized handler (1 LLM call)
└───┬────┘ └────┬─────┘ └──┬───┘ └────┬────┘
    └───────────┴───────────┴──────────┘
                       │
                       ▼
                    Output
```

### Stage 1 — Intent Router (`routing_logic.py`)

`intent_router` sends the user's message to Gemma with a strict classification prompt. The model must return exactly one word:

| Intent | Triggers when user asks about |
|---|---|
| `weather` | weather, temperature, rain, forecast |
| `homework` | math problems, studying, coding exercises, essay writing |
| `news` | current events, news, headlines |
| `general` | anything else — default fallback |

Uses `temperature=0` for deterministic, consistent classification. If the model returns an unrecognized value, it falls back to `general`.

### Stage 2 — Specialized Node (`nodes.py`)

Each node receives the classified input and generates a response using a role-specific system prompt:

- **weather** — weather assistant; directs users to reliable sources when real-time data isn't available
- **homework** — step-by-step tutor; explains reasoning rather than just giving answers
- **news** — news assistant; reminds users to verify with up-to-date sources
- **general** — general-purpose assistant; concise, helpful responses

### Graph Wiring (`build.py`)

```
intent_router
     │
     └── add_conditional_edges
              route_to_node(state) → state["intent"]
                   │
          ┌────────┼────────┬──────────┐
          ▼        ▼        ▼          ▼
       weather  homework   news     general
          │        │        │          │
          └────────┴────────┴──────────┘
                            │
                           END
```

`route_to_node` reads `state["intent"]` set by the router and returns the node name to jump to. LangGraph handles the branching from there.

### State (`agent_state.py`)

```python
class AgentState(TypedDict):
    intent: Literal["weather", "homework", "news", "general"]
    output: str
```

State is immutable between nodes — each node reads its input from state and writes its result to `output`.

---

## API (FastAPI — `server.py`)

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/chat` | Send a message |
| `GET` | `/chat/{chat_id}/history` | Get conversation history |
| `GET` | `/health` | Health check |

Each conversation is identified by `chat_id`. Different users get completely separate sessions — no shared state.

```bash
# Send a message
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"chat_id": "user-123", "message": "thời tiết Hà Nội hôm nay?"}'

# Response
{
  "chat_id": "user-123",
  "intent": "weather",
  "output": "..."
}

# Get history
curl http://localhost:8000/chat/user-123/history
```

---

## Project Structure

```
.
├── agent_state.py      # AgentState TypedDict
├── routing_logic.py    # intent_router node + route_to_node function
├── nodes.py            # weather / homework / news / general handler nodes
├── build.py            # StateGraph assembly and compilation
├── server.py           # FastAPI server
├── langgraph.json      # LangGraph CLI / Studio config
├── requirements.txt
└── .env                # API keys — never commit this file
```

---

## Setup

### Environment Variables (`.env`)

```env
# Google AI — required
GOOGLE_API_KEY="..."

# LangSmith tracing — optional, get key at smith.langchain.com
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY="..."
LANGCHAIN_PROJECT="langgraph-agent"
LANGCHAIN_ENDPOINT="https://api.smith.langchain.com"
```

### Run Locally

```bash
pip install -r requirements.txt

python3 server.py           # default port 8000
PORT=8080 python3 server.py # custom port
```

### LangGraph Studio (visual debugger)

```bash
langgraph dev
# API:    http://127.0.0.1:2024
# Studio: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

Open the Studio URL to see the live graph, test inputs, and inspect each node's state in real time.

---

## Monitoring with LangSmith

When `LANGCHAIN_TRACING_V2=true` is set, every request is automatically traced — no code changes needed. Each trace captures:

- Which intent was classified and which node handled the request
- Latency and token usage per LLM call
- Full input/output at each step of the graph

View traces at [smith.langchain.com](https://smith.langchain.com) under the project name set in `LANGCHAIN_PROJECT`.

---

## Adding a New Intent

Three files to touch:

**1. `routing_logic.py`** — register the new intent:
```python
INTENTS = ["weather", "homework", "news", "general", "cooking"]  # add here

SYSTEM_PROMPT = """...
- cooking: recipes, ingredients, cooking techniques
..."""
```

**2. `nodes.py`** — add the handler:
```python
def cooking_node(state: AgentState) -> AgentState:
    response = llm.invoke([HumanMessage(content=(
        "Role: Cooking assistant. "
        f"Question: {state['input']}"
    ))])
    return {"output": response.content}
```

**3. `build.py`** — wire it into the graph:
```python
builder.add_node("cooking", cooking_node)
builder.add_edge("cooking", END)
# inside add_conditional_edges map:
"cooking": "cooking",
```
