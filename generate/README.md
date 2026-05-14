# Generate Agent

A context-aware generation agent built with **LangGraph**. Routes user requests to specialized nodes (image / docs / video) based on the **full conversation history** — not just the current message.

Sub-project of [langgraph-agent](../README.md). Runs independently on port **8001**.

---

## The Core Problem It Solves

A user rarely gives complete context in one message:

```
Turn 1: "tôi muốn generate hình ảnh"    → domain known, but subject unknown → ask
Turn 2: "generate con mèo"              → subject known, domain from history → generate
```

Turn 2 alone ("generate con mèo") is ambiguous — it could be an image, a document, or a video. The router reads the **entire conversation** to carry context forward.

---

## How It Works

### Graph

```
User Input
    │
    ▼
┌──────────────────┐
│  context_router  │  ← LLM reads full history → detects domain
└────────┬─────────┘
         │
    domain = null ──────────────────────────────→ END
    (asks: image / docs / video?)                (response set by router)
         │
    ┌────┴───────────────────────┐
    ▼            ▼               ▼
┌───────┐   ┌───────┐      ┌───────┐
│ image │   │ docs  │      │ video │
└───┬───┘   └───┬───┘      └───┬───┘
    └───────────┴──────────────┘
                │
      ┌─────────┴─────────┐
      ▼                   ▼
  clarifying            done
  (ask what          (mock success)
   to generate)
         │
        END
```

### context_router (`router.py`)

Reads the **full message history** and outputs a domain:

| Situation | Domain |
|---|---|
| Current message clearly states domain | Detected directly |
| Current message is vague, but prior turns set domain | Inherited from history |
| User is answering a domain clarification question | Parsed from reply |
| No domain signal anywhere in history | `null` → ask user |

### Specialist Nodes (`nodes.py`)

Each node receives the full history and decides:

- **Enough info** → return mock success (`status: done`)
- **Missing info** → ask a targeted clarifying question (`status: clarifying`)

| Node | Required info | Optional info |
|---|---|---|
| `image` | Subject (what to draw) | Style, aspect ratio |
| `docs` | Document type + topic | Length, format |
| `video` | Content / topic | Video type, duration |

### State (`state.py`)

```python
class GenerateState(TypedDict):
    messages:  Annotated[list[BaseMessage], add_messages]  # full history
    domain:    Optional[Literal["image", "docs", "video"]]
    response:  str
    status:    Literal["clarifying", "done"]
```

History is persisted in `checkpoints.db` (SQLite) per `chat_id`.

---

## Conversation Flows

### Flow 1 — domain stated first, subject added later

```
User:  "tôi muốn generate hình ảnh"
Bot:   "Bạn muốn generate ảnh gì?" [clarifying]

User:  "generate con mèo"
Bot:   "[MOCK] Đã generate ảnh con mèo thành công ✓" [done]
```

### Flow 2 — subject stated first, domain unknown

```
User:  "generate con mèo"
Bot:   "Bạn muốn generate loại nội dung nào?
        🖼️ Hình ảnh / 📄 Tài liệu / 🎬 Video" [clarifying - domain unknown]

User:  "ảnh"
Bot:   "[MOCK] Đã generate ảnh con mèo thành công ✓" [done]
```

### Flow 3 — full info in one message

```
User:  "tạo ảnh phong cảnh Việt Nam style watercolor"
Bot:   "[MOCK] Đã generate ảnh phong cảnh Việt Nam (watercolor) thành công ✓" [done]
```

---

## API (`server.py`)

Runs on **port 8001** by default.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/generate/chat` | Send a message |
| `GET` | `/generate/chat/{chat_id}/history` | Conversation history |
| `GET` | `/health` | Health check |

### POST /generate/chat

**Request:**
```json
{ "chat_id": "user-123", "message": "tôi muốn generate hình ảnh" }
```

**Response:**
```json
{
  "chat_id": "user-123",
  "domain": "image",
  "status": "clarifying",
  "response": "Bạn muốn generate ảnh gì?"
}
```

**Next turn:**
```json
{ "chat_id": "user-123", "message": "con mèo màu cam" }
```
```json
{
  "chat_id": "user-123",
  "domain": "image",
  "status": "done",
  "response": "[MOCK] Đã generate ảnh con mèo màu cam thành công ✓"
}
```

### curl examples

```bash
# Turn 1
curl -X POST http://localhost:8001/generate/chat \
  -H "Content-Type: application/json" \
  -d '{"chat_id": "u1", "message": "tôi muốn generate hình ảnh"}'

# Turn 2 (same chat_id — history is carried over)
curl -X POST http://localhost:8001/generate/chat \
  -H "Content-Type: application/json" \
  -d '{"chat_id": "u1", "message": "generate con mèo"}'

# History
curl http://localhost:8001/generate/chat/u1/history
```

---

## Project Structure

```
generate/
├── state.py        # GenerateState TypedDict
├── router.py       # context_router + route_by_domain
├── nodes.py        # image_node, docs_node, video_node
├── graph.py        # StateGraph + SqliteSaver
├── server.py       # FastAPI server (port 8001)
└── checkpoints.db  # SQLite — auto-created on first run
```

---

## Setup

Uses the same `.env` as the parent project. Run from the `generate/` directory:

```bash
cd generate
python3 server.py           # port 8001
PORT=8002 python3 server.py # custom port
```

---

## Extending

### Add a new domain (e.g., `audio`)

**1. `state.py`** — add to the Literal:
```python
domain: Optional[Literal["image", "docs", "video", "audio"]]
```

**2. `router.py`** — update the prompt and routing map:
```python
# In ROUTER_PROMPT:
"- `audio`: nhạc, podcast, âm thanh, voiceover"

# In route_by_domain:
"audio": "audio",
```

**3. `nodes.py`** — add the specialist node:
```python
AUDIO_PROMPT = """..."""

def audio_node(state: GenerateState) -> dict:
    return _run_specialist(state, AUDIO_PROMPT)
```

**4. `graph.py`** — wire it in:
```python
builder.add_node("audio", audio_node)
builder.add_edge("audio", END)
# inside add_conditional_edges map:
"audio": "audio",
```
