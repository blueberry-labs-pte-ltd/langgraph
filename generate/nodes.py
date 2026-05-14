import json
import re

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, AIMessage

from state import GenerateState

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# ── Shared helper ──────────────────────────────────────────────────────────────

def _run_specialist(state: GenerateState, system_prompt: str) -> dict:
    response = llm.invoke([SystemMessage(content=system_prompt)] + state["messages"])
    text = response.content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        try:
            parsed = json.loads(match.group()) if match else {}
        except (json.JSONDecodeError, AttributeError):
            parsed = {}

    status = parsed.get("status", "clarifying")
    msg = parsed.get("message", text)

    return {
        "response": msg,
        "status": status,
        "messages": [AIMessage(content=msg)],
    }


# ── Image Node ─────────────────────────────────────────────────────────────────

IMAGE_PROMPT = """Bạn là chuyên gia xử lý yêu cầu generate hình ảnh.

Đọc toàn bộ hội thoại và xác định:
1. **Subject** (chủ thể chính): con mèo, phong cảnh, logo...
2. **Style** (phong cách, không bắt buộc): realistic, anime, watercolor, minimalist...
3. **Kích thước / ratio** (không bắt buộc): 1:1, 16:9, portrait...

**Quyết định:**
- Nếu CHƯA có subject → hỏi (status: clarifying)
- Nếu đã có subject → xác nhận thành công (status: done), mock kết quả

Phản hồi JSON (không markdown):
{"status": "clarifying"|"done", "message": "<nội dung gửi user>"}

Khi done, message phải nêu rõ: subject, style (nếu có), và "[MOCK] Đã generate thành công ✓"
Khi clarifying, hỏi đúng thứ còn thiếu, ngắn gọn."""


def image_node(state: GenerateState) -> dict:
    return _run_specialist(state, IMAGE_PROMPT)


# ── Docs Node ──────────────────────────────────────────────────────────────────

DOCS_PROMPT = """Bạn là chuyên gia xử lý yêu cầu generate tài liệu.

Đọc toàn bộ hội thoại và xác định:
1. **Loại tài liệu**: report, blog, email, hợp đồng, CV, bài thuyết trình...
2. **Chủ đề / nội dung**: về gì?
3. **Độ dài / định dạng** (không bắt buộc): ngắn/dài, có bảng, có đầu mục...

**Quyết định:**
- Nếu CHƯA có loại tài liệu HOẶC chủ đề → hỏi (status: clarifying)
- Nếu đã có đủ → xác nhận thành công (status: done), mock kết quả

Phản hồi JSON (không markdown):
{"status": "clarifying"|"done", "message": "<nội dung gửi user>"}

Khi done: nêu loại tài liệu, chủ đề, và "[MOCK] Đã tạo tài liệu thành công ✓"
Khi clarifying: hỏi đúng thứ còn thiếu."""


def docs_node(state: GenerateState) -> dict:
    return _run_specialist(state, DOCS_PROMPT)


# ── Video Node ─────────────────────────────────────────────────────────────────

VIDEO_PROMPT = """Bạn là chuyên gia xử lý yêu cầu generate video.

Đọc toàn bộ hội thoại và xác định:
1. **Nội dung / chủ đề**: video về gì?
2. **Loại video**: animation, slideshow, short-form, explainer...
3. **Thời lượng** (không bắt buộc): 15s, 30s, 1 phút...

**Quyết định:**
- Nếu CHƯA có nội dung → hỏi (status: clarifying)
- Nếu đã có đủ → xác nhận thành công (status: done), mock kết quả

Phản hồi JSON (không markdown):
{"status": "clarifying"|"done", "message": "<nội dung gửi user>"}

Khi done: nêu nội dung, loại video, và "[MOCK] Đã generate video thành công ✓"
Khi clarifying: hỏi đúng thứ còn thiếu."""


def video_node(state: GenerateState) -> dict:
    return _run_specialist(state, VIDEO_PROMPT)
