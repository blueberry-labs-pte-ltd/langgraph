import json
import re

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, AIMessage

from state import GenerateState

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

ROUTER_PROMPT = """Bạn là router cho hệ thống generation. Nhiệm vụ: đọc TOÀN BỘ lịch sử hội thoại và xác định domain.

**Domains:**
- `image`: ảnh, hình ảnh, illustration, thumbnail, banner, avatar, photo
- `docs`: tài liệu, văn bản, word, pdf, report, bài viết, blog, email, contract
- `video`: video, clip, animation, reel, short

**Quy tắc quan trọng:**
- Nếu tin nhắn hiện tại chung chung ("generate con mèo", "tạo về chủ đề A") nhưng TRƯỚC ĐÓ đã rõ domain → dùng domain đó
- Nếu user đang trả lời câu hỏi domain từ lượt trước → xác định domain từ câu trả lời
- Chỉ trả về null nếu KHÔNG CÓ BẤT KỲ gợi ý nào về domain trong toàn bộ hội thoại

Trả về JSON (không có markdown):
{"domain": "image"|"docs"|"video"|null, "reason": "<giải thích ngắn>"}"""


def context_router(state: GenerateState) -> dict:
    response = llm.invoke([SystemMessage(content=ROUTER_PROMPT)] + state["messages"])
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

    domain = parsed.get("domain")
    if domain not in ("image", "docs", "video"):
        domain = None

    if domain is None:
        msg = (
            "Bạn muốn generate loại nội dung nào?\n"
            "- 🖼️ **Hình ảnh** (ảnh, illustration, banner...)\n"
            "- 📄 **Tài liệu** (văn bản, report, email...)\n"
            "- 🎬 **Video** (clip, animation, reel...)"
        )
        return {
            "domain": None,
            "response": msg,
            "status": "clarifying",
            "messages": [AIMessage(content=msg)],
        }

    return {"domain": domain}


def route_by_domain(state: GenerateState) -> str:
    domain = state.get("domain")
    if domain in ("image", "docs", "video"):
        return domain
    return "end"  # already responded in context_router
