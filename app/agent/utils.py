"""
Pure helper utilities for Teacher Agent.
Retained: formatting helpers and payload parsing.
Removed: intent classification, affirmation detection, preference extraction
         (all handled natively by the LLM in the create_react_agent loop).
"""
import json
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage

logger = logging.getLogger(__name__)


def format_stage_label(stage: str) -> str:
    return stage.replace("_", " ").title()


def parse_tool_payload(payload: Any) -> Any:
    if isinstance(payload, (dict, list)):
        return payload
    if isinstance(payload, str):
        txt = payload.strip()
        if not txt:
            return {}
        if txt.startswith("```") and txt.endswith("```"):
            txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()
        try:
            return json.loads(txt)
        except Exception as e:
            logger.warning(f"Failed to parse tool payload: {e} | raw={txt[:200]}")
            return {}
    return {}


def format_chunk_previews(chunks: list[dict], max_items: int = 5) -> str:
    if not chunks:
        return "No chunks available."
    lines = []
    for i, c in enumerate(chunks[:max_items]):
        preview = (c.get("content_preview") or c.get("content") or "").strip()
        if len(preview) > 220:
            preview = preview[:220] + "..."
        lines.append(f"**Chunk {i+1}:** {preview}")
    return "\n\n".join(lines)


def format_question_previews(questions: list[dict], max_items: int = 8) -> str:
    if not questions:
        return "No questions generated."
    lines = []
    for i, q in enumerate(questions[:max_items]):
        q_text = str(q.get("question", "")).strip()
        q_type = q.get("type", "unknown")
        ref = q.get("reference_pages")
        ref_label = f" | *{ref}*" if ref else ""
        body = f"**Q{i+1}:** {q_text}\n*(Type: {q_type}{ref_label})*"
        if q_type == "mcq":
            options = q.get("options") or []
            if options:
                option_lines = [f"- {opt}" for opt in options[:6]]
                body += "\n" + "\n".join(option_lines)
        elif q_type == "fill_blank":
            answers = q.get("answers") or []
            if answers:
                body += f"\n*Answers:* {', '.join(str(a) for a in answers[:4])}"
        lines.append(body)
    return "\n\n".join(lines)


def extract_last_ai_content(result: dict[str, Any]) -> str:
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage) and msg.content:
            return str(msg.content)
    return ""
