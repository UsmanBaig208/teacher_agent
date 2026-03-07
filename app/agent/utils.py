"""
Pure helper utilities for Teacher Agent flow.
"""
import json
import logging
import math
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

logger = logging.getLogger(__name__)


def format_stage_label(stage: str) -> str:
    return stage.replace("_", " ").title()


class _AffirmativeDecision(BaseModel):
    affirmative: bool


def _is_affirmative_fallback(text: str) -> bool:
    """Regex heuristic used when the LLM call fails."""
    t = (text or "").strip().lower()
    if re.search(
        r"\byes\b.{0,60}\b(but|however|except|instead|although|though|actually|wait|rather|change|edit|modify|update)\b",
        t,
    ):
        return False
    if re.search(r"\b(yes|approve[d]?|confirm|okay|save)\b", t):
        return True
    if re.search(r"\bok\b", t):
        return True
    if "go ahead" in t:
        return True
    return t in ("y", "y.")


async def is_affirmative(text: str) -> bool:
    """
    Determine whether the teacher's message is a pure affirmation (True) or
    contains a contradictory qualifier / unsatisfied request (False).

    Uses a structured LLM call so nuanced phrasing like "yes but I wanted
    10 mcqs" is correctly classified as False.  Falls back to regex
    heuristics if the LLM call fails.
    """
    from app.services.llm import llm_service  # deferred to avoid circular import

    t = (text or "").strip()
    if not t:
        return False

    prompt = (
        "You are evaluating a teacher's response inside an educational assessment workflow.\n"
        "Decide whether the message is a PURE AFFIRMATION with no outstanding requests (True)"
        " or NOT (False).\n\n"
        "True examples: 'yes', 'ok', 'looks good', 'approve', 'go ahead', 'save it', 'confirmed'\n"
        "False examples: 'yes but make it 10 mcqs', 'ok however change difficulty',"
        " 'yes I wanted short answers', 'no', 'change the type', 'regenerate'\n\n"
        f"Message: {t}"
    )
    try:
        llm = llm_service.get_llm()
        model = llm.with_structured_output(
            _AffirmativeDecision, method="function_calling", include_raw=False
        )
        decision = await model.ainvoke(prompt)
        return bool(decision.affirmative)
    except Exception:
        return _is_affirmative_fallback(t)


def extract_lo_codes(text: str) -> list[str]:
    # Require full 6.5.X.Y.Z format to avoid matching version strings or dates.
    codes = re.findall(r"\b6\.5\.\d+\.\d+\.\d+\b", text or "")
    return list(dict.fromkeys(codes))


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


def latest_human_text(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return str(msg.content or "")
    return ""


class _QuestionPrefsDecision(BaseModel):
    has_preference_signal: bool
    """True if the message requests any change to question types, difficulty, or count."""
    question_types: list[str] | None = None
    """Requested types. Valid: mcq, short_answer, true_false, fill_blank."""
    difficulty_mix: str | None = None
    """Requested difficulty: easy, medium, hard, or mixed."""
    total_questions_requested: int | None = None
    """Raw total count requested (not divided by lo_count)."""


def _extract_prefs_fallback(lowered: str) -> _QuestionPrefsDecision:
    """Regex heuristic fallback when the LLM call fails."""
    type_aliases = {
        "mcq": [r"\bmcqs?\b", r"multiple\s+choice"],
        "short_answer": [r"short[\s_-]*answer"],
        "true_false": [r"true[\s_-]*false", r"\bt\/f\b"],
        "fill_blank": [r"fill[\s-]*in[\s-]*the[\s-]*blanks?", r"fill[\s-]*blanks?"],
    }
    change_directives = r"\b(make|change|use|generate|create|want|need|prefer|instead|only|switch|all|just|give)\b"
    found_types: list[str] = []
    if re.search(change_directives, lowered):
        for q_type, patterns in type_aliases.items():
            if any(re.search(p, lowered) for p in patterns):
                found_types.append(q_type)

    difficulty_mix: str | None = None
    for level in ["easy", "medium", "hard", "mixed"]:
        if re.search(r"\b" + level + r"\b", lowered):
            difficulty_mix = level
            break

    total: int | None = None
    _type_suffix = (
        r"(?:fill[\s-]*in[\s-]*the[\s-]*blanks?(?:\s*questions?)?"
        r"|fill[\s-]*blanks?(?:\s*questions?)?"
        r"|short[\s_-]*answer(?:\s*questions?)?"
        r"|true[\s_-]*false(?:\s*questions?)?"
        r"|mcqs?(?:\s*questions?)?"
        r"|multiple\s*choice(?:\s*questions?)?"
        r"|questions?|qs?)"
    )
    m = re.search(
        r"\b(?:create|generate|make|give|want|need)?\s*(\d+)\s*(?:total\s*)?" + _type_suffix + r"\b",
        lowered,
    )
    if m:
        total = int(m.group(1))

    has_signal = bool(
        found_types
        or difficulty_mix
        or total
        or re.search(r"\b\d+\s*(?:question|questions|qs?|per\s*lo|each\s*lo|mcqs?)\b", lowered)
    )
    return _QuestionPrefsDecision(
        has_preference_signal=has_signal,
        question_types=found_types or None,
        difficulty_mix=difficulty_mix,
        total_questions_requested=total,
    )


async def extract_question_preferences(
    feedback: str,
    current: dict[str, Any] | None,
    lo_count: int | None = None,
) -> dict[str, Any]:
    """
    Extract question preferences from the teacher's message using an LLM.

    The returned dict includes a private ``_has_preference_signal`` (bool) key
    that callers can pop to check whether any change was requested, without
    making a second LLM call.
    """
    from app.services.llm import llm_service  # deferred to avoid circular import

    prefs = dict(current or {})
    t = (feedback or "").strip()
    if not t:
        prefs.setdefault("question_types", ["mcq", "short_answer"])
        prefs.setdefault("difficulty_mix", "mixed")
        prefs.setdefault("questions_per_lo", 2)
        prefs["_has_preference_signal"] = False
        return prefs

    prompt = (
        "You are analyzing a teacher's message inside an educational assessment workflow.\n"
        "The teacher is reviewing draft questions and may be requesting changes to them.\n\n"
        "Extract the following from their message:\n"
        "- has_preference_signal: True if they want ANY change to question type, difficulty, or count.\n"
        "  Set False for pure approvals ('yes', 'ok', 'save it') or unrelated questions.\n"
        "- question_types: list of types requested, or null.\n"
        "  Valid values: mcq, short_answer, true_false, fill_blank\n"
        "  Examples: 'fill in the blanks' → fill_blank | 'MCQs' → mcq | 'true or false' → true_false\n"
        "- difficulty_mix: requested difficulty, or null. Values: easy, medium, hard, mixed\n"
        "- total_questions_requested: the raw total NUMBER they want, or null.\n"
        "  e.g. '5 fill in the blanks' → 5 | 'give me 10 mcqs' → 10\n\n"
        "Examples:\n"
        "  'yes please create 5 fill in the blanks' → signal=true, types=[fill_blank], total=5\n"
        "  'give me 10 mcqs' → signal=true, types=[mcq], total=10\n"
        "  'make them harder' → signal=true, difficulty=hard\n"
        "  'yes, looks good' → signal=false\n"
        "  'can you explain Q2?' → signal=false\n"
        "  'yes but I want short answers' → signal=true, types=[short_answer]\n\n"
        f"Message: {t}"
    )

    decision: _QuestionPrefsDecision
    try:
        llm = llm_service.get_llm()
        model = llm.with_structured_output(
            _QuestionPrefsDecision, method="function_calling", include_raw=False
        )
        decision = await model.ainvoke(prompt)
    except Exception:
        decision = _extract_prefs_fallback(t.lower())

    if decision.question_types:
        prefs["question_types"] = decision.question_types
    if decision.difficulty_mix:
        prefs["difficulty_mix"] = decision.difficulty_mix
    if decision.total_questions_requested:
        if lo_count and lo_count > 0:
            prefs["questions_per_lo"] = max(1, math.ceil(decision.total_questions_requested / lo_count))
        else:
            prefs["questions_per_lo"] = max(1, decision.total_questions_requested)
        prefs["total_questions_requested"] = decision.total_questions_requested

    prefs.setdefault("question_types", ["mcq", "short_answer"])
    prefs.setdefault("difficulty_mix", "mixed")
    prefs.setdefault("questions_per_lo", 2)
    prefs["_has_preference_signal"] = bool(decision.has_preference_signal)
    return prefs


async def has_question_preference_signal(text: str) -> bool:
    """
    Determine whether the teacher's message contains any question preference
    change request.  Delegates to the LLM-backed extract_question_preferences
    so the decision is consistent with actual extraction.
    """
    result = await extract_question_preferences(text, None, lo_count=None)
    return bool(result.pop("_has_preference_signal", False))
