"""
State and structured outputs for Teacher Agent graph.
"""
from typing import Any, Literal

from langgraph.graph import MessagesState
from pydantic import BaseModel


class IntentDecision(BaseModel):
    intent: Literal["workflow_progression", "general_question", "greeting", "farewell"]


class QuestionGenPlan(BaseModel):
    question_types: list[str]
    questions_per_lo: int
    difficulty_mix: str
    reasoning: str


class AgentState(MessagesState, total=False):
    stage: str  # discovery | retrieval | generation | review | save | completed
    review_target: str | None  # chunks | questions
    selected_los: list[str]
    retrieved_chunks: list[dict]
    approved_chunks: list[dict]
    draft_questions: list[dict]
    rejection_reason: str | None
    question_preferences: dict[str, Any]
    question_pref_prompted: bool
    router_intent: str
