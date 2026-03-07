"""
Teacher Agent — Multi-Agent Orchestrator.

Uses multiple specialized ReAct agents orchestrated by a LangGraph StateGraph.
Each agent has a focused prompt and only its relevant tools.

Architecture:
  User Message → Router Node (intent + session stage) → Agent Node → Response
    ├─ greeting  → Greeting Node  (no tools, tiny prompt)
    ├─ discovery → Discovery Agent (LO search + memory tools)
    ├─ content   → Content Agent   (chunk retrieval tools)
    └─ assessment→ Assessment Agent(generation + save tools)

MongoDB checkpointer on the parent graph persists full state.
"""
import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import create_react_agent

from app.agent.mongo_checkpointer import get_mongo_checkpointer
from app.agent.prompts import (
    ROUTER_PROMPT,
    GREETING_PROMPT,
    DISCOVERY_PROMPT,
    CONTENT_PROMPT,
    ASSESSMENT_PROMPT,
)
from app.agent.tools import DISCOVERY_TOOLS, CONTENT_TOOLS, ASSESSMENT_TOOLS
from app.agent.utils import extract_last_ai_content
from app.services.llm import llm_service

logger = logging.getLogger(__name__)


# ── Orchestrator State ─────────────────────────────────────────────

class OrchestratorState(MessagesState):
    """Extends MessagesState with routing metadata."""
    next_agent: str


# ── Router Node ────────────────────────────────────────────────────

# Keywords that signal a backward jump to discovery regardless of stage
_DISCOVERY_OVERRIDE_KEYWORDS = [
    "search for", "find lo", "find learning", "different topic",
    "other domain", "change topic", "look for lo", "new topic",
    "start over with", "search lo",
]


async def router_node(state: OrchestratorState, config: RunnableConfig) -> dict:
    """Classify intent + check session stage → pick the right agent.

    This is a lightweight node:
    - Tiny LLM call (~10 output tokens) for intent classification
    - MongoDB read for session stage
    - Returns only the routing decision (no messages added)
    """
    from app.db.mongodb import mongodb_service

    llm = llm_service.get_llm()

    # Get the last human message
    last_msg = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            last_msg = msg.content
            break

    if not last_msg:
        return {"next_agent": "greeting"}

    # ── Step 1: Intent classification (tiny LLM call) ──────────
    try:
        classification = await llm.ainvoke([
            SystemMessage(content=ROUTER_PROMPT),
            HumanMessage(content=last_msg),
        ])
        intent = classification.content.strip().lower()
    except Exception as e:
        logger.warning(f"Router classification failed, defaulting to workflow: {e}")
        intent = "workflow"

    if intent == "greeting":
        return {"next_agent": "greeting"}

    # ── Step 2: Get session stage from MongoDB ─────────────────
    configurable = config.get("configurable", {})
    session_id = configurable.get("session_id", "default")
    teacher_id = configurable.get("teacher_id", "default")

    try:
        session = await mongodb_service.get_session(session_id, teacher_id)
        stage = session.get("stage", "new") if session else "new"
    except Exception:
        stage = "new"

    # ── Step 3: Detect backward jumps (stage overrides) ────────
    msg_lower = last_msg.lower()
    if stage not in ("new", "discovery") and any(
        kw in msg_lower for kw in _DISCOVERY_OVERRIDE_KEYWORDS
    ):
        return {"next_agent": "discovery"}

    # ── Step 4: Route based on session stage ───────────────────
    if stage in ("new", "discovery"):
        return {"next_agent": "discovery"}
    elif stage == "los_selected":
        return {"next_agent": "content"}
    elif stage in ("chunks_approved", "questions_generated", "completed"):
        return {"next_agent": "assessment"}
    else:
        return {"next_agent": "discovery"}  # safe fallback


# ── Greeting Node (simple LLM call, no react agent) ───────────────

async def greeting_node(state: OrchestratorState, config: RunnableConfig) -> dict:
    """Handle greetings/farewells with session-context awareness.

    Checks MongoDB for an active session so the response can acknowledge
    ongoing work (e.g., "Good morning! We were working on your gravity
    assessment — ready to continue?").
    """
    from app.db.mongodb import mongodb_service

    llm = llm_service.get_llm()

    # Build dynamic session context
    session_context = "No active session."
    try:
        configurable = config.get("configurable", {})
        session_id = configurable.get("session_id", "default")
        teacher_id = configurable.get("teacher_id", "default")
        session = await mongodb_service.get_session(session_id, teacher_id)

        if session and session.get("stage") not in (None, "new", "completed"):
            stage = session.get("stage", "new")
            los = session.get("selected_los", [])
            parts = [f"Active session at stage: {stage}"]
            if los:
                parts.append(f"Selected LOs: {', '.join(los[:5])}")
            session_context = (
                " | ".join(parts)
                + "\nAcknowledge the active session briefly and offer to continue."
            )
    except Exception:
        pass

    prompt = GREETING_PROMPT.format(session_context=session_context)

    # Only pass the last message — minimal context for a greeting
    last_msg = state["messages"][-1] if state["messages"] else HumanMessage(content="Hello")

    response = await llm.ainvoke([
        SystemMessage(content=prompt),
        last_msg,
    ])

    return {"messages": [response]}


# ── Routing Edge ──────────────────────────────────────────────────

def route_edge(state: OrchestratorState) -> str:
    """Read the routing decision set by router_node."""
    return state.get("next_agent", "discovery")


# ── Graph Builder ─────────────────────────────────────────────────

def build_orchestrator_graph():
    """Build the multi-agent orchestrator graph.

    Creates 3 specialized ReAct agents (discovery, content, assessment)
    plus a lightweight greeting node, all coordinated by a router.
    """
    llm = llm_service.get_llm()
    checkpointer = get_mongo_checkpointer()

    # ── Create specialized ReAct agents (no checkpointer — parent owns it)
    discovery_agent = create_react_agent(
        model=llm,
        tools=DISCOVERY_TOOLS,
        prompt=SystemMessage(content=DISCOVERY_PROMPT),
    )
    content_agent = create_react_agent(
        model=llm,
        tools=CONTENT_TOOLS,
        prompt=SystemMessage(content=CONTENT_PROMPT),
    )
    assessment_agent = create_react_agent(
        model=llm,
        tools=ASSESSMENT_TOOLS,
        prompt=SystemMessage(content=ASSESSMENT_PROMPT),
    )

    # ── Build orchestrator StateGraph
    builder = StateGraph(OrchestratorState)

    # Nodes
    builder.add_node("router", router_node)
    builder.add_node("greeting", greeting_node)
    builder.add_node("discovery", discovery_agent)
    builder.add_node("content", content_agent)
    builder.add_node("assessment", assessment_agent)

    # Edges
    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", route_edge, {
        "greeting": "greeting",
        "discovery": "discovery",
        "content": "content",
        "assessment": "assessment",
    })
    builder.add_edge("greeting", END)
    builder.add_edge("discovery", END)
    builder.add_edge("content", END)
    builder.add_edge("assessment", END)

    return builder.compile(checkpointer=checkpointer)


# ── Public API (same interface as before) ─────────────────────────

class TeacherAgentGraph:
    """Orchestrator wrapper.

    Exposes the same public API used by the FastAPI routes:
        chat(message, session_id, teacher_id) -> str
        stream_chat(message, session_id, teacher_id) -> AsyncGenerator
        get_history(session_id) -> list[dict]
    """

    def __init__(self):
        self._graph = build_orchestrator_graph()

    @property
    def graph(self):
        return self._graph

    async def chat(self, message: str, session_id: str, teacher_id: str) -> str:
        """Send a message and get a complete response."""
        config = self._make_config(session_id, teacher_id)
        try:
            result = await self._graph.ainvoke(
                {"messages": [HumanMessage(content=message)]},
                config=config,
            )
            content = extract_last_ai_content(result)
            return content or "I couldn't generate a response. Please try again."
        except Exception as e:
            logger.error(f"Agent error: {e}", exc_info=True)
            raise

    async def stream_chat(self, message: str, session_id: str, teacher_id: str):
        """Yield streaming chunks (content, then optional interrupt)."""
        config = self._make_config(session_id, teacher_id)
        try:
            result = await self._graph.ainvoke(
                {"messages": [HumanMessage(content=message)]},
                config=config,
            )
            content = extract_last_ai_content(result)
            if content:
                yield {"type": "content", "content": content}
        except Exception as e:
            logger.error(f"Stream error: {e}", exc_info=True)
            yield {"type": "error", "content": str(e)}

    def get_history(self, session_id: str) -> list[dict]:
        """Return conversation history from the checkpointer."""
        try:
            config = {"configurable": {"thread_id": session_id}}
            state = self._graph.get_state(config)
            if not state or not state.values:
                return []

            history: list[dict] = []
            for msg in state.values.get("messages", []):
                if isinstance(msg, HumanMessage):
                    history.append({"role": "user", "content": msg.content})
                elif isinstance(msg, AIMessage):
                    if msg.content:
                        history.append({"role": "assistant", "content": msg.content})
            return history
        except Exception as e:
            logger.error(f"Error getting history: {e}")
            return []

    @staticmethod
    def _make_config(session_id: str, teacher_id: str) -> dict[str, Any]:
        return {
            "configurable": {
                "thread_id": session_id,
                "session_id": session_id,
                "teacher_id": teacher_id,
            }
        }


teacher_agent = TeacherAgentGraph()
