"""
Teacher Agent Graph.
State-machine-first LangGraph flow with strict HITL checkpoints.
"""
from datetime import datetime
import json
import logging
import re
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from app.agent.mongo_checkpointer import get_mongo_checkpointer
from app.agent.tools import ALL_TOOLS
from app.services.llm import llm_service

logger = logging.getLogger(__name__)


DISCOVERY_PROMPT = """You are a professional assessment co-pilot for teachers.
Goal in this stage: discover suitable learning outcomes.
Behavior:
- Be warm, concise, and professional.
- IF the topic is extremely broad (e.g., ONLY "science" or "math"), ask to narrow it down.
- IF the topic is specific (e.g., "chemical reactions", "ecosystems"), IMMEDIATELY use LO discovery tools. Do not ask for grade levels or more clarification.
- Present clear options with LO codes and short descriptions.
- CRITICAL: When presenting options, ask the teacher to reply with exact LO code(s)
  (example: 6.5.2.1.1) to proceed."""

AGENT_PERSONA_PROMPT = """You are an expert Educational Assessment Co-Pilot for teachers.

CURRENT WORKFLOW STATE
- Current Stage: {stage}
- Selected Learning Outcomes: {lo_count}
- Approved Content Chunks: {chunk_count}

CONVERSATIONAL RULES
1) Be warm, professional, collaborative, and natural.
2) Handle greetings and farewells gracefully.
3) If asked a side/general question, answer clearly and briefly.
4) After answering, use a natural bridge back to the current workflow checkpoint.
5) Guide the teacher; never auto-advance the workflow without explicit teacher input.

STRICT CONSTRAINTS
- Avoid robotic phrasing and repeated templates.
- Do not use: "When you're ready, we can continue from the X stage."
- Do not use generic chatbot clichés."""


class IntentDecision(BaseModel):
    intent: Literal["workflow_progression", "general_question", "greeting", "farewell"]


class TeacherAgentGraph:
    class AgentState(MessagesState, total=False):
        stage: str  # discovery | retrieval | generation | review | save | completed
        review_target: str | None  # chunks | questions
        selected_los: list[str]
        retrieved_chunks: list[dict]
        approved_chunks: list[dict]
        draft_questions: list[dict]
        rejection_reason: str | None
        question_preferences: dict[str, Any]
        router_intent: str

    STAGE_DISCOVERY = "discovery"
    STAGE_RETRIEVAL = "retrieval"
    STAGE_GENERATION = "generation"
    STAGE_REVIEW = "review"
    STAGE_SAVE = "save"
    STAGE_COMPLETED = "completed"

    LO_TOOL_NAMES = [
        "search_los_by_domain",
        "search_los_by_subdomain",
        "search_los_by_code",
        "search_los_semantic",
        "get_full_curriculum",
    ]
    
    def __init__(self):
        self._graph = None
        self._checkpointer = get_mongo_checkpointer()
        self._tool_map = {tool.name: tool for tool in ALL_TOOLS}
        llm = llm_service.get_llm()
        self._lo_model = llm.bind_tools([self._tool_map[n] for n in self.LO_TOOL_NAMES])
        self._qa_model = llm
        # Use function_calling+strict to avoid serializer warnings from raw-parsed wrappers.
        self._intent_model = llm.with_structured_output(
            IntentDecision,
            method="function_calling",
            include_raw=False,
            strict=True,
        )

    @staticmethod
    def _format_stage_label(stage: str) -> str:
        return stage.replace("_", " ").title()

    def _build_persona_prompt(self, state: AgentState, checkpoint: str | None = None) -> str:
        stage = state.get("stage", self.STAGE_DISCOVERY)
        lo_count = len(state.get("selected_los", []))
        chunk_count = len(state.get("approved_chunks", []))
        prompt = AGENT_PERSONA_PROMPT.format(
            stage=self._format_stage_label(stage),
            lo_count=lo_count,
            chunk_count=chunk_count,
        )

        if checkpoint:
            checkpoint_actions = {
                "lo_codes": "ask for LO codes (e.g., 6.5.2.1.1).",
                "chunks": "ask whether chunks are approved or rejected with a reason.",
                "questions": "ask whether draft questions are approved or what edits are needed.",
                "save": "ask whether to save now (yes/no, optional title).",
            }
            action = checkpoint_actions.get(checkpoint, "ask for the next required input.")
            prompt += (
                "\n\nCHECKPOINT HANDOFF\n"
                f"You are responding during checkpoint '{checkpoint}'. "
                f"After answering, naturally {action}"
            )
        return prompt

    @staticmethod
    def _is_affirmative(text: str) -> bool:
        t = (text or "").strip().lower()
        return any(x in t for x in ["yes", "y", "approve", "approved", "confirm", "ok", "okay", "go ahead", "save"])

    @staticmethod
    def _extract_lo_codes(text: str) -> list[str]:
        codes = re.findall(r"\b(?:6\.5\.)?\d+\.\d+\.\d+\b", text or "")
        normalized = [c if c.startswith("6.5.") else f"6.5.{c}" for c in codes]
        return list(dict.fromkeys(normalized))

    @staticmethod
    def _parse_tool_payload(payload: Any) -> Any:
        if isinstance(payload, (dict, list)):
            return payload
        if isinstance(payload, str):
            txt = payload.strip()
            if not txt:
                return {}
            try:
                return json.loads(txt)
            except Exception:
                return {}
        return {}

    def _extract_interrupt_message(self, config: dict[str, Any]) -> str | None:
        """Extract pending interrupt payload from LangGraph snapshot state."""
        try:
            state = self.graph.get_state(config)
            if not state:
                return None

            tasks = getattr(state, "tasks", None) or []
            for task in tasks:
                interrupts = getattr(task, "interrupts", None) or []
                if not interrupts:
                    continue
                value = interrupts[0].value
                if isinstance(value, dict):
                    return value.get("message") or str(value)
                return str(value)
            return None
        except Exception as e:
            logger.error(f"Failed to extract interrupt: {e}")
            return None

    def _fallback_interrupt_message(self, config: dict[str, Any]) -> str | None:
        """
        Failsafe interrupt message if structured extraction misses transient pause state.
        """
        try:
            state = self.graph.get_state(config)
            next_nodes = list(getattr(state, "next", None) or [])
            next_labels = {str(n) for n in next_nodes}
            if "chunk_approval" in next_labels:
                return "Approve retrieved chunks? Reply yes/no and include reason if no."
            if "question_approval" in next_labels:
                return "Approve questions? Reply yes/no. If no, share edits."
            if "save_assessment" in next_labels:
                return "Save assessment now? Reply yes/no. (Optional: 'yes title: My Quiz')"
            return None
        except Exception:
            return None

    @staticmethod
    def _extract_last_ai_content(result: dict[str, Any]) -> str:
        for msg in reversed(result.get("messages", [])):
            if isinstance(msg, AIMessage) and msg.content:
                return str(msg.content)
        return ""

    @staticmethod
    def _format_chunk_previews(chunks: list[dict], max_items: int = 5) -> str:
        if not chunks:
            return "No chunks available."
        lines = []
        for i, c in enumerate(chunks[:max_items]):
            preview = (c.get("content_preview") or c.get("content") or "").strip()
            if len(preview) > 220:
                preview = preview[:220] + "..."
            lines.append(f"**Chunk {i+1}:** {preview}")
        return "\n\n".join(lines)

    @staticmethod
    def _format_question_previews(questions: list[dict], max_items: int = 8) -> str:
        if not questions:
            return "No questions generated."
        lines = []
        for i, q in enumerate(questions[:max_items]):
            q_text = str(q.get("question", "")).strip()
            q_type = q.get("type", "unknown")
            lines.append(f"**Q{i+1}:** {q_text}\n*(Type: {q_type})*")
        return "\n\n".join(lines)

    def _has_pending_interrupt(self, config: dict[str, Any]) -> bool:
        try:
            state = self.graph.get_state(config)
            if not state:
                return False

            tasks = getattr(state, "tasks", None) or []
            if any(getattr(task, "interrupts", None) for task in tasks):
                return True

            # Fallback for versions where suspension is reflected in `next`.
            return bool(getattr(state, "next", None))
        except Exception:
            return False

    @staticmethod
    def _latest_human_text(messages: list[Any]) -> str:
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                return str(msg.content or "")
        return ""

    @staticmethod
    def _extract_question_preferences(feedback: str, current: dict[str, Any] | None) -> dict[str, Any]:
        prefs = dict(current or {})
        lowered = (feedback or "").lower()
        found_types = [q for q in ["mcq", "short_answer", "true_false", "fill_blank"] if q in lowered]
        if found_types:
            prefs["question_types"] = found_types
        for level in ["easy", "medium", "hard", "mixed"]:
            if level in lowered:
                prefs["difficulty_mix"] = level
                break
        m = re.search(r"(\d+)\s*(?:per\s*lo|each\s*lo|question[s]?\s*per)", lowered)
        if m:
            prefs["questions_per_lo"] = int(m.group(1))
        prefs.setdefault("question_types", ["mcq", "short_answer"])
        prefs.setdefault("difficulty_mix", "mixed")
        prefs.setdefault("questions_per_lo", 2)
        return prefs

    async def _classify_intent(
        self,
        text: str,
        stage: str,
    ) -> Literal["workflow_progression", "general_question", "greeting", "farewell"]:
        if not (text or "").strip():
            return "workflow_progression"
        prompt = (
            "Classify the teacher's latest message intent for a staged assessment workflow.\n"
            "Allowed labels: workflow_progression, general_question, greeting, farewell.\n"
            "Definitions:\n"
            "- greeting: hello/hi/start-chat social opener\n"
            "- farewell: bye/thanks/close-chat social closer\n"
            "- general_question: explanatory or side question not approving/rejecting current checkpoint\n"
            "- workflow_progression: message that advances current step (selection/approval/rejection/preferences/save)\n"
            f"Current stage: {stage}\n"
            f"Message: {text}"
        )
        try:
            decision = await self._intent_model.ainvoke(prompt)
            return decision.intent
        except Exception:
            return "workflow_progression"

    async def _bootstrap(self, state: AgentState) -> dict:
        return {
            "stage": state.get("stage", self.STAGE_DISCOVERY),
            "review_target": state.get("review_target"),
            "selected_los": state.get("selected_los", []),
            "approved_chunks": state.get("approved_chunks", []),
            "draft_questions": state.get("draft_questions", []),
            "rejection_reason": state.get("rejection_reason"),
            "question_preferences": state.get("question_preferences", {}),
        }

    async def _router(self, state: AgentState) -> dict:
        text = self._latest_human_text(state.get("messages", []))
        stage = state.get("stage", self.STAGE_DISCOVERY)
        intent = await self._classify_intent(text, stage)
        if intent in {"general_question", "greeting", "farewell"}:
            return {"router_intent": "conversational"}
        return {"router_intent": "workflow"}

    def _route_from_router(self, state: AgentState) -> str:
        return "conversational" if state.get("router_intent") == "conversational" else "stage_gate"

    async def _conversational(self, state: AgentState) -> dict:
        messages = [SystemMessage(content=self._build_persona_prompt(state)), *state.get("messages", [])]
        answer = await self._qa_model.ainvoke(messages)
        return {"messages": [answer]}

    async def _checkpoint_non_workflow_response(
        self,
        feedback: str,
        stage: str,
        checkpoint: str | None = None,
        review_target: str | None = None,
    ) -> dict:
        answer = await self._qa_model.ainvoke(
            [
                SystemMessage(
                    content=self._build_persona_prompt(
                        {
                            "stage": stage,
                            "selected_los": [],
                            "approved_chunks": [],
                        },
                        checkpoint=checkpoint,
                    )
                ),
                HumanMessage(content=feedback),
            ]
        )
        return {
            "stage": stage,
            "review_target": review_target,
            "messages": [answer],
        }

    def _route_from_stage_gate(self, state: AgentState) -> str:
        stage = state.get("stage", self.STAGE_DISCOVERY)
        if stage == self.STAGE_DISCOVERY:
            text = self._latest_human_text(state.get("messages", []))
            if self._extract_lo_codes(text):
                return "lo_approval"
            return "lo_discovery_agent"
        if stage == self.STAGE_RETRIEVAL:
            if state.get("rejection_reason"):
                return "refine_chunks"
            return "chunk_retrieval"
        if stage == self.STAGE_GENERATION:
            return "question_gen"
        if stage == self.STAGE_REVIEW:
            target = state.get("review_target")
            return "question_approval" if target == "questions" else "chunk_approval"
        if stage == self.STAGE_SAVE:
            return "save_assessment"
        return END

    async def _lo_discovery_agent(self, state: AgentState) -> dict:
        messages = [SystemMessage(content=DISCOVERY_PROMPT), *state.get("messages", [])]
        response = await self._lo_model.ainvoke(messages)
        return {"messages": [response]}

    def _route_from_lo_agent(self, state: AgentState) -> str:
        last = state.get("messages", [])[-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "lo_discovery_tools"
        # Keep discovery conversational; wait for teacher's next turn.
        return END

    def _route_after_lo_approval(self, state: AgentState) -> str:
        if state.get("stage") == self.STAGE_RETRIEVAL and state.get("selected_los"):
            return "chunk_retrieval"
        return "lo_discovery_agent"

    async def _lo_approval(self, state: AgentState, config: RunnableConfig | None = None) -> dict:
        # Codes are expected in the latest teacher message; stage_gate routes here only when present.
        text = self._latest_human_text(state.get("messages", []))
        codes = self._extract_lo_codes(text)
        if not codes:
            return {
                "stage": self.STAGE_DISCOVERY,
                "messages": [AIMessage(content="Please share LO code(s) like 6.5.2.1.1 to proceed.")],
            }

        await self._tool_map["save_selected_los"].ainvoke({"lo_codes": codes}, config=config)
        return {
            "stage": self.STAGE_RETRIEVAL,
            "selected_los": codes,
            "rejection_reason": None,
            "messages": [AIMessage(content=f"Saved {len(codes)} LO(s). Retrieving aligned content now.")],
        }

    async def _chunk_retrieval(self, state: AgentState) -> dict:
        selected = state.get("selected_los", [])
        if not selected:
            return {
                "stage": self.STAGE_DISCOVERY,
                "messages": [AIMessage(content="No selected LOs found. Let's start with discovery.")],
            }

        if len(selected) == 1:
            result = await self._tool_map["retrieve_chunks_for_lo"].ainvoke(
                {"lo_code": selected[0], "max_chunks": 5}
            )
            result = self._parse_tool_payload(result)
            chunks = result.get("chunks", []) if isinstance(result, dict) else []
        else:
            result = await self._tool_map["retrieve_chunks_for_multiple_los"].ainvoke(
                {"lo_codes": selected, "max_per_lo": 3, "max_total": 15}
            )
            result = self._parse_tool_payload(result)
            chunks = []
            if isinstance(result, dict):
                for item in result.get("results", []):
                    if isinstance(item, dict):
                        chunks.extend([c for c in item.get("chunks", []) if isinstance(c, dict)])

        chunk_previews = self._format_chunk_previews(chunks)
        lo_str = ", ".join(selected)
        return {
            "stage": self.STAGE_REVIEW,
            "review_target": "chunks",
            "retrieved_chunks": chunks,
            "messages": [
                AIMessage(
                    content=(
                        f"**Acknowledged LO selection: {lo_str}**\n\n"
                        f"Retrieved {len(chunks)} textbook chunk(s) to serve as source material for generating the assessment:\n\n{chunk_previews}"
                    )
                )
            ],
        }

    async def _chunk_approval(self, state: AgentState, config: RunnableConfig | None = None) -> dict:
        feedback = str(interrupt({
            "checkpoint": "chunk_approval",
            "message": "Approve retrieved chunks? Reply yes/no and include reason if no.",
        }))

        intent = await self._classify_intent(feedback, self.STAGE_REVIEW)
        if intent != "workflow_progression":
            return await self._checkpoint_non_workflow_response(
                feedback=feedback,
                stage=self.STAGE_REVIEW,
                checkpoint="chunks",
                review_target="chunks",
            )

        if self._is_affirmative(feedback):
            retrieved = state.get("retrieved_chunks", [])
            approved = [
                {
                    "id": c.get("chunk_id"),
                    "content": c.get("content"),
                    "chunk_id": c.get("chunk_id"),
                    "page_start": c.get("page_start"),
                    "page_end": c.get("page_end"),
                }
                for c in retrieved
                if c.get("chunk_id") and c.get("content")
            ]
            await self._tool_map["save_approved_chunks"].ainvoke({"chunks": approved}, config=config)
            return {
                "stage": self.STAGE_GENERATION,
                "review_target": None,
                "approved_chunks": approved,
                "rejection_reason": None,
                "messages": [AIMessage(content=f"Approved {len(approved)} chunk(s). Moving to question generation.")],
            }

        return {
            "stage": self.STAGE_RETRIEVAL,
            "review_target": None,
            "rejection_reason": feedback,
            "messages": [AIMessage(content="Got it. I will refine chunk retrieval using your feedback.")],
        }

    def _route_after_chunk_approval(self, state: AgentState) -> str:
        if state.get("stage") == self.STAGE_GENERATION:
            return "question_gen"
        if state.get("stage") == self.STAGE_RETRIEVAL and state.get("rejection_reason"):
            return "refine_chunks"
        return "chunk_approval"

    async def _refine_chunks(self, state: AgentState) -> dict:
        selected = state.get("selected_los", [])
        reason = state.get("rejection_reason")
        if not selected or not reason:
            return {"stage": self.STAGE_RETRIEVAL}

        excluded = [c.get("chunk_id") for c in state.get("retrieved_chunks", []) if c.get("chunk_id")]
        result = await self._tool_map["refine_chunk_search"].ainvoke(
            {
                "lo_codes": selected,
                "rejection_reason": reason,
                "excluded_chunk_ids": excluded,
                "max_chunks": 5,
            }
        )
        result = self._parse_tool_payload(result)
        chunks: list[dict] = []
        if isinstance(result, dict):
            for item in result.get("results", []):
                if isinstance(item, dict):
                    chunks.extend([c for c in item.get("chunks", []) if isinstance(c, dict)])

        dedup = {}
        for c in chunks:
            cid = c.get("chunk_id")
            if cid:
                dedup[cid] = c
        retrieved = list(dedup.values())

        chunk_previews = self._format_chunk_previews(retrieved)
        return {
            "stage": self.STAGE_REVIEW,
            "review_target": "chunks",
            "rejection_reason": None,
            "retrieved_chunks": retrieved,
            "messages": [
                AIMessage(
                    content=f"Refined search found {len(retrieved)} new chunk(s):\n\n{chunk_previews}"
                )
            ],
        }

    async def _question_gen(self, state: AgentState) -> dict:
        selected = state.get("selected_los", [])
        approved = state.get("approved_chunks", [])
        if not selected or not approved:
            return {
                "stage": self.STAGE_RETRIEVAL,
                "messages": [AIMessage(content="I need approved chunks before generating questions.")],
            }

        prefs = state.get("question_preferences", {})
        question_types = prefs.get("question_types", ["mcq", "short_answer"])
        questions_per_lo = int(prefs.get("questions_per_lo", 2))
        difficulty_mix = prefs.get("difficulty_mix", "mixed")
        chunk_texts = [c.get("content", "") for c in approved if c.get("content")]

        result = await self._tool_map["generate_questions"].ainvoke(
            {
                "learning_outcomes": selected,
                "chunks": chunk_texts,
                "question_types": question_types,
                "questions_per_lo": questions_per_lo,
                "difficulty_mix": difficulty_mix,
            }
        )
        result = self._parse_tool_payload(result)
        if not isinstance(result, dict) or not result.get("success"):
            return {
                "stage": self.STAGE_GENERATION,
                "messages": [AIMessage(content="Question generation failed. Share preferences and I will retry.")],
            }

        questions = result.get("questions", [])
        q_previews = self._format_question_previews(questions)
        return {
            "stage": self.STAGE_REVIEW,
            "review_target": "questions",
            "draft_questions": questions,
            "messages": [
                AIMessage(
                    content=f"Generated {len(questions)} draft question(s):\n\n{q_previews}"
                )
            ],
        }

    async def _question_approval(self, state: AgentState) -> dict:
        feedback = str(interrupt({
            "checkpoint": "question_approval",
            "message": "Approve questions? Reply yes/no. If no, share edits (types/difficulty/questions per LO).",
        }))

        intent = await self._classify_intent(feedback, self.STAGE_REVIEW)
        if intent != "workflow_progression":
            return await self._checkpoint_non_workflow_response(
                feedback=feedback,
                stage=self.STAGE_REVIEW,
                checkpoint="questions",
                review_target="questions",
            )

        if self._is_affirmative(feedback):
            return {
                "stage": self.STAGE_SAVE,
                "review_target": None,
                "messages": [AIMessage(content="Questions approved. Final save confirmation next.")],
            }

        prefs = self._extract_question_preferences(feedback, state.get("question_preferences"))
        return {
            "stage": self.STAGE_GENERATION,
            "review_target": None,
            "question_preferences": prefs,
            "messages": [AIMessage(content="Got your edits. Regenerating questions with updated preferences.")],
        }

    def _route_after_question_approval(self, state: AgentState) -> str:
        if state.get("stage") == self.STAGE_SAVE:
            return "save_assessment"
        if state.get("stage") == self.STAGE_GENERATION:
            return "question_gen"
        return "question_approval"

    async def _save_assessment(self, state: AgentState, config: RunnableConfig | None = None) -> dict:
        feedback = str(interrupt({
            "checkpoint": "save_approval",
            "message": "Save assessment now? Reply yes/no. Optional: yes title: Grade 8 Matter Quiz",
        }))

        intent = await self._classify_intent(feedback, self.STAGE_SAVE)
        if intent != "workflow_progression":
            return await self._checkpoint_non_workflow_response(
                feedback=feedback,
                stage=self.STAGE_SAVE,
                checkpoint="save",
                review_target=None,
            )

        if not self._is_affirmative(feedback):
            return {
                "stage": self.STAGE_REVIEW,
                "review_target": "questions",
                "messages": [AIMessage(content="No save performed. You can review/edit questions again.")],
            }

        questions = state.get("draft_questions", [])
        if not questions:
            return {
                "stage": self.STAGE_GENERATION,
                "messages": [AIMessage(content="No draft questions found. Generating again.")],
            }

        m = re.search(r"title\s*:\s*(.+)$", feedback, flags=re.IGNORECASE)
        title = m.group(1).strip() if m else f"Assessment {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}"
        result = await self._tool_map["save_final_assessment"].ainvoke(
            {"title": title, "questions": questions},
            config=config,
        )
        result = self._parse_tool_payload(result)
        if not isinstance(result, dict) or not result.get("success"):
            return {
                "stage": self.STAGE_SAVE,
                "messages": [AIMessage(content="Save failed. Please try again.")],
            }

        return {
            "stage": self.STAGE_COMPLETED,
            "messages": [AIMessage(content=f"Saved assessment '{title}' (ID: {result.get('assessment_id')}).")],
        }

    def _route_after_save_assessment(self, state: AgentState) -> str:
        if state.get("stage") == self.STAGE_COMPLETED:
            return END
        if state.get("stage") == self.STAGE_GENERATION:
            return "question_gen"
        if state.get("stage") == self.STAGE_REVIEW and state.get("review_target") == "questions":
            return "question_approval"
        return "save_assessment"
    
    def _build_graph(self):
        builder = StateGraph(self.AgentState)

        builder.add_node("bootstrap", self._bootstrap)
        builder.add_node("router", self._router)
        builder.add_node("conversational", self._conversational)
        builder.add_node("stage_gate", lambda state: state)

        builder.add_node("lo_discovery_agent", self._lo_discovery_agent)
        builder.add_node("lo_discovery_tools", ToolNode([self._tool_map[n] for n in self.LO_TOOL_NAMES]))
        builder.add_node("lo_approval", self._lo_approval)

        builder.add_node("chunk_retrieval", self._chunk_retrieval)
        builder.add_node("chunk_approval", self._chunk_approval)
        builder.add_node("refine_chunks", self._refine_chunks)

        builder.add_node("question_gen", self._question_gen)
        builder.add_node("question_approval", self._question_approval)

        builder.add_node("save_assessment", self._save_assessment)

        builder.add_edge(START, "bootstrap")
        builder.add_edge("bootstrap", "router")
        builder.add_conditional_edges("router", self._route_from_router, {"conversational": "conversational", "stage_gate": "stage_gate"})
        builder.add_edge("conversational", END)

        builder.add_conditional_edges(
            "stage_gate",
            self._route_from_stage_gate,
            {
                "lo_discovery_agent": "lo_discovery_agent",
                "lo_approval": "lo_approval",
                "chunk_retrieval": "chunk_retrieval",
                "refine_chunks": "refine_chunks",
                "question_gen": "question_gen",
                "chunk_approval": "chunk_approval",
                "question_approval": "question_approval",
                "save_assessment": "save_assessment",
                END: END,
            },
        )

        builder.add_conditional_edges(
            "lo_discovery_agent",
            self._route_from_lo_agent,
            {"lo_discovery_tools": "lo_discovery_tools", END: END},
        )
        builder.add_edge("lo_discovery_tools", "lo_discovery_agent")
        builder.add_conditional_edges(
            "lo_approval",
            self._route_after_lo_approval,
            {"chunk_retrieval": "chunk_retrieval", "lo_approval": "lo_approval"},
        )

        builder.add_edge("chunk_retrieval", "chunk_approval")
        builder.add_edge("refine_chunks", "chunk_approval")
        builder.add_conditional_edges(
            "chunk_approval",
            self._route_after_chunk_approval,
            {
                "question_gen": "question_gen",
                "refine_chunks": "refine_chunks",
                "chunk_approval": "chunk_approval",
            },
        )

        builder.add_edge("question_gen", "question_approval")
        builder.add_conditional_edges(
            "question_approval",
            self._route_after_question_approval,
            {
                "save_assessment": "save_assessment",
                "question_gen": "question_gen",
                "question_approval": "question_approval",
            },
        )

        builder.add_conditional_edges(
            "save_assessment",
            self._route_after_save_assessment,
            {
                END: END,
                "question_gen": "question_gen",
                "question_approval": "question_approval",
                "save_assessment": "save_assessment",
            },
        )

        return builder.compile(checkpointer=self._checkpointer)
    
    @property
    def graph(self):
        if self._graph is None:
            self._graph = self._build_graph()
        return self._graph
    
    async def chat(self, message: str, session_id: str, teacher_id: str) -> str:
        config = {"configurable": {"thread_id": session_id, "session_id": session_id, "teacher_id": teacher_id}}
        inputs = {"messages": [HumanMessage(content=message)]}
        try:
            if self._has_pending_interrupt(config):
                result = await self.graph.ainvoke(Command(resume=message), config=config)
            else:
                result = await self.graph.ainvoke(inputs, config=config)
            
            interrupt_message = self._extract_interrupt_message(config)
            if not interrupt_message:
                interrupt_message = self._fallback_interrupt_message(config)
            last_msg = self._extract_last_ai_content(result)
            if interrupt_message:
                if last_msg:
                    return f"{last_msg}\n\n**Action Required:** {interrupt_message}"
                return interrupt_message
            return last_msg or "I couldn't generate a response. Please try again."
        except Exception as e:
            logger.error(f"Agent error: {e}", exc_info=True)
            raise
    
    async def stream_chat(self, message: str, session_id: str, teacher_id: str):
        config = {"configurable": {"thread_id": session_id, "session_id": session_id, "teacher_id": teacher_id}}
        inputs = {"messages": [HumanMessage(content=message)]}
        try:
            if self._has_pending_interrupt(config):
                result = await self.graph.ainvoke(Command(resume=message), config=config)
            else:
                result = await self.graph.ainvoke(inputs, config=config)

            interrupt_message = self._extract_interrupt_message(config)
            if not interrupt_message:
                interrupt_message = self._fallback_interrupt_message(config)
            last_msg = self._extract_last_ai_content(result)
            if last_msg:
                yield {"type": "content", "content": last_msg}
            if interrupt_message:
                yield {"type": "interrupt", "content": interrupt_message}
                return
            if last_msg:
                return
        except Exception as e:
            logger.error(f"Stream error: {e}", exc_info=True)
            yield {"type": "error", "content": str(e)}
    
    def get_history(self, session_id: str) -> list[dict]:
        try:
            config = {"configurable": {"thread_id": session_id}}
            state = self.graph.get_state(config)
            if not state or not state.values:
                return []
            
            history = []
            for msg in state.values.get("messages", []):
                if isinstance(msg, HumanMessage):
                    history.append({"role": "user", "content": msg.content})
                elif isinstance(msg, AIMessage):
                    history.append({"role": "assistant", "content": msg.content})
            return history
        except Exception as e:
            logger.error(f"Error getting history: {e}")
            return []


teacher_agent = TeacherAgentGraph()
