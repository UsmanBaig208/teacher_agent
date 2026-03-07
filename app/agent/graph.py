"""
Teacher Agent Graph.
State-machine-first LangGraph flow with strict HITL checkpoints.
"""
from datetime import datetime, timezone
import json
import logging
import re
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from app.agent.mongo_checkpointer import get_mongo_checkpointer
from app.agent.prompts import (
    AGENT_PERSONA_PROMPT,
    CHUNK_RETRIEVAL_PROMPT,
    DISCOVERY_PROMPT,
    QUESTION_GEN_PROMPT,
)
from app.agent.state import AgentState, IntentDecision, QuestionGenPlan
from app.agent.tools import ALL_TOOLS
from app.agent.utils import (
    extract_last_ai_content,
    extract_lo_codes,
    extract_question_preferences,
    format_chunk_previews,
    format_question_previews,
    format_stage_label,
    has_question_preference_signal,
    is_affirmative,
    latest_human_text,
    parse_tool_payload,
)
from app.services.llm import llm_service

logger = logging.getLogger(__name__)


class TeacherAgentGraph:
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

    CHUNK_TOOL_NAMES = [
        "retrieve_chunks_for_lo",
        "retrieve_chunks_for_multiple_los",
        "refine_chunk_search",
    ]

    QGEN_TOOL_NAMES = [
        "generate_questions",
    ]
    
    def __init__(self):
        self._graph = None
        self._checkpointer = get_mongo_checkpointer()
        self._tool_map = {tool.name: tool for tool in ALL_TOOLS}
        llm = llm_service.get_llm()
        self._lo_model = llm.bind_tools([self._tool_map[n] for n in self.LO_TOOL_NAMES])
        self._chunk_model = llm.bind_tools([self._tool_map[n] for n in self.CHUNK_TOOL_NAMES])
        self._qa_model = llm
        # Use function_calling+strict to avoid serializer warnings from raw-parsed wrappers.
        self._intent_model = llm.with_structured_output(
            IntentDecision,
            method="function_calling",
            include_raw=False,
            strict=True,
        )
        self._qgen_planner = llm.with_structured_output(
            QuestionGenPlan,
            method="function_calling",
            include_raw=False,
            strict=True,
        )

    def _build_persona_prompt(self, state: AgentState, checkpoint: str | None = None) -> str:
        stage = state.get("stage", self.STAGE_DISCOVERY)
        lo_count = len(state.get("selected_los", []))
        chunk_count = len(state.get("approved_chunks", []))
        prompt = AGENT_PERSONA_PROMPT.format(
            stage=format_stage_label(stage),
            lo_count=lo_count,
            chunk_count=chunk_count,
        )

        if checkpoint:
            checkpoint_actions = {
                "lo_codes": "ask for LO codes (e.g., 6.5.2.1.1).",
                "chunks": "ask whether chunks are approved or rejected with a reason.",
                "question_preferences": "ask for preferred question count, types, and difficulty (or allow defaults).",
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
            "- greeting: a pure social hello/hi opener with NO topic or task content\n"
            "- farewell: bye/thanks/done social closer\n"
            "- general_question: a side/explanatory question clearly unrelated to the workflow\n"
            "- workflow_progression: message that advances the current step\n\n"
            "STAGE-SPECIFIC OVERRIDES (these take absolute priority):\n"
            "- In 'discovery' stage: ANY message that mentions a subject, topic, concept, or learning area"
            " (e.g. 'chemical reactions', 'understanding X', 'yes definition of Y', 'forces') is ALWAYS"
            " workflow_progression — even if phrased as a statement or affirmation.\n"
            "- In 'generation' stage: messages containing a number with a question type"
            " (e.g. '10 mcqs', '5 short answer', 'create 3 true/false') are ALWAYS workflow_progression.\n"
            "- In 'review' stages: 'yes', 'approve', 'no', 'reject', or any preference change are workflow_progression.\n"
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
            "question_pref_prompted": state.get("question_pref_prompted", False),
        }

    async def _router(self, state: AgentState) -> dict:
        text = latest_human_text(state.get("messages", []))
        stage = state.get("stage", self.STAGE_DISCOVERY)
        intent = await self._classify_intent(text, stage)
        if intent in {"general_question", "greeting", "farewell"}:
            return {"router_intent": "conversational"}
        return {"router_intent": "workflow"}

    # ---------- Routing ----------
    def _route_from_router(self, state: AgentState) -> str:
        return "conversational" if state.get("router_intent") == "conversational" else "stage_gate"

    def _route_from_stage_gate(self, state: AgentState) -> str:
        stage = state.get("stage", self.STAGE_DISCOVERY)
        if stage == self.STAGE_DISCOVERY:
            text = latest_human_text(state.get("messages", []))
            if extract_lo_codes(text):
                return "lo_approval"
            return "lo_discovery_agent"
        if stage == self.STAGE_RETRIEVAL:
            return "chunk_retrieval_agent"
        if stage == self.STAGE_GENERATION:
            return "question_gen_agent"
        if stage == self.STAGE_REVIEW:
            target = state.get("review_target")
            if target not in ("chunks", "questions"):
                logger.warning(f"Unexpected review_target={target!r} in REVIEW stage")
                return END
            return "question_approval" if target == "questions" else "chunk_approval"
        if stage == self.STAGE_SAVE:
            return "save_assessment"
        return END

    def _route_from_lo_agent(self, state: AgentState) -> str:
        last = state.get("messages", [])[-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "lo_discovery_tools"
        # Keep discovery conversational; wait for teacher's next turn.
        return END

    def _route_after_lo_approval(self, state: AgentState) -> str:
        if state.get("stage") == self.STAGE_RETRIEVAL and state.get("selected_los"):
            return "chunk_retrieval_agent"
        return "lo_discovery_agent"

    def _route_from_chunk_agent(self, state: AgentState) -> str:
        last = state.get("messages", [])[-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "chunk_retrieval_tools"
        return "process_retrieved_chunks"

    def _route_after_chunk_approval(self, state: AgentState) -> str:
        if state.get("stage") == self.STAGE_GENERATION:
            return "question_gen_agent"
        if state.get("stage") == self.STAGE_RETRIEVAL and state.get("rejection_reason"):
            return "chunk_retrieval_agent"
        return "chunk_approval"

    def _route_from_process_retrieved_chunks(self, state: AgentState) -> str:
        """If no chunks passed the threshold the stage was reset to discovery.
        In that case end the turn so the teacher sees the error message and
        can choose a different LO.  Otherwise proceed to chunk approval."""
        if state.get("stage") == self.STAGE_DISCOVERY:
            return END
        return "chunk_approval"

    def _route_after_question_approval(self, state: AgentState) -> str:
        if state.get("stage") == self.STAGE_SAVE:
            return "save_assessment"
        if state.get("stage") == self.STAGE_GENERATION:
            return "question_gen_agent"
        return "question_approval"

    def _route_after_save_assessment(self, state: AgentState) -> str:
        if state.get("stage") == self.STAGE_COMPLETED:
            return END
        if state.get("stage") == self.STAGE_GENERATION:
            return "question_gen_agent"
        if state.get("stage") == self.STAGE_REVIEW and state.get("review_target") == "questions":
            return "question_approval"
        return "save_assessment"

    # ---------- Node Handlers ----------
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

    async def _lo_discovery_agent(self, state: AgentState) -> dict:
        messages = [SystemMessage(content=DISCOVERY_PROMPT), *state.get("messages", [])]
        response = await self._lo_model.ainvoke(messages)
        return {"messages": [response]}

    async def _lo_approval(self, state: AgentState, config: RunnableConfig | None = None) -> dict:
        # Codes are expected in the latest teacher message; stage_gate routes here only when present.
        text = latest_human_text(state.get("messages", []))
        codes = extract_lo_codes(text)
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

    async def _chunk_retrieval_agent(self, state: AgentState) -> dict:
        selected = state.get("selected_los", [])
        if not selected:
            return {
                "stage": self.STAGE_DISCOVERY,
                "messages": [AIMessage(content="No selected LOs found. Let's start with discovery.")],
            }

        lo_str = ", ".join(selected)
        rejection = state.get("rejection_reason")
        context_parts = []
        if rejection:
            context_parts.append(f"TEACHER FEEDBACK (rejected previous chunks): {rejection}")
            excluded = [c.get("chunk_id") for c in state.get("retrieved_chunks", []) if c.get("chunk_id")]
            if excluded:
                context_parts.append(f"EXCLUDED CHUNK IDS (already shown): {', '.join(excluded)}")
        context = "\n".join(context_parts) if context_parts else "First retrieval attempt."

        prompt = CHUNK_RETRIEVAL_PROMPT.format(lo_codes=lo_str, context=context)
        messages = [SystemMessage(content=prompt), *state.get("messages", [])]
        response = await self._chunk_model.ainvoke(messages)
        return {"messages": [response]}

    def _process_retrieved_chunks(self, state: AgentState) -> dict:
        """Extract chunks from ToolMessages produced by the retrieval agent loop."""
        chunks: list[dict] = []
        for msg in state.get("messages", []):
            # ToolMessage from retrieval tools has a 'name' attribute.
            tool_name = getattr(msg, "name", None)
            if tool_name not in self.CHUNK_TOOL_NAMES:
                continue
            result = parse_tool_payload(getattr(msg, "content", ""))
            if not isinstance(result, dict):
                continue
            # Single-LO result shape
            for c in result.get("chunks", []):
                if isinstance(c, dict) and c.get("chunk_id"):
                    chunks.append(c)
            # Multi-LO result shape
            for item in result.get("results", []):
                if isinstance(item, dict):
                    for c in item.get("chunks", []):
                        if isinstance(c, dict) and c.get("chunk_id"):
                            chunks.append(c)

        # Deduplicate by chunk_id.
        seen: dict[str, dict] = {}
        for c in chunks:
            cid = c.get("chunk_id")
            if cid and cid not in seen:
                seen[cid] = c
        chunks = list(seen.values())

        chunk_previews = format_chunk_previews(chunks)
        lo_str = ", ".join(state.get("selected_los", []))

        # No chunks found above the similarity threshold — tell the teacher honestly.
        # Do NOT advance to chunk_approval; go back to retrieval so the teacher can
        # select a different LO or accept that the source material lacks coverage.
        if not chunks:
            # Collect any "no content" messages surfaced by the retrieval tools.
            no_content_details: list[str] = []
            for msg in state.get("messages", []):
                tool_name = getattr(msg, "name", None)
                if tool_name not in self.CHUNK_TOOL_NAMES:
                    continue
                result = parse_tool_payload(getattr(msg, "content", ""))
                if isinstance(result, dict) and not result.get("success") and result.get("message"):
                    no_content_details.append(result["message"])

            detail = no_content_details[0] if no_content_details else (
                "The source material does not appear to cover the selected learning outcome(s)."
            )
            return {
                "stage": self.STAGE_DISCOVERY,
                "review_target": None,
                "retrieved_chunks": [],
                "rejection_reason": None,
                "messages": [
                    AIMessage(
                        content=(
                            f"⚠️ **No relevant content found for: {lo_str}**\n\n"
                            f"{detail}\n\n"
                            "Please select a different learning outcome that is covered by the "
                            "available source material, or start fresh with a new topic."
                        )
                    )
                ],
            }

        return {
            "stage": self.STAGE_REVIEW,
            "review_target": "chunks",
            "retrieved_chunks": chunks,
            "rejection_reason": None,
            "messages": [
                AIMessage(
                    content=(
                        f"**Acknowledged LO selection: {lo_str}**\n\n"
                        f"Retrieved {len(chunks)} textbook chunk(s) to serve as source "
                        f"material for generating the assessment:\n\n{chunk_previews}"
                    )
                )
            ],
        }

    async def _chunk_approval(self, state: AgentState, config: RunnableConfig | None = None) -> dict:
        # State here is the pre-interrupt snapshot; retrieved_chunks is safe to read
        # because it was set before the interrupt and not modified during the pause.
        raw = interrupt({
            "checkpoint": "chunk_approval",
            "message": "Approve retrieved chunks? Reply yes/no and include reason if no.",
        })
        feedback = raw if isinstance(raw, str) else str(raw)

        intent = await self._classify_intent(feedback, self.STAGE_REVIEW)
        if intent != "workflow_progression":
            return await self._checkpoint_non_workflow_response(
                feedback=feedback,
                stage=self.STAGE_REVIEW,
                checkpoint="chunks",
                review_target="chunks",
            )

        if await is_affirmative(feedback):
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

    async def _question_gen_agent(self, state: AgentState) -> dict:
        """LLM plans question generation parameters; _execute_question_gen runs them."""
        selected = state.get("selected_los", [])
        approved = state.get("approved_chunks", [])
        if not selected or not approved:
            return {
                "stage": self.STAGE_RETRIEVAL,
                "messages": [AIMessage(content="I need approved chunks before generating questions.")],
            }

        prefs = dict(state.get("question_preferences", {}))
        if not state.get("question_pref_prompted"):
            raw = interrupt({
                "checkpoint": "question_preferences",
                "message": (
                    "Before I generate questions, share your preferences (optional): "
                    "total question count or per-LO count, question types (mcq/short_answer/true_false/fill_blank), "
                    "and difficulty (easy/medium/hard/mixed). Reply 'default' to continue."
                ),
            })
            feedback = raw if isinstance(raw, str) else str(raw)
            intent = await self._classify_intent(feedback, self.STAGE_GENERATION)
            if intent != "workflow_progression":
                return await self._checkpoint_non_workflow_response(
                    feedback=feedback,
                    stage=self.STAGE_GENERATION,
                    checkpoint="question_preferences",
                    review_target=None,
                )
            # Always attempt preference extraction — a message like "yes create 10 mcqs"
            # is both an affirmation and a preference.  Extraction is idempotent when no
            # signal is present (defaults are only set via setdefault, not overwritten).
            if (feedback or "").strip().lower() not in {"default", "use default", "defaults"}:
                prefs = await extract_question_preferences(feedback, prefs, lo_count=len(selected))
                prefs.pop("_has_preference_signal", None)  # discard signal flag, not needed here

        prompt = QUESTION_GEN_PROMPT.format(
            lo_count=len(selected),
            lo_codes=", ".join(selected),
            chunk_count=len(approved),
            preferences=json.dumps(prefs) if prefs else "No specific preferences yet.",
        )
        plan = await self._qgen_planner.ainvoke(prompt)
        logger.info(f"Question gen plan: {plan}")

        question_types = list(plan.question_types or [])
        questions_per_lo = int(plan.questions_per_lo)
        difficulty_mix = plan.difficulty_mix
        if prefs.get("question_types"):
            question_types = list(prefs["question_types"])
        if prefs.get("questions_per_lo"):
            questions_per_lo = int(prefs["questions_per_lo"])
        if prefs.get("difficulty_mix"):
            difficulty_mix = str(prefs["difficulty_mix"])

        # Execute the plan directly — chunks come from state, not from the LLM.
        # Annotate each chunk with its source page range so the LLM can cite it.
        chunk_texts: list[str] = []
        for c in approved:
            content = c.get("content", "").strip()
            if not content:
                continue
            page_start = c.get("page_start")
            page_end = c.get("page_end")
            if page_start and page_end and page_start != page_end:
                annotation = f"[Source: Pages {page_start}\u2013{page_end}]"
            elif page_start:
                annotation = f"[Source: Page {page_start}]"
            else:
                annotation = ""
            chunk_texts.append(f"{annotation}\n{content}" if annotation else content)
        result = await self._tool_map["generate_questions"].ainvoke(
            {
                "learning_outcomes": selected,
                "chunks": chunk_texts,
                "question_types": question_types,
                "questions_per_lo": questions_per_lo,
                "difficulty_mix": difficulty_mix,
            }
        )
        result = parse_tool_payload(result)
        if not isinstance(result, dict) or not result.get("success"):
            return {
                "stage": self.STAGE_GENERATION,
                "question_preferences": prefs,
                "question_pref_prompted": True,
                "messages": [AIMessage(content="Question generation failed. Share preferences and I will retry.")],
            }

        questions = result.get("questions", [])
        q_previews = format_question_previews(questions)

        # Surface a short note when overflow chunks were summarized.
        extra_notes = ""
        ctx_meta = result.get("context_metadata", {})
        if ctx_meta.get("summarized"):
            s_count = ctx_meta.get("summarized_chunk_count", 0)
            extra_notes += (
                "\n\n*\u2139\ufe0f " + str(s_count) + " chunk(s) exceeded the context budget and were "
                "automatically condensed into a summary to preserve all information.*"
            )
        if result.get("chunk_relevance_warning"):
            extra_notes += (
                "\n\n\u26a0\ufe0f **Content Coverage Notice:** The retrieved chunks may not fully cover the "
                "selected learning outcome. Questions have been grounded on the available content only. "
                "Consider rejecting these questions and refining your chunk retrieval for better results."
            )

        return {
            "stage": self.STAGE_REVIEW,
            "review_target": "questions",
            "draft_questions": questions,
            "question_preferences": prefs,
            "question_pref_prompted": True,
            "messages": [
                AIMessage(
                    content=(
                        f"Generated {len(questions)} draft question(s) "
                        f"({plan.reasoning}):\n\n{q_previews}{extra_notes}"
                    )
                )
            ],
        }

    async def _question_approval(self, state: AgentState) -> dict:
        raw = interrupt({
            "checkpoint": "question_approval",
            "message": "Approve questions? Reply yes/no. If no, share edits (types/difficulty/questions per LO).",
        })
        feedback = raw if isinstance(raw, str) else str(raw)

        intent = await self._classify_intent(feedback, self.STAGE_REVIEW)
        if intent != "workflow_progression":
            return await self._checkpoint_non_workflow_response(
                feedback=feedback,
                stage=self.STAGE_REVIEW,
                checkpoint="questions",
                review_target="questions",
            )

        # Single LLM call: extracts prefs AND tells us whether a change was requested.
        prefs = await extract_question_preferences(
            feedback,
            state.get("question_preferences"),
            lo_count=len(state.get("selected_los", [])),
        )
        has_prefs = bool(prefs.pop("_has_preference_signal", False))

        if await is_affirmative(feedback) and not has_prefs:
            return {
                "stage": self.STAGE_SAVE,
                "review_target": None,
                "messages": [AIMessage(content="Questions approved. Final save confirmation next.")],
            }

        if has_prefs:
            return {
                "stage": self.STAGE_GENERATION,
                "review_target": None,
                "question_preferences": prefs,
                "question_pref_prompted": True,
                "messages": [AIMessage(content="Got your edits. Regenerating questions with updated preferences.")],
            }

        # No clear regeneration signal (e.g. "give me page numbers", "retrieve chunks").
        # Respond conversationally while staying at the question review checkpoint.
        return await self._checkpoint_non_workflow_response(
            feedback=feedback,
            stage=self.STAGE_REVIEW,
            checkpoint="questions",
            review_target="questions",
        )

    async def _save_assessment(self, state: AgentState, config: RunnableConfig | None = None) -> dict:
        raw = interrupt({
            "checkpoint": "save_approval",
            "message": "Save assessment now? Reply yes/no. Optional: yes title: Grade 8 Matter Quiz",
        })
        feedback = raw if isinstance(raw, str) else str(raw)

        intent = await self._classify_intent(feedback, self.STAGE_SAVE)
        if intent != "workflow_progression":
            return await self._checkpoint_non_workflow_response(
                feedback=feedback,
                stage=self.STAGE_SAVE,
                checkpoint="save",
                review_target=None,
            )

        if not await is_affirmative(feedback):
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
        title = m.group(1).strip()[:120] if m else f"Assessment {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}"
        result = await self._tool_map["save_final_assessment"].ainvoke(
            {"title": title, "questions": questions},
            config=config,
        )
        result = parse_tool_payload(result)
        if not isinstance(result, dict) or not result.get("success"):
            return {
                "stage": self.STAGE_SAVE,
                "messages": [AIMessage(content="Save failed. Please try again.")],
            }

        return {
            "stage": self.STAGE_COMPLETED,
            "messages": [AIMessage(content=f"Saved assessment '{title}' (ID: {result.get('assessment_id')}).")],
        }
    
    # ---------- Graph Assembly ----------
    def _build_graph(self):
        builder = StateGraph(AgentState)

        builder.add_node("bootstrap", self._bootstrap)
        builder.add_node("router", self._router)
        builder.add_node("conversational", self._conversational)
        builder.add_node("stage_gate", lambda state: state)

        builder.add_node("lo_discovery_agent", self._lo_discovery_agent)
        builder.add_node("lo_discovery_tools", ToolNode([self._tool_map[n] for n in self.LO_TOOL_NAMES]))
        builder.add_node("lo_approval", self._lo_approval)

        builder.add_node("chunk_retrieval_agent", self._chunk_retrieval_agent)
        builder.add_node("chunk_retrieval_tools", ToolNode([self._tool_map[n] for n in self.CHUNK_TOOL_NAMES]))
        builder.add_node("process_retrieved_chunks", self._process_retrieved_chunks)
        builder.add_node("chunk_approval", self._chunk_approval)

        builder.add_node("question_gen_agent", self._question_gen_agent)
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
                "chunk_retrieval_agent": "chunk_retrieval_agent",
                "question_gen_agent": "question_gen_agent",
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
            {"chunk_retrieval_agent": "chunk_retrieval_agent", "lo_discovery_agent": "lo_discovery_agent"},
        )

        # Chunk retrieval agent loop: agent → tools → agent → ... → process
        builder.add_conditional_edges(
            "chunk_retrieval_agent",
            self._route_from_chunk_agent,
            {"chunk_retrieval_tools": "chunk_retrieval_tools", "process_retrieved_chunks": "process_retrieved_chunks"},
        )
        builder.add_edge("chunk_retrieval_tools", "chunk_retrieval_agent")
        builder.add_conditional_edges(
            "process_retrieved_chunks",
            self._route_from_process_retrieved_chunks,
            {"chunk_approval": "chunk_approval", END: END},
        )

        builder.add_conditional_edges(
            "chunk_approval",
            self._route_after_chunk_approval,
            {
                "question_gen_agent": "question_gen_agent",
                "chunk_retrieval_agent": "chunk_retrieval_agent",
                "chunk_approval": "chunk_approval",
            },
        )

        # Question gen: plan + execute (no tool loop, chunks injected directly)
        builder.add_edge("question_gen_agent", "question_approval")

        builder.add_conditional_edges(
            "question_approval",
            self._route_after_question_approval,
            {
                "save_assessment": "save_assessment",
                "question_gen_agent": "question_gen_agent",
                "question_approval": "question_approval",
            },
        )

        builder.add_conditional_edges(
            "save_assessment",
            self._route_after_save_assessment,
            {
                END: END,
                "question_gen_agent": "question_gen_agent",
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

    # ---------- Chat Entrypoints ----------
    async def _invoke_and_extract(self, message: str, config: dict) -> tuple[str, str | None]:
        """Invoke graph (or resume from interrupt) and return (ai_content, interrupt_message)."""
        inputs = {"messages": [HumanMessage(content=message)]}
        if self._has_pending_interrupt(config):
            result = await self.graph.ainvoke(Command(resume=message), config=config)
        else:
            result = await self.graph.ainvoke(inputs, config=config)
        interrupt_message = self._extract_interrupt_message(config)
        if not interrupt_message:
            interrupt_message = self._fallback_interrupt_message(config)
        last_msg = extract_last_ai_content(result)
        return last_msg, interrupt_message

    async def chat(self, message: str, session_id: str, teacher_id: str) -> str:
        config = {"configurable": {"thread_id": session_id, "session_id": session_id, "teacher_id": teacher_id}}
        try:
            last_msg, interrupt_message = await self._invoke_and_extract(message, config)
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
        try:
            last_msg, interrupt_message = await self._invoke_and_extract(message, config)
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
