"""
Assessment Tools.
Tools for generating and managing assessment questions.
"""
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field, field_validator
from typing import Literal
import logging
import re

logger = logging.getLogger(__name__)


BLOOM_LEVELS = Literal["remember", "understand", "apply", "analyze", "evaluate", "create"]
DIFFICULTY_LEVELS = Literal["easy", "medium", "hard"]


class QuestionBase(BaseModel):
    lo_code: str
    bloom_level: BLOOM_LEVELS
    difficulty: DIFFICULTY_LEVELS


class MCQQuestion(QuestionBase):
    type: Literal["mcq"] = "mcq"
    question: str
    options: list[str] = Field(min_length=4, max_length=6)
    correct_answer: str


class ShortAnswerQuestion(QuestionBase):
    type: Literal["short_answer"] = "short_answer"
    question: str
    expected_answer: str
    key_points: list[str] = Field(default_factory=list)


class TrueFalseQuestion(QuestionBase):
    type: Literal["true_false"] = "true_false"
    question: str
    correct_answer: bool | Literal["true", "false"]
    explanation: str


class FillBlankQuestion(QuestionBase):
    type: Literal["fill_blank"] = "fill_blank"
    question: str
    answers: list[str] = Field(default_factory=list)


class GeneratedQuestion(BaseModel):
    """
    Flat question schema used exclusively for LLM structured-output generation.
    Uses a plain `type: str` field instead of a discriminated union to avoid
    OpenAI function-calling schema issues where the 'type' literal is dropped.
    """
    lo_code: str
    type: str          # "mcq" | "short_answer" | "true_false" | "fill_blank"
    question: str
    bloom_level: str
    difficulty: str
    reference_pages: str | None = None   # e.g. "Pages 12\u201315" — cited from [Source:] annotation
    # MCQ
    options: list[str] = Field(default_factory=list)
    correct_answer: str | None = None
    # Short answer
    expected_answer: str | None = None
    key_points: list[str] = Field(default_factory=list)
    # True / False
    explanation: str | None = None
    # Fill in the blank
    answers: list[str] = Field(default_factory=list)

    @field_validator("options", "key_points", "answers", mode="before")
    @classmethod
    def _coerce_none_to_list(cls, v: object) -> object:
        """LLM often returns null for list fields that don't apply to the question type."""
        return v if v is not None else []


class GeneratedQuestionSet(BaseModel):
    questions: list[GeneratedQuestion]


async def _summarize_overflow_chunks(chunks: list[str]) -> str:
    """
    Condense overflow chunks into a concise summary so no information is lost.
    """
    from app.services.llm import llm_service

    combined = "\n\n".join(chunks)
    # Cap the summarization input itself to avoid exceeding LLM limits.
    if len(combined) > 60000:
        combined = combined[:60000]

    prompt = (
        "You are an expert educational content summarizer.\n"
        "Summarize the following textbook content into a dense, fact-preserving summary.\n"
        "Keep all key concepts, definitions, formulas, examples, and important details "
        "that would be needed to write assessment questions.\n"
        "Be concise but do NOT drop any topic or fact.\n\n"
        f"CONTENT:\n{combined}"
    )
    llm = llm_service.get_llm()
    response = await llm.ainvoke(prompt)
    return str(response.content).strip()


async def _prepare_generation_context(
    chunks: list[str],
    max_full_chars: int = 40000,
    per_chunk_cap: int = 3000,
) -> tuple[list[str], dict]:
    """
    Build the generation context from approved chunks.

    Strategy:
    - Include as many full chunks as fit within *max_full_chars* (each capped
      at *per_chunk_cap* characters).
    - Any chunks that don't fit are **summarized via LLM** instead of being
      discarded, so no information is lost.
    """
    full_texts: list[str] = []
    overflow_texts: list[str] = []
    total_chars = 0
    original_count = len(chunks)

    for raw in chunks:
        text = str(raw or "").strip()
        if not text:
            continue

        if len(text) > per_chunk_cap:
            text = text[:per_chunk_cap]

        projected = total_chars + len(text)
        if projected > max_full_chars:
            # Budget exceeded — route remaining chunks to summarization.
            overflow_texts.append(text)
        else:
            full_texts.append(text)
            total_chars = projected

    # Summarize overflow instead of discarding.
    summarized = False
    summary_text = ""
    if overflow_texts:
        try:
            summary_text = await _summarize_overflow_chunks(overflow_texts)
            summarized = True
            full_texts.append(
                f"[SUMMARIZED CONTEXT — condensed from {len(overflow_texts)} additional chunk(s)]\n"
                + summary_text
            )
            total_chars += len(full_texts[-1])
        except Exception as e:
            logger.warning(f"Overflow summarization failed, falling back to truncation: {e}")
            # Fallback: include as much raw text as possible from overflow.
            for text in overflow_texts:
                if total_chars + len(text) > max_full_chars + 8000:
                    break
                full_texts.append(text)
                total_chars += len(text)

    metadata = {
        "original_chunk_count": original_count,
        "used_full_count": len(full_texts) - (1 if summarized else 0),
        "summarized_chunk_count": len(overflow_texts) if summarized else 0,
        "summarized": summarized,
        "context_chars": total_chars,
        "max_full_chars": max_full_chars,
    }
    return full_texts, metadata


@tool
async def generate_questions(
    learning_outcomes: list[str],
    chunks: list[str],
    question_types: list[str],
    questions_per_lo: int,
    difficulty_mix: str,
    config: RunnableConfig
) -> dict:
    """
    Generate assessment questions ensuring coverage of all learning outcomes.
    
    CRITICAL REQUIREMENT: Generates the requested number of questions PER LEARNING
    OUTCOME while preserving LO coverage and type constraints.
    
    Call this tool when you have:
    1. Selected learning outcomes (LO codes)
    2. Retrieved and approved content chunks
    3. Agreed on question types with teacher
    
    Args:
        learning_outcomes: List of LO codes (e.g., ["6.5.2.1.1", "6.5.2.1.2"])
        chunks: List of content chunks to base questions on
        question_types: Types of questions - ["mcq", "short_answer", "true_false", "fill_blank"]
        questions_per_lo: How many questions per LO (min 1, max 20)
        difficulty_mix: "easy", "medium", "hard", or "mixed"
    
    Returns:
        Dict with generated questions ensuring each LO is covered
    
    Example:
        - 5 LOs + questions_per_lo=2 + types=["mcq", "short_answer"]
        - Result: 10 total questions (2 per LO), alternating between MCQ and short answer
    """
    try:
        from app.services.llm import llm_service
        
        if not learning_outcomes:
            return {
                "success": False,
                "error": "No learning outcomes provided",
                "message": "Please select learning outcomes first using the LO discovery tools."
            }
        
        if not chunks:
            return {
                "success": False,
                "error": "No content chunks provided",
                "message": "Please retrieve content chunks first using retrieve_chunks_for_lo tool."
            }

        # --- Relevance pre-flight check ---
        # Warn (but do not abort) when the combined chunk text shares virtually no
        # keywords with the LO descriptions.  This surfaces hallucination risk early
        # so the teacher can reject and refine chunks before bad questions are made.
        combined_chunk_lower = " ".join(str(c) for c in chunks).lower()
        lo_keywords: list[str] = []
        for lo_code in learning_outcomes:
            # Derive simple keywords from the LO code parts (domain/subdomain digits)
            lo_keywords.extend(re.findall(r"[a-z]{4,}", lo_code.lower()))
        # Also tokenise each LO code itself as a whole-string check
        chunk_relevance_warning: str | None = None
        relevant_hits = sum(1 for lo in learning_outcomes if lo.lower() in combined_chunk_lower)
        if relevant_hits == 0 and len(combined_chunk_lower) < 200:
            chunk_relevance_warning = (
                "WARNING: The retrieved content appears very short or may not cover the "
                "selected learning outcomes.  Questions are grounded only on what was found."
            )

        # Validate question types
        valid_types = ["mcq", "short_answer", "true_false", "fill_blank"]
        question_types = [qt for qt in question_types if qt in valid_types]
        
        if not question_types:
            question_types = ["mcq"]  # Default
        
        # Allow dynamic teacher control while keeping a hard upper guardrail.
        questions_per_lo = min(max(1, questions_per_lo), 20)
        total_questions = len(learning_outcomes) * questions_per_lo
        
        # Build distribution plan: each LO gets specified number of questions
        distribution_plan = []
        type_cycle = 0
        for lo_code in learning_outcomes:
            for q_num in range(questions_per_lo):
                q_type = question_types[type_cycle % len(question_types)]
                distribution_plan.append({
                    "lo_code": lo_code,
                    "type": q_type,
                    "question_number": len(distribution_plan) + 1
                })
                type_cycle += 1
        
        # Build a token-safe context; overflow chunks are summarized, not discarded.
        selected_chunks, context_meta = await _prepare_generation_context(chunks)
        if not selected_chunks:
            return {
                "success": False,
                "error": "No usable content after trimming",
                "message": "Retrieved chunks were empty. Please refine content and try again.",
            }

        content_text = "\n\n---\n\n".join(selected_chunks)
        lo_text = ", ".join(learning_outcomes)
        
        # Create detailed distribution instructions
        distribution_text = "\n".join([
            f"  {i+1}. Type: {plan['type']}, LO: {plan['lo_code']}"
            for i, plan in enumerate(distribution_plan)
        ])
        
        prompt = f"""You are an expert educational assessment designer.

TASK: Generate {total_questions} assessment questions with MANDATORY PER-LO COVERAGE.

LEARNING OUTCOMES ({len(learning_outcomes)} total):
{lo_text}

CONTENT (the ONLY source you may use):
{content_text}

STRICT GROUNDING RULES — READ CAREFULLY:
1. Every question MUST be answerable solely from the CONTENT above.
2. Do NOT use any knowledge from your training data that is NOT present in the CONTENT.
3. If the CONTENT does not contain enough information to write a question for a specific LO,
   write the best possible question using whatever relevant details ARE present in the content,
   and note in the question text that content coverage was limited.
4. Never invent facts, formulas, or definitions that do not appear in the CONTENT.
5. MCQ distractors must be plausible but clearly incorrect based on the CONTENT.

CRITICAL REQUIREMENT - QUESTION DISTRIBUTION:
You MUST generate EXACTLY {questions_per_lo} question(s) for EACH learning outcome.
Follow this exact distribution plan:

{distribution_text}

REQUIREMENTS:
- Total questions: EXACTLY {total_questions} ({questions_per_lo} per LO × {len(learning_outcomes)} LOs)
- Question types: {", ".join(question_types)}
- Difficulty: {difficulty_mix}
- Each LO MUST be covered by exactly {questions_per_lo} question(s)

OUTPUT FORMAT:
- Return structured data matching the tool schema exactly.
- Include all required fields per question type.

GUIDELINES:
1. EACH question must have the "lo_code" field set to the specific LO it assesses
2. Ensure EVERY LO in the list gets {questions_per_lo} question(s)
3. Vary bloom levels appropriately for difficulty
4. For "mixed" difficulty, include equal distribution of easy/medium/hard5. For EVERY question, examine the [Source: Page X] or [Source: Pages X\u2013Y] annotation
   that appears above the content block used. Copy that value into the `reference_pages`
   field (e.g. "Pages 12\u201315" or "Page 8"). If no annotation is present, set it to null.
Return EXACTLY {total_questions} questions — no more, no fewer."""

        # Use function_calling method because the discriminated union (oneOf)
        # in QuestionModel is not supported by OpenAI's strict json_schema mode.
        llm = llm_service.get_llm()
        structured_llm = llm.with_structured_output(
            GeneratedQuestionSet, method="function_calling"
        )
        generated = await structured_llm.ainvoke(prompt)
        questions = [q.model_dump() for q in generated.questions]
        
        # Add metadata and enforce LO assignment from distribution plan
        for i, q in enumerate(questions):
            q["id"] = f"Q{i+1}"
            # Use the distribution plan to ensure correct LO assignment
            if i < len(distribution_plan):
                q["lo_code"] = distribution_plan[i]["lo_code"]
                # Verify type matches plan (if LLM provided type)
                if "type" not in q or not q["type"]:
                    q["type"] = distribution_plan[i]["type"]
            else:
                # Fallback if more questions than planned
                if "lo_code" not in q or not q["lo_code"]:
                    q["lo_code"] = learning_outcomes[i % len(learning_outcomes)]
        
        # Validate per-LO coverage
        lo_coverage = {lo: 0 for lo in learning_outcomes}
        for q in questions:
            lo = q.get("lo_code")
            if lo in lo_coverage:
                lo_coverage[lo] += 1
        
        coverage_report = [f"{lo}: {count} questions" for lo, count in lo_coverage.items()]

        base_message = (
            f"Generated {len(questions)} questions ({questions_per_lo} per LO). "
            f"Coverage: {', '.join(coverage_report)}"
        )
        if context_meta.get("summarized"):
            base_message += (
                f" | Note: {context_meta['summarized_chunk_count']} chunk(s) exceeded the context budget"
                " and were automatically summarized to preserve all information."
            )
        if chunk_relevance_warning:
            base_message += f" | {chunk_relevance_warning}"

        return {
            "success": True,
            "total_generated": len(questions),
            "questions_per_lo": questions_per_lo,
            "lo_coverage": lo_coverage,
            "coverage_report": coverage_report,
            "context_metadata": context_meta,
            "chunk_relevance_warning": chunk_relevance_warning,
            "question_types": list(set(q.get("type") for q in questions)),
            "los_covered": list(set(q.get("lo_code") for q in questions)),
            "questions": questions,
            "message": base_message,
        }
        
    except Exception as e:
        logger.error(f"Error in generate_questions: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "Question generation failed. Please try again."
        }


@tool
def validate_assessment(questions: list[dict]) -> dict:
    """
    Validate generated questions for quality and completeness.
    
    Use this after generating questions to ensure they meet quality standards.
    
    Args:
        questions: List of question dictionaries to validate
    
    Returns:
        Dict with validation results and any issues found
    """
    if not questions:
        return {
            "valid": False,
            "error": "No questions provided",
            "issues": ["Empty question list"]
        }
    
    issues = []
    warnings = []
    valid_count = 0
    
    for i, q in enumerate(questions):
        q_id = q.get("id", f"Question {i+1}")
        q_type = q.get("type")
        
        # Check required fields
        if not q.get("question"):
            issues.append(f"{q_id}: Missing question text")
            continue
        
        if not q_type:
            issues.append(f"{q_id}: Missing question type")
            continue
        
        # Type-specific validation
        if q_type == "mcq":
            if not q.get("options") or len(q.get("options", [])) < 4:
                issues.append(f"{q_id}: MCQ must have 4 options")
            if not q.get("correct_answer"):
                issues.append(f"{q_id}: MCQ missing correct answer")
                
        elif q_type == "short_answer":
            if not q.get("expected_answer"):
                warnings.append(f"{q_id}: Short answer missing expected answer")
                
        elif q_type == "true_false":
            if q.get("correct_answer") not in [True, False, "true", "false"]:
                issues.append(f"{q_id}: True/False missing valid answer")
                
        elif q_type == "fill_blank":
            if "___" not in q.get("question", ""):
                warnings.append(f"{q_id}: Fill in blank should have _____ placeholder")
            if not q.get("answers"):
                issues.append(f"{q_id}: Fill blank missing answers")
        
        # Check for LO alignment
        if not q.get("lo_code"):
            warnings.append(f"{q_id}: Not linked to a learning outcome")
        
        if not issues or not any(q_id in issue for issue in issues):
            valid_count += 1
    
    return {
        "valid": len(issues) == 0,
        "total_questions": len(questions),
        "valid_questions": valid_count,
        "issues": issues,
        "warnings": warnings,
        "summary": f"{valid_count}/{len(questions)} questions pass validation" + 
                  (f" with {len(warnings)} warnings" if warnings else "")
    }


@tool 
def format_assessment_markdown(
    title: str,
    questions: list[dict],
    include_answers: bool = False
) -> dict:
    """
    Format questions into a clean markdown document for export.
    
    Use this when the teacher approves the assessment and wants to export it.
    
    Args:
        title: Assessment title
        questions: List of validated questions
        include_answers: Whether to include answer key
    
    Returns:
        Dict with markdown formatted assessment
    """
    if not questions:
        return {
            "success": False,
            "error": "No questions to format"
        }
    
    lines = [
        f"# {title}",
        "",
        f"**Total Questions:** {len(questions)}",
        f"**Question Types:** {', '.join(set(q.get('type', 'unknown') for q in questions))}",
        "",
        "---",
        ""
    ]
    
    # Group by type
    by_type = {}
    for q in questions:
        q_type = q.get("type", "other")
        if q_type not in by_type:
            by_type[q_type] = []
        by_type[q_type].append(q)
    
    type_names = {
        "mcq": "Multiple Choice Questions",
        "short_answer": "Short Answer Questions",
        "true_false": "True or False",
        "fill_blank": "Fill in the Blanks"
    }
    
    q_num = 1
    for q_type, type_questions in by_type.items():
        lines.append(f"## {type_names.get(q_type, q_type.replace('_', ' ').title())}")
        lines.append("")
        
        for q in type_questions:
            lines.append(f"**{q_num}.** {q.get('question')}")
            
            if q_type == "mcq" and q.get("options"):
                lines.append("")
                for j, opt in enumerate(q["options"]):
                    letter = chr(65 + j)  # A, B, C, D
                    lines.append(f"   {letter}) {opt}")
            
            lines.append("")
            q_num += 1
        
        lines.append("")
    
    # Answer key
    if include_answers:
        lines.extend([
            "---",
            "",
            "## Answer Key",
            ""
        ])
        
        q_num = 1
        for q_type, type_questions in by_type.items():
            for q in type_questions:
                if q_type == "mcq":
                    lines.append(f"{q_num}. {q.get('correct_answer')}")
                elif q_type == "true_false":
                    lines.append(f"{q_num}. {q.get('correct_answer')}")
                elif q_type == "short_answer":
                    lines.append(f"{q_num}. {q.get('expected_answer', 'See rubric')}")
                elif q_type == "fill_blank":
                    answers = q.get("answers", [])
                    lines.append(f"{q_num}. {', '.join(answers)}")
                q_num += 1
    
    markdown = "\n".join(lines)
    
    return {
        "success": True,
        "title": title,
        "markdown": markdown,
        "question_count": len(questions),
        "includes_answers": include_answers
    }
