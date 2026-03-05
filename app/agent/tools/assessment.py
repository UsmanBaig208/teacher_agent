"""
Assessment Tools.
Tools for generating and managing assessment questions.
"""
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field
from typing import Annotated, Literal
import logging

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


QuestionModel = Annotated[
    MCQQuestion | ShortAnswerQuestion | TrueFalseQuestion | FillBlankQuestion,
    Field(discriminator="type"),
]


class GeneratedQuestionSet(BaseModel):
    questions: list[QuestionModel]


def _prepare_generation_context(
    chunks: list[str],
    max_chars: int = 12000,
    max_chunks: int = 10,
) -> tuple[list[str], dict]:
    """
    Trim content context deterministically to avoid context-window bloat.
    """
    selected: list[str] = []
    total_chars = 0
    original_count = len(chunks)

    for raw in chunks[:max_chunks]:
        text = str(raw or "").strip()
        if not text:
            continue

        # Hard cap per chunk keeps any single chunk from dominating context.
        if len(text) > 2000:
            text = text[:2000]

        projected = total_chars + len(text)
        if projected > max_chars:
            break

        selected.append(text)
        total_chars = projected

    metadata = {
        "original_chunk_count": original_count,
        "used_chunk_count": len(selected),
        "trimmed": len(selected) < original_count,
        "context_chars": total_chars,
        "max_context_chars": max_chars,
    }
    return selected, metadata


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
    
    CRITICAL REQUIREMENT: Generates 1-2 questions PER LEARNING OUTCOME as specified
    in Part Two, Step 6 of the requirements.
    
    Call this tool when you have:
    1. Selected learning outcomes (LO codes)
    2. Retrieved and approved content chunks
    3. Agreed on question types with teacher
    
    Args:
        learning_outcomes: List of LO codes (e.g., ["6.5.2.1.1", "6.5.2.1.2"])
        chunks: List of content chunks to base questions on
        question_types: Types of questions - ["mcq", "short_answer", "true_false", "fill_blank"]
        questions_per_lo: How many questions per LO (1-2 recommended, max 3)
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
        
        # Validate question types
        valid_types = ["mcq", "short_answer", "true_false", "fill_blank"]
        question_types = [qt for qt in question_types if qt in valid_types]
        
        if not question_types:
            question_types = ["mcq"]  # Default
        
        # Enforce 1-2 questions per LO (requirement from Part Two Step 6)
        questions_per_lo = min(max(1, questions_per_lo), 3)  # Clamp 1-3, recommend 1-2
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
        
        # Build a token-safe context so large chunks don't bloat the prompt.
        selected_chunks, context_meta = _prepare_generation_context(chunks)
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

CONTENT:
{content_text}

CRITICAL REQUIREMENT - QUESTION DISTRIBUTION:
You MUST generate EXACTLY {questions_per_lo} question(s) for EACH learning outcome.
Follow this exact distribution plan:

{distribution_text}

REQUIREMENTS:
- Total questions: {total_questions} ({questions_per_lo} per LO × {len(learning_outcomes)} LOs)
- Question types: {", ".join(question_types)}
- Difficulty: {difficulty_mix}
- Each LO MUST be covered by exactly {questions_per_lo} question(s)
- Keep questions concise and aligned to the provided chunk evidence.

OUTPUT FORMAT:
- Return structured data matching the tool schema exactly.
- Include all required fields per question type.

GUIDELINES:
1. Questions must be directly based on the provided content
2. EACH question must have the "lo_code" field set to the specific LO it assesses
3. Ensure EVERY LO in the list gets {questions_per_lo} question(s)
4. Vary bloom levels appropriately for difficulty
5. MCQ distractors should be plausible but clearly incorrect
6. For "mixed" difficulty, include equal distribution of easy/medium/hard

Return exactly {total_questions} questions."""

        # Call LLM with strict schema validation (no regex/json splitting needed).
        llm = llm_service.get_llm()
        structured_llm = llm.with_structured_output(GeneratedQuestionSet)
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
        
        return {
            "success": True,
            "total_generated": len(questions),
            "questions_per_lo": questions_per_lo,
            "lo_coverage": lo_coverage,
            "coverage_report": coverage_report,
            "context_metadata": context_meta,
            "question_types": list(set(q.get("type") for q in questions)),
            "los_covered": list(set(q.get("lo_code") for q in questions)),
            "questions": questions,
            "message": f"Generated {len(questions)} questions ({questions_per_lo} per LO). Coverage: {', '.join(coverage_report)}"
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
