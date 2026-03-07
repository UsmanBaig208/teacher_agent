"""
State Tools.
Tools for managing session state and conversation memory.
"""
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


def _get_identifiers(config: RunnableConfig | None) -> tuple[str, str]:
    """Extract teacher_id and session_id from config."""
    from app.config import settings
    
    teacher_id = settings.DEMO_TEACHER_ID
    session_id = "default"
    
    if config and "configurable" in config:
        teacher_id = config["configurable"].get("teacher_id", teacher_id)
        session_id = config["configurable"].get("session_id", session_id)
    
    return teacher_id, session_id


@tool
async def save_selected_los(lo_codes: list[str], config: RunnableConfig) -> dict:
    """
    Save the learning outcomes selected by the teacher for this session.
    
    Call this AFTER the teacher confirms which LOs they want to assess.
    This persists the selection so it survives conversation turns.
    
    Args:
        lo_codes: List of LO codes (e.g., ["SC-08-PS-02", "SC-08-PS-03"])
    
    Returns:
        Confirmation of saved LOs
    """
    try:
        from app.db.mongodb import mongodb_service
        
        teacher_id, session_id = _get_identifiers(config)
        
        if not lo_codes:
            return {
                "success": False,
                "error": "No LO codes provided",
                "message": "Please provide at least one learning outcome code."
            }
        
        # Get full LO details
        los_with_details = []
        for code in lo_codes:
            lo = await mongodb_service.find_lo_by_code(code)
            if lo:
                los_with_details.append({
                    "code": code,
                    "description": lo.get("description"),
                    "subdomain_name": lo.get("subdomain_name")
                })
            else:
                los_with_details.append({
                    "code": code,
                    "description": "Not found",
                    "subdomain_name": "Unknown"
                })
        
        # Update session
        await mongodb_service.update_session(
            session_id=session_id,
            teacher_id=teacher_id,
            updates={
                "selected_los": lo_codes,
                "los_details": los_with_details,
                "stage": "los_selected",
                "updated_at": datetime.utcnow()
            }
        )
        
        return {
            "success": True,
            "saved_los": lo_codes,
            "count": len(lo_codes),
            "details": los_with_details,
            "message": f"Saved {len(lo_codes)} learning outcomes. Ready to retrieve content."
        }
        
    except Exception as e:
        logger.error(f"Error in save_selected_los: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to save learning outcomes. Please try again."
        }


@tool
async def save_approved_chunks(chunks: list[dict], config: RunnableConfig) -> dict:
    """
    Save the content chunks approved by the teacher.
    
    Call this AFTER the teacher reviews and approves the retrieved content.
    
    Args:
        chunks: List of chunk dicts with 'id' and 'content' keys
    
    Returns:
        Confirmation of saved chunks
    """
    try:
        from app.db.mongodb import mongodb_service
        
        teacher_id, session_id = _get_identifiers(config)
        
        if not chunks:
            return {
                "success": False,
                "error": "No chunks provided",
                "message": "Please provide content chunks to save."
            }
        
        # Update session
        await mongodb_service.update_session(
            session_id=session_id,
            teacher_id=teacher_id,
            updates={
                "approved_chunks": chunks,
                "chunk_count": len(chunks),
                "stage": "chunks_approved",
                "updated_at": datetime.utcnow()
            }
        )
        
        return {
            "success": True,
            "saved_chunk_count": len(chunks),
            "stage": "chunks_approved",
            "message": f"Saved {len(chunks)} content chunks. Ready to generate questions."
        }
        
    except Exception as e:
        logger.error(f"Error in save_approved_chunks: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to save chunks. Please try again."
        }


@tool
async def save_final_assessment(
    title: str,
    questions: list[dict],
    config: RunnableConfig
) -> dict:
    """
    Save the final approved assessment to the database.
    
    Call this when:
    - Teacher approves the generated questions
    - Teacher is done making edits
    - Assessment is ready to use
    
    Args:
        title: Title for the assessment
        questions: List of question objects
    
    Returns:
        Saved assessment ID and confirmation
    """
    try:
        from app.db.mongodb import mongodb_service
        from app.db.qdrant import qdrant_service
        from app.services.embeddings import embedding_service
        from app.config import settings
        from bson import ObjectId
        
        teacher_id, session_id = _get_identifiers(config)
        
        if not questions:
            return {
                "success": False,
                "error": "No questions provided",
                "message": "Assessment must have at least one question."
            }
        
        # Get session data for context
        session = await mongodb_service.get_session(session_id, teacher_id)
        selected_los = session.get("selected_los", []) if session else []
        
        # Prepare assessment document
        assessment = {
            "_id": ObjectId(),
            "teacher_id": teacher_id,
            "session_id": session_id,
            "title": title,
            "questions": questions,
            "los_covered": list(set(q.get("lo_code") for q in questions if q.get("lo_code"))),
            "question_count": len(questions),
            "question_types": list(set(q.get("type") for q in questions if q.get("type"))),
            "created_at": datetime.utcnow(),
            "metadata": {
                "selected_los": selected_los,
            }
        }
        
        # Save to MongoDB
        assessment_id = await mongodb_service.save_assessment(assessment)
        
        # Also store in Qdrant for future semantic search
        try:
            # Create embedding from title + question texts
            texts_to_embed = [title] + [q.get("question", "") for q in questions[:10]]
            combined_text = " ".join(texts_to_embed)
            embedding = embedding_service.embed_text(combined_text)
            
            qdrant_service.upsert_points(
                collection_name=settings.QDRANT_ASSESSMENTS_COLLECTION,
                points=[{
                    "id": str(assessment_id),
                    "vector": embedding,
                    "payload": {
                        "teacher_id": teacher_id,
                        "title": title,
                        "los_covered": assessment["los_covered"],
                        "question_count": len(questions),
                        "created_at": assessment["created_at"].isoformat()
                    }
                }]
            )
        except Exception as embed_error:
            logger.warning(f"Failed to embed assessment for search: {embed_error}")
        
        # Update session stage
        await mongodb_service.update_session(
            session_id=session_id,
            teacher_id=teacher_id,
            updates={
                "stage": "completed",
                "assessment_id": str(assessment_id),
                "completed_at": datetime.utcnow()
            }
        )
        
        return {
            "success": True,
            "assessment_id": str(assessment_id),
            "title": title,
            "question_count": len(questions),
            "los_covered": assessment["los_covered"],
            "message": f"Assessment '{title}' saved successfully with {len(questions)} questions!"
        }
        
    except Exception as e:
        logger.error(f"Error in save_final_assessment: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to save assessment. Please try again."
        }


@tool
async def get_session_state(config: RunnableConfig) -> dict:
    """
    Get the current session state and progress.
    
    Use this to:
    - Understand where the teacher is in the workflow
    - Retrieve previously selected LOs
    - Get approved chunks for question generation
    
    Returns:
        Current session state with selected LOs, chunks, and stage
    """
    try:
        from app.db.mongodb import mongodb_service
        
        teacher_id, session_id = _get_identifiers(config)
        
        session = await mongodb_service.get_session(session_id, teacher_id)
        
        if not session:
            return {
                "success": True,
                "exists": False,
                "stage": "new",
                "message": "New session - starting from the beginning.",
                "selected_los": [],
                "approved_chunks": []
            }
        
        return {
            "success": True,
            "exists": True,
            "session_id": session_id,
            "teacher_id": teacher_id,
            "stage": session.get("stage", "new"),
            "selected_los": session.get("selected_los", []),
            "los_details": session.get("los_details", []),
            "approved_chunks": session.get("approved_chunks", []),
            "assessment_id": session.get("assessment_id"),
            "created_at": str(session.get("created_at")),
            "updated_at": str(session.get("updated_at"))
        }
        
    except Exception as e:
        logger.error(f"Error in get_session_state: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to get session state."
        }


@tool
async def clear_session(config: RunnableConfig) -> dict:
    """
    Clear the current session to start fresh.
    
    Use when teacher explicitly wants to:
    - Start over
    - Clear selections
    - Begin a new assessment from scratch
    
    Returns:
        Confirmation that session was cleared
    """
    try:
        from app.db.mongodb import mongodb_service
        
        teacher_id, session_id = _get_identifiers(config)
        
        await mongodb_service.delete_session(session_id, teacher_id)
        
        return {
            "success": True,
            "message": "Session cleared. Starting fresh!",
            "stage": "new"
        }
        
    except Exception as e:
        logger.error(f"Error in clear_session: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to clear session."
        }


@tool
async def get_generation_context(config: RunnableConfig) -> dict:
    """
    Get everything needed for question generation in one call.

    Returns the selected LO codes and approved chunk texts (pre-formatted
    with page annotations) from the current session.  Call this BEFORE
    generate_questions so you have the correct `learning_outcomes` and
    `chunks` parameters.

    Returns:
        Dict with lo_codes (list[str]) and chunk_texts (list[str])
    """
    try:
        from app.db.mongodb import mongodb_service

        teacher_id, session_id = _get_identifiers(config)
        session = await mongodb_service.get_session(session_id, teacher_id)

        if not session:
            return {
                "success": False,
                "message": "No active session found. Please select LOs and approve chunks first.",
            }

        lo_codes = session.get("selected_los", [])
        approved = session.get("approved_chunks", [])

        if not approved:
            return {
                "success": False,
                "message": "No approved chunks in this session. Please approve chunks first.",
                "lo_codes": lo_codes,
            }

        # Format each chunk with page annotation (same logic as the old graph).
        chunk_texts: list[str] = []
        for c in approved:
            content = (c.get("content") or "").strip()
            if not content:
                continue
            page_start = c.get("page_start")
            page_end = c.get("page_end")
            if page_start and page_end and str(page_start) != str(page_end):
                annotation = f"[Source: Pages {page_start}\u2013{page_end}]"
            elif page_start:
                annotation = f"[Source: Page {page_start}]"
            else:
                annotation = ""
            chunk_texts.append(f"{annotation}\n{content}" if annotation else content)

        return {
            "success": True,
            "lo_codes": lo_codes,
            "chunk_texts": chunk_texts,
            "lo_count": len(lo_codes),
            "chunk_count": len(chunk_texts),
        }

    except Exception as e:
        logger.error(f"Error in get_generation_context: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to load generation context.",
        }
