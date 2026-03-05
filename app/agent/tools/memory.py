"""
Memory Tools.
Tools for accessing long-term memory (past assessments, weak areas).
"""
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
import logging

logger = logging.getLogger(__name__)


def _get_teacher_id(config: RunnableConfig | None) -> str:
    """Extract teacher_id from config or use default."""
    from app.config import settings
    
    if config and "configurable" in config:
        return config["configurable"].get("teacher_id", settings.DEMO_TEACHER_ID)
    return settings.DEMO_TEACHER_ID


@tool
async def get_last_assessment(config: RunnableConfig) -> dict:
    """
    Get the most recent assessment created by this teacher.
    
    Use this when teacher mentions:
    - "my last assessment"
    - "previous quiz"
    - "the assessment I created"
    - "last test"
    
    Returns:
        Dict with assessment details or message if none found
    """
    try:
        from app.db.mongodb import mongodb_service
        
        teacher_id = _get_teacher_id(config)
        
        assessment = await mongodb_service.get_last_assessment(teacher_id)
        
        if not assessment:
            return {
                "success": True,
                "message": "No previous assessments found for this teacher.",
                "assessment": None,
                "suggestion": "This appears to be your first assessment. Let's create one!"
            }
        
        # Format assessment summary
        questions = assessment.get("questions", [])
        los_covered = list(set(q.get("lo_code") for q in questions if q.get("lo_code")))
        
        return {
            "success": True,
            "assessment": {
                "id": str(assessment.get("_id")),
                "title": assessment.get("title"),
                "created_at": str(assessment.get("created_at")),
                "question_count": len(questions),
                "los_covered": los_covered,
                "question_types": list(set(q.get("type", "unknown") for q in questions)),
            }
        }
        
    except Exception as e:
        logger.error(f"Error in get_last_assessment: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to retrieve last assessment. Please try again."
        }


@tool
async def search_past_assessments(query: str, config: RunnableConfig) -> dict:
    """
    Search past assessments by topic or content.
    
    Use this when teacher mentions:
    - "my assessment on chemical reactions"
    - "the quiz about matter"
    - "tests I created for forces"
    
    Args:
        query: Search query (topic, subject, etc.)
    
    Returns:
        Dict with matching assessments
    """
    try:
        from app.db.mongodb import mongodb_service
        from app.db.qdrant import qdrant_service
        from app.services.embeddings import embedding_service
        from app.config import settings
        
        teacher_id = _get_teacher_id(config)
        
        # Get all teacher assessments
        assessments = await mongodb_service.get_teacher_assessments(teacher_id, limit=20)
        
        if not assessments:
            return {
                "success": True,
                "message": "No previous assessments found for this teacher.",
                "assessments": []
            }
        
        # Simple keyword matching (since we might not have embeddings for all assessments)
        query_lower = query.lower()
        matching = []
        
        for assessment in assessments:
            title = assessment.get("title", "").lower()
            los = assessment.get("los_covered", [])
            
            # Check if query matches title or LO codes
            if query_lower in title or any(query_lower in lo.lower() for lo in los):
                matching.append({
                    "id": str(assessment.get("_id")),
                    "title": assessment.get("title"),
                    "created_at": str(assessment.get("created_at")),
                    "question_count": len(assessment.get("questions", [])),
                    "los_covered": los,
                })
        
        if not matching:
            return {
                "success": True,
                "message": f"No assessments found matching '{query}'",
                "assessments": [],
                "suggestion": "Try different search terms or ask to see all recent assessments"
            }
        
        return {
            "success": True,
            "query": query,
            "total_found": len(matching),
            "assessments": matching[:5],  # Return top 5
        }
        
    except Exception as e:
        logger.error(f"Error in search_past_assessments: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to search assessments. Please try again."
        }


@tool
async def get_weak_areas(config: RunnableConfig) -> dict:
    """
    Get learning outcomes where students may have struggled in recent assessments.
    
    Use this when teacher mentions:
    - "students were weak"
    - "students struggled with"
    - "areas that need improvement"
    - "last assessment was not good"
    - "students didn't do well"
    
    NOTE: Since this is a demo without actual student results, this tool
    will return the LOs from the last assessment as potential focus areas.
    In production, this would analyze actual student performance data.
    
    Returns:
        Dict with weak areas and suggestions
    """
    try:
        from app.db.mongodb import mongodb_service
        
        teacher_id = _get_teacher_id(config)
        
        # Get recent assessments
        assessments = await mongodb_service.get_teacher_assessments(teacher_id, limit=3)
        
        if not assessments:
            return {
                "success": True,
                "message": "No previous assessments found to analyze.",
                "weak_areas": [],
                "suggestion": "Create an assessment first, then we can track student performance."
            }
        
        # Collect LOs from recent assessments
        # In production, this would analyze actual scores
        recent_los = set()
        for assessment in assessments:
            for q in assessment.get("questions", []):
                if q.get("lo_code"):
                    recent_los.add(q.get("lo_code"))
        
        # Get LO details
        weak_areas = []
        for lo_code in list(recent_los)[:5]:  # Limit to 5
            lo = await mongodb_service.find_lo_by_code(lo_code)
            if lo:
                weak_areas.append({
                    "lo_code": lo_code,
                    "description": lo.get("description"),
                    "subdomain_name": lo.get("subdomain_name"),
                    "suggestion": "Consider creating reinforcement questions for this topic"
                })
        
        return {
            "success": True,
            "note": "Demo mode: Showing LOs from recent assessments as potential focus areas",
            "analyzed_assessments": len(assessments),
            "weak_areas": weak_areas,
            "recommendation": "Consider creating a focused assessment on these topics to help students improve."
        }
        
    except Exception as e:
        logger.error(f"Error in get_weak_areas: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to analyze weak areas. Please try again."
        }
