"""
REST Chat Endpoint.
Standard request/response for chat interactions.
"""
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import Optional
import uuid
import logging

from app.config import settings
from app.agent import teacher_agent

logger = logging.getLogger(__name__)
router = APIRouter()


class ChatRequest(BaseModel):
    """Request model for chat endpoint."""
    message: str = Field(..., min_length=1, max_length=5000, description="User message")
    session_id: Optional[str] = Field(None, description="Session ID (auto-generated if not provided)")
    teacher_id: Optional[str] = Field(None, description="Teacher ID (uses demo ID if not provided)")


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""
    response: str = Field(..., description="Agent response")
    session_id: str = Field(..., description="Session ID for continuity")
    teacher_id: str = Field(..., description="Teacher ID used")


class HistoryResponse(BaseModel):
    """Response model for history endpoint."""
    session_id: str
    messages: list[dict]
    count: int


@router.post("/answer", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message to the Teacher Agent and get a response.
    
    This is a synchronous endpoint - it waits for the full response
    before returning. For streaming, use /answer/sse or /answer/ws.
    
    The agent follows a Human-in-the-Loop workflow, pausing at key
    checkpoints to get teacher confirmation:
    - After finding learning outcomes
    - After retrieving content
    - After generating questions
    - Before saving the assessment
    """
    try:
        # Generate or use provided session ID
        session_id = request.session_id or str(uuid.uuid4())
        teacher_id = request.teacher_id or settings.DEMO_TEACHER_ID
        
        logger.info(f"Chat request - session: {session_id}, teacher: {teacher_id}")
        
        # Get response from agent
        response = await teacher_agent.chat(
            message=request.message,
            session_id=session_id,
            teacher_id=teacher_id,
        )
        
        return ChatResponse(
            response=response,
            session_id=session_id,
            teacher_id=teacher_id,
        )
        
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history/{session_id}", response_model=HistoryResponse)
async def get_history(session_id: str):
    """
    Get conversation history for a session.
    
    Returns all messages in the conversation ordered chronologically.
    """
    try:
        history = teacher_agent.get_history(session_id)
        
        return HistoryResponse(
            session_id=session_id,
            messages=history,
            count=len(history)
        )
        
    except Exception as e:
        logger.error(f"History error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "teacher-agent"}
