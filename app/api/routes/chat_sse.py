"""
SSE (Server-Sent Events) Chat Endpoint.
Streaming responses for real-time updates.
"""
from fastapi import APIRouter, HTTPException, Query
from sse_starlette.sse import EventSourceResponse
from pydantic import BaseModel
import json
import uuid
import logging
import asyncio

from app.config import settings
from app.agent import teacher_agent

logger = logging.getLogger(__name__)
router = APIRouter()


async def generate_sse_events(
    message: str,
    session_id: str,
    teacher_id: str,
):
    """
    Generate SSE events from agent stream.
    
    Event types:
    - content: Streaming text content
    - tool_start: Tool execution started
    - tool_end: Tool execution completed
    - error: Error occurred
    - done: Stream completed
    """
    try:
        # Send session info first
        yield {
            "event": "session",
            "data": json.dumps({
                "session_id": session_id,
                "teacher_id": teacher_id
            })
        }
        
        full_response = ""
        
        async for chunk in teacher_agent.stream_chat(
            message=message,
            session_id=session_id,
            teacher_id=teacher_id,
        ):
            chunk_type = chunk.get("type")
            
            if chunk_type == "content":
                content = chunk.get("content", "")
                full_response += content
                yield {
                    "event": "content",
                    "data": json.dumps({"text": content})
                }
                
            elif chunk_type == "tool_start":
                yield {
                    "event": "tool_start",
                    "data": json.dumps({"tool": chunk.get("tool")})
                }
                
            elif chunk_type == "tool_end":
                yield {
                    "event": "tool_end",
                    "data": json.dumps({"tool": chunk.get("tool")})
                }
                
            elif chunk_type == "error":
                yield {
                    "event": "error",
                    "data": json.dumps({"error": chunk.get("content")})
                }
            elif chunk_type == "interrupt":
                content = chunk.get("content", "")
                full_response += content
                yield {
                    "event": "content",
                    "data": json.dumps({"text": content})
                }
        
        # Send done event with full response
        yield {
            "event": "done",
            "data": json.dumps({
                "complete": True,
                "full_response": full_response
            })
        }
        
    except asyncio.CancelledError:
        logger.info(f"SSE stream cancelled for session {session_id}")
        raise
    except Exception as e:
        logger.error(f"SSE stream error: {e}")
        yield {
            "event": "error",
            "data": json.dumps({"error": str(e)})
        }


@router.get("/answer/stream")
async def chat_stream(
    message: str = Query(..., min_length=1, max_length=5000, description="User message"),
    session_id: str = Query(None, description="Session ID (auto-generated if not provided)"),
    teacher_id: str = Query(None, description="Teacher ID (uses demo ID if not provided)"),
):
    """
    Stream chat responses using Server-Sent Events (SSE).
    
    Connect to this endpoint to receive streaming responses from the agent.
    
    ## Event Types
    
    - `session`: Session info (sent first)
    - `content`: Streaming text content chunks
    - `tool_start`: Tool execution started (includes tool name)
    - `tool_end`: Tool execution completed
    - `error`: Error occurred
    - `done`: Stream completed with full response
    
    ## Example Usage (JavaScript)
    
    ```javascript
    const eventSource = new EventSource(
        `/api/answer/stream?message=${encodeURIComponent(message)}&session_id=${sessionId}`
    );
    
    eventSource.addEventListener('content', (e) => {
        const data = JSON.parse(e.data);
        appendToChat(data.text);
    });
    
    eventSource.addEventListener('done', (e) => {
        eventSource.close();
    });
    ```
    
    ## Human-in-the-Loop
    
    The agent naturally pauses at checkpoints by asking questions in the response.
    The client should wait for the `done` event, then allow the user to respond
    before making another request.
    """
    session_id = session_id or str(uuid.uuid4())
    teacher_id = teacher_id or settings.DEMO_TEACHER_ID
    
    logger.info(f"SSE chat request - session: {session_id}, teacher: {teacher_id}")
    
    return EventSourceResponse(
        generate_sse_events(
            message=message,
            session_id=session_id,
            teacher_id=teacher_id,
        ),
        media_type="text/event-stream"
    )
