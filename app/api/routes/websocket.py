"""
WebSocket Chat Endpoint.
Bidirectional real-time communication.
"""
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query
import json
import uuid
import logging
import asyncio
from typing import Dict, Optional

from app.config import settings
from app.agent import teacher_agent

logger = logging.getLogger(__name__)
router = APIRouter()


class ConnectionManager:
    """Manage active WebSocket connections."""
    
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
    
    async def connect(self, websocket: WebSocket, session_id: str):
        await websocket.accept()
        self.active_connections[session_id] = websocket
        logger.info(f"WebSocket connected: {session_id}")
    
    def disconnect(self, session_id: str):
        if session_id in self.active_connections:
            del self.active_connections[session_id]
            logger.info(f"WebSocket disconnected: {session_id}")
    
    async def send_json(self, session_id: str, data: dict):
        if session_id in self.active_connections:
            await self.active_connections[session_id].send_json(data)


manager = ConnectionManager()


@router.websocket("/answer/ws")
async def websocket_chat(
    websocket: WebSocket,
    session_id: Optional[str] = Query(None, description="Session ID")
):
    """
    WebSocket endpoint for real-time chat.
    
    ## Connection Protocol
    
    1. Connect to `/api/answer/ws`
    2. Optionally send init message with session_id and teacher_id
    3. Send messages in format: `{"type": "message", "content": "your message"}`
    4. Receive streaming responses
    
    ## Message Types (Client → Server)
    
    - `init`: Initialize session (optional)
      ```json
      {"type": "init", "session_id": "...", "teacher_id": "..."}
      ```
    
    - `message`: Send chat message
      ```json
      {"type": "message", "content": "Hello, I want to create an assessment"}
      ```
    
    ## Message Types (Server → Client)
    
    - `connected`: Connection established
      ```json
      {"type": "connected", "session_id": "..."}
      ```
    
    - `content`: Streaming text content
      ```json
      {"type": "content", "text": "..."}
      ```
    
    - `tool_start`: Tool execution started
      ```json
      {"type": "tool_start", "tool": "search_los_by_domain"}
      ```
    
    - `tool_end`: Tool execution completed
      ```json
      {"type": "tool_end", "tool": "search_los_by_domain"}
      ```
    
    - `done`: Response complete
      ```json
      {"type": "done", "full_response": "..."}
      ```
    
    - `error`: Error occurred
      ```json
      {"type": "error", "message": "..."}
      ```
    
    ## Human-in-the-Loop
    
    The agent pauses at checkpoints by asking questions. The WebSocket stays
    open so the user can respond naturally. Each message is processed with
    full conversation context.
    
    ## Example Usage (JavaScript)
    
    ```javascript
    const ws = new WebSocket('ws://localhost:8000/api/answer/ws');
    
    ws.onopen = () => {
        ws.send(JSON.stringify({ type: 'init', session_id: 'my-session' }));
    };
    
    ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        switch (data.type) {
            case 'content':
                appendToChat(data.text);
                break;
            case 'done':
                enableInput();
                break;
        }
    };
    
    function sendMessage(text) {
        ws.send(JSON.stringify({ type: 'message', content: text }));
    }
    ```
    """
    # Use provided session_id or generate new one
    session_id = session_id or str(uuid.uuid4())
    teacher_id = settings.DEMO_TEACHER_ID
    
    await manager.connect(websocket, session_id)
    
    try:
        # Send connection confirmation
        await websocket.send_json({
            "type": "connected",
            "session_id": session_id,
            "teacher_id": teacher_id
        })
        
        while True:
            # Receive message
            data = await websocket.receive_text()
            
            try:
                message = json.loads(data)
            except json.JSONDecodeError:
                await websocket.send_json({
                    "type": "error",
                    "message": "Invalid JSON"
                })
                continue
            
            msg_type = message.get("type")
            
            # Handle init message
            if msg_type == "init":
                if message.get("session_id"):
                    # Update session tracking
                    old_session = session_id
                    session_id = message.get("session_id")
                    teacher_id = message.get("teacher_id", teacher_id)
                    
                    manager.disconnect(old_session)
                    manager.active_connections[session_id] = websocket
                    
                await websocket.send_json({
                    "type": "session_updated",
                    "session_id": session_id,
                    "teacher_id": teacher_id
                })
                continue
            
            # Handle chat message
            if msg_type == "message":
                content = message.get("content", "").strip()
                
                if not content:
                    await websocket.send_json({
                        "type": "error",
                        "message": "Empty message"
                    })
                    continue
                
                # Send stream start
                await websocket.send_json({
                    "type": "stream_start"
                })
                
                # Stream response
                full_response = ""
                
                try:
                    async for chunk in teacher_agent.stream_chat(
                        message=content,
                        session_id=session_id,
                        teacher_id=teacher_id,
                    ):
                        chunk_type = chunk.get("type")
                        
                        if chunk_type == "content":
                            text = chunk.get("content", "")
                            full_response += text
                            await websocket.send_json({
                                "type": "content",
                                "text": text
                            })
                            
                        elif chunk_type == "tool_start":
                            await websocket.send_json({
                                "type": "tool_start",
                                "tool": chunk.get("tool")
                            })
                            
                        elif chunk_type == "tool_end":
                            await websocket.send_json({
                                "type": "tool_end",
                                "tool": chunk.get("tool")
                            })
                            
                        elif chunk_type == "error":
                            await websocket.send_json({
                                "type": "error",
                                "message": chunk.get("content")
                            })
                        elif chunk_type == "interrupt":
                            text = chunk.get("content", "")
                            full_response += text
                            await websocket.send_json({
                                "type": "content",
                                "text": text
                            })
                    
                    # Send completion
                    await websocket.send_json({
                        "type": "stream_end",
                        "full_response": full_response
                    })
                    
                except Exception as e:
                    logger.error(f"Stream error: {e}")
                    await websocket.send_json({
                        "type": "error",
                        "message": str(e)
                    })
            
            else:
                await websocket.send_json({
                    "type": "error",
                    "message": f"Unknown message type: {msg_type}"
                })
    
    except WebSocketDisconnect:
        manager.disconnect(session_id)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(session_id)
