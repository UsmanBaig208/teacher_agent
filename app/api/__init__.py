# API Module
"""
FastAPI application setup.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os
import logging

from app.api.routes import chat_router, chat_sse_router, websocket_router
from app.config import settings
from app.db.mongodb import mongodb_service
from app.db.qdrant import qdrant_service

logger = logging.getLogger(__name__)

# Get the static files directory
STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "static")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    
    app = FastAPI(
        title="Teacher Assessment Agent",
        description="""
        An AI-powered agent that helps teachers create curriculum-aligned assessments.
        
        ## Features
        
        - **LO Discovery**: Find learning outcomes by domain, code, or semantic search
        - **Content Retrieval**: Get relevant book content for assessments
        - **Question Generation**: Create MCQ, short answer, true/false, and fill-in-blank questions
        - **Human-in-the-Loop**: Teacher approval at every critical step
        
        ## API Endpoints
        
        - `POST /api/answer` - Standard request/response chat
        - `GET /api/answer/stream` - Server-Sent Events for streaming
        - `WebSocket /api/answer/ws` - WebSocket for bidirectional communication
        
        ## Frontend
        
        - `/` - Landing page
        - `/rest` - REST API chat interface
        - `/sse` - SSE streaming chat interface
        - `/ws` - WebSocket chat interface
        """,
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc"
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Mount static files
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    
    # Include API routers
    app.include_router(chat_router, prefix="/api", tags=["Chat"])
    app.include_router(chat_sse_router, prefix="/api", tags=["Streaming"])
    app.include_router(websocket_router, prefix="/api", tags=["WebSocket"])
    
    # Frontend routes
    @app.get("/", include_in_schema=False)
    async def landing_page():
        """Serve the landing page."""
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))
    
    @app.get("/rest", include_in_schema=False)
    async def rest_chat_page():
        """Serve the REST API chat page."""
        return FileResponse(os.path.join(STATIC_DIR, "rest.html"))
    
    @app.get("/sse", include_in_schema=False)
    async def sse_chat_page():
        """Serve the SSE streaming chat page."""
        return FileResponse(os.path.join(STATIC_DIR, "sse.html"))
    
    @app.get("/ws", include_in_schema=False)
    async def websocket_chat_page():
        """Serve the WebSocket chat page."""
        return FileResponse(os.path.join(STATIC_DIR, "ws.html"))

    @app.on_event("startup")
    async def startup_dependency_health_checks():
        """Log dependency connectivity status on startup."""
        mongo_status = await mongodb_service.health_check()
        if mongo_status["ok"]:
            logger.info("[Startup] %s", mongo_status["message"])
        else:
            logger.warning("[Startup] %s", mongo_status["message"])

        qdrant_status = qdrant_service.health_check()
        if qdrant_status["ok"]:
            logger.info("[Startup] %s", qdrant_status["message"])
        else:
            logger.warning("[Startup] %s", qdrant_status["message"])
    
    return app


app = create_app()
