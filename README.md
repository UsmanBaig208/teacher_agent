# Teacher Assessment Agent

An AI-powered backend that helps teachers create curriculum-aligned assessments using a **multi-agent orchestrated architecture** built with **LangGraph**, **LangChain**, **OpenAI**, **Qdrant**, and **MongoDB**.

## Features

- **Multi-Agent Architecture**: 4 specialized agents orchestrated by a LangGraph StateGraph
- **LO Discovery**: Find learning outcomes by domain, subdomain, code, or semantic search
- **Content Retrieval**: Get relevant book content aligned with selected LOs from Qdrant
- **Question Generation**: Create MCQ, short answer, true/false, and fill-in-blank questions grounded in textbook content
- **Strict Human-in-the-Loop (HITL)**: Teacher approval required at every critical checkpoint
- **Cost-Efficient Routing**: Greetings/farewells use a tiny prompt (~150 tokens) instead of the full agent
- **Session-Aware**: MongoDB-backed sessions track stage progression across conversation turns
- **Structured Output**: Pydantic-validated question generation with per-LO distribution
- **Multiple APIs**: REST, SSE streaming, and WebSocket endpoints

## Architecture

```
User Message
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│                      FastAPI Server                           │
├──────────────────────────────────────────────────────────────┤
│  REST API         │    SSE Stream       │    WebSocket        │
├──────────────────────────────────────────────────────────────┤
│              LangGraph Orchestrator (StateGraph)              │
│                                                               │
│  ┌─────────┐                                                  │
│  │ ROUTER  │─── intent classifier + session stage ──┐         │
│  └─────────┘                                        │         │
│       │                                             │         │
│       ├─ greeting ──► 🤝 Greeting Node              │         │
│       │                  (no tools, ~150 token prompt)         │
│       │                                             │         │
│       ├─ discovery ─► 🔍 Discovery Agent            │         │
│       │                  (11 tools: LO search + memory)       │
│       │                                             │         │
│       ├─ content ───► 📚 Content Agent              │         │
│       │                  (6 tools: chunk retrieval)  │         │
│       │                                             │         │
│       └─ assessment ► 📝 Assessment Agent           │         │
│                          (7 tools: generation + save)│         │
│                                                               │
└──────────────┬──────────────────────┬────────────────────────┘
               ▼                      ▼
        ┌─────────────┐         ┌─────────────┐
        │   Qdrant    │         │   MongoDB   │
        │ vectors/RAG │         │ sessions +  │
        │             │         │ checkpoints │
        └─────────────┘         └─────────────┘
```

### Agent Responsibilities

| Agent | Stage | Tools | Prompt Size |
|-------|-------|-------|-------------|
| 🤝 **Greeting** | — | `get_session_state` (optional) | ~150 tokens |
| 🔍 **Discovery** | Stage 1 | LO search (5) + memory (3) + `save_selected_los` + state (2) | ~400 tokens |
| 📚 **Content** | Stage 2 | Chunk retrieval (3) + `save_approved_chunks` + state (2) | ~350 tokens |
| 📝 **Assessment** | Stage 3–4 | Generation (4) + `save_final_assessment` + state (2) | ~450 tokens |

### Workflow Stages

1. **Discovery** — Teacher describes a topic → agent searches LOs → teacher selects LO codes
2. **Content Retrieval** — Agent retrieves textbook chunks from Qdrant → teacher approves/rejects
3. **Question Generation** — Agent generates grounded questions → teacher approves/edits
4. **Save** — Teacher confirms → assessment saved to MongoDB + Qdrant

### Stage Management

Stage transitions happen inside tools and are persisted in MongoDB:

| Tool Call | Sets Stage To | Next Turn Routes To |
|-----------|--------------|---------------------|
| `save_selected_los` | `los_selected` | Content Agent |
| `save_approved_chunks` | `chunks_approved` | Assessment Agent |
| `save_final_assessment` | `completed` | Assessment Agent |
| `clear_session` | `new` | Discovery Agent |

The router also detects **backward jumps** — if a teacher says "search for different LOs" during any stage, the router overrides and routes back to the Discovery Agent.

### 4. Access the API

- **Swagger Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/api/health
- **Landing Page**: http://localhost:8000/

## API Usage

### REST Chat

```bash
curl -X POST http://localhost:8000/api/answer \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello, I want to create an assessment for Matter and Energy"}'
```

### SSE Streaming

```javascript
const eventSource = new EventSource(
    `http://localhost:8000/api/answer/stream?message=${encodeURIComponent("Hello")}`
);

eventSource.addEventListener('content', (e) => {
    const data = JSON.parse(e.data);
    console.log(data.text);
});

eventSource.addEventListener('done', () => {
    eventSource.close();
});
```

## Human-in-the-Loop Checkpoints

Each agent enforces mandatory approval points:

1. **LO Selection** (Discovery Agent): Teacher selects which LOs to assess
2. **Chunk Approval** (Content Agent): Teacher approves/rejects retrieved textbook content
3. **Question Approval** (Assessment Agent): Teacher approves/revises generated questions
4. **Save Confirmation** (Assessment Agent): Teacher confirms before persisting to DB

No agent proceeds past these checkpoints without explicit teacher input.

## Project Structure

```
teacher_agent/
├── app/
│   ├── agent/
│   │   ├── graph.py              # LangGraph orchestrator (router + 4 agents)
│   │   ├── prompts.py            # Focused prompts for each agent
│   │   ├── utils.py              # Formatting helpers
│   │   ├── state.py              # State schema
│   │   ├── mongo_checkpointer.py # MongoDB checkpointer for LangGraph
│   │   └── tools/
│   │       ├── __init__.py       # Tool groups (DISCOVERY/CONTENT/ASSESSMENT_TOOLS)
│   │       ├── lo_discovery.py   # LO search tools (semantic, domain, code)
│   │       ├── chunk_retrieval.py# Textbook chunk retrieval + refinement
│   │       ├── memory.py         # Past assessments, weak areas
│   │       ├── assessment.py     # Question generation + validation
│   │       └── state_tools.py    # Session state management (save/load/clear)
│   ├── api/
│   │   └── routes/
│   │       ├── chat.py           # REST endpoint
│   │       ├── chat_sse.py       # SSE endpoint
│   │       └── websocket.py      # WebSocket endpoint
│   ├── db/
│   │   ├── mongodb.py            # MongoDB client
│   │   └── qdrant.py             # Qdrant client
│   ├── services/
│   │   ├── embeddings.py         # OpenAI embeddings
│   │   └── llm.py                # OpenAI chat model
│   └── config.py                 # Settings
├── scripts/
│   ├── index_los.py              # Index learning outcomes into Qdrant
│   ├── index_chunks.py           # Index book chunks into Qdrant
│   └── run_indexing.py           # Run all indexing
├── static/                       # Frontend (landing page + chat UIs)
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

## Local Development

### Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Set environment variables
export OPENAI_API_KEY=your_key
export MONGODB_URI=mongodb://localhost:27017
export QDRANT_HOST=localhost
```
# Run app
python main.py
```

## Configuration

| Variable | Description | Default |
|----------|-------------|---------|
| OPENAI_API_KEY | OpenAI API key | Required |
| OPENAI_MODEL | Chat model | gpt-4o-mini |
| QDRANT_HOST | Qdrant host | localhost |
| QDRANT_PORT | Qdrant port | 6333 |
| MONGODB_URI | MongoDB connection string | mongodb://localhost:27017 |
| MONGODB_DB | Database name | teacher_agent |
| DEMO_TEACHER_ID | Fixed teacher ID for demo | demo_teacher_001 |
| HOST | API host | 0.0.0.0 |
| PORT | API port | 8000 |

## License

MIT
