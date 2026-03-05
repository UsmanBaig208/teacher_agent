# Teacher Assessment Agent

An AI-powered backend that helps teachers create curriculum-aligned assessments using **LangGraph**, **LangChain**, **OpenAI**, **Qdrant**, and **MongoDB**.

## Features

- **LO Discovery**: Find learning outcomes by domain, subdomain, code, or semantic search
- **Content Retrieval**: Get relevant book content aligned with selected LOs
- **Question Generation**: Create MCQ, short answer, true/false, and fill-in-blank questions
- **Strict Human-in-the-Loop (HITL)**: Deterministic approval checkpoints with LangGraph interrupts
- **Stage-based State Machine**: Explicit graph stages for discovery, retrieval, generation, review, and save
- **Professional Conversational Handling**: Greeting/farewell/general question routing with state-aware responses
- **Structured Output**: Pydantic-validated question generation output
- **Startup Dependency Checks**: MongoDB and Qdrant connectivity checks logged at app startup
- **Multiple APIs**: REST, SSE streaming, and WebSocket endpoints

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Server                         │
├─────────────────────────────────────────────────────────────┤
│  REST API      │    SSE Stream    │    WebSocket            │
├─────────────────────────────────────────────────────────────┤
│                LangGraph State Machine                      │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ router -> stage_gate -> discovery/retrieval/...      │   │
│  │   - lo_discovery_agent (+ LO tools loop)             │   │
│  │   - lo_approval                                       │   │
│  │   - chunk_retrieval / refine_chunks                  │   │
│  │   - chunk_approval (interrupt)                       │   │
│  │   - question_gen / question_approval (interrupt)     │   │
│  │   - save_assessment (interrupt)                      │   │
│  └──────────────────────────────────────────────────────┘   │
└──────────────┬──────────────────────┬────────────────────────┘
               ▼                      ▼
        ┌─────────────┐         ┌─────────────┐
        │   Qdrant    │         │   MongoDB   │
        │ vectors/RAG │         │ sessions +  │
        │             │         │ checkpoints │
        └─────────────┘         └─────────────┘
```

### Workflow Stages

1. `discovery` - discover and present LO options  
2. `retrieval` - retrieve/refine textbook chunks for selected LOs  
3. `generation` - generate structured draft questions  
4. `review` - human approval loop for chunks/questions  
5. `save` - final approval and persistence  

## Quick Start

### Prerequisites

- Docker and Docker Compose
- OpenAI API key

### 1. Setup Environment

```bash
cd teacher_agent

# Copy environment template
cp .env.example .env

# Edit .env and add your OPENAI_API_KEY
```

### 2. Start Services

```bash
# Start MongoDB, Qdrant, and the app
docker-compose up -d
```

### 3. Index Data

```bash
# Run indexing script (inside container or locally)
docker-compose exec app python scripts/run_indexing.py
```

### 4. Access the API

- **Swagger Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/api/health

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

### WebSocket

```javascript
const ws = new WebSocket('ws://localhost:8000/api/answer/ws');

ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.type === 'content') {
        console.log(data.text);
    }
};

ws.send(JSON.stringify({ type: 'message', content: 'Hello!' }));
```

## Human-in-the-Loop Workflow

The graph enforces mandatory checkpoints with `interrupt()`:

1. **Chunk approval**: teacher approves/rejects retrieved source chunks  
2. **Question approval**: teacher approves/revises generated questions  
3. **Final save approval**: teacher confirms persistence to DB

The agent does not proceed past these stages without explicit teacher input.

## Project Structure

```
teacher_agent/
├── app/
│   ├── agent/
│   │   ├── graph.py           # LangGraph state-machine graph + HITL
│   │   └── tools/             # All agent tools
│   │       ├── lo_discovery.py
│   │       ├── chunk_retrieval.py
│   │       ├── memory.py
│   │       ├── assessment.py
│   │       └── state_tools.py
│   ├── api/
│   │   └── routes/
│   │       ├── chat.py        # REST endpoint
│   │       ├── chat_sse.py    # SSE endpoint
│   │       └── websocket.py   # WebSocket endpoint
│   ├── db/
│   │   ├── mongodb.py         # MongoDB client + startup health check
│   │   └── qdrant.py          # Qdrant client + startup health check
│   ├── services/
│   │   ├── embeddings.py      # OpenAI embeddings
│   │   └── llm.py             # OpenAI chat model
│   └── config.py              # Settings
├── scripts/
│   ├── index_los.py           # Index learning outcomes
│   ├── index_chunks.py        # Index book chunks
│   └── run_indexing.py        # Run all indexing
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
export GROQ_API_KEY=your_key
export MONGODB_URI=mongodb://localhost:27017
export QDRANT_HOST=localhost
```

### Run

```bash
# Start MongoDB and Qdrant (Docker)
docker-compose up -d mongodb qdrant

# Index data
python scripts/run_indexing.py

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
