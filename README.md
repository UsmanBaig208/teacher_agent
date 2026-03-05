# Teacher Assessment Agent

An AI-powered agent that helps teachers create curriculum-aligned assessments using LangGraph, Groq, Qdrant, and MongoDB.

## Features

- **LO Discovery**: Find learning outcomes by domain, subdomain, code, or semantic search
- **Content Retrieval**: Get relevant book content aligned with selected LOs
- **Question Generation**: Create MCQ, short answer, true/false, and fill-in-blank questions
- **Human-in-the-Loop**: Teacher approval required at every critical step
- **Multiple APIs**: REST, SSE streaming, and WebSocket endpoints

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Server                         │
├─────────────────────────────────────────────────────────────┤
│  REST API      │    SSE Stream    │    WebSocket            │
├─────────────────────────────────────────────────────────────┤
│                    LangGraph Agent                          │
│  ┌──────────────────────────────────────────────────────┐  │
│  │                  ReAct Agent (Groq)                   │  │
│  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────────┐ │  │
│  │  │   LO    │ │ Content │ │ Memory  │ │  Assessment │ │  │
│  │  │Discovery│ │Retrieval│ │  Tools  │ │    Tools    │ │  │
│  │  └────┬────┘ └────┬────┘ └────┬────┘ └──────┬──────┘ │  │
│  └───────┼──────────┼──────────┼───────────────┼────────┘  │
└──────────┼──────────┼──────────┼───────────────┼────────────┘
           │          │          │               │
           ▼          ▼          ▼               ▼
    ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
    │  Qdrant  │ │  Qdrant  │ │ MongoDB  │ │   Groq   │
    │(LO embd.)│ │ (chunks) │ │(sessions)│ │   LLM    │
    └──────────┘ └──────────┘ └──────────┘ └──────────┘
```

## Quick Start

### Prerequisites

- Docker and Docker Compose
- Groq API key ([Get one here](https://console.groq.com/))

### 1. Setup Environment

```bash
cd teacher_agent

# Copy environment template
cp .env.example .env

# Edit .env and add your GROQ_API_KEY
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

The agent follows a structured workflow with mandatory checkpoints:

1. **LO Discovery** → Agent presents options → **Teacher selects LOs**
2. **Content Retrieval** → Agent shows content → **Teacher approves**
3. **Question Generation** → Agent creates questions → **Teacher reviews/edits**
4. **Finalize** → Agent shows summary → **Teacher confirms save**

The agent will NOT proceed to the next stage without explicit teacher approval.

## Project Structure

```
teacher_agent/
├── app/
│   ├── agent/
│   │   ├── graph.py           # LangGraph agent with system prompt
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
│   │   ├── mongodb.py         # MongoDB client
│   │   └── qdrant.py          # Qdrant client
│   ├── services/
│   │   ├── embeddings.py      # Sentence transformers
│   │   └── llm.py             # Groq LLM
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
| GROQ_API_KEY | Groq API key | Required |
| GROQ_MODEL | Model to use | llama-3.3-70b-versatile |
| QDRANT_HOST | Qdrant host | localhost |
| QDRANT_PORT | Qdrant port | 6333 |
| MONGODB_URI | MongoDB connection string | mongodb://localhost:27017 |
| MONGODB_DB | Database name | teacher_agent |
| DEMO_TEACHER_ID | Fixed teacher ID for demo | demo_teacher_001 |
| HOST | API host | 0.0.0.0 |
| PORT | API port | 8000 |

## License

MIT
