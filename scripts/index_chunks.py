"""
Index Book Chunks into Qdrant.
Run this script once to populate the vector database with book content.
"""
import sys
import os
import json

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qdrant_client.http.models import PointStruct
from app.config import settings
from app.db.qdrant import qdrant_service
from app.services.embeddings import embedding_service


def index_book_chunks(json_path: str, force: bool = False):
    """
    Index book chunks from JSON file into Qdrant.
    
    Expected JSON format:
    [
        {
            "chunkId": "c15",
            "content": "...",
            "pageSpan": {"pageStart": 20, "pageEnd": 20},
            ...
        },
        ...
    ]
    
    Args:
        json_path: Path to the chunks.json file
        force: If True, re-index even if data already exists
    """
    # Check if already indexed
    try:
        info = qdrant_service.get_collection_info(settings.COLLECTION_BOOK_CHUNKS)
        existing_count = info.get('points_count', 0)
        if existing_count > 0 and not force:
            print(f"Book chunks already indexed ({existing_count} points in Qdrant). Skipping...")
            print("Use --force flag to re-index.")
            return
    except Exception:
        # Collection doesn't exist yet
        existing_count = 0
    
    print(f"Loading chunks from: {json_path}")
    
    # Load chunks
    with open(json_path, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    print(f"Loaded {len(chunks)} chunks")
    
    # Ensure collection exists (recreate if forcing)
    qdrant_service.ensure_collection(settings.COLLECTION_BOOK_CHUNKS, recreate=force)
    
    # Process chunks
    print("Generating embeddings (this may take a few minutes)...")
    
    # Extract content for embedding
    contents = [chunk.get("content", "") for chunk in chunks]
    
    # Generate embeddings in batches
    batch_size = 32
    all_embeddings = []
    
    for i in range(0, len(contents), batch_size):
        batch = contents[i:i + batch_size]
        batch_embeddings = embedding_service.embed_batch(batch)
        all_embeddings.extend(batch_embeddings)
        print(f"  Processed {min(i + batch_size, len(contents))}/{len(contents)} chunks")
    
    # Create Qdrant points
    points = []
    for i, (chunk, embedding) in enumerate(zip(chunks, all_embeddings)):
        chunk_id = chunk.get("chunkId", f"c{i}")
        content = chunk.get("content", "")
        page_span = chunk.get("pageSpan", {})
        
        point = PointStruct(
            id=i,  # Use integer ID
            vector=embedding,
            payload={
                "chunk_id": chunk_id,
                "content": content,
                "content_preview": content[:500] if len(content) > 500 else content,
                "page_start": page_span.get("pageStart"),
                "page_end": page_span.get("pageEnd"),
                "word_count": len(content.split()),
            }
        )
        points.append(point)
    
    # Upsert to Qdrant
    if points:
        print("Uploading to Qdrant...")
        qdrant_service.upsert_points(settings.COLLECTION_BOOK_CHUNKS, points)
    else:
        print("No chunks to upload to Qdrant")
    
    # Print summary
    print("\n=== Indexing Summary ===")
    print(f"Total chunks indexed: {len(points)}")
    
    # Get collection info
    info = qdrant_service.get_collection_info(settings.COLLECTION_BOOK_CHUNKS)
    print(f"Collection: {info['name']}")
    print(f"Points count: {info['points_count']}")
    
    # Sample content
    print("\n=== Sample Chunks ===")
    for i in range(min(3, len(chunks))):
        chunk = chunks[i]
        print(f"\n{chunk['chunkId']}:")
        print(f"  Pages: {chunk.get('pageSpan', {}).get('pageStart')} - {chunk.get('pageSpan', {}).get('pageEnd')}")
        print(f"  Content: {chunk.get('content', '')[:100]}...")


if __name__ == "__main__":
    # Check multiple possible paths
    possible_paths = [
        # Command line argument
        sys.argv[1] if len(sys.argv) > 1 else None,
        # Same directory as script (primary location)
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "chunks.json"),
        # Docker data directory
        "/app/data/chunks.json",
        # Relative to script (local development - parent directories)
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "chunks.json"
        ),
        # Current directory
        "chunks.json",
    ]
    
    json_path = None
    for path in possible_paths:
        if path and os.path.exists(path):
            json_path = path
            break
    
    if not json_path:
        print("Error: Could not find chunks.json file")
        print("Searched paths:")
        for p in possible_paths:
            if p:
                print(f"  - {p}")
        sys.exit(1)
    
    index_book_chunks(json_path)
    print("\nDone!")
