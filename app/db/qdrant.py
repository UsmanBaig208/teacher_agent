"""
Qdrant Vector Database Client.
Handles connections and operations for vector storage.
"""
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from functools import lru_cache
from typing import Any
import logging

from app.config import settings

logger = logging.getLogger(__name__)


class QdrantService:
    """Service for Qdrant vector database operations."""
    
    def __init__(self):
        api_key = settings.QDRANT_API_KEY if settings.QDRANT_API_KEY else None
        host = (settings.QDRANT_HOST or "").strip()
        url = (settings.QDRANT_URL or "").strip()

        # Support both local host/port and cloud URL-based configuration.
        if not url and host.startswith(("http://", "https://")):
            url = host

        if url:
            self.client = QdrantClient(
                url=url,
                api_key=api_key,
            )
        else:
            self.client = QdrantClient(
                host=host,
                port=settings.QDRANT_PORT,
                api_key=api_key,
            )
        self.embedding_dim = settings.EMBEDDING_DIMENSION  # Use dimension from config
    
    def ensure_collection(self, collection_name: str, recreate: bool = False):
        """Create collection if it doesn't exist, optionally recreate if it exists."""
        collections = self.client.get_collections().collections
        collection_names = [c.name for c in collections]
        
        if collection_name in collection_names:
            if recreate:
                logger.info(f"Deleting existing collection: {collection_name}")
                self.client.delete_collection(collection_name=collection_name)
            else:
                logger.info(f"Collection already exists: {collection_name}")
                return
        
        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=self.embedding_dim,
                distance=Distance.COSINE,
            ),
        )
        logger.info(f"Created collection: {collection_name}")
    
    def upsert_points(
        self, 
        collection_name: str, 
        points: list[PointStruct]
    ):
        """Insert or update points in collection."""
        self.client.upsert(
            collection_name=collection_name,
            points=points,
        )
        logger.info(f"Upserted {len(points)} points to {collection_name}")
    
    def search(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int = 5,
        query_filter: dict | None = None,
        score_threshold: float | None = None,
    ) -> list[dict]:
        """Search for similar vectors."""
        filter_condition = None
        if query_filter:
            must_conditions = []
            for key, value in query_filter.items():
                must_conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchValue(value=value),
                    )
                )
            filter_condition = models.Filter(must=must_conditions)
        
        results = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=limit,
            query_filter=filter_condition,
            score_threshold=score_threshold,
        )
        
        return [
            {
                "id": str(r.id),
                "score": r.score,
                "payload": r.payload,
            }
            for r in results.points
        ]
    
    def delete_collection(self, collection_name: str):
        """Delete a collection."""
        self.client.delete_collection(collection_name=collection_name)
        logger.info(f"Deleted collection: {collection_name}")
    
    def get_collection_info(self, collection_name: str) -> dict:
        """Get collection information."""
        info = self.client.get_collection(collection_name=collection_name)
        return {
            "name": collection_name,
            "points_count": info.points_count,
        }

    def health_check(self) -> dict:
        """Check Qdrant connectivity for startup diagnostics."""
        try:
            collections = self.client.get_collections()
            total = len(getattr(collections, "collections", []) or [])
            return {
                "ok": True,
                "message": f"Connected to Qdrant. Collections visible: {total}",
            }
        except Exception as e:
            return {
                "ok": False,
                "message": f"Qdrant connection failed: {e}",
            }


@lru_cache()
def get_qdrant_service() -> QdrantService:
    """Get cached Qdrant service instance."""
    return QdrantService()


qdrant_service = get_qdrant_service()
