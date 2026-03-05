"""
MongoDB Client.
Handles connections and operations for document storage.
"""
from motor.motor_asyncio import AsyncIOMotorClient
from pymongo import MongoClient
from functools import lru_cache
from datetime import datetime, timedelta
from typing import Any
import logging

from app.config import settings

logger = logging.getLogger(__name__)


class MongoDBService:
    """Service for MongoDB operations (async)."""
    
    def __init__(self):
        # Async client for API operations
        self.async_client = AsyncIOMotorClient(settings.MONGODB_URI)
        self.async_db = self.async_client[settings.MONGODB_DB]
        
        # Sync client for scripts
        self.sync_client = MongoClient(settings.MONGODB_URI)
        self.sync_db = self.sync_client[settings.MONGODB_DB]
    
    # ==================== Learning Outcomes ====================
    
    def get_los_collection(self):
        """Get LOs collection (sync)."""
        return self.sync_db[settings.MONGO_COLLECTION_LOS]
    
    async def get_los_collection_async(self):
        """Get LOs collection (async)."""
        return self.async_db[settings.MONGO_COLLECTION_LOS]
    
    async def find_los_by_domain(self, domain_number: int) -> list[dict]:
        """Find LOs by domain number."""
        collection = self.async_db[settings.MONGO_COLLECTION_LOS]
        cursor = collection.find({"domain_number": domain_number})
        return await cursor.to_list(length=100)
    
    async def find_los_by_subdomain(self, subdomain: str) -> list[dict]:
        """Find LOs by subdomain number or name."""
        collection = self.async_db[settings.MONGO_COLLECTION_LOS]
        
        # Try as subdomain number first (e.g., "2.1")
        cursor = collection.find({"subdomain_number": subdomain})
        results = await cursor.to_list(length=100)
        
        if not results:
            # Try as subdomain name (partial match)
            cursor = collection.find({
                "subdomain_name": {"$regex": subdomain, "$options": "i"}
            })
            results = await cursor.to_list(length=100)
        
        return results
    
    async def find_lo_by_code(self, lo_code: str) -> dict | None:
        """Find specific LO by code."""
        collection = self.async_db[settings.MONGO_COLLECTION_LOS]
        return await collection.find_one({"lo_code": lo_code})
    
    async def get_all_los(self) -> list[dict]:
        """Get all learning outcomes."""
        collection = self.async_db[settings.MONGO_COLLECTION_LOS]
        cursor = collection.find({})
        return await cursor.to_list(length=200)
    
    # ==================== Sessions ====================
    
    async def save_session(self, session_id: str, teacher_id: str, state: dict):
        """Save or update session state."""
        collection = self.async_db[settings.MONGO_COLLECTION_SESSIONS]
        await collection.update_one(
            {"_id": session_id, "teacher_id": teacher_id},
            {
                "$set": {
                    "session_id": session_id,  # Ensure session_id field is set
                    "teacher_id": teacher_id,
                    "state": state,
                    "last_active": datetime.utcnow(),
                },
                "$setOnInsert": {
                    "created_at": datetime.utcnow(),
                }
            },
            upsert=True,
        )
        logger.debug(f"Saved session: {session_id}")
    
    async def update_session(
        self,
        session_id: str,
        teacher_id: str,
        updates: dict
    ):
        """Update specific fields in session."""
        collection = self.async_db[settings.MONGO_COLLECTION_SESSIONS]
        updates["session_id"] = session_id  # Ensure session_id field is set
        updates["last_active"] = datetime.utcnow()
        await collection.update_one(
            {"_id": session_id, "teacher_id": teacher_id},
            {
                "$set": updates,
                "$setOnInsert": {
                    "created_at": datetime.utcnow(),
                    "teacher_id": teacher_id,
                }
            },
            upsert=True,
        )
        logger.debug(f"Updated session: {session_id}")
    
    async def get_session(self, session_id: str, teacher_id: str = None) -> dict | None:
        """Get session by ID and optionally teacher_id."""
        collection = self.async_db[settings.MONGO_COLLECTION_SESSIONS]
        query = {"_id": session_id}
        if teacher_id:
            query["teacher_id"] = teacher_id
        return await collection.find_one(query)
    
    async def delete_session(self, session_id: str, teacher_id: str = None):
        """Delete session."""
        collection = self.async_db[settings.MONGO_COLLECTION_SESSIONS]
        query = {"_id": session_id}
        if teacher_id:
            query["teacher_id"] = teacher_id
        await collection.delete_one(query)
        logger.debug(f"Deleted session: {session_id}")
    
    async def cleanup_expired_sessions(self):
        """Remove sessions older than timeout."""
        collection = self.async_db[settings.MONGO_COLLECTION_SESSIONS]
        cutoff = datetime.utcnow() - timedelta(hours=settings.SESSION_TIMEOUT_HOURS)
        result = await collection.delete_many({"last_active": {"$lt": cutoff}})
        if result.deleted_count > 0:
            logger.info(f"Cleaned up {result.deleted_count} expired sessions")
    
    # ==================== Assessments ====================
    
    async def save_assessment(self, assessment: dict) -> str:
        """Save assessment and return ID."""
        collection = self.async_db[settings.MONGO_COLLECTION_ASSESSMENTS]
        assessment["created_at"] = datetime.utcnow()
        result = await collection.insert_one(assessment)
        return str(result.inserted_id)
    
    async def get_teacher_assessments(
        self, 
        teacher_id: str, 
        limit: int = 10
    ) -> list[dict]:
        """Get assessments for a teacher, most recent first."""
        collection = self.async_db[settings.MONGO_COLLECTION_ASSESSMENTS]
        cursor = collection.find(
            {"teacher_id": teacher_id}
        ).sort("created_at", -1).limit(limit)
        return await cursor.to_list(length=limit)
    
    async def get_last_assessment(self, teacher_id: str) -> dict | None:
        """Get most recent assessment for teacher."""
        assessments = await self.get_teacher_assessments(teacher_id, limit=1)
        return assessments[0] if assessments else None

    async def health_check(self) -> dict:
        """Check MongoDB connectivity for startup diagnostics."""
        try:
            await self.async_client.admin.command("ping")
            return {
                "ok": True,
                "message": f"Connected to MongoDB database '{settings.MONGODB_DB}'",
            }
        except Exception as e:
            return {
                "ok": False,
                "message": f"MongoDB connection failed: {e}",
            }


@lru_cache()
def get_mongodb_service() -> MongoDBService:
    """Get cached MongoDB service instance."""
    return MongoDBService()


mongodb_service = get_mongodb_service()
