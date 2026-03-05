"""
MongoDB Checkpointer for LangGraph.
Persists conversation state to MongoDB for recovery across server restarts.
"""
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from typing import Optional, Any, AsyncIterator, Iterator, Sequence
import pickle
import logging
from datetime import datetime

from app.db.mongodb import mongodb_service

logger = logging.getLogger(__name__)


class MongoCheckpointer(BaseCheckpointSaver):
    """
    Checkpoint saver that uses MongoDB for persistence.
    Stores LangGraph state in MongoDB for recovery across restarts.
    """
    
    def __init__(self):
        super().__init__()
        self.collection_name = "langgraph_checkpoints"
    
    def put(
        self,
        config: dict,
        checkpoint: dict,
        metadata: dict,
        new_versions: dict,
    ) -> dict:
        """Save a checkpoint to MongoDB."""
        try:
            collection = mongodb_service.sync_db[self.collection_name]
            
            thread_id = config["configurable"].get("thread_id")
            checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
            checkpoint_id = checkpoint.get("id", "")
            
            if not thread_id:
                logger.warning("No thread_id in config, skipping checkpoint save")
                return {"configurable": {"thread_id": thread_id, "checkpoint_id": checkpoint_id, "checkpoint_ns": checkpoint_ns}}
            
            # Serialize checkpoint
            checkpoint_data = pickle.dumps(checkpoint)
            
            doc_id = f"{thread_id}:{checkpoint_ns}" if checkpoint_ns else thread_id
            
            doc = {
                "_id": doc_id,
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
                "checkpoint_data": checkpoint_data,
                "metadata": metadata,
                "updated_at": datetime.utcnow(),
            }
            
            # Upsert the checkpoint
            collection.update_one(
                {"_id": doc_id},
                {"$set": doc},
                upsert=True
            )
            
            logger.debug(f"Saved checkpoint for thread: {thread_id}")
            return {"configurable": {"thread_id": thread_id, "checkpoint_id": checkpoint_id, "checkpoint_ns": checkpoint_ns}}
            
        except Exception as e:
            logger.error(f"Error saving checkpoint: {e}", exc_info=True)
            return config
    
    async def aput(
        self,
        config: dict,
        checkpoint: dict,
        metadata: dict,
        new_versions: dict,
    ) -> dict:
        """Async save a checkpoint to MongoDB."""
        try:
            collection = mongodb_service.async_db[self.collection_name]
            
            thread_id = config["configurable"].get("thread_id")
            checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
            checkpoint_id = checkpoint.get("id", "")
            
            if not thread_id:
                logger.warning("No thread_id in config, skipping checkpoint save")
                return {"configurable": {"thread_id": thread_id, "checkpoint_id": checkpoint_id, "checkpoint_ns": checkpoint_ns}}
            
            # Serialize checkpoint
            checkpoint_data = pickle.dumps(checkpoint)
            
            doc_id = f"{thread_id}:{checkpoint_ns}" if checkpoint_ns else thread_id
            
            doc = {
                "_id": doc_id,
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
                "checkpoint_data": checkpoint_data,
                "metadata": metadata,
                "updated_at": datetime.utcnow(),
            }
            
            # Upsert the checkpoint
            await collection.update_one(
                {"_id": doc_id},
                {"$set": doc},
                upsert=True
            )
            
            logger.debug(f"Saved checkpoint for thread: {thread_id}")
            return {"configurable": {"thread_id": thread_id, "checkpoint_id": checkpoint_id, "checkpoint_ns": checkpoint_ns}}
            
        except Exception as e:
            logger.error(f"Error saving checkpoint: {e}", exc_info=True)
            return config
    
    def get_tuple(self, config: dict) -> Optional[CheckpointTuple]:
        """Load a checkpoint tuple from MongoDB."""
        try:
            collection = mongodb_service.sync_db[self.collection_name]
            
            thread_id = config["configurable"].get("thread_id")
            checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
            
            if not thread_id:
                return None
            
            doc_id = f"{thread_id}:{checkpoint_ns}" if checkpoint_ns else thread_id
            doc = collection.find_one({"_id": doc_id})
            
            if not doc:
                logger.debug(f"No checkpoint found for thread: {thread_id}")
                return None
            
            # Deserialize checkpoint
            checkpoint = pickle.loads(doc["checkpoint_data"])
            metadata = doc.get("metadata", {})
            checkpoint_id = doc.get("checkpoint_id", "")
            
            result_config = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            }
            
            logger.debug(f"Loaded checkpoint for thread: {thread_id}")
            return CheckpointTuple(
                config=result_config,
                checkpoint=checkpoint,
                metadata=metadata,
                parent_config=None,
                pending_writes=[],
            )
            
        except Exception as e:
            logger.error(f"Error loading checkpoint: {e}", exc_info=True)
            return None
    
    async def aget_tuple(self, config: dict) -> Optional[CheckpointTuple]:
        """Async load a checkpoint tuple from MongoDB."""
        try:
            collection = mongodb_service.async_db[self.collection_name]
            
            thread_id = config["configurable"].get("thread_id")
            checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
            
            if not thread_id:
                return None
            
            doc_id = f"{thread_id}:{checkpoint_ns}" if checkpoint_ns else thread_id
            doc = await collection.find_one({"_id": doc_id})
            
            if not doc:
                logger.debug(f"No checkpoint found for thread: {thread_id}")
                return None
            
            # Deserialize checkpoint
            checkpoint = pickle.loads(doc["checkpoint_data"])
            metadata = doc.get("metadata", {})
            checkpoint_id = doc.get("checkpoint_id", "")
            
            result_config = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            }
            
            logger.debug(f"Loaded checkpoint for thread: {thread_id}")
            return CheckpointTuple(
                config=result_config,
                checkpoint=checkpoint,
                metadata=metadata,
                parent_config=None,
                pending_writes=[],
            )
            
        except Exception as e:
            logger.error(f"Error loading checkpoint: {e}", exc_info=True)
            return None
    
    def list(self, config: dict, **kwargs) -> Iterator[CheckpointTuple]:
        """List checkpoints."""
        # Return empty iterator for simplicity
        return iter([])
    
    async def alist(self, config: dict, **kwargs) -> AsyncIterator[CheckpointTuple]:
        """Async list checkpoints."""
        # Return empty async iterator
        return
        yield  # Makes this an async generator
    
    async def aput_writes(self, config: dict, writes: Sequence[tuple], task_id: str) -> None:
        """Async put writes - required by LangGraph."""
        # For simple implementation, we don't need to handle writes separately
        # They'll be captured in the checkpoint
        pass


def get_mongo_checkpointer() -> MongoCheckpointer:
    """Get MongoDB checkpointer instance."""
    return MongoCheckpointer()
