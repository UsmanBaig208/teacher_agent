"""
Fix MongoDB sessions collection - remove duplicate null session_id entries.
Run this once if you encounter duplicate key errors.
"""
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.db.mongodb import mongodb_service
import asyncio


async def fix_sessions():
    """Fix sessions collection by removing documents with null session_id."""
    print("Fixing sessions collection...")
    
    # Get sync collection
    collection = mongodb_service.sync_db['sessions']
    
    # Remove all documents with null session_id
    result = collection.delete_many({"session_id": None})
    print(f"Deleted {result.deleted_count} sessions with null session_id")
    
    # Update any remaining documents to ensure session_id matches _id
    count = 0
    for doc in collection.find({}):
        if doc.get('session_id') != doc.get('_id'):
            collection.update_one(
                {'_id': doc['_id']},
                {'$set': {'session_id': doc['_id']}}
            )
            count += 1
    
    if count > 0:
        print(f"Updated {count} sessions to ensure session_id matches _id")
    
    print("Sessions collection fixed!")
    print("\nNote: If you still see errors, you may need to drop and recreate the unique index:")
    print("  db.sessions.dropIndex('session_id_1')")


if __name__ == "__main__":
    asyncio.run(fix_sessions())
