"""
Check MongoDB LangGraph checkpoints.
Verifies that conversation state is being persisted.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.db.mongodb import mongodb_service
from datetime import datetime

collection = mongodb_service.sync_db['langgraph_checkpoints']

print("=" * 60)
print("LANGGRAPH CHECKPOINTS IN MONGODB")
print("=" * 60)

checkpoints = list(collection.find().sort("updated_at", -1))

if not checkpoints:
    print("\n⚠️  No checkpoints found!")
    print("This could mean:")
    print("  1. No conversations have happened yet")
    print("  2. Checkpointing is not working")
    print("\nTry having a conversation first, then run this script again.")
else:
    print(f"\n✅ Found {len(checkpoints)} checkpoint(s)\n")
    
    for i, doc in enumerate(checkpoints, 1):
        thread_id = doc.get('thread_id', 'unknown')
        updated = doc.get('updated_at', datetime.now())
        checkpoint_data = doc.get('checkpoint_data', b'')
        
        print(f"Checkpoint #{i}")
        print(f"  Session ID: {thread_id}")
        print(f"  Last Updated: {updated}")
        print(f"  Data Size: {len(checkpoint_data):,} bytes")
        print(f"  Has Data: {'✅ Yes' if checkpoint_data else '❌ No'}")
        print("-" * 60)

print("\n" + "=" * 60)
print("VERIFICATION STEPS")
print("=" * 60)
print("""
To verify persistence across server restarts:

1. Note a session_id from above (e.g., sse_xyz123)
2. Have a conversation using that session
3. Stop the server (Ctrl+C)
4. Restart: python main.py
5. Open frontend with SAME session_id
6. Ask: "what were we working on?"
7. Agent should remember the conversation!

If agent remembers = ✅ Persistence working!
If agent forgets = ❌ Persistence broken!
""")
