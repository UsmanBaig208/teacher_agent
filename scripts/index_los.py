"""
Index Learning Outcomes into MongoDB and Qdrant.
Run this script once to populate the databases with LO data.
"""
import sys
import os
import csv
import re

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qdrant_client.http.models import PointStruct
from app.config import settings
from app.db.qdrant import qdrant_service
from app.db.mongodb import mongodb_service
from app.services.embeddings import embedding_service


def parse_lo_code(text: str) -> str | None:
    """Extract LO code like 6.5.2.1.1 from text."""
    # Pattern: 6.5.X.X.X where X is digits
    match = re.search(r'6\.5\.\d+\.\d+\.\d+', text)
    if match:
        return match.group(0)
    return None


def parse_domain_info(domain_text: str) -> dict:
    """
    Parse domain text like:
    'Domain 2: Physical Sciences. Subdomain 2.1: Matter and its Interactions'
    
    Returns dict with domain_number, domain_name, subdomain_number, subdomain_name
    """
    result = {
        "domain_number": None,
        "domain_name": None,
        "subdomain_number": None,
        "subdomain_name": None,
    }
    
    # Parse domain
    domain_match = re.search(r'Domain\s+(\d+):\s*([^.]+)', domain_text)
    if domain_match:
        result["domain_number"] = int(domain_match.group(1))
        result["domain_name"] = domain_match.group(2).strip()
    
    # Parse subdomain
    subdomain_match = re.search(r'Subdomain\s+([\d.]+):\s*(.+?)(?:\.|$)', domain_text)
    if subdomain_match:
        result["subdomain_number"] = subdomain_match.group(1).strip()
        result["subdomain_name"] = subdomain_match.group(2).strip()
    
    return result


def clean_lo_description(text: str) -> str:
    """Remove LO code prefix and 'Learning Outcome' prefix from description."""
    # Remove "Learning Outcome X.X.X.X.X:" prefix
    text = re.sub(r'^Learning Outcome\s+\d+\.\d+\.\d+\.\d+\.\d+[:\s]*', '', text)
    # Remove standalone LO code prefix
    text = re.sub(r'^\d+\.\d+\.\d+\.\d+\.\d+[:\s]*', '', text)
    return text.strip()


def index_learning_outcomes(csv_path: str, force: bool = False):
    """
    Index learning outcomes from CSV file.
    
    Expected CSV format:
    Domain,Learning Outcome
    "Domain X: Name. Subdomain X.X: Name","6.5.X.X.X Description..."
    
    Args:
        csv_path: Path to the LO.csv file
        force: If True, re-index even if data already exists
    """
    # Get MongoDB collection
    los_collection = mongodb_service.get_los_collection()
    
    # Check if already indexed
    existing_count = los_collection.count_documents({})
    if existing_count > 0 and not force:
        print(f"LOs already indexed ({existing_count} documents in MongoDB). Skipping...")
        print("Use --force flag to re-index.")
        return
    
    print(f"Loading LOs from: {csv_path}")
    
    # Ensure Qdrant collection exists (recreate if forcing)
    qdrant_service.ensure_collection(settings.COLLECTION_LO_EMBEDDINGS, recreate=force)
    
    # Clear existing data if force re-indexing
    if existing_count > 0:
        los_collection.delete_many({})
        print("Cleared existing LO data from MongoDB")
    
    # Read and process CSV
    los = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Find the header line (skip malformed lines at start)
    header_idx = 0
    for i, line in enumerate(lines):
        if 'Domain' in line and 'Learning Outcome' in line:
            header_idx = i
            break
    
    # Parse CSV starting from header
    import io
    csv_content = ''.join(lines[header_idx:])
    reader = csv.DictReader(io.StringIO(csv_content))
    
    for row in reader:
        domain_text = row.get('Domain', '')
        lo_text = row.get('Learning Outcome', '')
        
        if not domain_text or not lo_text:
            continue
        
        # Parse domain info
        domain_info = parse_domain_info(domain_text)
        
        # Parse LO code
        lo_code = parse_lo_code(lo_text)
        if not lo_code:
            print(f"Warning: Could not parse LO code from: {lo_text[:50]}...")
            continue
        
        # Clean description
        description = clean_lo_description(lo_text)
        
        lo_doc = {
            "_id": lo_code,
            "lo_code": lo_code,
            "domain_number": domain_info["domain_number"],
            "domain_name": domain_info["domain_name"],
            "subdomain_number": domain_info["subdomain_number"],
            "subdomain_name": domain_info["subdomain_name"],
            "description": description,
            "full_text": f"{domain_text}. {lo_text}",
        }
        los.append(lo_doc)
    
    print(f"Parsed {len(los)} learning outcomes")
    
    # Insert into MongoDB
    if los:
        los_collection.insert_many(los)
        print(f"Inserted {len(los)} LOs into MongoDB")
    
    # Generate embeddings and insert into Qdrant
    print("Generating embeddings...")
    
    # Prepare texts for embedding (use full context for better retrieval)
    texts = [lo["full_text"] for lo in los]
    embeddings = embedding_service.embed_batch(texts)
    
    # Create Qdrant points
    points = []
    for i, (lo, embedding) in enumerate(zip(los, embeddings)):
        point = PointStruct(
            id=i,  # Use integer ID for Qdrant
            vector=embedding,
            payload={
                "lo_code": lo["lo_code"],
                "domain_number": lo["domain_number"],
                "domain_name": lo["domain_name"],
                "subdomain_number": lo["subdomain_number"],
                "subdomain_name": lo["subdomain_name"],
                "description": lo["description"],
            }
        )
        points.append(point)
    
    # Upsert to Qdrant
    if points:
        qdrant_service.upsert_points(settings.COLLECTION_LO_EMBEDDINGS, points)
        print(f"Indexed {len(points)} LO embeddings into Qdrant")
    else:
        print("No LO embeddings to index into Qdrant")
    
    # Print summary
    print("\n=== Indexing Summary ===")
    print(f"Total LOs indexed: {len(los)}")
    
    # Group by domain
    domains = {}
    for lo in los:
        d = lo["domain_number"]
        if d not in domains:
            domains[d] = []
        domains[d].append(lo)
    
    for d_num in sorted(domains.keys()):
        d_los = domains[d_num]
        d_name = d_los[0]["domain_name"] if d_los else "Unknown"
        print(f"  Domain {d_num} ({d_name}): {len(d_los)} LOs")


if __name__ == "__main__":
    # Check multiple possible paths
    possible_paths = [
        # Command line argument
        sys.argv[1] if len(sys.argv) > 1 else None,
        # Same directory as script (primary location)
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "LO.csv"),
        # Docker data directory
        "/app/data/LO.csv",
        # Relative to script (local development - parent directories)
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "LO.csv"
        ),
        # Current directory
        "LO.csv",
    ]
    
    csv_path = None
    for path in possible_paths:
        if path and os.path.exists(path):
            csv_path = path
            break
    
    if not csv_path:
        print("Error: Could not find LO.csv file")
        print("Searched paths:")
        for p in possible_paths:
            if p:
                print(f"  - {p}")
        sys.exit(1)
    
    index_learning_outcomes(csv_path)
    print("\nDone!")
