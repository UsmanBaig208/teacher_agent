"""
Run all indexing scripts.
This script indexes both LOs and book chunks into the databases.

Usage:
    python scripts/run_indexing.py [--los-path PATH] [--chunks-path PATH]
"""
import sys
import os
import argparse

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    # Scripts directory (where data files are located)
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    
    parser = argparse.ArgumentParser(description="Index LOs and book chunks into databases")
    parser.add_argument(
        "--los-path",
        default=os.path.join(scripts_dir, "LO.csv"),
        help="Path to LO.csv file"
    )
    parser.add_argument(
        "--chunks-path",
        default=os.path.join(scripts_dir, "chunks.json"),
        help="Path to chunks.json file"
    )
    parser.add_argument(
        "--skip-los",
        action="store_true",
        help="Skip LO indexing"
    )
    parser.add_argument(
        "--skip-chunks",
        action="store_true",
        help="Skip chunk indexing"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-indexing even if data already exists"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("TEACHER AGENT - DATABASE INDEXING")
    print("=" * 60)
    
    # Validate paths
    if not args.skip_los and not os.path.exists(args.los_path):
        print(f"Error: LO.csv not found at: {args.los_path}")
        sys.exit(1)
    
    if not args.skip_chunks and not os.path.exists(args.chunks_path):
        print(f"Error: chunks.json not found at: {args.chunks_path}")
        sys.exit(1)
    
    # Index LOs
    if not args.skip_los:
        print("\n" + "=" * 60)
        print("STEP 1: Indexing Learning Outcomes")
        print("=" * 60 + "\n")
        
        from scripts.index_los import index_learning_outcomes
        index_learning_outcomes(args.los_path, force=args.force)
    else:
        print("\nSkipping LO indexing (--skip-los flag)")
    
    # Index chunks
    if not args.skip_chunks:
        print("\n" + "=" * 60)
        print("STEP 2: Indexing Book Chunks")
        print("=" * 60 + "\n")
        
        from scripts.index_chunks import index_book_chunks
        index_book_chunks(args.chunks_path, force=args.force)
    else:
        print("\nSkipping chunk indexing (--skip-chunks flag)")
    
    print("\n" + "=" * 60)
    print("INDEXING COMPLETE!")
    print("=" * 60)
    print("\nYou can now start the API server with:")
    print("  uvicorn app.main:app --reload")


if __name__ == "__main__":
    main()
