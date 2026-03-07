"""
Chunk Retrieval Tools.
Tools for retrieving relevant textbook content for learning outcomes.
"""
from langchain_core.tools import tool
import asyncio
import logging

from app.config import settings

logger = logging.getLogger(__name__)


def _retrieval_error_message(error_text: str) -> str:
    if "10061" in error_text or "refused" in error_text.lower():
        return (
            "Content retrieval is temporarily unavailable because the vector database "
            "connection failed. Please ensure Qdrant is running and try again."
        )
    return "Failed to retrieve content. Please try again."


async def _retrieve_chunks_for_single_lo(
    lo_code: str,
    max_chunks: int = 5
) -> list[dict]:
    """Internal function to retrieve chunks for a single LO."""
    from app.db.qdrant import qdrant_service
    from app.db.mongodb import mongodb_service
    from app.services.embeddings import embedding_service
    
    # Get LO details
    lo = await mongodb_service.find_lo_by_code(lo_code)
    if not lo:
        return []
    
    # Create search query from LO description
    query_text = f"{lo.get('description', '')} {lo.get('subdomain_name', '')}"
    query_embedding = embedding_service.embed(query_text)
    
    # Search for relevant chunks
    results = qdrant_service.search(
        collection_name=settings.COLLECTION_BOOK_CHUNKS,
        query_vector=query_embedding,
        limit=max_chunks,
        score_threshold=0.5,  # Raised from 0.3 — only return genuinely relevant chunks
    )
    
    chunks = []
    for r in results:
        chunks.append({
            "chunk_id": r["payload"].get("chunk_id"),
            "content": r["payload"].get("content"),
            "content_preview": r["payload"].get("content_preview", r["payload"].get("content", "")[:500]),
            "page_start": r["payload"].get("page_start"),
            "page_end": r["payload"].get("page_end"),
            "relevance_score": round(r["score"], 3),
        })
    
    return chunks


@tool
async def retrieve_chunks_for_lo(lo_code: str, max_chunks: int = 5) -> dict:
    """
    Retrieve relevant textbook content for a single learning outcome.
    
    Use this when teacher has selected ONE specific LO and you need to get
    the relevant textbook content for it.
    
    Args:
        lo_code: The LO code like "6.5.2.1.1"
        max_chunks: Maximum number of chunks to return (default 5)
    
    Returns:
        Dict with chunks and metadata, or error message
    """
    try:
        from app.db.mongodb import mongodb_service
        
        # Normalize LO code
        if not lo_code.startswith("6.5"):
            lo_code = f"6.5.{lo_code}"
        
        # Get LO details
        lo = await mongodb_service.find_lo_by_code(lo_code)
        if not lo:
            return {
                "success": False,
                "message": f"Learning outcome '{lo_code}' not found",
            }
        
        # Retrieve chunks
        chunks = await _retrieve_chunks_for_single_lo(lo_code, max_chunks)
        
        if not chunks:
            return {
                "success": False,
                "lo_code": lo_code,
                "lo_description": lo.get("description"),
                "chunks": [],
                "message": (
                    f"No relevant textbook content found for LO '{lo_code}' "
                    f"({lo.get('description', 'N/A')}) above the similarity threshold. "
                    "The source material does not appear to cover this learning outcome. "
                    "Inform the teacher that assessment generation cannot proceed without "
                    "matching content — do NOT generate questions using external knowledge."
                ),
            }
        
        return {
            "success": True,
            "lo_code": lo_code,
            "lo_description": lo.get("description"),
            "total_chunks": len(chunks),
            "chunks": chunks,
        }
        
    except Exception as e:
        logger.error(f"Error in retrieve_chunks_for_lo: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": _retrieval_error_message(str(e))
        }


@tool
async def retrieve_chunks_for_multiple_los(
    lo_codes: list[str],
    max_per_lo: int = 3,
    max_total: int = 15
) -> dict:
    """
    Retrieve textbook content for multiple learning outcomes efficiently.
    
    This tool uses a smart retrieval strategy:
    1. Fetches content for all LOs in parallel
    2. Deduplicates chunks that appear for multiple LOs
    3. Prioritizes chunks that cover multiple LOs
    4. Ensures each LO has minimum coverage
    
    Use this when teacher has selected MULTIPLE LOs and you need content for all of them.
    
    Args:
        lo_codes: List of LO codes like ["6.5.2.1.1", "6.5.2.1.2"]
        max_per_lo: Maximum chunks per LO (default 3)
        max_total: Maximum total chunks (default 15)
    
    Returns:
        Dict mapping each LO to its relevant chunks
    """
    try:
        from app.db.mongodb import mongodb_service
        
        # Normalize LO codes
        normalized_codes = []
        for code in lo_codes:
            if not code.startswith("6.5"):
                code = f"6.5.{code}"
            normalized_codes.append(code)
        
        # Validate all LOs exist
        valid_los = []
        invalid_los = []
        for code in normalized_codes:
            lo = await mongodb_service.find_lo_by_code(code)
            if lo:
                valid_los.append({
                    "lo_code": code,
                    "description": lo.get("description"),
                    "subdomain_name": lo.get("subdomain_name"),
                })
            else:
                invalid_los.append(code)
        
        if invalid_los:
            logger.warning(f"Invalid LO codes: {invalid_los}")
        
        if not valid_los:
            return {
                "success": False,
                "message": "No valid learning outcomes found",
                "invalid_codes": invalid_los,
            }
        
        # Parallel retrieval for all LOs
        tasks = [
            _retrieve_chunks_for_single_lo(lo["lo_code"], max_per_lo + 2)  # Get extra for dedup
            for lo in valid_los
        ]
        results = await asyncio.gather(*tasks)
        
        # Track all chunks and their LO coverage
        all_chunks = {}  # chunk_id -> {chunk_data, los: set, max_score}
        
        for lo, chunks in zip(valid_los, results):
            for chunk in chunks:
                chunk_id = chunk["chunk_id"]
                if chunk_id in all_chunks:
                    all_chunks[chunk_id]["los"].add(lo["lo_code"])
                    all_chunks[chunk_id]["max_score"] = max(
                        all_chunks[chunk_id]["max_score"],
                        chunk["relevance_score"]
                    )
                else:
                    all_chunks[chunk_id] = {
                        "chunk": chunk,
                        "los": {lo["lo_code"]},
                        "max_score": chunk["relevance_score"],
                    }
        
        # Calculate final scores with coverage bonus
        for chunk_id, data in all_chunks.items():
            coverage_bonus = len(data["los"]) * 0.1
            data["final_score"] = data["max_score"] + coverage_bonus
        
        # Balanced selection: ensure minimum per LO, then fill with best
        result_chunks = {lo["lo_code"]: [] for lo in valid_los}
        used_chunks = set()
        
        # First pass: Ensure each LO has at least 2 chunks
        for lo in valid_los:
            lo_code = lo["lo_code"]
            lo_chunks = [
                (cid, data) for cid, data in all_chunks.items()
                if lo_code in data["los"] and cid not in used_chunks
            ]
            lo_chunks.sort(key=lambda x: x[1]["final_score"], reverse=True)
            
            for cid, data in lo_chunks[:2]:
                result_chunks[lo_code].append(data["chunk"])
                used_chunks.add(cid)
        
        # Second pass: Fill remaining slots with highest scoring chunks
        remaining = [
            (cid, data) for cid, data in all_chunks.items()
            if cid not in used_chunks
        ]
        remaining.sort(key=lambda x: x[1]["final_score"], reverse=True)
        
        total_used = len(used_chunks)
        for cid, data in remaining:
            if total_used >= max_total:
                break
            # Add to the LO with fewest chunks
            target_lo = min(data["los"], key=lambda lo: len(result_chunks.get(lo, [])))
            if target_lo in result_chunks and len(result_chunks[target_lo]) < max_per_lo:
                result_chunks[target_lo].append(data["chunk"])
                total_used += 1
        
        # Format output
        formatted_results = []
        total_chunks = 0
        for lo in valid_los:
            lo_code = lo["lo_code"]
            chunks = result_chunks.get(lo_code, [])
            total_chunks += len(chunks)
            formatted_results.append({
                "lo_code": lo_code,
                "lo_description": lo["description"],
                "chunk_count": len(chunks),
                "chunks": chunks,
            })
        
        return {
            "success": True,
            "total_los": len(valid_los),
            "total_chunks": total_chunks,
            "invalid_codes": invalid_los if invalid_los else None,
            "results": formatted_results,
        }
        
    except Exception as e:
        logger.error(f"Error in retrieve_chunks_for_multiple_los: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": _retrieval_error_message(str(e))
        }


@tool
async def refine_chunk_search(
    lo_codes: list[str],
    rejection_reason: str,
    excluded_chunk_ids: list[str] | None = None,
    max_chunks: int = 5,
    score_threshold: float = 0.4,
) -> dict:
    """
    Re-search for textbook content after the teacher rejected previous results.

    This is the REFINEMENT tool. Use it when:
    - The teacher says the retrieved content is not relevant enough
    - The teacher provides feedback explaining WHY the chunks were unsuitable
    - You need to fetch alternative content that better matches the teacher's intent

    HOW IT WORKS:
    1. Takes the teacher's rejection reason and uses it to BUILD A NEW search query
       that combines the LO description with the feedback context.
    2. Excludes any chunk IDs the teacher has already seen / rejected.
    3. Uses a lower score threshold so broader results can surface.
    4. Retrieves more candidate chunks and re-ranks them using a composite
       score that rewards alignment with the teacher's feedback.

    Args:
        lo_codes: LO codes to refine search for (e.g. ["6.5.2.1.1"])
        rejection_reason: The teacher's explanation of why the previous chunks
                          were not suitable (e.g. "I need content about chemical
                          reactions, not physical properties")
        excluded_chunk_ids: Chunk IDs from previous results to exclude
        max_chunks: Maximum chunks to return per LO (default 5)
        score_threshold: Minimum relevance threshold – lower means broader
                         search (default 0.25, vs 0.3 for normal search)

    Returns:
        Dict with refined chunks per LO, search metadata, and guidance
    """
    try:
        from app.db.qdrant import qdrant_service
        from app.db.mongodb import mongodb_service
        from app.services.embeddings import embedding_service

        if not lo_codes:
            return {
                "success": False,
                "message": "No LO codes provided. Specify which LOs to refine."
            }

        if not rejection_reason or not rejection_reason.strip():
            return {
                "success": False,
                "message": (
                    "A rejection reason is required so I can adjust the search. "
                    "Ask the teacher what they didn't like about the previous content."
                ),
            }

        excluded = set(excluded_chunk_ids or [])

        # Normalize LO codes
        normalized = []
        for code in lo_codes:
            if not code.startswith("6.5"):
                code = f"6.5.{code}"
            normalized.append(code)

        refined_results = []
        total_new_chunks = 0

        for lo_code in normalized:
            lo = await mongodb_service.find_lo_by_code(lo_code)
            if not lo:
                refined_results.append({
                    "lo_code": lo_code,
                    "error": f"LO '{lo_code}' not found",
                    "chunks": [],
                })
                continue

            lo_desc = lo.get("description", "")
            subdomain = lo.get("subdomain_name", "")

            # ── Build a refined query that fuses LO context + teacher feedback ──
            refined_query = (
                f"{lo_desc}. {subdomain}. "
                f"The teacher specifically wants: {rejection_reason}"
            )

            refined_embedding = embedding_service.embed(refined_query)

            # Fetch more candidates than needed so we can filter & re-rank
            fetch_limit = max_chunks * 3 if excluded else max_chunks * 2

            raw_results = qdrant_service.search(
                collection_name=settings.COLLECTION_BOOK_CHUNKS,
                query_vector=refined_embedding,
                limit=fetch_limit,
                score_threshold=score_threshold,
            )

            # ── Filter out excluded chunks ──
            filtered = [
                r for r in raw_results
                if r["payload"].get("chunk_id") not in excluded
            ]

            # ── Re-rank: boost chunks whose content tokens overlap with feedback ──
            feedback_tokens = set(rejection_reason.lower().split())
            for item in filtered:
                content_tokens = set(item["payload"].get("content", "").lower().split())
                overlap = len(feedback_tokens & content_tokens)
                # Small bonus proportional to keyword overlap
                item["adjusted_score"] = item["score"] + (overlap * 0.02)

            filtered.sort(key=lambda x: x["adjusted_score"], reverse=True)

            # Take top-N after re-ranking
            top_chunks = filtered[:max_chunks]

            chunks_out = []
            for r in top_chunks:
                chunks_out.append({
                    "chunk_id": r["payload"].get("chunk_id"),
                    "content": r["payload"].get("content"),
                    "content_preview": r["payload"].get(
                        "content_preview",
                        r["payload"].get("content", "")[:500],
                    ),
                    "page_start": r["payload"].get("page_start"),
                    "page_end": r["payload"].get("page_end"),
                    "relevance_score": round(r["adjusted_score"], 3),
                })

            total_new_chunks += len(chunks_out)
            refined_results.append({
                "lo_code": lo_code,
                "lo_description": lo_desc,
                "chunk_count": len(chunks_out),
                "chunks": chunks_out,
            })

        return {
            "success": True,
            "refined": True,
            "feedback_used": rejection_reason,
            "excluded_count": len(excluded),
            "total_new_chunks": total_new_chunks,
            "results": refined_results,
            "guidance": (
                "Present these refined results to the teacher. "
                "If still not satisfactory, call refine_chunk_search again "
                "with updated rejection_reason and the new excluded_chunk_ids."
            ),
        }

    except Exception as e:
        logger.error(f"Error in refine_chunk_search: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": _retrieval_error_message(str(e))
        }
