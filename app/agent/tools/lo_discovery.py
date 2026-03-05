"""
Learning Outcome Discovery Tools.
Tools for searching and retrieving learning outcomes.
"""
from langchain_core.tools import tool
from typing import Literal
import logging

logger = logging.getLogger(__name__)


def _qdrant_unavailable_message(error_text: str) -> str:
    """Human-friendly message when vector DB is unreachable."""
    if "10061" in error_text or "refused" in error_text.lower():
        return (
            "Semantic LO search is temporarily unavailable because the vector database "
            "connection failed. Please ensure Qdrant is running, or use domain/subdomain "
            "LO search for now."
        )
    return "Failed to search learning outcomes. Please try again."


def format_los_as_markdown(los: list[dict], title: str = "Learning Outcomes") -> str:
    """
    Format learning outcomes in a detailed, readable markdown table.
    Addresses requirement: "Presenting this data in more detailed and 
    understandable formats will have a high impact".
    
    Args:
        los: List of LO dictionaries
        title: Header title for the table
    
    Returns:
        Formatted markdown string
    """
    if not los:
        return f"**{title}**: None found"
    
    md = f"\n### {title}\n\n"
    md += "| LO Code | Description | Domain | Subdomain |\n"
    md += "|---------|-------------|---------|-----------|\n"
    
    for lo in los:
        code = lo.get("lo_code", "N/A")
        desc = lo.get("description", "N/A")
        # Truncate long descriptions
        if len(desc) > 80:
            desc = desc[:77] + "..."
        domain = f"D{lo.get('domain_number', '?')}: {lo.get('domain_name', 'N/A')[:20]}"
        subdomain = f"{lo.get('subdomain_number', '?')}: {lo.get('subdomain_name', 'N/A')[:25]}"
        
        md += f"| `{code}` | {desc} | {domain} | {subdomain} |\n"
    
    md += f"\n**Total**: {len(los)} learning outcomes\n"
    return md


@tool
async def search_los_by_domain(domain_number: int) -> dict:
    """
    Search learning outcomes by domain number.
    
    Common domain numbers:
    - Domain 1: Life Sciences (cells, ecosystems, genetics)
    - Domain 2: Physical Sciences (matter, forces, energy, waves, electromagnetism)
    - Domain 3: Earth and Space Sciences (solar system, Earth systems)
    
    Use this when teacher mentions:
    - "Domain 1" or "Domain 2" etc.
    - "Life Sciences" or "Physical Sciences" or "Earth Sciences"
    - Topics that clearly fall into one domain
    
    Args:
        domain_number: The domain number (e.g., 1, 2, 3, etc.)
    
    Returns:
        Dict with list of LOs, formatted markdown, or error message
    """
    try:
        from app.db.mongodb import mongodb_service
        
        # Dynamic validation: check if domain exists in database
        if domain_number < 1:
            return {
                "success": False,
                "message": f"Invalid domain number {domain_number}. Must be positive.",
                "los": []
            }
        
        results = await mongodb_service.find_los_by_domain(domain_number)
        
        if not results:
            return {
                "success": False,
                "message": f"No learning outcomes found for Domain {domain_number}",
                "los": []
            }
        
        # Format results nicely
        formatted_los = []
        subdomains = {}
        
        for lo in results:
            subdomain = lo.get("subdomain_number", "Unknown")
            if subdomain not in subdomains:
                subdomains[subdomain] = {
                    "subdomain_number": subdomain,
                    "subdomain_name": lo.get("subdomain_name", "Unknown"),
                    "los": []
                }
            
            subdomains[subdomain]["los"].append({
                "lo_code": lo.get("lo_code"),
                "description": lo.get("description"),
            })
        
        domain_name = results[0].get("domain_name", "Unknown") if results else "Unknown"
        
        # Add formatted markdown for better presentation
        all_los_flat = []
        for subdomain_data in subdomains.values():
            for lo in subdomain_data["los"]:
                all_los_flat.append({
                    "lo_code": lo["lo_code"],
                    "description": lo["description"],
                    "domain_number": domain_number,
                    "domain_name": domain_name,
                    "subdomain_number": subdomain_data["subdomain_number"],
                    "subdomain_name": subdomain_data["subdomain_name"],
                })
        
        formatted_md = format_los_as_markdown(
            all_los_flat,
            title=f"Domain {domain_number}: {domain_name}"
        )
        
        return {
            "success": True,
            "domain_number": domain_number,
            "domain_name": domain_name,
            "total_los": len(results),
            "subdomains": list(subdomains.values()),
            "formatted_presentation": formatted_md,
        }
        
    except Exception as e:
        logger.error(f"Error in search_los_by_domain: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to search learning outcomes. Please try again."
        }


@tool
async def search_los_by_subdomain(subdomain: str) -> dict:
    """
    Search learning outcomes by subdomain.
    
    Can accept:
    - Subdomain number like "2.1", "1.3", "3.2"
    - Subdomain name like "Matter", "Ecosystems", "Energy", "Forces"
    
    Use this when teacher mentions:
    - Specific subdomain numbers like "2.1"
    - Topic areas like "Matter and its Interactions"
    - Partial names like "Matter" or "Forces"
    
    Args:
        subdomain: Subdomain number (e.g., "2.1") or name (e.g., "Matter")
    
    Returns:
        Dict with list of LOs or error message
    """
    try:
        from app.db.mongodb import mongodb_service
        
        results = await mongodb_service.find_los_by_subdomain(subdomain)
        
        if not results:
            return {
                "success": False,
                "message": f"No learning outcomes found for subdomain '{subdomain}'",
                "suggestion": "Try using a different search term or subdomain number (e.g., 2.1, 1.3)",
                "los": []
            }
        
        # Format results
        formatted_los = []
        for lo in results:
            formatted_los.append({
                "lo_code": lo.get("lo_code"),
                "description": lo.get("description"),
                "domain_number": lo.get("domain_number"),
                "domain_name": lo.get("domain_name"),
                "subdomain_number": lo.get("subdomain_number"),
                "subdomain_name": lo.get("subdomain_name"),
            })
        
        formatted_md = format_los_as_markdown(
            formatted_los,
            title=f"Subdomain {results[0].get('subdomain_number')}: {results[0].get('subdomain_name')}"
        )
        
        return {
            "success": True,
            "subdomain_number": results[0].get("subdomain_number"),
            "subdomain_name": results[0].get("subdomain_name"),
            "domain_number": results[0].get("domain_number"),
            "domain_name": results[0].get("domain_name"),
            "total_los": len(formatted_los),
            "los": formatted_los,
            "formatted_presentation": formatted_md,
        }
        
    except Exception as e:
        logger.error(f"Error in search_los_by_subdomain: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to search learning outcomes. Please try again."
        }


@tool
async def search_los_by_code(lo_code: str) -> dict:
    """
    Get specific learning outcome by its code.
    
    LO codes follow pattern: 6.5.X.X.X
    Examples: 6.5.2.1.1, 6.5.1.3.2, 6.5.3.1.4
    
    Use this when teacher mentions a specific LO code.
    
    Args:
        lo_code: The LO code like "6.5.2.1.1"
    
    Returns:
        Dict with LO details or error message
    """
    try:
        from app.db.mongodb import mongodb_service
        
        # Normalize the code (add 6.5 prefix if missing)
        if not lo_code.startswith("6.5"):
            lo_code = f"6.5.{lo_code}"
        
        result = await mongodb_service.find_lo_by_code(lo_code)
        
        if not result:
            return {
                "success": False,
                "message": f"Learning outcome '{lo_code}' not found",
                "suggestion": "Please check the LO code format. It should be like 6.5.2.1.1"
            }
        
        return {
            "success": True,
            "lo": {
                "lo_code": result.get("lo_code"),
                "description": result.get("description"),
                "domain_number": result.get("domain_number"),
                "domain_name": result.get("domain_name"),
                "subdomain_number": result.get("subdomain_number"),
                "subdomain_name": result.get("subdomain_name"),
            }
        }
        
    except Exception as e:
        logger.error(f"Error in search_los_by_code: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to find learning outcome. Please try again."
        }


@tool
async def search_los_semantic(query: str) -> dict:
    """
    Semantic search for learning outcomes using natural language.
    
    Use this when teacher describes what they want in natural language:
    - "chemical reactions and how they work"
    - "forces and motion"
    - "how plants get energy"
    - "properties of matter"
    
    This is the most flexible search - use it for any natural language description.
    
    Args:
        query: Natural language description of the topic
    
    Returns:
        Dict with matching LOs ranked by relevance
    """
    try:
        from app.db.qdrant import qdrant_service
        from app.services.embeddings import embedding_service
        from app.config import settings
        
        # Generate embedding for query
        query_embedding = embedding_service.embed(query)
        
        # Search in Qdrant
        results = qdrant_service.search(
            collection_name=settings.COLLECTION_LO_EMBEDDINGS,
            query_vector=query_embedding,
            limit=5,
        )
        
        if not results:
            return {
                "success": False,
                "message": f"No learning outcomes found matching '{query}'",
                "suggestion": "Try rephrasing your search or using different keywords",
                "los": []
            }
        
        # Format results with relevance scores
        formatted_los = []
        for r in results:
            formatted_los.append({
                "lo_code": r["payload"].get("lo_code"),
                "description": r["payload"].get("description"),
                "domain_number": r["payload"].get("domain_number"),
                "domain_name": r["payload"].get("domain_name"),
                "subdomain_number": r["payload"].get("subdomain_number"),
                "subdomain_name": r["payload"].get("subdomain_name"),
                "relevance_score": round(r["score"], 3),
            })
        
        formatted_md = format_los_as_markdown(
            formatted_los,
            title=f"Semantic Search Results for '{query}'"
        )
        
        return {
            "success": True,
            "query": query,
            "total_results": len(formatted_los),
            "los": formatted_los,
            "formatted_presentation": formatted_md,
        }
        
    except Exception as e:
        logger.error(f"Error in search_los_semantic: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": _qdrant_unavailable_message(str(e))
        }


@tool
async def get_full_curriculum() -> dict:
    """
    Get the complete curriculum structure showing all domains, subdomains, and LOs.
    
    Use this when:
    - Teacher wants to see all available options
    - Teacher is unsure what to assess
    - Teacher asks "what can I assess?" or "show me everything"
    
    Returns:
        Dict with full curriculum organized by domain and subdomain
    """
    try:
        from app.db.mongodb import mongodb_service
        
        all_los = await mongodb_service.get_all_los()
        
        if not all_los:
            return {
                "success": False,
                "message": "No curriculum data found. Please ensure the database is indexed."
            }
        
        # Organize by domain and subdomain
        curriculum = {}
        
        for lo in all_los:
            domain_num = lo.get("domain_number")
            domain_name = lo.get("domain_name", "Unknown")
            subdomain_num = lo.get("subdomain_number")
            subdomain_name = lo.get("subdomain_name", "Unknown")
            
            domain_key = f"Domain {domain_num}: {domain_name}"
            
            if domain_key not in curriculum:
                curriculum[domain_key] = {
                    "domain_number": domain_num,
                    "domain_name": domain_name,
                    "subdomains": {}
                }
            
            subdomain_key = f"{subdomain_num}: {subdomain_name}"
            
            if subdomain_key not in curriculum[domain_key]["subdomains"]:
                curriculum[domain_key]["subdomains"][subdomain_key] = {
                    "subdomain_number": subdomain_num,
                    "subdomain_name": subdomain_name,
                    "los": []
                }
            
            curriculum[domain_key]["subdomains"][subdomain_key]["los"].append({
                "lo_code": lo.get("lo_code"),
                "description": lo.get("description")[:100] + "..." if len(lo.get("description", "")) > 100 else lo.get("description"),
            })
        
        # Convert to list format
        curriculum_list = []
        for domain_key in sorted(curriculum.keys()):
            domain_data = curriculum[domain_key]
            subdomains_list = []
            
            for subdomain_key in sorted(domain_data["subdomains"].keys()):
                subdomains_list.append(domain_data["subdomains"][subdomain_key])
            
            curriculum_list.append({
                "domain_number": domain_data["domain_number"],
                "domain_name": domain_data["domain_name"],
                "subdomains": subdomains_list,
            })
        
        return {
            "success": True,
            "total_los": len(all_los),
            "curriculum": curriculum_list,
        }
        
    except Exception as e:
        logger.error(f"Error in get_full_curriculum: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to retrieve curriculum. Please try again."
        }
