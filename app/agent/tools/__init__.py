# Agent Tools
from .lo_discovery import (
    search_los_by_domain,
    search_los_by_subdomain,
    search_los_by_code,
    search_los_semantic,
    get_full_curriculum,
)
from .chunk_retrieval import (
    retrieve_chunks_for_lo,
    retrieve_chunks_for_multiple_los,
    refine_chunk_search,
)
from .memory import (
    get_last_assessment,
    search_past_assessments,
    get_weak_areas,
)
from .assessment import (
    generate_questions,
    validate_assessment,
    format_assessment_markdown,
)
from .state_tools import (
    save_selected_los,
    save_approved_chunks,
    save_final_assessment,
    get_session_state,
    clear_session,
    get_generation_context,
)

# ── Per-agent tool groups ─────────────────────────────────────────
# Each group contains only the tools relevant to that agent.

DISCOVERY_TOOLS = [
    # LO Search
    search_los_by_domain,
    search_los_by_subdomain,
    search_los_by_code,
    search_los_semantic,
    get_full_curriculum,
    # Memory (teacher references past work / weak areas)
    get_last_assessment,
    search_past_assessments,
    get_weak_areas,
    # State
    save_selected_los,
    get_session_state,
    clear_session,
]

CONTENT_TOOLS = [
    # Chunk retrieval & refinement
    retrieve_chunks_for_lo,
    retrieve_chunks_for_multiple_los,
    refine_chunk_search,
    # State
    save_approved_chunks,
    get_session_state,
    clear_session,
]

ASSESSMENT_TOOLS = [
    # Question generation & formatting
    get_generation_context,
    generate_questions,
    validate_assessment,
    format_assessment_markdown,
    # State
    save_final_assessment,
    get_session_state,
    clear_session,
]

# ── Full list (backward compatibility) ────────────────────────────

ALL_TOOLS = [
    # LO Discovery
    search_los_by_domain,
    search_los_by_subdomain,
    search_los_by_code,
    search_los_semantic,
    get_full_curriculum,
    # Chunk Retrieval
    retrieve_chunks_for_lo,
    retrieve_chunks_for_multiple_los,
    refine_chunk_search,
    # Memory
    get_last_assessment,
    search_past_assessments,
    get_weak_areas,
    # Assessment
    generate_questions,
    validate_assessment,
    format_assessment_markdown,
    # State
    save_selected_los,
    save_approved_chunks,
    save_final_assessment,
    get_session_state,
    clear_session,
    get_generation_context,
]

__all__ = [
    "ALL_TOOLS",
    "DISCOVERY_TOOLS",
    "CONTENT_TOOLS",
    "ASSESSMENT_TOOLS",
    # LO Discovery
    "search_los_by_domain",
    "search_los_by_subdomain",
    "search_los_by_code",
    "search_los_semantic",
    "get_full_curriculum",
    # Chunk Retrieval
    "retrieve_chunks_for_lo",
    "retrieve_chunks_for_multiple_los",
    "refine_chunk_search",
    # Memory
    "get_last_assessment",
    "search_past_assessments",
    "get_weak_areas",
    # Assessment
    "generate_questions",
    "validate_assessment",
    "format_assessment_markdown",
    # State
    "save_selected_los",
    "save_approved_chunks",
    "save_final_assessment",
    "get_session_state",
    "clear_session",
    "get_generation_context",
]
