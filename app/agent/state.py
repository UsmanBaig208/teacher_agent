"""
State for Teacher Agent graph.
"""
from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """Minimal state — create_react_agent uses MessagesState by default.
    Custom fields kept as optional for forward compatibility."""
    pass
