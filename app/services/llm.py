"""
LLM Service.
Handles OpenAI LLM interactions.
"""
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from functools import lru_cache
import logging

from app.config import settings

logger = logging.getLogger(__name__)


class LLMService:
    """Service for LLM operations using OpenAI."""
    
    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            api_key=settings.OPENAI_API_KEY,
            temperature=0.1,
            max_tokens=4096,
        )
        logger.info(f"LLM initialized with model: {settings.OPENAI_MODEL}")
    
    def get_llm(self) -> ChatOpenAI:
        """Get the LLM instance."""
        return self.llm
    
    async def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        """Generate a response from the LLM."""
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))
        
        response = await self.llm.ainvoke(messages)
        return response.content


@lru_cache()
def get_llm_service() -> LLMService:
    """Get cached LLM service instance."""
    return LLMService()


llm_service = get_llm_service()
