"""ChronoRisk causal RAG engine for time-series pattern retrieval, news sentiment, and risk copilot."""

from src.rag.copilot import RAGBriefing, RiskCopilot
from src.rag.news_store import NewsDocument, NewsRAGStore
from src.rag.pattern_retriever import (
    RAG_FEATURE_NAMES,
    STATE_COLS,
    CausalPatternRetriever,
    HistoricalAnalog,
    extract_state_matrix,
    find_top_historical_analogs,
)

__all__ = [
    "CausalPatternRetriever",
    "HistoricalAnalog",
    "NewsDocument",
    "NewsRAGStore",
    "RAGBriefing",
    "RAG_FEATURE_NAMES",
    "RiskCopilot",
    "STATE_COLS",
    "extract_state_matrix",
    "find_top_historical_analogs",
]
