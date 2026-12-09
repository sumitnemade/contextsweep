"""contextsweep — automatic LLM context-window management.

Keeps only relevant context in the window: hybrid relevance scoring decides
what stays, everything evicted is archived in SQLite and replaced by a short
pointer stub the agent can recall on demand.
"""

from .archive import Archive
from .agent_tools import CONTEXTSWEEP_TOOLS, dispatch_tool
from .embedders import HashingEmbedder, cosine
from .manager import ContextSweep, RECALL_MARK, STUB_MARK
from .native import (
    COMPACT_BETA,
    CONTEXT_EDITING_BETA,
    CLEAR_TOOL_USES_STRATEGY,
    CLEAR_THINKING_STRATEGY,
    native_request_options,
)
from .scoring import BM25, HybridScorer, tokenize
from .summarize import extractive_summary
from .tokens import AnthropicCounter, HeuristicCounter
from .types import Item, ManagedContext, PassReport, Policy, Score

__version__ = "0.7.0"

__all__ = [
    "Archive",
    "AnthropicCounter",
    "BM25",
    "COMPACT_BETA",
    "CONTEXTSWEEP_TOOLS",
    "CONTEXT_EDITING_BETA",
    "CLEAR_TOOL_USES_STRATEGY",
    "CLEAR_THINKING_STRATEGY",
    "ContextSweep",
    "HashingEmbedder",
    "HeuristicCounter",
    "HybridScorer",
    "Item",
    "ManagedContext",
    "PassReport",
    "Policy",
    "RECALL_MARK",
    "Score",
    "STUB_MARK",
    "cosine",
    "dispatch_tool",
    "extractive_summary",
    "native_request_options",
    "tokenize",
    "__version__",
]
