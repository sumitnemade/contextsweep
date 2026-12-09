"""Core data types: policy knobs, items, scores, reports."""
from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Policy:
    """Tunable knobs for the context-management pipeline.

    Every attribute maps 1:1 to a JSON key (see :meth:`Policy.from_dict`), so
    the CLI and stored session configs use the same shape.
    """

    # --- budget -----------------------------------------------------------
    max_context_tokens: int = 100_000
    response_reserve_tokens: int = 8_000

    # --- protection -------------------------------------------------------
    protect_recent_messages: int = 6
    protect_first_turn: bool = False
    must_keep_score: float = 0.9

    # --- v0.5 curation: liveness, not budget -------------------------------
    # The trigger for collection is *liveness* (dead-store elimination),
    # never size. curation_mode:
    #   "always" — every request: collect provably-dead tool results
    #     (superseded/duplicate on the same channel) block-by-block and sweep
    #     stale low-utility items; max_context_tokens becomes an emergency
    #     backstop, not the trigger.
    #   "budget" — legacy 0.4.x behavior: only evict while est > budget.
    #   "off"    — passthrough (archive/flush still record history).
    curation_mode: str = "always"
    # newest N results per channel that supersession always keeps
    supersede_keep_last: int = 1
    # stale sweep (the uncertain class): old + task-unrelated + low-salience
    # + big enough for a stub to pay for itself -> collected even when the
    # window is nearly empty. Pure user text is never stale (enforced).
    stale_sweep: bool = True
    stale_after_messages: int = 24
    stale_max_score: float = 0.30
    stale_min_tokens: int = 60

    # --- hybrid scoring weights (recency + semantic + salience + role) ----
    w_recency: float = 0.35
    w_semantic: float = 0.35
    w_salience: float = 0.20
    w_role: float = 0.10
    recency_tau_messages: float = 8.0

    # --- eviction mechanics -------------------------------------------------
    clear_tool_inputs: bool = False
    summary_max_chars: int = 240

    # --- archive hygiene (LONG_RUN findings G3/G4) ---------------------------
    # content below this token floor is replaced by an omission stub instead
    # of being archived (keeps "no hits"/blank chatter out of the search corpus)
    min_archive_tokens: int = 12
    # search marks older versions of the same file path as superseded
    search_supersede: bool = True
    # recall() may fall back to the whole database when the aid exists only
    # in another session (G1). Turn OFF for strict per-session isolation
    # when several conversations share one DB file.
    allow_cross_session_recall: bool = True

    # --- native Anthropic integration (applied on top of local passes) ----
    native_context_editing: bool = True
    native_trigger_tokens: int = 100_000
    native_keep_tool_uses: int = 3
    native_clear_at_least_tokens: int = 0
    native_exclude_tools: List[str] = field(
        default_factory=lambda: ["contextsweep_retrieve", "contextsweep_search"]
    )
    native_clear_thinking: bool = False
    native_compaction_beta: bool = False
    native_compaction_body: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "Policy":
        if not d:
            return cls()
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(k for k in d if k not in names)
        if unknown:
            warnings.warn(
                f"contextsweep.Policy: unknown keys ignored (typo?): {unknown}",
                stacklevel=2,
            )
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class Item:
    """One context item = one message in the conversation."""

    aid: str
    turn: int
    role: str
    kind: str  # "text" | "tool_use" | "tool_result"
    content: str  # original full text (pre-stub)
    tokens: int = 0
    pinned: bool = False
    evicted: bool = False
    summary: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Score:
    """Relevance breakdown for one item."""

    aid: str
    turn: int
    role: str
    kind: str
    tokens: int
    recency: float
    semantic: float
    salience: float
    role_weight: float
    total: float
    pinned: bool = False
    protected: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class EvictionRecord:
    aid: str
    turn: int
    role: str
    kind: str
    tokens_before: int
    tokens_after: int
    score: float
    summary: str
    archived: bool = True  # False = omission stub, nothing was stored (G3)
    # why it was collected: "superseded" / "duplicate" (liveness, v0.5),
    # "stale" (old + task-unrelated sweep), "budget" (emergency backstop)
    reason: str = "budget"

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class PassReport:
    """What a single management pass did."""

    session: str
    query_text: str
    tokens_before: int
    tokens_after: int
    system_tokens: int
    budget: int
    budget_effective: int
    evicted: List[EvictionRecord] = field(default_factory=list)
    evicted_tokens: int = 0
    budget_unmet: bool = False
    scores: List[Score] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class ManagedContext:
    """Result of a management pass: the request you send to the model."""

    system: Optional[str]
    messages: List[Dict[str, Any]]
    report: PassReport
