"""ContextSweep — the automatic context-window manager.

Pipeline run before every LLM call (:meth:`ContextSweep.prepare`):

1. Normalize messages into items; previously evicted items are already short
   pointer stubs and are skipped.
2. Score every item with the hybrid scorer (recency + semantic + salience +
   role) against the current task (the newest real user text, or an override).
3. Curation (v0.5 liveness — runs on EVERY request, budget or not): collect
   provably-dead tool results (``liveness.dead_blocks``: superseded stores —
   a newer result exists on the same tool+target channel — and duplicate
   stores), block-by-block, then sweep stale items (old + task-unrelated +
   low-salience). Each collection archives the original in SQLite and
   replaces it with a short pointer stub the agent can recall via
   ``contextsweep_retrieve``.
4. Budget backstop: ONLY while the estimated total exceeds the effective
   budget (``max_context_tokens - response_reserve_tokens``) — an emergency
   valve, not the trigger — evict the lowest *value per token* item.
5. Structural validity is invariant: messages are never removed, reordered or
   re-typed; ``tool_use`` / ``tool_result`` pairing stays intact (only block
   *contents* are replaced), so the managed list is always safe to send.
"""
from __future__ import annotations

import copy
import hashlib
import json
import warnings
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

from .archive import Archive
from .blocks import content_blocks, message_kind, message_text
from .liveness import dead_blocks
from .scoring import HybridScorer
from .summarize import extractive_summary
from .tokens import HeuristicCounter, TokenCounter
from .types import (
    EvictionRecord,
    Item,
    ManagedContext,
    PassReport,
    Policy,
    Score,
)

STUB_MARK = "[contextsweep:archived]"
RECALL_MARK = "[contextsweep:recalled]"
# replacement stub for harness/derived traffic that must NOT enter the archive
# (LONG_RUN G3): role-"tool" feedback, near-empty chatter, recalled dumps
DERIVED_MARK = "[contextsweep:omitted]"
# OpenAI-style role-"tool" feedback below this size is treated as derived
# chatter (search outputs, "no hits"); above it, it is real tool payload
# worth archiving (read_file results in OpenAI-shaped harnesses)
TOOL_FEEDBACK_ARCHIVE_MIN = 200
# a "version" of a file must be a substantial dump; a 13-token note that
# merely mentions the path must never supersede the real content (v2 fix —
# the naive path-grouping let flush-archived notes demote the actual docs)
VERSION_MIN_TOKENS = 100

_STUB_AID_HINT = 'contextsweep_retrieve("'


def _stub_text(aid: str, tokens: int, summary: str) -> str:
    s = (summary or "").strip().replace("\n", " ")
    if len(s) > 160:
        s = s[:157] + "..."
    tail = f' Recall with {_STUB_AID_HINT}{aid}").'
    return f"{STUB_MARK} id={aid} ~{tokens}tok archived. {s}{tail}"


class ContextSweep:
    """Manages a conversation: liveness curation first, budget as backstop."""

    def __init__(
        self,
        policy: Optional[Policy] = None,
        archive_path: str = "contextsweep.db",
        session: str = "default",
        counter: Optional[TokenCounter] = None,
        embedder: Any = None,
        summarizer: Any = None,
        task: str = "",
        archive: Optional[Archive] = None,
    ):
        self.policy = policy or Policy()
        self.archive = archive or Archive(archive_path)
        self.session = session
        self.counter = counter or HeuristicCounter()
        self.embedder = embedder
        self.summarizer = summarizer
        self._task = task
        self._pinned_turns: set = set()
        # pins remembered in-process too, so pin(aid) works *before* the item
        # has ever been archived (a bare archive UPDATE would silently no-op)
        self._pinned_aids: set = set(self.archive.pinned_aids(self.session))
        self.scorer = HybridScorer(self.policy, embedder=embedder)

    # ------------------------------------------------------------- task/pins
    def set_task(self, text: str) -> None:
        """Override the 'current task' used for semantic relevance."""
        self._task = text

    def pin(self, aid: Optional[str] = None, turn: Optional[int] = None) -> None:
        """Pin an archived item (by id) or an in-context turn: never evicted."""
        if aid:
            self._pinned_aids.add(aid)
            self.archive.add_pin(self.session, aid)
            self.archive.set_pinned(self.session, aid, True)
        if turn is not None:
            self._pinned_turns.add(turn)
        self.archive.log_event(self.session, "pin", aid=aid, detail=str(turn))

    def unpin(self, aid: Optional[str] = None, turn: Optional[int] = None) -> None:
        if aid:
            self._pinned_aids.discard(aid)
            self.archive.remove_pin(self.session, aid)
            self.archive.set_pinned(self.session, aid, False)
        if turn is not None:
            self._pinned_turns.discard(turn)
        self.archive.log_event(self.session, "unpin", aid=aid, detail=str(turn))

    # ----------------------------------------------------------- main pass
    def prepare(self, system: Optional[str] = None,
                messages: Optional[Sequence[Dict[str, Any]]] = None) -> ManagedContext:
        """Return a managed copy of the conversation that fits the budget."""
        p = self.policy
        msgs = copy.deepcopy(list(messages or []))
        msg_tokens = [self.counter.count_message(m) for m in msgs]
        system_tokens = self.counter.count_text(system) if system else 0
        items = self._items_from(msgs)

        pinned_aids = self.archive.pinned_aids(self.session)
        evicted_before = self.archive.evicted_aids(self.session)
        for it in items:
            it.pinned = (
                it.aid in pinned_aids
                or it.aid in self._pinned_aids
                or it.turn in self._pinned_turns
            )

        last = len(msgs) - 1
        protected_turns = set(
            range(max(0, last - p.protect_recent_messages + 1), last + 1)
        )
        if p.protect_first_turn and msgs:
            protected_turns.add(0)

        query = self._query_text(msgs)
        scores = self.scorer.score(items, query, last_turn=last)
        score_map = {s.aid: s for s in scores}
        for s in scores:
            s.protected = s.turn in protected_turns

        est_before = system_tokens + sum(msg_tokens)
        est = est_before
        # clamp the reserve so a misconfigured one can't zero out the budget
        reserve = min(p.response_reserve_tokens, p.max_context_tokens // 2)
        budget_eff = max(1, p.max_context_tokens - reserve)
        evicted_records: List[EvictionRecord] = []
        processed: set = set()
        mode = (p.curation_mode if p.curation_mode in ("always", "budget", "off")
                else "always")

        if mode == "always" and items:
            # ---- liveness curation: collect the provably dead, any size ----
            # roots = recent tail + pinned turns; only stores no root can
            # still reach are collected (DCE/GC). User text needs no root of
            # its own: the stale sweep exempts it and dead-store collection
            # only touches tool_result blocks, so instructions/requirements
            # are enforced by construction; the backstop's value-per-token
            # queue keeps (small) task statements alive on its own, while a
            # pasted multi-thousand-token dump stays evictable data.
            roots = set(protected_turns) | {it.turn for it in items if it.pinned}
            dead = dead_blocks(msgs, roots, keep_last=p.supersede_keep_last)
            by_turn: Dict[int, List[int]] = {}
            for t, bi in dead:
                by_turn.setdefault(t, []).append(bi)
            for t, idxs in sorted(by_turn.items()):
                it_opt = next((x for x in items if x.turn == t), None)
                if it_opt is None or it_opt.pinned:
                    continue
                it = it_opt
                whys = {dead[(t, b)] for b in idxs}
                rec = self._stub_blocks(
                    msgs, it, idxs, score_map.get(it.aid), evicted_before,
                    "superseded" if "superseded" in whys else "duplicate")
                if rec is not None:
                    msg_tokens[t] = self.counter.count_message(msgs[t])
                    evicted_records.append(rec)
                    processed.add(t)
            est = system_tokens + sum(msg_tokens)

            # ---- stale sweep: old + task-unrelated + low utility -----------
            if p.stale_sweep:
                for it in items:
                    if it.turn in processed or it.turn in roots:
                        continue
                    if it.role == "user" and it.kind == "text":
                        continue  # instructions/requirements are enforced
                    if (last - it.turn) < p.stale_after_messages:
                        continue
                    if it.tokens < p.stale_min_tokens:
                        continue
                    if score_map[it.aid].total > p.stale_max_score:
                        continue
                    rec = self._evict_message(msgs, it, score_map[it.aid],
                                              evicted_before)
                    if rec is not None:
                        rec.reason = "stale"
                        msg_tokens[it.turn] = self.counter.count_message(msgs[it.turn])
                        evicted_records.append(rec)
                        processed.add(it.turn)
                est = system_tokens + sum(msg_tokens)

        if mode != "off" and est > budget_eff and items:
            # ---- emergency backstop (0.4.x mechanics, last resort only) ----
            cands = [
                it for it in items
                if it.turn not in protected_turns and not it.pinned
                and it.turn not in processed
            ]
            if cands:
                # lowest value-per-token first; must-keep items only as a
                # last resort (end of the queue)
                order = sorted(
                    cands,
                    key=lambda it: (score_map[it.aid].total + 1e-6) / max(it.tokens, 1),
                )
                queue = (
                    [it for it in order if score_map[it.aid].total < p.must_keep_score]
                    + [it for it in order if score_map[it.aid].total >= p.must_keep_score]
                )
                for it in queue:
                    if est <= budget_eff:
                        break
                    rec = self._evict_message(msgs, it, score_map[it.aid], evicted_before)
                    if rec is None:
                        continue  # nothing stubbable in that message
                    msg_tokens[it.turn] = self.counter.count_message(msgs[it.turn])
                    est = system_tokens + sum(msg_tokens)
                    evicted_records.append(rec)

        report = PassReport(
            session=self.session,
            query_text=query,
            tokens_before=est_before,
            tokens_after=est,
            system_tokens=system_tokens,
            budget=p.max_context_tokens,
            budget_effective=budget_eff,
            evicted=evicted_records,
            evicted_tokens=sum(r.tokens_before - r.tokens_after for r in evicted_records),
            budget_unmet=est > budget_eff,
            scores=scores,
        )
        self.archive.upsert_session(
            self.session, self._task, json.dumps(p.to_dict(), default=str)
        )
        self.archive.log_event(
            self.session, "prepare",
            tokens_before=est_before, tokens_after=est,
            detail=f"evicted={len(evicted_records)}",
        )
        return ManagedContext(system=system, messages=msgs, report=report)

    # ---------------------------------------------------- session flush
    def flush(self, system: Optional[str] = None,
              messages: Optional[Sequence[Dict[str, Any]]] = None) -> ManagedContext:
        """End-of-session flush (LONG_RUN G2): archive every remaining
        non-stub item so nothing dies with the window.

        Call this when a working session ends and the harness is about to
        discard the conversation. Every real user/assistant/tool_result item
        is archived (pinned/already-archived ones are skipped naturally);
        derived/harness traffic is omitted as usual. Next session's `search`
        /`retrieve` can then reach facts that plain `prepare` never evicted.
        """
        p = self.policy
        msgs = copy.deepcopy(list(messages or []))
        items = self._items_from(msgs)
        evicted_before = self.archive.evicted_aids(self.session)
        sys_tokens = self.counter.count_text(system) if system else 0
        est_before = sys_tokens + sum(self.counter.count_message(m) for m in msgs)
        records: List[EvictionRecord] = []
        for it in items:
            rec = self._evict_message(msgs, it, None, evicted_before)
            if rec is not None:
                records.append(rec)
        est_after = sys_tokens + sum(self.counter.count_message(m) for m in msgs)
        report = PassReport(
            session=self.session,
            query_text=self._task or "(flush)",
            tokens_before=est_before,
            tokens_after=est_after,
            system_tokens=sys_tokens,
            budget=p.max_context_tokens,
            budget_effective=max(1, p.max_context_tokens - min(
                p.response_reserve_tokens, p.max_context_tokens // 2)),
            evicted=records,
            evicted_tokens=sum(r.tokens_before - r.tokens_after for r in records),
            budget_unmet=est_after > p.max_context_tokens,
            scores=[],
        )
        self.archive.log_event(
            self.session, "flush",
            tokens_before=est_before, tokens_after=est_after,
            detail=f"archived={sum(1 for r in records if r.archived)}",
        )
        return ManagedContext(system=system, messages=msgs, report=report)

    # ------------------------------------------------------------ recall
    def recall(self, aid: str) -> Dict[str, Any]:
        """Fetch the full original content of an archived item.

        If the aid is not in this session, falls back to the same database
        (LONG_RUN G1): sessions on one project DB can recall each other's
        rows, so per-day session names no longer mean amnesia."""
        row = self.archive.get(self.session, aid)
        from_session = self.session
        if row is None and self.policy.allow_cross_session_recall:
            row = self.archive.get_any(aid)
            if row is not None:
                from_session = row["session"]
                self.archive.log_event(
                    self.session, "cross_session_recall", aid=aid,
                    detail=f"resolved from session '{from_session}'",
                )
        if row is None:
            raise KeyError(f"unknown archive_id: {aid}")
        self.archive.mark_recalled(self.session, aid)
        self.archive.log_event(self.session, "recall", aid=aid)
        return {
            "archive_id": row["aid"],
            "turn": row["turn"],
            "role": row["role"],
            "kind": row["kind"],
            "tokens": row["tokens"],
            "content": row["content"],
            "summary": row["summary"],
            "session": from_session,
        }

    def recall_into(self, messages: List[Dict[str, Any]], aid: str) -> List[Dict[str, Any]]:
        """Append a recalled item to the conversation as a user message."""
        rec = self.recall(aid)
        messages.append({
            "role": "user",
            "content": f"{RECALL_MARK} {aid}\n{rec['content']}",
        })
        return messages

    def search(self, query: str, k: int = 5, scope: str = "session") -> List[Dict[str, Any]]:
        """BM25 search over archived items (summaries + full content).

        scope="session" searches this session; scope="all" searches the whole
        database (LONG_RUN G1). Hits carry ``session``/``archived_on`` (G8)
        and ``current``/``superseded_by`` (G4): when several archived rows
        share the same file path, only the most recently archived one is
        current — the stale-pick failure mode (config v1 ranked above v2) is
        fixed by demoting superseded rows to the tail of the hit list. If
        nothing matches lexically, the newest rows are returned with
        ``hint=True`` (G7) so the agent has somewhere to look instead of a
        bare dead end that triggers retry loops."""
        from .scoring import BM25, tokenize, _PATH_RE  # local import: hot path

        rows = (self.archive.list_items(self.session) if scope == "session"
                else self.archive.list_items_all())
        docs = [tokenize((r["summary"] or "") + "\n" + (r["content"] or "")) for r in rows]
        q = tokenize(query)
        scores = BM25(docs).score(q) if q else [0.0] * len(rows)
        # G4: score first, recency (rowid = archive order) breaks ties
        order = sorted(range(len(rows)),
                       key=lambda i: (-scores[i], -rows[i]["rid"]))[: max(1, k)]

        def _hit(r, score_val: float, hint: bool) -> Dict[str, Any]:
            return {
                "archive_id": r["aid"],
                "score": round(score_val, 4),
                "turn": r["turn"],
                "kind": r["kind"],
                "tokens": r["tokens"],
                "archived": bool(r["evicted_at"]),
                # summary is lossy (extractive); excerpt is raw content head —
                # models overgeneralized from summaries alone in QA (T2)
                "summary": (r["summary"] or "")[:400],
                "excerpt": (r["content"] or "")[:400],
                "session": r["session"],
                "archived_on": (r["created_at"] or "")[:10],
                "rowid": r["rid"],
                "hint": hint,
            }

        hits = [_hit(rows[i], scores[i], False) for i in order if scores[i] > 0]
        if not hits and rows:
            # G7: bare dead ends cause unbounded retry loops — offer the
            # newest rows as a starting point, explicitly flagged
            for r in sorted(rows, key=lambda r: -r["rid"])[: max(1, k)]:
                hits.append(_hit(r, 0.0, True))
        if scope == "session":
            # project-scope hits are tagged with their session; single-session
            # hits are not (the caller already knows the session) — MCP contract
            for h in hits:
                h.pop("session", None)

        if self.policy.search_supersede and hits:
            groups: Dict[str, List[int]] = {}
            for i, h in enumerate(hits):
                if h["tokens"] < VERSION_MIN_TOKENS:
                    continue  # a passing mention of a path is not a version
                m = _PATH_RE.search(h["excerpt"])
                if m:
                    groups.setdefault(m.group(0), []).append(i)
            superseded: Dict[int, str] = {}
            for idxs in groups.values():
                if len(idxs) > 1:
                    keep = max(idxs, key=lambda i: hits[i]["rowid"])
                    for i in idxs:
                        if i != keep:
                            superseded[i] = hits[keep]["archive_id"]
            if superseded:
                hits = ([h for i, h in enumerate(hits) if i not in superseded]
                        + [dict(h, superseded_by=superseded[i])
                           for i, h in enumerate(hits) if i in superseded])
        for h in hits:
            h.setdefault("superseded_by", None)
            h["current"] = h.get("superseded_by") is None
        self.archive.log_event(self.session, "search", detail=(query or "")[:200])
        return hits

    # -------------------------------------------------------------- stats
    def stats(self) -> Dict[str, Any]:
        return self.archive.stats(self.session)

    # -------------------------------------------------------------- purge
    def purge(self, older_than_days: float = 30.0, keep_pinned: bool = True,
              dry_run: bool = False) -> Dict[str, Any]:
        """Delete archive rows and events older than the cutoff (LONG_RUN G5).

        Pinned rows survive unless ``keep_pinned=False``. ``dry_run=True``
        only reports what would be removed. Returns item/event counts."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=older_than_days)
                  ).isoformat(timespec="seconds")
        return self.archive.purge(self.session, cutoff,
                                  keep_pinned=keep_pinned, dry_run=dry_run)

    # ------------------------------------------------------- LLM request
    def chat(self, client: Any, *, model: str, system: Optional[str] = None,
             messages: Optional[Sequence[Dict[str, Any]]] = None,
             max_tokens: int = 4096, **kwargs: Any) -> Any:
        """One-shot helper: prepare the window, then call the Anthropic API.

        Applies native context-editing/compaction options automatically
        (beta routes via ``client.beta.messages.create`` when available).
        """
        from .native import native_request_options

        mc = self.prepare(system=system, messages=messages)
        opts = native_request_options(self.policy)
        betas = opts.pop("betas", [])
        create_kwargs: Dict[str, Any] = dict(
            model=model, system=mc.system, messages=mc.messages,
            max_tokens=max_tokens, **kwargs,
        )
        creator = client.messages.create
        if betas:
            beta_creator = getattr(getattr(client, "beta", None), "messages", None)
            if beta_creator is not None:
                creator = beta_creator.create
                create_kwargs["betas"] = betas
            else:
                # beta features are rejected without the beta header; sending
                # context_management to a beta-less client would 400 (QA fix)
                opts.pop("context_management", None)
                opts.pop("compaction", None)
                warnings.warn(
                    "contextsweep: client has no beta.messages route; dropped "
                    "native context_management/compaction params (they require "
                    "the beta header). Use client.beta.messages-capable client "
                    "or set native_context_editing=False.",
                    stacklevel=2,
                )
        create_kwargs.update(opts)
        resp = creator(**create_kwargs)
        usage = getattr(resp, "usage", None)
        self.archive.log_event(
            self.session, "turn",
            tokens_before=getattr(usage, "input_tokens", None),
            tokens_after=getattr(usage, "output_tokens", None),
        )
        return resp

    # ----------------------------------------------------------- internals
    def _items_from(self, msgs: List[Dict[str, Any]]) -> List[Item]:
        items: List[Item] = []
        for i, m in enumerate(msgs):
            text = message_text(m)
            if STUB_MARK in text:
                continue  # already an archived pointer stub
            aid = self._aid(i, m.get("role", ""), text)
            items.append(Item(
                aid=aid, turn=i, role=m.get("role", "user"),
                kind=message_kind(m), content=text,
                tokens=self.counter.count_message(m),
            ))
        return items

    def _aid(self, turn: int, role: str, text: str) -> str:
        h = hashlib.md5(
            (role + "\x00" + text).encode("utf-8", "ignore"),
            usedforsecurity=False,
        ).hexdigest()[:8]
        return f"cs_{turn:04d}_{h}"

    def _query_text(self, msgs: List[Dict[str, Any]]) -> str:
        if self._task:
            return self._task
        for m in reversed(msgs):
            if m.get("role") == "user" and message_kind(m) == "text":
                t = message_text(m)
                # stubs and recalled dumps are not the user's task; using them
                # as the relevance query skews scoring (QA finding)
                if not t.strip() or RECALL_MARK in t or STUB_MARK in t:
                    continue
                return t[:2000]
        row = self.archive.get_session(self.session)
        if row is not None and row["task"]:
            return str(row["task"])
        return ""

    def _stub_blocks(self, msgs: List[Dict[str, Any]], item: Item,
                     block_idxs: List[int], score: Optional[Score],
                     evicted_before: set, reason: str) -> Optional[EvictionRecord]:
        """Archive the full original message once, then stub only the dead
        blocks of it (v0.5 block-level curation).

        Every block stub points at the same archive row, so
        ``contextsweep_retrieve`` returns the whole original — live sibling
        blocks included. Blocks whose content is below
        ``min_archive_tokens`` are left alone: stubbing them would grow the
        window instead of shrinking it."""
        i = item.turn
        m = msgs[i]
        before = self.counter.count_message(m)
        score_total = score.total if score is not None else 0.0
        content = m.get("content")

        if isinstance(content, str):
            targets = ([0]
                       if self.counter.count_text(content) >= self.policy.min_archive_tokens
                       else [])
        else:
            blks = content_blocks(content)
            targets = []
            for bi in block_idxs:
                if not 0 <= bi < len(blks):
                    continue
                b = blks[bi]
                if b.get("type") not in ("tool_result", "text"):
                    continue
                btext = message_text({"content": [b]})
                if self.counter.count_text(btext) < self.policy.min_archive_tokens:
                    continue
                targets.append(bi)
        if not targets:
            return None

        summary = self._summarize(item.content)
        already_archived = item.aid in evicted_before
        if not already_archived and item.content:
            # G5 dedup: identical content already archived reuses the row
            row = self.archive.get_by_content(self.session, item.content)
            if row is not None:
                item.aid = row["aid"]
                already_archived = True
        if not already_archived:
            item.summary = summary
            self.archive.put_item(self.session, item)
            if item.aid in self._pinned_aids:
                # pin(aid) was set before this row existed — persist it now
                self.archive.set_pinned(self.session, item.aid, True)

        stub = _stub_text(item.aid, item.tokens, summary)
        changed = False
        if isinstance(content, str):
            m["content"] = stub
            changed = True
        else:
            blks = content_blocks(content)
            for bi in targets:
                b = blks[bi]
                if b.get("type") == "tool_result":
                    b["content"] = stub
                    changed = True
                elif b.get("type") == "text":
                    b["text"] = stub
                    changed = True
        if not changed:
            return None

        after = self.counter.count_message(m)
        if not already_archived:
            # re-stubbing an already-archived aid (caller re-sent originals)
            # must not duplicate evict events or refresh the timestamp
            self.archive.mark_evicted(self.session, item.aid, score_total, before, after)
            self.archive.log_event(
                self.session, "evict", aid=item.aid,
                tokens_before=before, tokens_after=after,
                score=score_total,
                detail=f"{item.kind} turn={i} blocks={targets} reason={reason}",
            )
        return EvictionRecord(
            aid=item.aid, turn=i, role=item.role, kind=item.kind,
            tokens_before=before, tokens_after=after,
            score=score_total, summary=summary, archived=True, reason=reason,
        )

    def _summarize(self, text: str) -> str:
        if self.summarizer is not None:
            try:
                s = self.summarizer.summarize(text)
                if s:
                    return str(s)
            except Exception:  # noqa: S110 — custom summarizers are best-effort
                pass
        return extractive_summary(text, self.policy.summary_max_chars)

    def _evict_message(self, msgs: List[Dict[str, Any]], item: Item,
                       score: Optional[Score], evicted_before: set) -> Optional[EvictionRecord]:
        i = item.turn
        m = msgs[i]
        before = self.counter.count_message(m)
        score_total = score.total if score is not None else 0.0
        text = item.content or ""

        # --- archive hygiene (LONG_RUN G3) -----------------------------------
        # Recalled dumps, harness feedback (role "tool" below the payload
        # floor) and near-empty chatter are never re-archived: they get an
        # omission stub — pairing stays intact, no new corpus row. Recalled
        # dumps point back at the original row's aid.
        derived = False
        orig_aid = None
        if text.startswith(RECALL_MARK):
            derived = True
            head = text[len(RECALL_MARK):].strip().split("\n", 1)[0].strip()
            if head:
                orig_aid = head.split()[0]
        elif item.role == "tool" and item.tokens < TOOL_FEEDBACK_ARCHIVE_MIN:
            derived = True
        elif item.tokens < self.policy.min_archive_tokens:
            derived = True

        if derived:
            stub = (_stub_text(orig_aid, item.tokens, "(recalled dump re-stubbed)")
                    if orig_aid else
                    f"{DERIVED_MARK} {item.role}/{item.kind} ~{item.tokens}tok "
                    "omitted (harness traffic or too small to archive).")
            content = m.get("content")
            if isinstance(content, str):
                m["content"] = stub
            else:
                for b in content_blocks(content):
                    t = b.get("type")
                    if t == "text":
                        b["text"] = stub
                    elif t == "tool_result":
                        b["content"] = stub
                    elif t == "tool_use" and self.policy.clear_tool_inputs:
                        b["input"] = {"contextsweep_omitted": True}
            after = self.counter.count_message(m)
            return EvictionRecord(
                aid=item.aid, turn=i, role=item.role, kind=item.kind,
                tokens_before=before, tokens_after=after,
                score=score_total, summary=stub, archived=False,
            )

        summary = self._summarize(item.content)
        already_archived = item.aid in evicted_before
        if not already_archived and item.content:
            # G5 dedup: identical content already archived (replayed at a
            # shifted turn, or a recalled dump fed back through a tool role)
            # reuses the existing row instead of duplicating it
            row = self.archive.get_by_content(self.session, item.content)
            if row is not None:
                item.aid = row["aid"]
                already_archived = True
        if not already_archived:
            item.summary = summary
            self.archive.put_item(self.session, item)
            if item.aid in self._pinned_aids:
                # pin(aid) was set before this row existed — persist it now
                self.archive.set_pinned(self.session, item.aid, True)

        stub = _stub_text(item.aid, item.tokens, summary)
        content = m.get("content")
        changed = False
        if isinstance(content, str):
            m["content"] = stub
            changed = True
        else:
            for b in content_blocks(content):
                t = b.get("type")
                if t == "text":
                    b["text"] = stub
                    changed = True
                elif t == "tool_result":
                    b["content"] = stub
                    changed = True
                elif t == "tool_use" and self.policy.clear_tool_inputs:
                    b["input"] = {"contextsweep_archived": item.aid}
                    changed = True
        if not changed:
            return None  # e.g. a bare tool_use with input clearing disabled

        after = self.counter.count_message(m)
        if not already_archived:
            # re-stubbing an already-archived aid (caller re-sent originals)
            # must not duplicate evict events or refresh the timestamp
            self.archive.mark_evicted(self.session, item.aid, score_total, before, after)
            self.archive.log_event(
                self.session, "evict", aid=item.aid,
                tokens_before=before, tokens_after=after,
                score=score_total, detail=f"{item.kind} turn={i}",
            )
        return EvictionRecord(
            aid=item.aid, turn=i, role=item.role, kind=item.kind,
            tokens_before=before, tokens_after=after,
            score=score_total, summary=summary, archived=True,
        )
