from contextsweep.embedders import HashingEmbedder, cosine
from contextsweep.scoring import BM25, HybridScorer, tokenize, salience
from contextsweep.types import Item, Policy


def _item(aid, turn, content, role="user", kind="text", tokens=None):
    return Item(
        aid=aid, turn=turn, role=role, kind=kind, content=content,
        tokens=tokens if tokens is not None else max(1, len(content) // 4),
    )


def test_tokenize_drops_stopwords():
    toks = tokenize("The LOGIN bug is in the AUTH flow")
    assert "login" in toks and "auth" in toks
    assert "the" not in toks and "in" not in toks


def test_bm25_ranks_relevant_doc_first():
    docs = [tokenize("fix the login auth token refresh flow"),
            tokenize("project scaffold boilerplate modules")]
    bm = BM25(docs)
    s = bm.score(tokenize("login auth"))
    assert s[0] > s[1]
    assert s[0] > 0.0


def test_bm25_empty_corpus_returns_no_scores_not_crash():
    # regression: `N = len(docs) or 1` made score() index dl[0] on an empty
    # corpus -> IndexError (hit via MCP search on a session with no items)
    assert BM25([]).score(tokenize("anything")) == []
    assert BM25([[]]).score(tokenize("anything")) == [0.0]


def test_recency_decay_prefers_recent():
    p = Policy(protect_recent_messages=0)
    sc = HybridScorer(p)
    items = [_item("a", 2, "same text here"), _item("b", 14, "same text here")]
    scores = {s.aid: s for s in sc.score(items, "same text", last_turn=14)}
    # "b" (turn 14) is the newest and must score higher on recency and total
    assert scores["b"].recency > scores["a"].recency
    assert scores["b"].total > scores["a"].total


def test_semantic_relevance_dominates_for_equal_recency():
    p = Policy(protect_recent_messages=0)
    sc = HybridScorer(p)
    items = [
        _item("auth", 5, "fix the login auth token refresh flow in auth.py"),
        _item("scaf", 5, "project scaffold boilerplate modules and structure"),
    ]
    scores = {s.aid: s for s in sc.score(items, "login auth token bug", last_turn=10)}
    assert scores["auth"].semantic > scores["scaf"].semantic
    assert scores["auth"].total > scores["scaf"].total


def test_salience_markers_and_size_penalty():
    plain = salience("a quiet line of text", 50)
    marked = salience("IMPORTANT decision: must keep this constraint", 50)
    assert marked > plain
    big = salience("IMPORTANT decision", 5000)
    small = salience("IMPORTANT decision", 50)
    assert small > big  # verbose blobs are penalized


def test_role_weights():
    p = Policy(protect_recent_messages=0)
    sc = HybridScorer(p)
    items = [
        _item("u", 3, "some content here", role="user"),
        _item("a", 3, "some content here", role="assistant"),
        _item("t", 3, "some content here", role="user", kind="tool_result"),
    ]
    scores = {s.aid: s for s in sc.score(items, "content", last_turn=5)}
    assert scores["u"].role_weight > scores["a"].role_weight > scores["t"].role_weight


def test_hashing_embedder_cosine_similarity():
    emb = HashingEmbedder(dim=128)
    q = emb.embed("fix login auth token refresh bug")
    good = emb.embed("auth token login refresh flow broken")
    bad = emb.embed("scaffold boilerplate modules structure example")
    assert cosine(q, good) > cosine(q, bad)
    assert cosine(q, q) > 0.99


def test_hybrid_scorer_with_embedder_runs():
    p = Policy(protect_recent_messages=0)
    sc = HybridScorer(p, embedder=HashingEmbedder())
    items = [_item("a", 1, "auth token login"), _item("b", 9, "unrelated scaffold")]
    scores = sc.score(items, "login auth", last_turn=10)
    assert len(scores) == 2
    assert all(0.0 <= s.total <= 1.0 for s in scores)
