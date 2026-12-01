"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import ENTITY_TYPES, canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    # Part 6 — TODO: label match in the question + BM25 page seeds
    q_canon = re.sub(r"\(\s*\)", "", canon(question))
    seeds: list[str] = []
    labels = []
    for n, d in g.nodes(data=True):
        if d.get("type") == "Symbol" or d.get("type") in ENTITY_TYPES:
            label = canon(d.get("label", ""))
            if label:
                labels.append((label, n))
    for label, n in sorted(labels, key=lambda x: -len(x[0])):
        if len(label) < 4 and " " not in label:
            continue                    # single short words match too much
        pattern = r"(?<![a-z0-9.])" + re.escape(label) + r"(?![a-z0-9])"
        if re.search(pattern, q_canon):
            if n not in seeds:
                seeds.append(n)
    for chunk in get_retriever().search(question, k_pages):
        page_id = f"page:{chunk['slug']}"
        if page_id in g and page_id not in seeds:
            seeds.append(page_id)
    return seeds


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    # Part 6 — TODO: BFS over in+out edges with relation filter and hub cut-off
    visited = set(start)
    traversed: list[tuple] = []
    seen_edges: set[tuple] = set()
    frontier = list(start)
    seed_set = set(start)
    for _ in range(hops):
        nxt = []
        for node in frontier:
            if node not in g:
                continue
            if node not in seed_set and g.degree(node) > HUB_DEGREE:
                continue                # reached, but not expanded further
            neighbours = []
            for u, v, d in g.out_edges(node, data=True):
                neighbours.append((u, v, d))
            for u, v, d in g.in_edges(node, data=True):
                neighbours.append((v, u, d))     # reverse the in-edge so (u, v) = (node, other)
            for u, v, d in neighbours:
                if d.get("relation") in SKIP_RELATIONS:
                    continue
                edge_key = (u, v, d.get("relation"), d.get("source"))
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    traversed.append((u, v, d))
                if v not in visited:
                    visited.add(v)
                    nxt.append(v)
        frontier = nxt
        if not frontier:
            break
    return visited, traversed


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    # Part 6 — TODO: rank + format facts, then attach one passage per top page
    question_tokens = set(tokenize(question))
    keep_relations = {"RELATED", "LINKS_TO", "MENTIONS"}
    scored = []
    for u, v, d in edges:
        if d.get("layer") == "llm" or d.get("relation") in keep_relations:
            scored.append((_edge_score(d, question_tokens, g, u, v), u, v, d))
    scored.sort(key=lambda x: -x[0])

    lines, cited = [], {}
    for _, u, v, d in scored[:MAX_FACTS]:
        source = d.get("source", "")
        if source and f"page:{source}" not in g:
            source = ""             # RELATED/MENTIONS edges carry a synthetic source, not a page
        evidence = d.get("evidence", "")
        line = f"{_label(g, u)} -[{d.get('relation')}]-> {_label(g, v)}   [{source}]"
        if evidence:
            line += f' "{evidence[:160]}"'
        lines.append(line)
        if source:
            cited[source] = cited.get(source, 0) + 1
    context = "Knowledge graph facts:\n" + ("\n".join(lines) or "(no semantic facts found)")

    pages = [s for s, _ in sorted(cited.items(), key=lambda kv: -kv[1])][:MAX_PAGES]
    retriever = get_retriever()
    passages = []
    for slug in pages:
        hits = [c for c in retriever.search(question, 30) if c["slug"] == slug]
        if hits:
            passages.append(f"[{slug}] {hits[0]['text']}")
    if passages:
        context += "\n\nPassages:\n" + "\n\n".join(passages)
    return context, pages


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
