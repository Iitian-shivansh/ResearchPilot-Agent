"""retrieval_v1: does search return the passage that answers the question?

Each question is labelled with short quotes from the documents. A chunk is relevant if it
contains one of them, so the same labels score any chunking or ranking method. Rankings
are computed in memory: exact cosine search over the production Gemini embeddings, which
is what Qdrant does for a collection this small.

    python -m src.evals.retrieval            # score all methods (embeds once, then cached)

The documents are third-party texts and are not in the repository. Their hashes are in the
benchmark file, so a changed or missing document stops the run instead of shifting scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.ranking import BM25, DEPTH, fuse

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "benchmark" / "retrieval_v1.json"
CORPUS = ROOT / "knowledge_base"
CACHE = ROOT / ".cache" / "retrieval"
RESULTS = ROOT / "results"
# query_knowledge_base stops at MAX_KB_RESULT_CHARS, which fits three default chunks.
SHOWN_TO_MODEL = 3


@dataclass(frozen=True)
class RetrievalCase:
    case_id: str
    split: str
    question: str
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class Chunk:
    document_id: str
    index: int
    text: str


def normalize(text: str) -> str:
    return " ".join(text.split())


def load_retrieval_benchmark(path: str | Path = BENCHMARK) -> tuple[dict[str, str], tuple[RetrievalCase, ...]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = tuple(RetrievalCase(c["case_id"], c["split"], c["question"], tuple(c["evidence"]))
                  for c in payload["cases"])
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("case IDs must be unique")
    for case in cases:
        if case.split not in {"dev", "test"} or not case.evidence or not all(case.evidence):
            raise ValueError(f"{case.case_id}: needs a dev/test split and non-empty evidence")
    return payload["corpus"], cases


def load_corpus(hashes: dict[str, str], root: Path = CORPUS) -> dict[str, str]:
    from src.ingestion import _read_document

    documents, problems = {}, []
    for document_id, expected in hashes.items():
        path = root / document_id
        text = normalize(_read_document(path)) if path.exists() else ""
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != expected:
            problems.append(f"{document_id} ({'changed' if text else 'missing'})")
        documents[document_id] = text
    if problems:
        raise ValueError("the corpus differs from the labelled one: " + ", ".join(problems))
    return documents


def chunk_corpus(documents: dict[str, str], size: int, overlap: int) -> list[Chunk]:
    from src.ingestion import chunk_text

    return [Chunk(document_id, index, text) for document_id, content in documents.items()
            for index, text in enumerate(chunk_text(content, size, overlap))]


# --------------------------------------------------------------------------- #
# Rankers: each returns chunk positions, best first
# --------------------------------------------------------------------------- #

def rank_dense(vectors: Any, query_vector: Any, depth: int = DEPTH) -> list[int]:
    import numpy as np

    vectors, query = np.asarray(vectors), np.asarray(query_vector)
    scores = vectors @ query / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query))
    return [int(i) for i in np.argsort(-scores, kind="stable")[:depth]]


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

def first_relevant_rank(ranking: Sequence[int], chunks: Sequence[Chunk], case: RetrievalCase) -> int | None:
    return next((rank for rank, i in enumerate(ranking, start=1)
                 if any(quote in chunks[i].text for quote in case.evidence)), None)


def summarize(ranks: Sequence[int | None]) -> dict[str, float]:
    """Each question needs one passage, so recall@k is the share of questions answered in the top k."""

    n = len(ranks)
    return {"questions": n,
            **{f"recall@{k}": sum(r is not None and r <= k for r in ranks) / n for k in (1, 3, 5, 10)},
            "mrr@10": sum(1 / r for r in ranks if r is not None and r <= 10) / n}


def paired_difference(a: Sequence[int | None], b: Sequence[int | None], k: int = SHOWN_TO_MODEL,
                      samples: int = 5000) -> tuple[float, float, float]:
    """recall@k of b minus a, with a 95% bootstrap interval over questions."""

    hit = lambda rank: rank is not None and rank <= k  # noqa: E731
    differences = [hit(y) - hit(x) for x, y in zip(a, b)]
    rng, n = random.Random(0), len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(samples))
    return sum(differences) / n, means[int(0.025 * samples)], means[int(0.975 * samples)]


# --------------------------------------------------------------------------- #
# Embeddings (the only network use)
# --------------------------------------------------------------------------- #

def embed_cached(texts: Sequence[str], kind: str, embed: Callable[[list[str]], list[list[float]]],
                 batch: int = 50, cache: Path = CACHE) -> Any:
    """Embed each distinct text once; saved after every batch, so a quota stop loses nothing."""

    import numpy as np

    path = cache / f"{kind}.npz"
    known: dict[str, Any] = {}
    if path.exists():
        with np.load(path) as stored:
            known = dict(zip(stored["keys"].tolist(), stored["vectors"]))
    keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
    todo = list(dict.fromkeys((key, text) for key, text in zip(keys, texts) if key not in known))
    for start in range(0, len(todo), batch):
        part = todo[start:start + batch]
        vectors = embed([text for _, text in part])
        if len(vectors) != len(part):
            raise ValueError(f"asked for {len(part)} embeddings, got {len(vectors)}")
        known.update({key: np.asarray(vector, dtype=np.float32) for (key, _), vector in zip(part, vectors)})
        cache.mkdir(parents=True, exist_ok=True)
        np.savez(path, keys=np.array(list(known)), vectors=np.stack(list(known.values())))
        print(f"  embedded {min(start + batch, len(todo))}/{len(todo)} {kind}", flush=True)
    return np.stack([known[key] for key in keys])


# --------------------------------------------------------------------------- #
# Run and report
# --------------------------------------------------------------------------- #

METHODS = ("dense", "bm25", "hybrid")
DESCRIPTIONS = {"dense": "Gemini embeddings, cosine (the app's search before hybrid)", "bm25": "keyword search (BM25)",
                "hybrid": "both, combined by reciprocal rank fusion (what the app uses)"}


def evaluate(chunks: Sequence[Chunk], cases: Sequence[RetrievalCase], vectors: Any,
             query_vectors: Any) -> tuple[dict[str, dict[str, int | None]], dict[str, dict[str, list[int]]]]:
    """First relevant rank, and the full ranking, per method and case."""

    keyword = BM25([chunk.text for chunk in chunks])
    rankings: dict[str, dict[str, list[int]]] = {method: {} for method in METHODS}
    for case, query_vector in zip(cases, query_vectors):
        dense, sparse = rank_dense(vectors, query_vector), keyword.rank(case.question)
        for method, ranking in zip(METHODS, (dense, sparse, fuse([dense, sparse]))):
            rankings[method][case.case_id] = ranking
    ranks = {method: {case.case_id: first_relevant_rank(rankings[method][case.case_id], chunks, case)
                      for case in cases} for method in METHODS}
    return ranks, rankings


def render_markdown(cases: Sequence[RetrievalCase], ranks: dict[str, dict[str, int | None]], corpus: str) -> str:
    lines = ["# Retrieval quality (retrieval_v1)", "",
             "Does search return the passage that answers the question? A question counts as answered in",
             f"the top k if one of the first k chunks contains the labelled quote. The model is shown about {SHOWN_TO_MODEL}",
             "chunks per search, so recall@3 is the number that matters most.", "", corpus, ""]
    for split, title in (("test", "Test questions (report these)"), ("dev", "Development questions (for tuning)")):
        ids = [case.case_id for case in cases if case.split == split]
        lines += [f"## {title}: {len(ids)}", "", "| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |",
                  "|---|---|---|---|---|---|"]
        for method in ranks:
            s = summarize([ranks[method][i] for i in ids])
            lines.append(f"| {DESCRIPTIONS.get(method, method)} | " + " | ".join(
                f"{s[key]:.3f}" for key in ("recall@1", "recall@3", "recall@5", "recall@10", "mrr@10")) + " |")
        lines.append("")
        for method in list(ranks)[1:]:
            mean, low, high = paired_difference([ranks["dense"][i] for i in ids], [ranks[method][i] for i in ids])
            lines.append(f"- Recall@3, {method} minus dense: {mean:+.3f} (95% bootstrap interval {low:+.3f} to {high:+.3f})")
        lines.append("")
    lines += ["## Rank of the first relevant chunk", "", "| Case | Split | Question | " + " | ".join(ranks) + " |",
              "|---|---|---|" + "---|" * len(ranks)]
    lines += [f"| {c.case_id} | {c.split} | {c.question} | "
              + " | ".join(str(ranks[m][c.case_id] or f">{DEPTH}") for m in ranks) + " |" for c in cases]
    lines += ["", "## Limitations", "",
              "- The questions were written by an AI assistant from randomly sampled passages, not collected from users.",
              "- A small set: intervals are wide, so small differences between methods are not evidence.",
              "- Labels started as one passage per question. Unlabelled top-3 results of all methods were then reviewed",
              "  together for every question some method missed, and 23 questions gained further valid passages. Other",
              "  passages that answer a question may still be unlabelled and count as misses.",
              "- This measures search alone, not the final answer.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score search methods on retrieval_v1.")
    parser.add_argument("--no-write", action="store_true", help="Print without updating results/.")
    args = parser.parse_args(argv)
    from src.ingestion import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE

    hashes, cases = load_retrieval_benchmark()
    documents = load_corpus(hashes)
    chunks = chunk_corpus(documents, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP)

    model: Any = None

    def client() -> Any:  # created only when something is not cached yet
        nonlocal model
        if model is None:
            import os

            from dotenv import load_dotenv
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            load_dotenv(ROOT / ".env")
            model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001",
                                                 google_api_key=os.environ["GEMINI_API_KEY"])
        return model

    queries = embed_cached([c.question for c in cases], "queries",
                           lambda texts: [client().embed_query(text) for text in texts])
    vectors = embed_cached([c.text for c in chunks], "chunks", lambda texts: client().embed_documents(texts))
    ranks, _ = evaluate(chunks, cases, vectors, queries)
    markdown = render_markdown(cases, ranks, f"Corpus: {len(documents)} public documents (MCP specification, OWASP "
                               f"LLM Top 10, six papers), {len(chunks)} chunks of {DEFAULT_CHUNK_SIZE} characters.")
    if not args.no_write:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "retrieval_v1.md").write_text(markdown, encoding="utf-8")
        (RESULTS / "retrieval_v1.json").write_text(json.dumps(
            {"benchmark": "retrieval_v1", "chunks": len(chunks), "ranks": ranks}, indent=2) + "\n", encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
