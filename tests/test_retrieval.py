"""Retrieval benchmark: labels, rankers and scores. No documents, keys or network needed."""

import json
import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np

from src.evals.retrieval import (
    BM25, RESULTS, Chunk, RetrievalCase, embed_cached, evaluate, first_relevant_rank, fuse, load_corpus,
    load_retrieval_benchmark, paired_difference, rank_dense, render_markdown, summarize,
)

CHUNKS = [Chunk("a", 0, "cats sleep all day"), Chunk("a", 1, "error code E42 means overheating"),
          Chunk("b", 0, "dogs bark at night")]
CASES = (RetrievalCase("q1", "test", "What is E42?", ("means overheating",)),
         RetrievalCase("q2", "dev", "Which pets nap?", ("cats sleep",)))


class TestRankers(TestCase):
    def test_bm25_finds_exact_terms_and_skips_chunks_without_any(self):
        self.assertEqual(BM25([c.text for c in CHUNKS]).rank("What is E42?"), [1])

    def test_bm25_prefers_rare_words(self):
        self.assertEqual(BM25(["the the the", "the zebra", "the dog"]).rank("the zebra")[0], 1)

    def test_dense_ignores_vector_length(self):
        self.assertEqual(rank_dense([[10, 10], [0, 1], [1, 0]], [0, 2]), [1, 0, 2])

    def test_fusion_rewards_agreement(self):
        self.assertEqual(fuse([[1, 2, 3], [4, 2, 5]])[0], 2)


class TestScores(TestCase):
    def test_metrics(self):
        s = summarize([1, 4, None, 20])
        self.assertEqual((s["recall@1"], s["recall@3"], s["recall@5"], s["recall@10"]), (0.25, 0.25, 0.5, 0.5))
        self.assertAlmostEqual(s["mrr@10"], (1 + 1 / 4) / 4)

    def test_relevance_is_the_labelled_quote(self):
        self.assertEqual(first_relevant_rank([2, 1, 0], CHUNKS, CASES[0]), 2)
        self.assertIsNone(first_relevant_rank([2, 0], CHUNKS, CASES[0]))

    def test_paired_difference(self):
        self.assertEqual(paired_difference([1, None], [1, None]), (0.0, 0.0, 0.0))
        mean, low, high = paired_difference([None] * 10, [1] * 5 + [None] * 5)
        self.assertEqual(mean, 0.5)
        self.assertTrue(0 < low < mean < high <= 1)

    def test_evaluate_and_report(self):
        ranks, _ = evaluate(CHUNKS, CASES, [[1, 0], [0, 1], [1, 1]], [[1, 0], [1, 0]])
        self.assertEqual((ranks["dense"]["q1"], ranks["bm25"]["q1"], ranks["dense"]["q2"]), (3, 1, 1))
        self.assertIsNone(ranks["bm25"]["q2"])  # no shared word
        self.assertIn("| q2 | dev | Which pets nap? | 1 | >50 |", render_markdown(CASES, ranks, "Corpus"))


class TestData(TestCase):
    def test_committed_benchmark_is_valid(self):
        corpus, cases = load_retrieval_benchmark()
        self.assertGreaterEqual(sum(c.split == "test" for c in cases), 80)
        self.assertFalse([d for d in corpus if "researchpilot" in d])

    def test_committed_report_matches_the_committed_ranks(self):
        report = json.loads((RESULTS / "retrieval_v1.json").read_text(encoding="utf-8"))
        _, cases = load_retrieval_benchmark()
        text = (RESULTS / "retrieval_v1.md").read_text(encoding="utf-8")
        corpus = next(line for line in text.splitlines() if line.startswith("Corpus:"))
        self.assertEqual(render_markdown(cases, report["ranks"], corpus), text)

    def test_changed_or_missing_documents_stop_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "a.md").write_text("new text", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"a.md \(changed\), b.md \(missing\)"):
                load_corpus({"a.md": "0", "b.md": "0"}, Path(folder))

    def test_embeddings_are_cached_and_survive_a_failure(self):
        calls = []

        def embed(texts):
            calls.append(texts)
            if len(calls) == 2:
                raise RuntimeError("quota")
            return [[len(text), 1.0] for text in texts]

        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RuntimeError):
                embed_cached(["a", "bb", "ccc"], "x", embed, batch=2, cache=Path(folder))
            vectors = embed_cached(["ccc", "a", "bb", "a"], "x", embed, batch=2, cache=Path(folder))
        self.assertEqual(calls, [["a", "bb"], ["ccc"], ["ccc"]])
        np.testing.assert_array_equal(vectors[:, 0], [3, 1, 2, 1])
