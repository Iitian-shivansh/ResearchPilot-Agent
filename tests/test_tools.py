"""Unit tests for retrieval configuration and structured evidence output."""

import json
import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src import tools
from src.tools import query_knowledge_base


class FakeEmbeddings:
    def embed_query(self, query: str):
        return [0.1, 0.2, 0.3]


class FakeClient:
    def __init__(self):
        self.kwargs = None

    def query_points(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            points=[
                SimpleNamespace(
                    payload={
                        "text": "Relevant chunk",
                        "document_id": "notes.md",
                        "chunk_index": 2,
                    },
                    score=0.87,
                )
            ]
        )


class TestKnowledgeBaseTool(TestCase):
    def test_retrieval_passes_limit_and_score_threshold(self):
        client = FakeClient()
        with patch.dict(
            os.environ,
            {"QDRANT_URL": "https://example", "QDRANT_API_KEY": "key",
             "KB_TOP_K": "3", "KB_SCORE_THRESHOLD": "0.72"},
        ), patch("src.tools.QdrantClient", return_value=client), patch(
            "src.tools.GoogleGenerativeAIEmbeddings",
            return_value=FakeEmbeddings(),
        ):
            result = json.loads(query_knowledge_base.invoke({"query": "question"}))

        self.assertTrue(result["ok"])
        self.assertEqual(client.kwargs["limit"], 3)
        self.assertEqual(client.kwargs["score_threshold"], 0.72)
        self.assertEqual(result["evidence"][0]["evidence_id"], "KB-1")
        self.assertEqual(result["evidence"][0]["source_id"], "notes.md")

    def test_invalid_retrieval_settings_fall_back_safely(self):
        client = FakeClient()
        with patch.dict(
            os.environ,
            {"QDRANT_URL": "https://example", "QDRANT_API_KEY": "key",
             "KB_TOP_K": "invalid", "KB_SCORE_THRESHOLD": "invalid"},
        ), patch("src.tools.QdrantClient", return_value=client), patch(
            "src.tools.GoogleGenerativeAIEmbeddings",
            return_value=FakeEmbeddings(),
        ):
            query_knowledge_base.invoke({"query": "question"})

        self.assertEqual(client.kwargs["limit"], 5)
        self.assertEqual(client.kwargs["score_threshold"], 0.0)


class LongChunkClient(FakeClient):
    """One full-size ingested chunk whose key fact sits past character 500."""

    TEXT = ("Background paragraph. " * 30)[:640] + " Halcyon runs in Oslo, Nairobi and Montreal."

    def query_points(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(points=[
            SimpleNamespace(payload={"text": self.TEXT, "document_id": "overview.md", "chunk_index": 0},
                            score=0.9),
        ])


class TestKnowledgeBaseChunkVisibility(TestCase):
    def test_fact_late_in_a_full_size_chunk_reaches_the_model(self):
        # Regression: chunks were cut to 500 characters, so this fact was invisible.
        with patch.dict(os.environ, {"QDRANT_URL": "https://example", "QDRANT_API_KEY": "key"}), \
                patch("src.tools.QdrantClient", return_value=LongChunkClient()), \
                patch("src.tools.GoogleGenerativeAIEmbeddings", return_value=FakeEmbeddings()):
            result = json.loads(query_knowledge_base.invoke({"query": "regions"}))
        self.assertGreater(LongChunkClient.TEXT.find("Oslo"), 500)
        self.assertIn("Oslo, Nairobi and Montreal", result["data"]["results"])
        self.assertIn("Oslo, Nairobi and Montreal", result["evidence"][0]["excerpt"])
        self.assertNotIn("[truncated]", result["data"]["results"])

    def test_chunk_size_cap_covers_default_ingestion_chunks(self):
        from src.tools import MAX_KB_CHUNK_CHARS, MAX_KB_RESULT_CHARS
        import inspect
        import ingest
        default_chunk = int(inspect.getsource(ingest).split('"--chunk-size"')[1].split("default=")[1].split(",")[0])
        self.assertGreaterEqual(MAX_KB_CHUNK_CHARS, default_chunk)
        self.assertGreaterEqual(MAX_KB_RESULT_CHARS, 3 * default_chunk)


class CollectionClient:
    """Four stored chunks; embedding search returns them in the order given by ``dense``."""

    TEXTS = {"a": "cats sleep all day", "b": "dogs bark at night",
             "c": "error code E42 means overheating", "d": "birds sing at dawn"}

    def __init__(self, dense=("a", "b", "d"), scroll_error=None):
        self.dense, self.scroll_error = dense, scroll_error
        self.scrolls, self.limits = 0, []

    def _point(self, key, score=None):
        return SimpleNamespace(id=key, score=score,
                               payload={"text": self.TEXTS[key], "document_id": f"{key}.md", "chunk_index": 0})

    def scroll(self, *, limit, offset=None, **kwargs):
        self.scrolls += 1
        if self.scroll_error:
            raise self.scroll_error
        keys = list(self.TEXTS)
        start = offset or 0  # two chunks per page, so paging is exercised
        return [self._point(k) for k in keys[start:start + 2]], start + 2 if start + 2 < len(keys) else None

    def query_points(self, *, limit, score_threshold, **kwargs):
        self.limits.append(limit)
        scored = [(k, 0.9 - 0.1 * i) for i, k in enumerate(self.dense)]
        return SimpleNamespace(points=[self._point(k, s) for k, s in scored if s >= score_threshold][:limit])


class TestHybridSearch(TestCase):
    def setUp(self):
        tools._keyword_indexes.clear()
        self.addCleanup(tools._keyword_indexes.clear)

    def search(self, client, query="What is E42?", **env):
        with patch.dict(os.environ, {"QDRANT_URL": "https://example", "QDRANT_API_KEY": "key", **env}), \
                patch("src.tools.QdrantClient", return_value=client), \
                patch("src.tools.GoogleGenerativeAIEmbeddings", return_value=FakeEmbeddings()):
            result = json.loads(query_knowledge_base.invoke({"query": query}))
        self.assertTrue(result["ok"], result)
        return result

    @staticmethod
    def sources(result):
        return [e["source_id"] for e in result["evidence"]]

    def test_keyword_match_missed_by_embeddings_is_found(self):
        result = self.search(CollectionClient())
        self.assertIn("c.md", self.sources(result)[:2])
        found = next(e for e in result["evidence"] if e["source_id"] == "c.md")
        self.assertIsNone(found["score"])
        self.assertIn("Doc: c.md | Chunk: 0 | Score: keyword match]", result["data"]["results"])

    def test_both_searches_agreeing_ranks_first_and_keeps_the_similarity(self):
        result = self.search(CollectionClient(dense=("a", "c", "b")))
        self.assertEqual((self.sources(result)[0], result["evidence"][0]["score"]), ("c.md", 0.8))

    def test_result_limit_still_applies(self):
        client = CollectionClient()
        self.assertEqual(len(self.search(client, KB_TOP_K="2")["evidence"]), 2)
        self.assertEqual(client.limits, [50])

    def test_similarity_threshold_also_covers_keyword_matches(self):
        self.assertNotIn("c.md", self.sources(self.search(CollectionClient(), KB_SCORE_THRESHOLD="0.5")))

    def test_can_be_switched_off(self):
        client = CollectionClient()
        self.assertEqual(self.sources(self.search(client, KB_HYBRID_SEARCH="off")), ["a.md", "b.md", "d.md"])
        self.assertEqual((client.scrolls, client.limits), (0, [5]))

    def test_falls_back_to_embeddings_and_retries_later(self):
        client = CollectionClient(scroll_error=RuntimeError("timeout"))
        with self.assertLogs("src.tools", "WARNING"):
            self.assertEqual(self.sources(self.search(client)), ["a.md", "b.md", "d.md"])
        client.scroll_error = None
        self.assertIn("c.md", self.sources(self.search(client)))

    def test_large_collections_use_embeddings_alone(self):
        with patch("src.tools.MAX_KEYWORD_CHUNKS", 3), self.assertLogs("src.tools", "WARNING"):
            self.assertEqual(self.sources(self.search(CollectionClient())), ["a.md", "b.md", "d.md"])

    def test_chunks_are_read_once_until_the_index_expires(self):
        client = CollectionClient()
        self.search(client)
        self.search(client)
        self.assertEqual(client.scrolls, 2)  # one read of two pages
        with patch("src.tools.time.monotonic", return_value=float("inf")):
            self.search(client)
        self.assertEqual(client.scrolls, 4)

    def test_each_collection_has_its_own_index(self):
        client = CollectionClient()
        self.search(client, KB_COLLECTION="one")
        self.search(client, KB_COLLECTION="two")
        self.assertEqual(client.scrolls, 4)
