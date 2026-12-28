import asyncio
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.chunker import TextChunker
from app.graph import build_rag_graph
from app.hybrid_store import HybridVectorStore
from app.llm import LLMError
from app.main import app, get_llm, get_store
from app.rrf import rrf_fuse
from app.store import InMemoryVectorStore, StoredChunk


class FakeLLMClient:
    async def embed(self, texts: list[str]) -> list[np.ndarray]:
        return [
            np.array([1.0, 0.0], dtype=np.float32)
            for _ in texts
        ]

    async def generate(self, question: str, context: str) -> str:
        return f"Fake answer using: {context}"


class FailingLLMClient:
    async def embed(self, texts: list[str]) -> list[np.ndarray]:
        raise LLMError("boom")

    async def generate(self, question: str, context: str) -> str:
        raise LLMError("boom")


@pytest.fixture
def client():
    fresh_store = HybridVectorStore(QdrantClient(":memory:"))
    app.dependency_overrides[get_store] = lambda: fresh_store
    app.dependency_overrides[get_llm] = lambda: FakeLLMClient()

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def test_chunker_overlap_no_duplicate_tail():
    chunker = TextChunker(chunk_size=6, overlap=2)
    assert chunker.split("abcdefghij") == ["abcdef", "efghij"]


def test_chunker_invalid_params():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=10, overlap=10)


def test_store_ranks_closest_vector_first():
    store = InMemoryVectorStore()
    closest = StoredChunk(
        doc_id="closest",
        chunk_index=0,
        text="closest",
        embedding=np.array([1.0, 0.0], dtype=np.float32),
    )
    other = StoredChunk(
        doc_id="other",
        chunk_index=0,
        text="other",
        embedding=np.array([0.0, 1.0], dtype=np.float32),
    )
    store.add([other, closest])

    ranked = store.search(
        np.array([0.9, 0.1], dtype=np.float32),
        top_k=2,
    )

    assert ranked[0][1] is closest


def test_rrf_fuse_rewards_document_in_both_lists():
    fused = rrf_fuse([
        ["both", "solo"],
        ["both", "other"],
        ["solo", "both"],
    ])

    assert fused[0][0] == "both"


def test_hybrid_store_boosts_exact_keyword_match():
    store = HybridVectorStore(QdrantClient(":memory:"))
    common = StoredChunk(
        doc_id="common",
        chunk_index=0,
        text="shared words",
        embedding=np.array([1.0, 0.0], dtype=np.float32),
    )
    exact = StoredChunk(
        doc_id="exact",
        chunk_index=0,
        text="shared words exactkeyword",
        embedding=np.array([1.0, 0.0], dtype=np.float32),
    )
    store.add([common, exact])

    ranked = store.search(
        np.array([1.0, 0.0], dtype=np.float32),
        top_k=2,
        query_text="exactkeyword",
    )

    assert ranked[0][1] is exact


def test_hybrid_store_deduplicates_reingested_chunks():
    store = HybridVectorStore(QdrantClient(":memory:"))
    original = StoredChunk(
        doc_id="doc",
        chunk_index=0,
        text="original keyword",
        embedding=np.array([1.0, 0.0], dtype=np.float32),
    )
    updated = StoredChunk(
        doc_id="doc",
        chunk_index=0,
        text="updated keyword",
        embedding=np.array([1.0, 0.0], dtype=np.float32),
    )
    store.add([original])
    store.add([updated])

    ranked = store.search(
        np.array([1.0, 0.0], dtype=np.float32),
        top_k=2,
        query_text="updated",
    )

    assert store.count() == 1
    assert len(ranked) == 1
    assert ranked[0][1] is updated


def test_hybrid_store_overfetches_before_fusion(monkeypatch):
    client = QdrantClient(":memory:")
    store = HybridVectorStore(client)
    chunks = [
        StoredChunk(
            doc_id=doc_id,
            chunk_index=0,
            text=doc_id,
            embedding=np.array([1.0, 0.0], dtype=np.float32),
        )
        for doc_id in (
            "dense-first",
            "dense-second",
            "shared-third",
            "bm25-first",
            "bm25-second",
        )
    ]
    store.add(chunks)
    query_ids = [store._chunk_id(chunk) for chunk in chunks]
    qdrant_id_by_chunk_id = {
        chunk_id: qdrant_id
        for qdrant_id, chunk_id in store._chunk_ids_by_qdrant_id().items()
    }
    qdrant_ids = [qdrant_id_by_chunk_id[chunk_id] for chunk_id in query_ids]
    received_limit = None

    def fake_query_points(*, limit, **kwargs):
        nonlocal received_limit
        received_limit = limit
        return type(
            "QueryResponse",
            (),
            {
                "points": [
                    type("Point", (), {"id": qdrant_id})()
                    for qdrant_id in qdrant_ids[:3]
                ]
            },
        )()

    monkeypatch.setattr(client, "query_points", fake_query_points)
    monkeypatch.setattr(
        store,
        "_bm25_ids",
        lambda query_text, candidate_k: query_ids[3:5] + [query_ids[2]],
    )

    ranked = store.search(
        np.array([1.0, 0.0], dtype=np.float32),
        top_k=2,
        query_text="query",
    )

    assert received_limit == 20
    assert ranked[0][1] is chunks[2]


def test_ingest_and_query_flow(client):
    ingest_response = client.post(
        "/ingest",
        json={"doc_id": "doc", "text": "alpha beta"},
    )
    assert ingest_response.status_code == 200
    assert ingest_response.json() == {
        "doc_id": "doc",
        "chunks_added": 1,
    }

    health_response = client.get("/health")
    assert health_response.status_code == 200
    assert health_response.json()["chunks_indexed"] > 0

    query_response = client.post(
        "/query",
        json={"question": "What is alpha?", "top_k": 1},
    )
    assert query_response.status_code == 200
    assert query_response.json()["answer"].startswith("Fake answer using:")
    source = query_response.json()["sources"][0]
    assert source["doc_id"] == "doc"
    assert source["chunk_index"] == 0
    assert source["score"] == pytest.approx(2 / 61)
    assert source["text"] == "alpha beta"


def test_query_empty_store_returns_400(client):
    response = client.post(
        "/query",
        json={"question": "What is alpha?", "top_k": 1},
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "No documents indexed yet"}


def test_graph_direct_route_skips_retrieval(monkeypatch):
    store = HybridVectorStore(QdrantClient(":memory:"))
    store.add([
        StoredChunk(
            doc_id="doc",
            chunk_index=0,
            text="indexed context",
            embedding=np.array([1.0, 0.0], dtype=np.float32),
        )
    ])

    search = Mock(side_effect=AssertionError("direct route must not retrieve"))
    monkeypatch.setattr(store, "search", search)
    result = asyncio.run(
        build_rag_graph(store, FakeLLMClient()).ainvoke(
            {"question": "hello", "top_k": 1, "sources": []}
        )
    )

    assert result["route"] == "direct"
    assert result["sources"] == []
    search.assert_not_called()


def test_graph_rag_route_returns_sources():
    store = HybridVectorStore(QdrantClient(":memory:"))
    chunk = StoredChunk(
        doc_id="doc",
        chunk_index=0,
        text="indexed context",
        embedding=np.array([1.0, 0.0], dtype=np.float32),
    )
    store.add([chunk])

    result = asyncio.run(
        build_rag_graph(store, FakeLLMClient()).ainvoke(
            {"question": "What is indexed?", "top_k": 1, "sources": []}
        )
    )

    assert result["route"] == "rag"
    assert result["sources"][0][1] is chunk


def test_llm_failure_returns_502(client):
    app.dependency_overrides[get_llm] = lambda: FailingLLMClient()

    response = client.post(
        "/ingest",
        json={"doc_id": "doc", "text": "alpha beta"},
    )

    assert response.status_code == 502
    assert response.json() == {"detail": "boom"}
