import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.chunker import TextChunker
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
    fresh_store = InMemoryVectorStore()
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
    assert query_response.json()["sources"] == [{
        "doc_id": "doc",
        "chunk_index": 0,
        "score": 1.0,
        "text": "alpha beta",
    }]


def test_query_empty_store_returns_400(client):
    response = client.post(
        "/query",
        json={"question": "What is alpha?", "top_k": 1},
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "No documents indexed yet"}


def test_llm_failure_returns_502(client):
    app.dependency_overrides[get_llm] = lambda: FailingLLMClient()

    response = client.post(
        "/ingest",
        json={"doc_id": "doc", "text": "alpha beta"},
    )

    assert response.status_code == 502
    assert response.json() == {"detail": "boom"}
