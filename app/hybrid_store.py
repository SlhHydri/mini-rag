from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from app.rrf import rrf_fuse
from app.store import StoredChunk


class HybridVectorStore:
    def __init__(
        self,
        client: QdrantClient,
        collection_name: str = "chunks",
    ) -> None:
        self._client = client
        self._collection_name = collection_name
        self._chunks: list[StoredChunk] = []
        self._chunk_ids: list[str] = []
        self._bm25: BM25Okapi | None = None

    def add(self, items: list[StoredChunk]) -> None:
        if not items:
            return

        if not self._client.collection_exists(self._collection_name):
            vector_size = items[0].embedding.shape[0]
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                ),
            )

        points = [
            PointStruct(
                id=str(uuid5(NAMESPACE_URL, self._chunk_id(item))),
                vector=item.embedding.tolist(),
            )
            for item in items
        ]
        self._client.upsert(
            collection_name=self._collection_name,
            points=points,
        )

        self._chunks.extend(items)
        self._chunk_ids.extend(self._chunk_id(item) for item in items)
        tokenized_corpus = [
            chunk.text.lower().split()
            for chunk in self._chunks
        ]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        query_text: str,
    ) -> list[tuple[float, StoredChunk]]:
        if top_k <= 0 or not self._chunks:
            return []

        dense_response = self._client.query_points(
            collection_name=self._collection_name,
            query=query_embedding.tolist(),
            limit=top_k,
            with_payload=False,
        )
        dense_ids = [
            self._chunk_ids_by_qdrant_id()[str(point.id)]
            for point in dense_response.points
        ]

        bm25_ids = self._bm25_ids(query_text, top_k)
        fused = rrf_fuse([dense_ids, bm25_ids])[:top_k]
        chunks_by_id = {
            self._chunk_id(chunk): chunk
            for chunk in self._chunks
        }
        return [
            (score, chunks_by_id[chunk_id])
            for chunk_id, score in fused
        ]

    def count(self) -> int:
        return len(self._chunks)

    def _bm25_ids(self, query_text: str, top_k: int) -> list[str]:
        if self._bm25 is None:
            return []

        scores = self._bm25.get_scores(query_text.lower().split())
        ranked_indexes = np.argsort(-scores, kind="stable")[:top_k]
        return [self._chunk_ids[index] for index in ranked_indexes]

    def _chunk_ids_by_qdrant_id(self) -> dict[str, str]:
        return {
            str(uuid5(NAMESPACE_URL, chunk_id)): chunk_id
            for chunk_id in self._chunk_ids
        }

    @staticmethod
    def _chunk_id(chunk: StoredChunk) -> str:
        return f"{chunk.doc_id}:{chunk.chunk_index}"
