from dataclasses import dataclass

import numpy as np


@dataclass
class StoredChunk:
    doc_id: str
    chunk_index: int
    text: str
    embedding: np.ndarray


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._chunks: list[StoredChunk] = []

    def add(self, items: list[StoredChunk]) -> None:
        self._chunks.extend(items)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        query_text: str | None = None,
    ) -> list[tuple[float, StoredChunk]]:
        query_norm = np.linalg.norm(query_embedding)
        scored_chunks: list[tuple[float, StoredChunk]] = []

        for chunk in self._chunks:
            chunk_norm = np.linalg.norm(chunk.embedding)
            denominator = query_norm * chunk_norm
            score = (
                float(np.dot(query_embedding, chunk.embedding) / denominator)
                if denominator != 0
                else 0.0
            )
            scored_chunks.append((score, chunk))

        scored_chunks.sort(key=lambda item: item[0], reverse=True)
        return scored_chunks[:top_k]

    def count(self) -> int:
        return len(self._chunks)
