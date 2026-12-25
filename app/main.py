import os

import numpy as np
from fastapi import FastAPI
from fastapi import HTTPException
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI()
client = AsyncOpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ["OPENAI_BASE_URL"],
)

chunks: list[dict] = []


class IngestRequest(BaseModel):
    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


class IngestResponse(BaseModel):
    doc_id: str
    chunks_added: int


class QuerySource(BaseModel):
    doc_id: str
    chunk_index: int
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[QuerySource]


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": len(chunks)}


@app.post("/ingest")
async def ingest(body: IngestRequest) -> IngestResponse:
    text_chunks = [
        body.text[index:index + 300]
        for index in range(0, len(body.text), 300)
    ]
    embedding_response = await client.embeddings.create(
        model=os.environ["EMBED_MODEL"],
        input=text_chunks,
    )
    chunks.extend(
        {
            "doc_id": body.doc_id,
            "text": chunk,
            "chunk_index": index,
            "embedding": np.array(
                embedding_response.data[index].embedding,
                dtype=np.float32,
            ),
        }
        for index, chunk in enumerate(text_chunks)
    )
    return IngestResponse(
        doc_id=body.doc_id,
        chunks_added=len(text_chunks),
    )


@app.post("/query")
async def query(body: QueryRequest) -> QueryResponse:
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet",
        )

    embedding_response = await client.embeddings.create(
        model=os.environ["EMBED_MODEL"],
        input=[body.question],
    )
    query_embedding = np.array(
        embedding_response.data[0].embedding,
        dtype=np.float32,
    )
    query_norm = np.linalg.norm(query_embedding)

    scored_chunks = []
    for chunk in chunks:
        chunk_embedding = chunk["embedding"]
        chunk_norm = np.linalg.norm(chunk_embedding)
        denominator = query_norm * chunk_norm
        score = (
            float(np.dot(query_embedding, chunk_embedding) / denominator)
            if denominator != 0
            else 0.0
        )
        scored_chunks.append((score, chunk))

    ranked_chunks = sorted(
        scored_chunks,
        key=lambda item: item[0],
        reverse=True,
    )
    top_chunks = [
        chunk
        for _, chunk in ranked_chunks[:body.top_k]
    ]
    context = "\n\n".join(
        f"[{chunk['doc_id']}:{chunk['chunk_index']}]\n{chunk['text']}"
        for chunk in top_chunks
    )
    chat_response = await client.chat.completions.create(
        model=os.environ["CHAT_MODEL"],
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question using only the provided context. "
                    "If the context does not contain the answer, say so."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{body.question}",
            },
        ],
    )
    answer = chat_response.choices[0].message.content or ""
    sources = [
        QuerySource(
            doc_id=chunk["doc_id"],
            chunk_index=chunk["chunk_index"],
            score=score,
            text=chunk["text"],
        )
        for score, chunk in ranked_chunks[:body.top_k]
    ]
    return QueryResponse(answer=answer, sources=sources)