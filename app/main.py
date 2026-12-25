from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI()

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


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": len(chunks)}


@app.post("/ingest")
def ingest(body: IngestRequest) -> IngestResponse:
    text_chunks = [
        body.text[index:index + 300]
        for index in range(0, len(body.text), 300)
    ]
    chunks.extend(
        {"doc_id": body.doc_id, "text": chunk, "chunk_index": index}
        for index, chunk in enumerate(text_chunks)
    )
    return IngestResponse(
        doc_id=body.doc_id,
        chunks_added=len(text_chunks),
    )