from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

chunks: list[dict] = []


class IngestRequest(BaseModel):
    doc_id: str
    text: str


class QueryRequest(BaseModel):
    question: str
    top_k: int = 3


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": len(chunks)}


@app.post("/ingest")
def ingest(body: IngestRequest):
    text_chunks = [
        body.text[index:index + 300]
        for index in range(0, len(body.text), 300)
    ]
    chunks.extend(
        {"doc_id": body.doc_id, "text": chunk}
        for chunk in text_chunks
    )
    return {"doc_id": body.doc_id, "chunks_added": len(text_chunks)}