import os
from functools import lru_cache

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.chunker import TextChunker
from app.llm import LLMClient, LLMError
from app.schemas import (
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    QuerySource,
)
from app.store import InMemoryVectorStore, StoredChunk

load_dotenv()

app = FastAPI()
store = InMemoryVectorStore()
chunker = TextChunker()


@app.exception_handler(LLMError)
async def llm_error_handler(_, exc: LLMError):
    return JSONResponse(
        status_code=502,
        content={"detail": str(exc)},
    )


def get_store() -> InMemoryVectorStore:
    return store


def get_chunker() -> TextChunker:
    return chunker


@lru_cache
def get_llm() -> LLMClient:
    return LLMClient(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["OPENAI_BASE_URL"],
        embed_model=os.environ["EMBED_MODEL"],
        chat_model=os.environ["CHAT_MODEL"],
    )


@app.get("/health")
def health(
    store: InMemoryVectorStore = Depends(get_store),
):
    return {"status": "ok", "chunks_indexed": store.count()}


@app.post("/ingest")
async def ingest(
    body: IngestRequest,
    store: InMemoryVectorStore = Depends(get_store),
    chunker: TextChunker = Depends(get_chunker),
    llm: LLMClient = Depends(get_llm),
) -> IngestResponse:
    text_chunks = chunker.split(body.text)
    embeddings = await llm.embed(text_chunks)
    store.add([
        StoredChunk(
            doc_id=body.doc_id,
            chunk_index=index,
            text=text,
            embedding=embedding,
        )
        for index, (text, embedding) in enumerate(
            zip(text_chunks, embeddings, strict=True)
        )
    ])
    return IngestResponse(
        doc_id=body.doc_id,
        chunks_added=len(text_chunks),
    )


@app.post("/query")
async def query(
    body: QueryRequest,
    store: InMemoryVectorStore = Depends(get_store),
    llm: LLMClient = Depends(get_llm),
) -> QueryResponse:
    if store.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet",
        )

    query_embedding = (await llm.embed([body.question]))[0]
    top_ranked = store.search(query_embedding, body.top_k)
    context = "\n\n".join(
        f"[{chunk.doc_id}:{chunk.chunk_index}]\n{chunk.text}"
        for _, chunk in top_ranked
    )
    answer = await llm.generate(body.question, context)
    sources = [
        QuerySource(
            doc_id=chunk.doc_id,
            chunk_index=chunk.chunk_index,
            score=score,
            text=chunk.text,
        )
        for score, chunk in top_ranked
    ]
    return QueryResponse(answer=answer, sources=sources)
