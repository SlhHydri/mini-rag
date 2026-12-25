from pydantic import BaseModel, ConfigDict, Field


class IngestRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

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
