from typing import Literal, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from app.hybrid_store import HybridVectorStore
from app.llm import LLMClient
from app.store import StoredChunk


class RAGState(TypedDict):
    question: str
    top_k: int
    route: NotRequired[Literal["rag", "direct"]]
    sources: list[tuple[float, StoredChunk]]
    answer: NotRequired[str]


def build_rag_graph(store: HybridVectorStore, llm: LLMClient):
    def route_node(state: RAGState) -> dict[str, Literal["rag", "direct"]]:
        question = state["question"].strip().casefold()
        if store.count() == 0 or question in {"hi", "hello"}:
            return {"route": "direct"}
        return {"route": "rag"}

    async def retrieve_node(
        state: RAGState,
    ) -> dict[str, list[tuple[float, StoredChunk]]]:
        query_embedding = (await llm.embed([state["question"]]))[0]
        return {
            "sources": store.search(
                query_embedding,
                state["top_k"],
                state["question"],
            )
        }

    async def generate_node(state: RAGState) -> dict[str, str]:
        context = "\n\n".join(
            f"[{chunk.doc_id}:{chunk.chunk_index}]\n{chunk.text}"
            for _, chunk in state.get("sources", [])
        )
        answer = await llm.generate(state["question"], context)
        return {"answer": answer}

    graph = StateGraph(RAGState)
    graph.add_node("router", route_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        lambda state: state["route"],
        {"rag": "retrieve", "direct": "generate"},
    )
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()
