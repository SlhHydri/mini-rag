import numpy as np
from fastapi import HTTPException
from openai import AsyncOpenAI, OpenAIError


class LLMClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        embed_model: str,
        chat_model: str,
    ) -> None:
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        self._embed_model = embed_model
        self._chat_model = chat_model

    async def embed(self, texts: list[str]) -> list[np.ndarray]:
        try:
            response = await self._client.embeddings.create(
                model=self._embed_model,
                input=texts,
            )
        except OpenAIError as exc:
            raise HTTPException(
                status_code=502,
                detail="Upstream LLM error",
            ) from exc

        return [
            np.array(item.embedding, dtype=np.float32)
            for item in response.data
        ]

    async def generate(self, question: str, context: str) -> str:
        try:
            response = await self._client.chat.completions.create(
                model=self._chat_model,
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
                        "content": (
                            f"Context:\n{context}\n\nQuestion:\n{question}"
                        ),
                    },
                ],
            )
        except OpenAIError as exc:
            raise HTTPException(
                status_code=502,
                detail="Upstream LLM error",
            ) from exc

        return response.choices[0].message.content or ""
