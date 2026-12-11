"""Local ChromaDB vector store for semantic deduplication of past comments."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

logger = logging.getLogger(__name__)


class VectorMemory:
    """Stores past comments in ChromaDB to detect semantic repetition."""

    def __init__(
        self,
        chroma_dir: Path,
        *,
        collection_name: str = "reddit_comments",
        embedding_model: str = "",
        openai_api_key: str = "",
        openai_base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self.chroma_dir = chroma_dir
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.chroma_dir))

        embedding_fn = None
        if embedding_model and openai_api_key and not openai_api_key.startswith("sk-your-"):
            embedding_fn = OpenAIEmbeddingFunction(
                api_key=openai_api_key,
                api_base=openai_base_url,
                model_name=embedding_model,
            )

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=embedding_fn,
        )

    def count(self) -> int:
        return self._collection.count()

    def add_comment(
        self,
        comment_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Index a drafted or posted comment for future similarity checks."""
        if not text.strip():
            return
        safe_meta = {k: str(v) for k, v in (metadata or {}).items()}
        self._collection.upsert(
            ids=[comment_id],
            documents=[text],
            metadatas=[safe_meta] if safe_meta else None,
        )

    def find_similar(self, text: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return up to `top_k` semantically similar past comments with cosine similarity."""
        total = self._collection.count()
        if total == 0 or not text.strip():
            return []

        n_results = min(top_k, total)
        res = self._collection.query(
            query_texts=[text],
            n_results=n_results,
            include=["documents", "distances", "metadatas"],
        )

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]

        matches: list[dict[str, Any]] = []
        for cid, doc, dist, meta in zip(ids, docs, dists, metas):
            # Chroma cosine distance is in [0, 2]; similarity = 1 - distance
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            matches.append(
                {
                    "id": cid,
                    "text": doc,
                    "similarity": round(similarity, 4),
                    "metadata": meta or {},
                }
            )
        matches.sort(key=lambda m: m["similarity"], reverse=True)
        return matches

    def max_similarity(self, text: str) -> tuple[float, str | None]:
        """Return (highest_similarity, matching_comment_text) against stored comments."""
        matches = self.find_similar(text, top_k=1)
        if not matches:
            return 0.0, None
        return matches[0]["similarity"], matches[0]["text"]
