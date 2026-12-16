"""ChromaDB-backed vector memory for semantic recall."""

from __future__ import annotations

from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.config import settings
from src.graph.state import AgentMemory


class ChromaMemory:
    """Vector memory layer backed by ChromaDB.

    Provides semantic search over long-term memories so the supervisor
    can recall relevant past episodes, facts, and preferences before
    planning a new task.
    """

    COLLECTION_EPISODES = "memory_episodes"
    COLLECTION_FACTS = "memory_facts"
    COLLECTION_PREFERENCES = "memory_preferences"

    def __init__(self):
        self._client: chromadb.ClientAPI | None = None
        self._collections: dict[str, Any] = {}

    @property
    def client(self) -> chromadb.ClientAPI:
        if self._client is None:
            if settings.chroma_mode == "http":
                self._client = chromadb.HttpClient(
                    host=settings.chroma_host,
                    port=settings.chroma_port,
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
            elif settings.chroma_mode == "persistent":
                self._client = chromadb.PersistentClient(
                    path=settings.chroma_persist_directory,
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
            else:
                self._client = chromadb.Client(
                    settings=ChromaSettings(anonymized_telemetry=False)
                )
        return self._client

    def _get_collection(self, name: str) -> Any:
        if name not in self._collections:
            self._collections[name] = self.client.get_or_create_collection(name)
        return self._collections[name]

    def add_memory(self, memory: AgentMemory, embedding: list[float]) -> None:
        """Add a memory embedding to the appropriate collection."""
        collection_name = {
            "episode": self.COLLECTION_EPISODES,
            "fact": self.COLLECTION_FACTS,
            "preference": self.COLLECTION_PREFERENCES,
        }.get(memory.memory_type, self.COLLECTION_FACTS)

        collection = self._get_collection(collection_name)
        doc_id = memory.id or f"mem_{memory.user_id}_{abs(hash(memory.content))}"

        collection.add(
            embeddings=[embedding],
            documents=[memory.content],
            metadatas=[{
                "user_id": memory.user_id,
                "memory_type": memory.memory_type,
                "importance_score": memory.importance_score,
                "access_count": memory.access_count,
                "created_at": memory.created_at.isoformat(),
            }],
            ids=[doc_id],
        )

        # Store the ChromaDB id back reference
        memory.embedding_id = doc_id

    def search(
        self,
        query_embedding: list[float],
        user_id: str,
        memory_type: str | None = None,
        limit: int = 5,
        min_importance: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Semantic search over memories for a user."""
        collections = []
        if memory_type:
            collections = [self._collection_name_for_type(memory_type)]
        else:
            collections = [
                self.COLLECTION_EPISODES,
                self.COLLECTION_FACTS,
                self.COLLECTION_PREFERENCES,
            ]

        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for coll_name in collections:
            try:
                collection = self._get_collection(coll_name)
                query_result = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=limit,
                    where={"user_id": user_id},
                )

                docs = query_result.get("documents", [[]])[0]
                metas = query_result.get("metadatas", [[]])[0]
                ids = query_result.get("ids", [[]])[0]
                distances = query_result.get("distances", [[]])[0]

                for doc, meta, doc_id, dist in zip(docs, metas, ids, distances):
                    if doc_id in seen_ids:
                        continue
                    importance = float(meta.get("importance_score", 1.0))
                    if importance < min_importance:
                        continue
                    seen_ids.add(doc_id)
                    results.append({
                        "id": doc_id,
                        "content": doc,
                        "memory_type": meta.get("memory_type", "fact"),
                        "importance_score": importance,
                        "distance": float(dist),
                        "metadata": meta,
                    })
            except Exception:
                # Collection may not exist yet; skip gracefully
                continue

        # Sort by relevance (distance) then importance
        results.sort(key=lambda r: (r["distance"], -r["importance_score"]))
        return results[:limit]

    def delete_memory(self, embedding_id: str) -> None:
        """Delete a memory embedding by ChromaDB id."""
        for coll_name in [
            self.COLLECTION_EPISODES,
            self.COLLECTION_FACTS,
            self.COLLECTION_PREFERENCES,
        ]:
            try:
                collection = self._get_collection(coll_name)
                collection.delete(ids=[embedding_id])
            except Exception:
                continue

    def get_all_for_user(self, user_id: str) -> list[dict[str, Any]]:
        """Get all memories for a user (dashboard view)."""
        results: list[dict[str, Any]] = []
        for coll_name in [
            self.COLLECTION_EPISODES,
            self.COLLECTION_FACTS,
            self.COLLECTION_PREFERENCES,
        ]:
            try:
                collection = self._get_collection(coll_name)
                query_result = collection.get(
                    where={"user_id": user_id},
                )
                docs = query_result.get("documents", [])
                metas = query_result.get("metadatas", [])
                ids = query_result.get("ids", [])
                for doc, meta, doc_id in zip(docs, metas, ids):
                    results.append({
                        "id": doc_id,
                        "content": doc,
                        "memory_type": meta.get("memory_type", "fact"),
                        "importance_score": float(meta.get("importance_score", 1.0)),
                        "metadata": meta,
                    })
            except Exception:
                continue
        return results

    def reset_user(self, user_id: str) -> int:
        """Delete all memories for a user (right to forget)."""
        deleted = 0
        for coll_name in [
            self.COLLECTION_EPISODES,
            self.COLLECTION_FACTS,
            self.COLLECTION_PREFERENCES,
        ]:
            try:
                collection = self._get_collection(coll_name)
                query_result = collection.get(where={"user_id": user_id})
                ids = query_result.get("ids", [])
                if ids:
                    collection.delete(ids=ids)
                    deleted += len(ids)
            except Exception:
                continue
        return deleted

    @staticmethod
    def _collection_name_for_type(memory_type: str) -> str:
        return {
            "episode": ChromaMemory.COLLECTION_EPISODES,
            "fact": ChromaMemory.COLLECTION_FACTS,
            "preference": ChromaMemory.COLLECTION_PREFERENCES,
        }.get(memory_type, ChromaMemory.COLLECTION_FACTS)