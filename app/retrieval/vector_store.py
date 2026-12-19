"""Persistent, page-cited semantic search with local ChromaDB."""

from pathlib import Path

import chromadb
from chromadb.api.types import EmbeddingFunction
from chromadb.config import Settings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from app.ingestion.chunker import Chunk

DEFAULT_STORE = Path(__file__).resolve().parents[2] / "data" / "vectorstore"


def local_embeddings() -> ONNXMiniLM_L6_V2:
    model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
    model.DOWNLOAD_PATH = DEFAULT_STORE / "models" / model.MODEL_NAME
    return model


class VectorStore:
    def __init__(
        self,
        path: Path = DEFAULT_STORE,
        embedding_function: EmbeddingFunction | None = None,
        collection_name: str = "apparel_minilm",
    ):
        self.client = chromadb.PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_function or local_embeddings(),
            configuration={"hnsw": {"space": "cosine"}},
        )

    def replace_document(self, source: str, chunks: list[Chunk]) -> int:
        """Upsert by stable position, then retire removed pages or shorter tails."""
        if any(chunk["source_filename"] != source for chunk in chunks):
            raise ValueError("All chunks must belong to the same PDF.")
        previous = self.collection.get(where={"source_filename": source}, include=[])
        ids = [chunk["chunk_id"] for chunk in chunks]
        if chunks:
            self.collection.upsert(
                ids=ids,
                documents=[chunk["text"] for chunk in chunks],
                metadatas=[
                    {k: v for k, v in chunk.items() if k not in ("text", "chunk_id")}
                    for chunk in chunks
                ],
            )
        stale = set(previous["ids"]).difference(ids)
        if stale:
            self.collection.delete(ids=list(stale))
        return len(ids)

    def search(self, query: str, limit: int = 3) -> list[dict]:
        """Return the closest original passages with cosine similarity scores."""
        if not query.strip() or limit < 1:
            raise ValueError("Use a nonempty query and a positive result limit.")
        count = self.collection.count()
        if not count:
            return []
        matches = self.collection.query(
            query_texts=[query],
            n_results=min(limit, count),
            include=["documents", "metadatas", "distances"],
        )
        return [
            {
                **metadata,
                "chunk_id": chunk_id,
                "text": text,
                "similarity": 1.0 - distance,
            }
            for chunk_id, text, metadata, distance in zip(
                matches["ids"][0],
                matches["documents"][0],
                matches["metadatas"][0],
                matches["distances"][0],
                strict=True,
            )
        ]
