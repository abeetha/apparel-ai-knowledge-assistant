"""Search local documents and display the original text with citations."""

import argparse
from pathlib import Path

from app.retrieval.vector_store import DEFAULT_STORE, VectorStore


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find the three closest PDF passages.")
    parser.add_argument("query")
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    args = parser.parse_args()
    if not args.query.strip():
        parser.error("Enter a search question.")
    results = VectorStore(args.store).search(args.query)
    if not results:
        print("No indexed text. Index a PDF with extractable text first.")
    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. {result['source_filename']} | page {result['page_number']} "
            f"| cosine similarity {result['similarity']:.4f}"
        )
        print(result["text"])
