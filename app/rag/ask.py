"""Ask one question against a local PDF index."""

import argparse
from pathlib import Path

from dotenv import load_dotenv

from app.rag.llm import LLMError
from app.rag.rag_pipeline import ask
from app.retrieval.vector_store import DEFAULT_STORE, VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer a question using indexed PDF evidence.")
    parser.add_argument("question")
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("Enter a nonempty question.")
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    store = VectorStore(args.store)
    try:
        result = ask(args.question, store)
    except LLMError as exc:
        parser.exit(1, f"LLM error: {exc}\n")
    finally:
        store.client.close()

    print(f"Question: {result['question']}")
    print(f"Answer: {result['answer']}")
    if result["sources"]:
        print("Sources:")
        for source in result["sources"]:
            print(f"- {source['source_filename']}, page {source['page_number']}")
    else:
        print("Sources: none cited")


if __name__ == "__main__":
    main()
