"""Measure retrieval on the sample PDFs.

For each question in questions.json we know which page holds the answer. The
score is the share of questions where a chunk from one of those pages shows up
in the top k search results (hit rate at k). That checks retrieval only.

With --answers each question also goes through the whole answering flow
(retrieve, grade, rewrite, generate). A question counts when the answer cites,
with [n], a passage from one of the expected pages. That checks that the flow
answers from the right place; it does not judge the wording.

    python -m evaluation.run_eval               # the embedding model set in .env
    python -m evaluation.run_eval --answers     # also run the full flow (uses the chat model)
    python -m evaluation.run_eval --baseline    # keyword baseline, no key needed
"""

import argparse
import json
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore

from backend.config import load_settings
from backend.ingest import ingest_pdf
from backend.rag import NOT_FOUND, answer_question, build_graph
from backend.services import (
    OPENAI_DEFAULT_EMBEDDING_MODEL,
    build_chat_model,
    build_embeddings,
    search,
)

from .baseline import WordHashEmbeddings

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PDFS = ROOT / "sample_pdfs"
QUESTIONS = Path(__file__).resolve().parent / "questions.json"
EVAL_USER = 0


def index_samples(store: VectorStore) -> int:
    """Index every sample PDF the same way the app does. Returns the chunk count."""
    total = 0
    for doc_id, path in enumerate(sorted(SAMPLE_PDFS.glob("*.pdf")), start=1):
        with open(path, "rb") as handle:
            _pages, chunks = ingest_pdf(
                handle, filename=path.name, user_id=EVAL_USER, doc_id=doc_id, store=store
            )
        total += chunks
    return total


def hit_rate(store: VectorStore, questions: list[dict], k: int) -> tuple[int, list[dict]]:
    """Count questions whose expected page is in the top k. Also returns the misses."""
    hits = 0
    misses = []
    for item in questions:
        results = search(store, item["question"], EVAL_USER, k)
        found = [(doc.metadata["filename"], doc.metadata["page"]) for doc in results]
        if any(name == item["filename"] and page in item["pages"] for name, page in found):
            hits += 1
        else:
            misses.append({**item, "retrieved": found})
    return hits, misses


def answer_rate(graph, questions: list[dict], pause: float = 0.0) -> tuple[int, list[dict]]:
    """Count questions whose answer cites a passage from an expected page."""
    correct = 0
    misses = []
    for item in questions:
        result = answer_question(graph, item["question"], EVAL_USER)
        cited = {int(number) for number in re.findall(r"\[(\d+)\]", result["answer"])}
        cited_pages = [
            (source["filename"], source["page"])
            for source in result["sources"]
            if source["number"] in cited
        ]
        if any(name == item["filename"] and page in item["pages"] for name, page in cited_pages):
            correct += 1
        else:
            if result["answer"] == NOT_FOUND:
                reason = "said not found"
            elif not cited_pages:
                reason = "gave no citation"
            else:
                reason = f"cited {cited_pages}"
            misses.append({**item, "reason": reason, "answer": result["answer"]})
        time.sleep(pause)
    return correct, misses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--k", type=int, default=4, help="how many chunks to retrieve")
    parser.add_argument(
        "--baseline", action="store_true", help="use keyword vectors, no API key"
    )
    parser.add_argument(
        "--answers", action="store_true", help="also run the full answering flow"
    )
    parser.add_argument(
        "--pause", type=float, default=0.0, help="seconds to wait between questions"
    )
    args = parser.parse_args()
    if args.answers and args.baseline:
        parser.error("--answers needs the real models, so it can't be used with --baseline")

    if args.baseline:
        embeddings = WordHashEmbeddings()
        label = "keyword baseline"
    else:
        load_dotenv()
        settings = load_settings(require_secret_key=False)
        embeddings = build_embeddings(settings)
        model = settings.embedding_model or OPENAI_DEFAULT_EMBEDDING_MODEL
        label = f"{settings.llm_provider} {model}"

    store = InMemoryVectorStore(embeddings)
    chunks = index_samples(store)
    questions = json.loads(QUESTIONS.read_text())
    hits, misses = hit_rate(store, questions, args.k)

    print(f"Embeddings: {label}")
    print(f"Indexed {chunks} chunks from {len(list(SAMPLE_PDFS.glob('*.pdf')))} PDFs")
    print(f"Hit rate at {args.k}: {hits}/{len(questions)} ({hits / len(questions):.0%})")
    for miss in misses:
        print(f"  MISS  {miss['question']}")
        print(f"        expected {miss['filename']} pages {miss['pages']}, got {miss['retrieved']}")

    if args.answers:
        graph = build_graph(
            build_chat_model(settings),
            store,
            top_k=args.k,
            max_rewrites=settings.max_rewrites,
        )
        correct, wrong = answer_rate(graph, questions, pause=args.pause)
        print(f"Chat model: {settings.llm_provider} {settings.chat_model}")
        print(
            f"Answers citing the right page: {correct}/{len(questions)} "
            f"({correct / len(questions):.0%})"
        )
        for miss in wrong:
            print(f"  MISS  {miss['question']}")
            print(f"        expected {miss['filename']} pages {miss['pages']}, {miss['reason']}")
            print(f"        answer: {' '.join(miss['answer'].split())[:200]}")


if __name__ == "__main__":
    main()
