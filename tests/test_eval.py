import json

from langchain_core.documents import Document

from backend.rag import build_graph
from evaluation.run_eval import EVAL_USER, QUESTIONS, SAMPLE_PDFS, answer_rate, hit_rate

from .conftest import ScriptedChat


def test_hit_rate_counts_expected_pages(store):
    store.add_documents(
        [
            Document(
                page_content="The capital of France is Paris.",
                metadata={"user_id": EVAL_USER, "filename": "a.pdf", "page": 2},
            ),
            Document(
                page_content="Bananas are rich in potassium.",
                metadata={"user_id": EVAL_USER, "filename": "a.pdf", "page": 5},
            ),
        ]
    )
    questions = [
        {"question": "capital of France", "filename": "a.pdf", "pages": [2]},
        {"question": "capital of France", "filename": "a.pdf", "pages": [9]},
    ]

    hits, misses = hit_rate(store, questions, k=1)

    assert hits == 1
    assert misses[0]["pages"] == [9]
    assert misses[0]["retrieved"] == [("a.pdf", 2)]


def test_question_file_points_at_real_sample_pdfs():
    questions = json.loads(QUESTIONS.read_text())
    names = {path.name for path in SAMPLE_PDFS.glob("*.pdf")}
    assert len(questions) >= 15
    for item in questions:
        assert item["filename"] in names
        assert item["pages"]


def test_answer_rate_needs_a_citation_to_the_right_page(store):
    store.add_documents(
        [
            Document(
                page_content="The capital of France is Paris.",
                metadata={"user_id": EVAL_USER, "filename": "a.pdf", "page": 2},
            )
        ]
    )
    questions = [
        {"question": "capital of France", "filename": "a.pdf", "pages": [2]},  # cited, right page
        {"question": "capital of France", "filename": "a.pdf", "pages": [9]},  # cited, wrong page
        {"question": "capital of France", "filename": "a.pdf", "pages": [2]},  # no citation
        {"question": "capital of France", "filename": "a.pdf", "pages": [2]},  # not found
    ]
    llm = ScriptedChat(
        responses=[
            "1", "Paris [1].",
            "1", "Paris [1].",
            "1", "Paris.",
            "none", "capital city of France", "none",
        ]
    )
    graph = build_graph(llm, store, top_k=1)

    correct, misses = answer_rate(graph, questions)

    assert correct == 1
    assert [miss["reason"] for miss in misses] == [
        "cited [('a.pdf', 2)]",
        "gave no citation",
        "said not found",
    ]
