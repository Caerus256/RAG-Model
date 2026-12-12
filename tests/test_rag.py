import pytest
from langchain_core.documents import Document

from backend.rag import NOT_FOUND, answer_question, build_graph, parse_grades

from .conftest import ScriptedChat


def passage(text, *, user_id=1, filename="notes.pdf", page=1):
    return Document(
        page_content=text,
        metadata={"user_id": user_id, "doc_id": 1, "filename": filename, "page": page},
    )


@pytest.fixture
def filled_store(store):
    store.add_documents(
        [
            passage("The capital of France is Paris.", page=2),
            passage("Bananas are rich in potassium.", page=5),
        ]
    )
    return store


@pytest.mark.parametrize(
    "reply, count, expected",
    [
        ("1, 3", 4, [1, 3]),
        ("none", 4, []),
        ("Passages 2 and 2 help.", 4, [2]),
        ("7", 4, []),
        ("", 4, []),
    ],
)
def test_parse_grades(reply, count, expected):
    assert parse_grades(reply, count) == expected


def test_answers_from_relevant_passage_with_source(filled_store):
    llm = ScriptedChat(responses=["1", "Paris [1]."])
    graph = build_graph(llm, filled_store, top_k=2)

    result = answer_question(graph, "What is the capital of France?", user_id=1)

    assert result["answer"] == "Paris [1]."
    assert result["rewrites"] == 0
    assert result["sources"] == [
        {
            "number": 1,
            "filename": "notes.pdf",
            "page": 2,
            "text": "The capital of France is Paris.",
        }
    ]
    grade_prompt, answer_prompt = llm.prompts
    assert "Bananas" in grade_prompt  # the grader saw both search results
    assert "Bananas" not in answer_prompt  # the answer only saw the relevant one


def test_rewrites_the_query_when_nothing_is_relevant(filled_store):
    llm = ScriptedChat(
        responses=["none", "capital of France", "1", "It is Paris [1]."]
    )
    graph = build_graph(llm, filled_store, top_k=1)

    result = answer_question(graph, "Where does the Eiffel Tower stand?", user_id=1)

    assert result["rewrites"] == 1
    assert result["answer"] == "It is Paris [1]."
    assert result["sources"][0]["page"] == 2
    assert len(llm.prompts) == 4  # grade, rewrite, grade, answer


def test_gives_up_without_guessing(filled_store):
    llm = ScriptedChat(responses=["none", "another query", "none"])
    graph = build_graph(llm, filled_store, top_k=2, max_rewrites=1)

    result = answer_question(graph, "Who won the 1987 cricket world cup?", user_id=1)

    assert result["answer"] == NOT_FOUND
    assert result["sources"] == []
    assert result["rewrites"] == 1
    assert len(llm.prompts) == 3  # no fourth call to write an answer


def test_other_users_documents_are_never_retrieved(filled_store):
    llm = ScriptedChat(responses=["capital city France"])
    graph = build_graph(llm, filled_store, top_k=4)

    result = answer_question(graph, "What is the capital of France?", user_id=2)

    assert result["answer"] == NOT_FOUND
    assert result["sources"] == []
    # User 2 has no documents, so the only model call is the query rewrite,
    # and user 1's text was never put in front of the model.
    assert len(llm.prompts) == 1
    assert "Paris" not in llm.prompts[0]
