"""The question-answering flow, written as a LangGraph graph.

    retrieve -> grade -+-> generate            (some passages are relevant)
        ^              +-> rewrite -> retrieve (none are, and a retry is left)
        |              +-> give_up             (none are, and no retries left)
        +--- rewrite

retrieve  fetch the top-k chunks for the query from this user's documents
grade     ask the model which of those chunks actually help with the question
rewrite   ask the model for a better search query, then retrieve again
generate  answer from the relevant chunks only, citing them as [1], [2], ...
give_up   say the documents don't cover it, without asking the model to guess
"""

import re
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langgraph.graph import END, START, StateGraph

from .services import search

NOT_FOUND = "I couldn't find anything about that in your documents."

GRADE_PROMPT = """You are checking search results for a question.

Question: {question}

Passages:
{passages}

Which passages contain information that helps answer the question?
Reply with their numbers separated by commas, for example: 1, 3
If none of them help, reply with the single word: none"""

REWRITE_PROMPT = """A search over the user's documents found nothing useful for this question.

Question: {question}
Search query that was tried: {query}

Write one different search query that might find the answer. Use other words
for the same idea, or the terms a document would likely use.
Reply with the query only."""

ANSWER_PROMPT = """Answer the question using only the passages below.
After each fact, cite the passage it came from like [1] or [2].
If the passages do not contain the answer, say you don't know.

Passages:
{passages}

Question: {question}"""


class RagState(TypedDict, total=False):
    question: str
    user_id: int
    query: str  # what we search with; starts as the question
    passages: list[Document]  # what the last search returned
    relevant: list[Document]  # the passages that passed grading
    rewrites: int  # how many times the query has been rewritten
    answer: str


def format_passages(passages: list[Document]) -> str:
    blocks = []
    for number, doc in enumerate(passages, start=1):
        source = f"{doc.metadata.get('filename', '?')}, page {doc.metadata.get('page', '?')}"
        blocks.append(f"[{number}] ({source})\n{doc.page_content}")
    return "\n\n".join(blocks)


def parse_grades(reply: str, count: int) -> list[int]:
    """Read the grader's reply ("1, 3" or "none") as passage numbers 1..count."""
    numbers = []
    for match in re.findall(r"\d+", reply):
        number = int(match)
        if 1 <= number <= count and number not in numbers:
            numbers.append(number)
    return numbers


def build_graph(
    llm: BaseChatModel, store: VectorStore, *, top_k: int = 4, max_rewrites: int = 1
):
    def retrieve(state: RagState) -> RagState:
        query = state.get("query") or state["question"]
        passages = search(store, query, state["user_id"], top_k)
        return {"query": query, "passages": passages}

    def grade(state: RagState) -> RagState:
        passages = state["passages"]
        if not passages:
            return {"relevant": []}
        reply = llm.invoke(
            GRADE_PROMPT.format(
                question=state["question"], passages=format_passages(passages)
            )
        ).text
        keep = parse_grades(reply, len(passages))
        return {"relevant": [passages[number - 1] for number in keep]}

    def next_step(state: RagState) -> str:
        if state["relevant"]:
            return "generate"
        if state.get("rewrites", 0) < max_rewrites:
            return "rewrite"
        return "give_up"

    def rewrite(state: RagState) -> RagState:
        reply = llm.invoke(
            REWRITE_PROMPT.format(question=state["question"], query=state["query"])
        ).text.strip()
        return {
            "query": reply or state["question"],
            "rewrites": state.get("rewrites", 0) + 1,
        }

    def generate(state: RagState) -> RagState:
        reply = llm.invoke(
            ANSWER_PROMPT.format(
                question=state["question"],
                passages=format_passages(state["relevant"]),
            )
        ).text.strip()
        return {"answer": reply}

    def give_up(state: RagState) -> RagState:
        return {"answer": NOT_FOUND, "relevant": []}

    graph = StateGraph(RagState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("generate", generate)
    graph.add_node("give_up", give_up)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        next_step,
        {"generate": "generate", "rewrite": "rewrite", "give_up": "give_up"},
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", END)
    graph.add_edge("give_up", END)
    return graph.compile()


def answer_question(graph, question: str, user_id: int) -> dict:
    """Run the graph and shape the result for the API.

    Source number N is the passage the answer cites as [N].
    """
    final = graph.invoke({"question": question, "user_id": user_id, "rewrites": 0})
    sources = [
        {
            "number": number,
            "filename": doc.metadata.get("filename"),
            "page": doc.metadata.get("page"),
            "text": doc.page_content,
        }
        for number, doc in enumerate(final.get("relevant", []), start=1)
    ]
    return {
        "answer": final["answer"],
        "sources": sources,
        "rewrites": final.get("rewrites", 0),
    }
