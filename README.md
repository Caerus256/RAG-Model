# Document Q&A with Retrieval-Augmented Generation (RAG)

A Flask web app where you log in, upload PDFs and ask questions about them in a chat. Answers come from an OpenAI or Gemini model that is only shown passages retrieved from your own documents, and every answer lists the file and page it used.

## How it works

**Uploading a PDF**

1. The text of each page is extracted with `pypdf`.
2. Each page is split into overlapping chunks (800 characters, 200 overlap). Pages are split one at a time, so every chunk belongs to exactly one page.
3. Each chunk is embedded with the provider's embedding model (OpenAI or Gemini) and stored in an Astra DB (Cassandra) vector collection, together with the uploader's user id, the file name and the page number.
4. Chunks are sent 50 at a time. If the provider answers that the rate limit is reached, the app waits as long as it was told to and sends that batch again. If an upload still fails, the batches already stored are removed, so nothing is left half-indexed.

**Asking a question**

The answering flow is a LangGraph graph (`backend/rag.py`):

```
retrieve -> grade -+-> generate            some passages are relevant
    ^              +-> rewrite -> retrieve none are, and a retry is left
    |              +-> give_up             none are, and no retries left
    +--- rewrite
```

- **retrieve**: fetch the top 4 chunks for the query, filtered to the logged-in user's documents.
- **grade**: ask the model which of those chunks actually help answer the question.
- **rewrite**: if none do, ask the model for a different search query and retrieve again (once).
- **generate**: answer from the relevant chunks only, citing them as `[1]`, `[2]`.
- **give_up**: if nothing relevant turns up after the retry, say so instead of letting the model guess.

The response contains the answer and the cited passages (file, page, text), which the chat page shows under each answer.

**Accounts**

Users register with a username and password. Passwords are stored as salted hashes, and the login is kept in Flask's signed session cookie. The chat page, upload, ask and document list all require a login. The user id is attached to every chunk and applied as a filter inside the vector store, so one user's question never retrieves another user's text.

## Layout

| Path | What's in it |
|---|---|
| `backend/app.py` | App factory and the page, upload, ask and document-list routes |
| `backend/auth.py` | Register, login, logout and the login-required decorators |
| `backend/ingest.py` | PDF text extraction, chunking and batched storing |
| `backend/retry.py` | Waiting and retrying when a provider's rate limit is hit |
| `backend/rag.py` | The LangGraph answering flow and its prompts |
| `backend/services.py` | Builds the OpenAI or Gemini models and the Astra DB client; the per-user search |
| `backend/config.py`, `backend/db.py` | Settings from the environment; SQLite for users and the document list |
| `evaluation/` | Retrieval evaluation: questions with known answer pages, and the script |
| `tests/` | Tests, with a scripted chat model and local embeddings (no network) |
| `sample_pdfs/` | Three PDFs used by the tests and the evaluation |

## Setup

You need Python 3.11 or newer, an OpenAI or Gemini API key and an Astra DB database.

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env      # then fill it in
```

`.env` holds `SECRET_KEY`, the provider (`LLM_PROVIDER=openai` or `gemini`) with its API key and model names, and the Astra DB endpoint and token. Nothing secret is in the code. If you leave the two Astra values empty, vectors are kept in memory, which is enough to try the app but is lost when the server stops.

Embedding models from different providers produce vectors of different sizes, so use a new `ASTRA_DB_COLLECTION` name if you change the provider or the embedding model.

## Running

```sh
flask --app backend.app run
```

Open http://localhost:5000, register, log in, upload a PDF and ask something about it.

## Tests

```sh
pytest -q
```

The tests don't need any keys. The chat model is replaced by one that returns scripted replies, and embeddings are computed locally. They cover login and logout, upload checks, that the whole document is indexed, rate-limit retries and cleanup after a failed upload, each path through the graph (answer, rewrite and retry, give up), and that one user can't retrieve another user's documents.

## Evaluation

`evaluation/questions.json` has 20 questions about the sample PDFs, each with the page(s) where the answer is. The script indexes the PDFs the same way the app does and reports the hit rate at k: the share of questions where a chunk from an expected page is among the top k results. It measures retrieval only.

```sh
python -m evaluation.run_eval               # the embedding model set in .env
python -m evaluation.run_eval --answers     # also run the full answering flow
python -m evaluation.run_eval --baseline    # keyword baseline, no key needed
```

With `--answers`, each question also goes through the whole flow (retrieve, grade, rewrite, generate) with the real chat model. A question counts when the answer cites, with `[n]`, a passage from an expected page. This has not been measured yet.

| Embeddings | Hit rate at 4 |
|---|---|
| Keyword baseline (bag of words) | 13/20 (65%) |
| Gemini `gemini-embedding-001` | 19/20 (95%) |

## Limits

- Scanned PDFs (images without text) are rejected; there is no OCR.
- Uploaded documents can't be deleted from the page yet.
- Each question is answered on its own; earlier messages in the chat are not used.
- The forms have no CSRF tokens. The session cookie is `SameSite=Lax`, which blocks cross-site POSTs in current browsers.
