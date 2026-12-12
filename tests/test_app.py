import io
import sqlite3

from backend.rag import NOT_FOUND

from .conftest import sign_up, upload


def test_everything_needs_a_login(make_app):
    app, _ = make_app()
    client = app.test_client()

    page = client.get("/")
    assert page.status_code == 302
    assert page.headers["Location"].endswith("/login")

    assert client.get("/documents").status_code == 401
    assert client.post("/ask", json={"question": "hi"}).status_code == 401
    assert client.post("/upload", data={}).status_code == 401


def test_register_checks_input(make_app):
    app, _ = make_app()
    client = app.test_client()

    short_name = client.post("/register", data={"username": "ab", "password": "long-enough"})
    short_password = client.post("/register", data={"username": "asha", "password": "short"})
    assert short_name.status_code == 400
    assert short_password.status_code == 400

    first = client.post("/register", data={"username": "asha", "password": "long-enough"})
    again = client.post("/register", data={"username": "asha", "password": "long-enough"})
    assert first.status_code == 302
    assert again.status_code == 400
    assert b"taken" in again.data


def test_passwords_are_stored_hashed(make_app):
    app, _ = make_app()
    sign_up(app.test_client(), "asha", "correct-horse")

    conn = sqlite3.connect(app.extensions["settings"].database_path)
    stored = conn.execute("SELECT password_hash FROM users").fetchone()[0]
    conn.close()
    assert "correct-horse" not in stored


def test_login_and_logout(make_app):
    app, _ = make_app()
    client = app.test_client()
    client.post("/register", data={"username": "asha", "password": "correct-horse"})

    wrong = client.post("/login", data={"username": "asha", "password": "wrong-password"})
    assert wrong.status_code == 401
    assert client.get("/documents").status_code == 401

    right = client.post("/login", data={"username": "asha", "password": "correct-horse"})
    assert right.status_code == 302
    assert b"asha" in client.get("/").data

    client.post("/logout")
    assert client.get("/documents").status_code == 401


def test_upload_rejects_what_it_cannot_read(make_app, store):
    app, _ = make_app()
    client = app.test_client()
    sign_up(client, "asha")

    no_file = client.post("/upload", data={}, content_type="multipart/form-data")
    text_file = client.post(
        "/upload",
        data={"file": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    broken_pdf = client.post(
        "/upload",
        data={"file": (io.BytesIO(b"not really a pdf"), "broken.pdf")},
        content_type="multipart/form-data",
    )

    assert no_file.status_code == 400
    assert text_file.status_code == 400
    assert broken_pdf.status_code == 400
    assert client.get("/documents").get_json()["documents"] == []
    assert len(store.store) == 0


def test_upload_then_ask_returns_answer_with_sources(make_app):
    app, llm = make_app(["1", "The sample has 170 reviews [1]."])
    client = app.test_client()
    sign_up(client, "asha")

    uploaded = upload(client)
    assert uploaded.status_code == 200
    assert uploaded.get_json()["document"]["pages"] == 6

    listed = client.get("/documents").get_json()["documents"]
    assert [doc["filename"] for doc in listed] == ["pdf4testing.pdf"]
    assert listed[0]["chunks"] > 0

    reply = client.post(
        "/ask", json={"question": "How many SLRs were in the final data analysis sample?"}
    )
    body = reply.get_json()
    assert reply.status_code == 200
    assert body["answer"] == "The sample has 170 reviews [1]."
    assert body["sources"][0]["filename"] == "pdf4testing.pdf"
    assert 1 <= body["sources"][0]["page"] <= 6
    assert len(llm.prompts) == 2


def test_ask_needs_a_question(make_app):
    app, _ = make_app()
    client = app.test_client()
    sign_up(client, "asha")

    assert client.post("/ask", json={"question": "   "}).status_code == 400
    assert client.post("/ask", json={"question": "x" * 1001}).status_code == 400
    assert client.post("/ask", data="not json").status_code == 400


def test_users_only_see_their_own_documents(make_app):
    # Script: asha's question is graded and answered; ravi's question finds
    # nothing, so the only model call is one query rewrite.
    app, llm = make_app(["1", "Answer for asha [1].", "another query"])
    asha = app.test_client()
    ravi = app.test_client()
    sign_up(asha, "asha")
    sign_up(ravi, "ravi")

    upload(asha)
    question = {"question": "How many SLRs were in the final data analysis sample?"}

    assert asha.post("/ask", json=question).get_json()["sources"]

    assert ravi.get("/documents").get_json()["documents"] == []
    answer = ravi.post("/ask", json=question).get_json()
    assert answer["answer"] == NOT_FOUND
    assert answer["sources"] == []
    # Three model calls in total: two for asha, one rewrite for ravi. Ravi's
    # prompt holds his question but none of the text from asha's document.
    assert len(llm.prompts) == 3
    assert "Passages:" in llm.prompts[0]
    assert "Passages:" not in llm.prompts[2]
