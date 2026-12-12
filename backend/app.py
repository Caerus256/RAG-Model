"""The Flask app: the chat page and the upload, ask and document-list endpoints.

Run it with:  flask --app backend.app run
"""

from dotenv import load_dotenv
from flask import (
    Blueprint,
    Flask,
    current_app,
    jsonify,
    render_template,
    request,
    session,
)
from werkzeug.utils import secure_filename

from . import auth
from .auth import api_login_required, login_required
from .config import Settings, load_settings
from .db import close_db, get_db, init_db
from .ingest import UnreadablePdf, ingest_pdf
from .rag import answer_question, build_graph
from .services import Services, build_services

bp = Blueprint("main", __name__)

MAX_QUESTION_LENGTH = 1000


def create_app(
    settings: Settings | None = None, services: Services | None = None
) -> Flask:
    """Build the app. Tests pass their own settings and fake services."""
    if settings is None:
        load_dotenv()
        settings = load_settings()

    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=settings.secret_key,
        MAX_CONTENT_LENGTH=settings.max_upload_mb * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
    )
    app.extensions["settings"] = settings
    if services is not None:
        app.extensions["services"] = services

    init_db(settings.database_path)
    app.teardown_appcontext(close_db)
    app.register_blueprint(auth.bp)
    app.register_blueprint(bp)

    @app.errorhandler(413)
    def too_large(_error):
        return (
            jsonify(error=f"File is larger than {settings.max_upload_mb} MB."),
            413,
        )

    return app


def get_services() -> Services:
    """The model and vector store clients, created the first time they're needed."""
    extensions = current_app.extensions
    if "services" not in extensions:
        extensions["services"] = build_services(extensions["settings"])
    return extensions["services"]


def get_graph():
    extensions = current_app.extensions
    if "graph" not in extensions:
        services = get_services()
        settings = extensions["settings"]
        extensions["graph"] = build_graph(
            services.llm,
            services.store,
            top_k=settings.top_k,
            max_rewrites=settings.max_rewrites,
        )
    return extensions["graph"]


@bp.route("/")
@login_required
def index():
    return render_template("index.html", username=session.get("username"))


@bp.route("/documents")
@api_login_required
def documents():
    rows = (
        get_db()
        .execute(
            "SELECT id, filename, pages, chunks, uploaded_at FROM documents "
            "WHERE user_id = ? ORDER BY id DESC",
            (session["user_id"],),
        )
        .fetchall()
    )
    return jsonify(documents=[dict(row) for row in rows])


@bp.route("/upload", methods=["POST"])
@api_login_required
def upload():
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify(error="Choose a PDF file to upload."), 400

    filename = secure_filename(file.filename)
    if not filename.lower().endswith(".pdf"):
        return jsonify(error="Only PDF files are supported."), 400

    settings = current_app.extensions["settings"]
    user_id = session["user_id"]
    db = get_db()

    # Insert the row first so the chunks can carry the document's id.
    doc_id = db.execute(
        "INSERT INTO documents (user_id, filename) VALUES (?, ?)", (user_id, filename)
    ).lastrowid
    try:
        pages, chunks = ingest_pdf(
            file.stream,
            filename=filename,
            user_id=user_id,
            doc_id=doc_id,
            store=get_services().store,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    except UnreadablePdf as exc:
        db.rollback()
        return jsonify(error=str(exc)), 400
    except Exception:
        db.rollback()
        current_app.logger.exception("Indexing %s failed", filename)
        return jsonify(error="Could not index that file. Try again."), 502

    db.execute(
        "UPDATE documents SET pages = ?, chunks = ? WHERE id = ?",
        (pages, chunks, doc_id),
    )
    db.commit()
    return jsonify(
        message=f"Indexed {filename}: {pages} pages, {chunks} chunks.",
        document={"id": doc_id, "filename": filename, "pages": pages, "chunks": chunks},
    )


@bp.route("/ask", methods=["POST"])
@api_login_required
def ask():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    if not question:
        return jsonify(error="Type a question first."), 400
    if len(question) > MAX_QUESTION_LENGTH:
        return jsonify(error="That question is too long."), 400

    try:
        result = answer_question(get_graph(), question, session["user_id"])
    except Exception:
        current_app.logger.exception("Answering failed")
        return jsonify(error="Could not answer right now. Try again."), 502
    return jsonify(result)
