"""Registration, login and logout, plus the decorators that guard routes.

Passwords are stored as salted hashes (Werkzeug). After login the user's id is
kept in Flask's signed session cookie.
"""

import functools
import sqlite3

from flask import (
    Blueprint,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from .db import get_db

bp = Blueprint("auth", __name__)

MIN_PASSWORD_LENGTH = 8


def login_required(view):
    """For pages: send logged-out visitors to the login page."""

    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("auth.login"))
        return view(*args, **kwargs)

    return wrapped


def api_login_required(view):
    """For JSON endpoints: answer 401 instead of redirecting."""

    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return jsonify(error="Please log in first."), 401
        return view(*args, **kwargs)

    return wrapped


@bp.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html")

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")

    error = None
    if not 3 <= len(username) <= 32:
        error = "Username must be 3 to 32 characters."
    elif len(password) < MIN_PASSWORD_LENGTH:
        error = f"Password must be at least {MIN_PASSWORD_LENGTH} characters."
    else:
        db = get_db()
        try:
            db.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, generate_password_hash(password)),
            )
            db.commit()
        except sqlite3.IntegrityError:
            error = "That username is taken."

    if error:
        flash(error)
        return render_template("register.html"), 400

    flash("Account created. Please log in.")
    return redirect(url_for("auth.login"))


@bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    user = (
        get_db()
        .execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (username,),
        )
        .fetchone()
    )
    if user is None or not check_password_hash(user["password_hash"], password):
        flash("Invalid username or password.")
        return render_template("login.html"), 401

    session.clear()
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    return redirect(url_for("main.index"))


@bp.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("auth.login"))
