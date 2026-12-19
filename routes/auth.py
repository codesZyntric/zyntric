from flask import Blueprint, current_app, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash
from database.connection import db
from database.models import User
from routes.security import get_current_user, get_or_create_csrf_token, require_csrf

auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/login", methods=["GET", "POST"])
def login_page():
    if request.method == "GET":
        csrf_token = get_or_create_csrf_token()
        has_admin = User.query.filter_by(role="admin").first() is not None
        return render_template("login.html", csrf_token=csrf_token, has_admin=has_admin)

    if not current_app.config.get("TESTING"):
        # Validate form CSRF
        supplied = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
        if not supplied or supplied != session.get("csrf_token"):
            return render_template(
                "login.html",
                csrf_token=get_or_create_csrf_token(),
                has_admin=True,
                error="Invalid session token. Please refresh and try again.",
            ), 403

    username = (request.form.get("username") or "").strip()
    password = request.form.get("password") or ""
    user = User.query.filter_by(username=username).first()

    if not user or not check_password_hash(user.password_hash, password):
        return render_template(
            "login.html",
            csrf_token=get_or_create_csrf_token(),
            has_admin=User.query.filter_by(role="admin").first() is not None,
            error="Invalid username or password.",
        ), 401

    session["user_id"] = user.id
    session["role"] = user.role
    next_url = request.args.get("next") or ("/admin" if user.role == "admin" else "/")
    if not next_url.startswith("/"):
        next_url = "/"
    return redirect(next_url)


@auth_bp.route("/api/auth/login", methods=["POST"])
@require_csrf
def api_login():
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    user = User.query.filter_by(username=username).first()
    if not user or not check_password_hash(user.password_hash, password):
        return jsonify({"error": "Invalid credentials."}), 401
    session["user_id"] = user.id
    session["role"] = user.role
    return jsonify(
        {"user": {"id": user.id, "username": user.username, "role": user.role}}
    ), 200


@auth_bp.route("/api/auth/bootstrap-admin", methods=["POST"])
@require_csrf
def bootstrap_admin():
    """Allow secure one-time admin creation ONLY when zero admin accounts exist."""
    if User.query.filter_by(role="admin").first() is not None:
        return jsonify({"error": "Administrator account already initialized."}), 409

    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "admin").strip()
    password = data.get("password") or ""
    if len(password) < 8:
        return jsonify({"error": "Admin password must be at least 8 characters."}), 400

    admin = User(
        username=username,
        password_hash=generate_password_hash(password),
        role="admin",
    )
    db.session.add(admin)
    db.session.commit()
    session["user_id"] = admin.id
    session["role"] = "admin"
    return jsonify({"message": "Zyntric Console administrator initialized.", "username": username}), 201


@auth_bp.route("/logout", methods=["POST", "GET"])
def logout():
    session.pop("user_id", None)
    session.pop("role", None)
    return redirect(url_for("chat.chat_page"))


@auth_bp.route("/api/auth/me", methods=["GET"])
def auth_me():
    user = get_current_user()
    if not user:
        return jsonify({"authenticated": False, "user": None}), 200
    return jsonify(
        {
            "authenticated": True,
            "user": {"id": user.id, "username": user.username, "role": user.role},
        }
    ), 200
