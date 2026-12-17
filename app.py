"""
app.py - Flask application, REST APIs, and CLI management commands for CampusAI.

Provides:
- User chat interface & session-isolated REST APIs
- Admin authentication, dashboard analytics, FAQ CRUD, and log exports
- Waitress production server support & CLI helpers (--init-db, --create-admin, --download-models)
"""

import argparse
import csv
import getpass
import io
import json
import uuid
from functools import wraps
from typing import Any, Dict, Optional

from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from chatbot import CampusAIChatbot
from config import Config
from database import DatabaseManager
from preprocessing import ensure_nltk_resources


def create_app(
    test_config: Optional[Dict[str, Any]] = None,
    preload_model: bool = True,
) -> Flask:
    """Application factory creating and configuring the Flask app."""
    Config.ensure_directories()
    app = Flask(
        __name__,
        template_folder=str(Config.TEMPLATES_DIR),
        static_folder=str(Config.STATIC_DIR),
    )
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    db = DatabaseManager(db_path=app.config.get("DATABASE_PATH"))
    db.init_db(seed_faqs=True, seed_admin=True)

    chatbot = CampusAIChatbot(
        db_manager=db,
        high_threshold=app.config.get(
            "HIGH_CONFIDENCE_THRESHOLD", Config.HIGH_CONFIDENCE_THRESHOLD
        ),
        medium_threshold=app.config.get(
            "MEDIUM_CONFIDENCE_THRESHOLD", Config.MEDIUM_CONFIDENCE_THRESHOLD
        ),
        embeddings_path=app.config.get("EMBEDDINGS_PATH", Config.EMBEDDINGS_PATH),
        embeddings_meta_path=app.config.get(
            "EMBEDDINGS_META_PATH", Config.EMBEDDINGS_META_PATH
        ),
        preload_model=preload_model,
    )

    app.extensions["db"] = db
    app.extensions["chatbot"] = chatbot

    # ------------------------------------------------------------------
    # Helper functions & Auth decorators
    # ------------------------------------------------------------------

    def get_or_create_user_session_id() -> str:
        """Ensure each browser client gets an isolated anonymous session ID."""
        if "user_session_id" not in session:
            session["user_session_id"] = str(uuid.uuid4())
        return session["user_session_id"]

    def admin_required(view_func):
        """Protect admin pages and API routes."""

        @wraps(view_func)
        def wrapped(*args, **kwargs):
            if not session.get("admin_id"):
                if request.path.startswith("/api/"):
                    return jsonify({"error": "Authentication required."}), 401
                return redirect(url_for("admin_login_page"))
            return view_func(*args, **kwargs)

        return wrapped

    def parse_faq_payload(payload: Dict[str, Any], partial: bool = False) -> Dict[str, Any]:
        """Validate and normalize FAQ input from admin forms/API."""
        required_fields = ["category", "topic", "question", "answer"]
        if not partial:
            for field in required_fields:
                if not str(payload.get(field, "")).strip():
                    raise ValueError(f"Field '{field}' is required.")

        data: Dict[str, Any] = {}
        for field in ["category", "topic", "question", "answer", "source"]:
            if field in payload and payload[field] is not None:
                val = str(payload[field]).strip()
                if field in required_fields and not val:
                    raise ValueError(f"Field '{field}' cannot be empty.")
                data[field] = val

        for list_field in ["alternative_questions", "keywords"]:
            if list_field in payload and payload[list_field] is not None:
                raw_val = payload[list_field]
                if isinstance(raw_val, list):
                    data[list_field] = [str(x).strip() for x in raw_val if str(x).strip()]
                elif isinstance(raw_val, str):
                    # Accept comma-separated or newline-separated strings
                    sep = "\n" if "\n" in raw_val else ","
                    data[list_field] = [
                        x.strip() for x in raw_val.split(sep) if x.strip()
                    ]
                else:
                    raise ValueError(f"Field '{list_field}' must be a list or string.")

        return data

    # ------------------------------------------------------------------
    # Frontend Page Routes
    # ------------------------------------------------------------------

    @app.route("/")
    def index():
        get_or_create_user_session_id()
        return render_template(
            "index.html",
            college_name=Config.COLLEGE_NAME,
            suggested_questions=Config.SUGGESTED_QUESTIONS,
        )

    @app.route("/admin")
    def admin_root():
        if session.get("admin_id"):
            return redirect(url_for("admin_dashboard_page"))
        return redirect(url_for("admin_login_page"))

    @app.route("/admin/login")
    def admin_login_page():
        if session.get("admin_id"):
            return redirect(url_for("admin_dashboard_page"))
        return render_template("admin_login.html")

    @app.route("/admin/dashboard")
    @admin_required
    def admin_dashboard_page():
        return render_template(
            "dashboard.html",
            admin_username=session.get("admin_username", "Admin"),
            active_page="dashboard",
        )

    @app.route("/admin/faqs")
    @admin_required
    def admin_faqs_page():
        categories = db.get_faq_categories()
        return render_template(
            "manage_faqs.html",
            admin_username=session.get("admin_username", "Admin"),
            categories=categories,
            active_page="faqs",
        )

    @app.route("/admin/logs")
    @admin_required
    def admin_logs_page():
        return render_template(
            "chat_logs.html",
            admin_username=session.get("admin_username", "Admin"),
            active_page="logs",
        )

    # ------------------------------------------------------------------
    # Public Chat REST APIs
    # ------------------------------------------------------------------

    @app.route("/api/health", methods=["GET"])
    def health_check():
        faqs = db.get_all_faqs()
        return jsonify({"status": "ok", "faqs_count": len(faqs)}), 200

    @app.route("/api/conversations", methods=["GET"])
    def list_conversations():
        user_sid = get_or_create_user_session_id()
        search_q = request.args.get("q", "")
        conversations = db.get_conversations_by_session(user_sid, search_query=search_q)
        return jsonify({"conversations": conversations}), 200

    @app.route("/api/conversations", methods=["POST"])
    def create_conversation():
        user_sid = get_or_create_user_session_id()
        payload = request.get_json(silent=True) or {}
        title = str(payload.get("title", "New Conversation")).strip() or "New Conversation"
        conv = db.create_conversation(session_id=user_sid, title=title)
        return jsonify({"conversation": conv}), 201

    @app.route("/api/conversations/<conversation_id>", methods=["GET"])
    def get_conversation_detail(conversation_id: str):
        user_sid = get_or_create_user_session_id()
        conv = db.get_conversation(conversation_id, session_id=user_sid)
        if not conv:
            return jsonify({"error": "Conversation not found."}), 404
        messages = db.get_messages_by_conversation(conversation_id)
        return jsonify({"conversation": conv, "messages": messages}), 200

    @app.route("/api/conversations/<conversation_id>", methods=["DELETE"])
    def delete_conversation(conversation_id: str):
        user_sid = get_or_create_user_session_id()
        deleted = db.delete_conversation(conversation_id, session_id=user_sid)
        if not deleted:
            return jsonify({"error": "Conversation not found."}), 404
        chatbot.context_manager.reset_context(conversation_id)
        return jsonify({"message": "Conversation deleted."}), 200

    @app.route("/api/conversations/<conversation_id>/clear", methods=["POST"])
    def clear_conversation(conversation_id: str):
        user_sid = get_or_create_user_session_id()
        cleared = db.clear_conversation_messages(conversation_id, session_id=user_sid)
        if not cleared:
            return jsonify({"error": "Conversation not found."}), 404
        chatbot.context_manager.reset_context(conversation_id)
        return jsonify({"message": "Conversation cleared."}), 200

    @app.route("/api/chat", methods=["POST"])
    def chat_endpoint():
        user_sid = get_or_create_user_session_id()
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON request body."}), 400

        raw_message = payload.get("message")
        if not isinstance(raw_message, str) or not raw_message.strip():
            return jsonify({"error": "Message cannot be empty."}), 400

        message = raw_message.strip()
        if len(message) > 1000:
            return jsonify({"error": "Message is too long (maximum 1000 characters)."}), 400

        conversation_id = payload.get("conversation_id")
        if conversation_id:
            conv = db.get_conversation(conversation_id, session_id=user_sid)
            if not conv:
                return jsonify({"error": "Conversation not found."}), 404
        else:
            title = message[:52] + ("..." if len(message) > 52 else "")
            conv = db.create_conversation(session_id=user_sid, title=title)
            conversation_id = conv["conversation_id"]

        # Auto-title conversation on first user message
        if conv["title"] == "New Conversation":
            auto_title = message[:52] + ("..." if len(message) > 52 else "")
            db.update_conversation_title(conversation_id, user_sid, auto_title)
            conv["title"] = auto_title

        result = chatbot.process_query(
            user_message=message,
            conversation_id=conversation_id,
            persist_to_db=True,
        )

        # Return user-facing fields (do not expose similarity score as probability/accuracy)
        return (
            jsonify(
                {
                    "message_id": result["message_id"],
                    "conversation_id": conversation_id,
                    "conversation_title": conv["title"],
                    "user_message": result["user_message"],
                    "bot_response": result["bot_response"],
                    "status": result["status"],
                    "suggestions": result["suggestions"],
                    "matched_category": result["matched_category"],
                    "context_used": result["context_used"],
                    "timestamp": result["timestamp"],
                }
            ),
            200,
        )

    @app.route("/api/feedback", methods=["POST"])
    def submit_feedback():
        user_sid = get_or_create_user_session_id()
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON request body."}), 400

        message_id = str(payload.get("message_id", "")).strip()
        rating = str(payload.get("rating", "")).strip().lower()

        if not message_id:
            return jsonify({"error": "message_id is required."}), 400
        if rating not in {"up", "down"}:
            return jsonify({"error": "rating must be 'up' or 'down'."}), 400

        msg = db.get_message_with_owner(message_id, session_id=user_sid)
        if not msg:
            return jsonify({"error": "Message not found."}), 404

        saved = db.save_feedback(message_id, rating)
        return jsonify({"feedback": saved}), 200

    # ------------------------------------------------------------------
    # Admin Authentication & Analytics APIs
    # ------------------------------------------------------------------

    @app.route("/api/admin/login", methods=["POST"])
    def admin_login():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON request body."}), 400

        username = str(payload.get("username", "")).strip()
        password = str(payload.get("password", ""))

        if not username or not password:
            return jsonify({"error": "Username and password are required."}), 400

        admin = db.verify_admin(username, password)
        if not admin:
            return jsonify({"error": "Invalid username or password."}), 401

        session["admin_id"] = admin["id"]
        session["admin_username"] = admin["username"]
        return jsonify({"message": "Login successful.", "username": admin["username"]}), 200

    @app.route("/api/admin/logout", methods=["POST"])
    def admin_logout():
        session.pop("admin_id", None)
        session.pop("admin_username", None)
        return jsonify({"message": "Logged out successfully."}), 200

    @app.route("/api/admin/analytics", methods=["GET"])
    @admin_required
    def admin_analytics():
        analytics = db.get_dashboard_analytics()
        return jsonify(analytics), 200

    # ------------------------------------------------------------------
    # Admin FAQ Management APIs
    # ------------------------------------------------------------------

    @app.route("/api/admin/faqs", methods=["GET"])
    @admin_required
    def admin_list_faqs():
        search_q = request.args.get("q", "")
        category = request.args.get("category", "")
        faqs = db.get_all_faqs(search=search_q, category=category)
        categories = db.get_faq_categories()
        return jsonify({"faqs": faqs, "categories": categories}), 200

    @app.route("/api/admin/faqs", methods=["POST"])
    @admin_required
    def admin_add_faq():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON request body."}), 400
        try:
            data = parse_faq_payload(payload, partial=False)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        created = db.add_faq(data)
        chatbot.refresh_embeddings()
        return jsonify({"faq": created, "message": "FAQ added and embeddings refreshed."}), 201

    @app.route("/api/admin/faqs/<faq_id>", methods=["PUT"])
    @admin_required
    def admin_update_faq(faq_id: str):
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON request body."}), 400
        try:
            data = parse_faq_payload(payload, partial=True)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        updated = db.update_faq(faq_id, data)
        if not updated:
            return jsonify({"error": "FAQ not found."}), 404

        chatbot.refresh_embeddings()
        return jsonify({"faq": updated, "message": "FAQ updated and embeddings refreshed."}), 200

    @app.route("/api/admin/faqs/<faq_id>", methods=["DELETE"])
    @admin_required
    def admin_delete_faq(faq_id: str):
        deleted = db.delete_faq(faq_id)
        if not deleted:
            return jsonify({"error": "FAQ not found."}), 404

        chatbot.refresh_embeddings()
        return jsonify({"message": "FAQ deleted and embeddings refreshed."}), 200

    @app.route("/api/admin/refresh-embeddings", methods=["POST"])
    @admin_required
    def admin_refresh_embeddings():
        count = chatbot.refresh_embeddings()
        return jsonify(
            {
                "message": f"AI embeddings refreshed successfully for {count} FAQs.",
                "faq_count": count,
            }
        ), 200

    # ------------------------------------------------------------------
    # Admin Logs, Unanswered Questions & Exports APIs
    # ------------------------------------------------------------------

    @app.route("/api/admin/logs", methods=["GET"])
    @admin_required
    def admin_get_logs():
        limit = request.args.get("limit", default=200, type=int)
        limit = max(1, min(limit, 1000))
        logs = db.get_interaction_logs(limit=limit)
        return jsonify({"logs": logs}), 200

    @app.route("/api/admin/unanswered", methods=["GET"])
    @admin_required
    def admin_get_unanswered():
        status = request.args.get("status", "all")
        items = db.get_unanswered_questions(status=status)
        return jsonify({"unanswered": items}), 200

    @app.route("/api/admin/unanswered/<int:item_id>", methods=["PATCH"])
    @admin_required
    def admin_update_unanswered(item_id: int):
        payload = request.get_json(silent=True) or {}
        status = str(payload.get("status", "")).strip()
        if status not in {"pending", "resolved", "dismissed"}:
            return jsonify({"error": "Invalid status value."}), 400
        ok = db.update_unanswered_status(item_id, status)
        if not ok:
            return jsonify({"error": "Unanswered question not found."}), 404
        return jsonify({"message": "Status updated."}), 200

    @app.route("/api/admin/unanswered/<int:item_id>/convert", methods=["POST"])
    @admin_required
    def admin_convert_unanswered(item_id: int):
        item = db.get_unanswered_by_id(item_id)
        if not item:
            return jsonify({"error": "Unanswered question not found."}), 404

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON request body."}), 400

        # Default question from unanswered record if omitted
        if not payload.get("question"):
            payload["question"] = item["question"]

        try:
            data = parse_faq_payload(payload, partial=False)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        created_faq = db.add_faq(data)
        db.update_unanswered_status(item_id, "resolved")
        chatbot.refresh_embeddings()
        return (
            jsonify(
                {
                    "faq": created_faq,
                    "message": "Converted unanswered question into FAQ and refreshed embeddings.",
                }
            ),
            201,
        )

    @app.route("/api/admin/export/logs", methods=["GET"])
    @admin_required
    def admin_export_logs_csv():
        logs = db.get_interaction_logs(limit=5000)
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "message_id",
                "conversation_id",
                "timestamp",
                "user_message",
                "bot_response",
                "matched_faq_id",
                "matched_category",
                "similarity_score",
                "response_time_sec",
                "feedback_rating",
            ]
        )
        for row in logs:
            writer.writerow(
                [
                    row["message_id"],
                    row["conversation_id"],
                    row["timestamp"],
                    row["user_message"],
                    row["bot_response"],
                    row["matched_faq_id"] or "",
                    row["matched_category"] or "",
                    row["similarity_score"],
                    row["response_time"],
                    row["feedback_rating"] or "",
                ]
            )

        csv_bytes = output.getvalue()
        return Response(
            csv_bytes,
            mimetype="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=campusai_interaction_logs.csv"
            },
        )

    @app.route("/api/admin/export/faqs", methods=["GET"])
    @admin_required
    def admin_export_faqs_json():
        faqs = db.get_all_faqs()
        json_str = json.dumps(faqs, indent=2, ensure_ascii=False)
        return Response(
            json_str,
            mimetype="application/json",
            headers={
                "Content-Disposition": "attachment; filename=campusai_faqs_export.json"
            },
        )

    return app


def run_cli():
    """Handle CLI commands for initialization, model download, admin creation, and serving."""
    parser = argparse.ArgumentParser(description="CampusAI Application & Management CLI")
    parser.add_argument(
        "--init-db",
        action="store_true",
        help="Initialize SQLite database and seed FAQs from dataset/faqs.json.",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Download NLTK data and pretrained all-MiniLM-L6-v2 model and build embeddings.",
    )
    parser.add_argument(
        "--create-admin",
        action="store_true",
        help="Create or update an admin account interactively or via --username/--password.",
    )
    parser.add_argument("--username", type=str, help="Admin username for --create-admin.")
    parser.add_argument("--password", type=str, help="Admin password for --create-admin.")
    parser.add_argument(
        "--production",
        action="store_true",
        help="Run using Waitress production WSGI server instead of Flask dev server.",
    )

    args = parser.parse_args()

    if args.init_db:
        Config.ensure_directories()
        db = DatabaseManager()
        db.init_db(seed_faqs=True, seed_admin=True)
        print(f"Database initialized at: {db.db_path}")
        print(f"Total FAQs loaded: {len(db.get_all_faqs())}")
        return

    if args.download_models:
        Config.ensure_directories()
        ensure_nltk_resources(force_local_dir=True)
        db = DatabaseManager()
        db.init_db(seed_faqs=True, seed_admin=True)
        bot = CampusAIChatbot(db_manager=db, preload_model=True)
        count = bot.refresh_embeddings()
        print(f"Downloaded models and cached embeddings for {count} FAQs.")
        return

    if args.create_admin:
        db = DatabaseManager()
        db.init_db(seed_faqs=False, seed_admin=False)
        username = args.username or input("Admin username: ").strip()
        password = args.password or getpass.getpass("Admin password: ")
        if not username or len(password) < 6:
            print("Error: Username is required and password must be at least 6 characters.")
            return
        action = db.create_or_update_admin(username, password)
        print(f"Admin account '{username}' {action} successfully.")
        return

    app = create_app()
    if args.production:
        from waitress import serve

        print(f"Starting CampusAI (Waitress WSGI) at http://{Config.HOST}:{Config.PORT}")
        serve(app, host=Config.HOST, port=Config.PORT)
    else:
        print(f"Starting CampusAI (Flask dev) at http://{Config.HOST}:{Config.PORT}")
        app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)


if __name__ == "__main__":
    run_cli()
