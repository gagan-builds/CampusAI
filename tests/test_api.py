"""
tests/test_api.py - Flask REST API, auth, session isolation, and persistence tests.
"""

from pathlib import Path

import pytest

from app import create_app
from config import Config


@pytest.fixture
def client_and_db(tmp_path: Path):
    """Create a Flask test client backed by temporary DB and embedding paths."""
    db_path = tmp_path / "api_test.db"
    emb_path = tmp_path / "embeddings.npy"
    meta_path = tmp_path / "embeddings_meta.json"

    app = create_app(
        test_config={
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "EMBEDDINGS_PATH": emb_path,
            "EMBEDDINGS_META_PATH": meta_path,
        },
        preload_model=True,
    )
    return app, app.test_client(), db_path, emb_path, meta_path


def test_home_and_health_endpoints(client_and_db):
    _, client, _, _, _ = client_and_db
    res_home = client.get("/")
    assert res_home.status_code == 200
    assert b"CampusAI" in res_home.data

    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    data = res_health.get_json()
    assert data["status"] == "ok"
    assert data["faqs_count"] >= 150


def test_chat_validation_and_context_flow(client_and_db):
    _, client, _, _, _ = client_and_db

    # Empty message rejected
    bad = client.post("/api/chat", json={"message": "   "})
    assert bad.status_code == 400

    # Context-aware multi-turn conversation
    r1 = client.post("/api/chat", json={"message": "Tell me about B.Tech."})
    assert r1.status_code == 200
    d1 = r1.get_json()
    cid = d1["conversation_id"]
    assert d1["status"] == "matched"

    r2 = client.post(
        "/api/chat",
        json={"message": "What is its duration?", "conversation_id": cid},
    )
    assert r2.status_code == 200
    d2 = r2.get_json()
    assert d2["context_used"] is True
    assert "four years" in d2["bot_response"].lower()

    # Feedback
    fb = client.post(
        "/api/feedback",
        json={"message_id": d2["message_id"], "rating": "up"},
    )
    assert fb.status_code == 200
    assert fb.get_json()["feedback"]["rating"] == "up"


def test_session_isolation_prevents_cross_user_access(client_and_db):
    app, client_a, _, _, _ = client_and_db
    client_b = app.test_client()

    res_a = client_a.post("/api/chat", json={"message": "What courses are available?"})
    assert res_a.status_code == 200
    cid_a = res_a.get_json()["conversation_id"]

    # Client B must NOT be able to view, post to, or delete Client A's conversation
    assert client_b.get(f"/api/conversations/{cid_a}").status_code == 404
    assert (
        client_b.post(
            "/api/chat",
            json={"message": "Hello", "conversation_id": cid_a},
        ).status_code
        == 404
    )
    assert client_b.delete(f"/api/conversations/{cid_a}").status_code == 404


def test_database_persistence_across_app_restart(client_and_db):
    _, client, db_path, emb_path, meta_path = client_and_db

    res = client.post("/api/chat", json={"message": "What are the library timings?"})
    assert res.status_code == 200
    cid = res.get_json()["conversation_id"]

    # Simulate server restart with a brand new Flask app pointing to the same SQLite DB
    restarted_app = create_app(
        test_config={
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "EMBEDDINGS_PATH": emb_path,
            "EMBEDDINGS_META_PATH": meta_path,
        },
        preload_model=True,
    )
    db = restarted_app.extensions["db"]
    saved_conv = db.get_conversation(cid)
    saved_msgs = db.get_messages_by_conversation(cid)
    assert saved_conv is not None
    assert len(saved_msgs) == 1
    assert saved_msgs[0]["matched_faq_id"] == "FAQ-089"


def test_admin_auth_crud_and_exports(client_and_db):
    _, client, _, _, _ = client_and_db

    # Protected routes deny unauthenticated access
    assert client.get("/api/admin/analytics").status_code == 401
    assert client.get("/admin/dashboard").status_code == 302

    # Wrong password rejected
    bad_login = client.post(
        "/api/admin/login",
        json={"username": Config.DEFAULT_ADMIN_USERNAME, "password": "wrong-password"},
    )
    assert bad_login.status_code == 401

    # Valid login
    good_login = client.post(
        "/api/admin/login",
        json={
            "username": Config.DEFAULT_ADMIN_USERNAME,
            "password": Config.DEFAULT_ADMIN_PASSWORD,
        },
    )
    assert good_login.status_code == 200

    # Trigger an unanswered question first
    unk = client.post(
        "/api/chat",
        json={"message": "Do you have an aerospace wind tunnel lab?"},
    )
    assert unk.status_code == 200

    # Analytics endpoint
    analytics = client.get("/api/admin/analytics")
    assert analytics.status_code == 200
    assert analytics.get_json()["summary"]["total_questions"] >= 1

    # Add, update, delete FAQ
    created = client.post(
        "/api/admin/faqs",
        json={
            "category": "Campus facilities",
            "topic": "Observatory",
            "question": "Is there an astronomy telescope dome?",
            "answer": "Yes, on the Science Block rooftop.",
            "keywords": ["astronomy", "telescope"],
        },
    )
    assert created.status_code == 201
    faq_id = created.get_json()["faq"]["id"]

    updated = client.put(
        f"/api/admin/faqs/{faq_id}",
        json={"answer": "Yes, open on Friday evenings."},
    )
    assert updated.status_code == 200
    assert "Friday" in updated.get_json()["faq"]["answer"]

    deleted = client.delete(f"/api/admin/faqs/{faq_id}")
    assert deleted.status_code == 200

    # Exports
    csv_res = client.get("/api/admin/export/logs")
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.content_type

    json_res = client.get("/api/admin/export/faqs")
    assert json_res.status_code == 200
    assert "application/json" in json_res.content_type
