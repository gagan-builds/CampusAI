"""
tests/test_chatbot.py - Unit and integration tests for CampusAI NLP & Context engine.
"""

from pathlib import Path

import pytest

from chatbot import CampusAIChatbot
from database import DatabaseManager
from preprocessing import TextPreprocessor


@pytest.fixture
def temp_chatbot(tmp_path: Path):
    """Provide an isolated CampusAI chatbot backed by a temporary SQLite DB."""
    db_path = tmp_path / "test_chatbot.db"
    emb_path = tmp_path / "embeddings.npy"
    meta_path = tmp_path / "embeddings_meta.json"

    db = DatabaseManager(db_path=db_path)
    db.init_db(seed_faqs=True, seed_admin=False)

    bot = CampusAIChatbot(
        db_manager=db,
        embeddings_path=emb_path,
        embeddings_meta_path=meta_path,
        preload_model=True,
    )
    return bot, db


def test_preprocessing_preserves_negations():
    prep = TextPreprocessor()
    result = prep.preprocess("I do not have maths in 12th, can I still apply?")
    assert "not" in result["tokens"]
    assert result["has_negation"] is True
    assert "not" in result["normalized"]


def test_preprocessing_normalizes_course_names():
    prep = TextPreprocessor()
    res1 = prep.preprocess("What is the duration of B.Tech?")
    res2 = prep.preprocess("What is btech fee structure?")
    assert "btech" in res1["tokens"]
    assert "btech" in res2["tokens"]


def test_semantic_search_matches_expected_faq(temp_chatbot):
    bot, db = temp_chatbot
    conv = db.create_conversation("sess-1", "Test")
    res = bot.process_query(
        "What are the opening and closing hours for the library?",
        conversation_id=conv["conversation_id"],
    )
    assert res["status"] == "matched"
    assert res["matched_faq_id"] == "FAQ-089"
    assert res["similarity_score"] >= bot.high_threshold


def test_context_aware_follow_up_conversation(temp_chatbot):
    bot, db = temp_chatbot
    conv = db.create_conversation("sess-ctx", "Context Test")
    cid = conv["conversation_id"]

    r1 = bot.process_query("Tell me about B.Tech.", conversation_id=cid)
    assert r1["matched_faq_id"] == "FAQ-010"

    r2 = bot.process_query("What is its duration?", conversation_id=cid)
    assert r2["context_used"] is True
    assert r2["matched_faq_id"] == "FAQ-011"
    assert "four years" in r2["bot_response"].lower()

    r3 = bot.process_query("What about its eligibility?", conversation_id=cid)
    assert r3["context_used"] is True
    assert r3["matched_faq_id"] == "FAQ-137"

    # Topic switch should NOT force B.Tech onto library timings
    r4 = bot.process_query("What are the library timings?", conversation_id=cid)
    assert r4["matched_faq_id"] == "FAQ-089"


def test_unrelated_question_triggers_fallback_and_logs(temp_chatbot):
    bot, db = temp_chatbot
    conv = db.create_conversation("sess-unk", "Unknown Test")
    res = bot.process_query(
        "What is the weather forecast in London tomorrow?",
        conversation_id=conv["conversation_id"],
    )
    assert res["status"] == "fallback"
    assert res["matched_faq_id"] is None
    assert res["similarity_score"] < bot.medium_threshold

    unanswered = db.get_unanswered_questions(status="pending")
    assert any("London" in item["question"] for item in unanswered)


def test_embeddings_rebuild_after_faq_addition(temp_chatbot):
    bot, db = temp_chatbot
    initial_count = len(bot.faqs)
    assert bot.embeddings_path.exists()

    new_faq = db.add_faq(
        {
            "category": "Campus facilities",
            "topic": "Robotics Arena",
            "question": "Is there a drone testing arena on campus?",
            "answer": "Yes, an outdoor netted drone testing arena is available near Block C.",
            "alternative_questions": ["Where can students test drones?"],
            "keywords": ["drone", "testing", "arena"],
        }
    )
    bot.refresh_embeddings()
    assert len(bot.faqs) == initial_count + 1

    conv = db.create_conversation("sess-new", "New FAQ")
    res = bot.process_query(
        "Where can students test drones on campus?",
        conversation_id=conv["conversation_id"],
    )
    assert res["matched_faq_id"] == new_faq["id"]
