"""
database.py - SQLite database layer for CampusAI.

Handles schema initialization, FAQ seeding from dataset/faqs.json,
parameterized CRUD operations, session-scoped conversation storage,
feedback, unanswered question logging, and admin analytics queries.
"""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from werkzeug.security import check_password_hash, generate_password_hash

from config import Config


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted in ISO-8601 (seconds precision)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class DatabaseManager:
    """Manages SQLite connections and all database operations for CampusAI."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path or Config.DATABASE_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def get_connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection and always close it on exit."""
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self, seed_faqs: bool = True, seed_admin: bool = True) -> None:
        """Create all required tables and optionally seed initial FAQs and admin."""
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # 1. Conversations table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS Conversations (
                    conversation_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT 'New Conversation',
                    created_at TEXT NOT NULL
                );
                """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversations_session
                ON Conversations(session_id, created_at DESC);
                """
            )

            # 2. FAQs table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS FAQs (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    variations TEXT NOT NULL DEFAULT '[]',
                    keywords TEXT NOT NULL DEFAULT '[]',
                    source TEXT NOT NULL DEFAULT 'Sample Campus Data',
                    updated_at TEXT NOT NULL
                );
                """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_faqs_category
                ON FAQs(category);
                """
            )

            # 3. Messages table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS Messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    user_message TEXT NOT NULL,
                    bot_response TEXT NOT NULL,
                    similarity_score REAL NOT NULL DEFAULT 0.0,
                    matched_faq_id TEXT,
                    response_time REAL NOT NULL DEFAULT 0.0,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES Conversations(conversation_id)
                        ON DELETE CASCADE,
                    FOREIGN KEY (matched_faq_id)
                        REFERENCES FAQs(id)
                        ON DELETE SET NULL
                );
                """
            )
            cursor.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON Messages(conversation_id, timestamp ASC);
                """
            )

            # 4. Feedback table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS Feedback (
                    feedback_id TEXT PRIMARY KEY,
                    message_id TEXT NOT NULL UNIQUE,
                    rating TEXT NOT NULL CHECK(rating IN ('up', 'down')),
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (message_id)
                        REFERENCES Messages(message_id)
                        ON DELETE CASCADE
                );
                """
            )

            # 5. Unanswered_Questions table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS Unanswered_Questions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    similarity_score REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK(status IN ('pending', 'resolved', 'dismissed')),
                    timestamp TEXT NOT NULL
                );
                """
            )

            # 6. Admin table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS Admin (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL
                );
                """
            )

            # 7. Persistent short-term conversation context table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS Conversation_Context (
                    conversation_id TEXT PRIMARY KEY,
                    current_topic TEXT,
                    current_category TEXT,
                    last_course TEXT,
                    recent_turns TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES Conversations(conversation_id)
                        ON DELETE CASCADE
                );
                """
            )

            conn.commit()

        if seed_faqs:
            self.seed_faqs_from_json()
        if seed_admin:
            self.seed_default_admin()

    def seed_faqs_from_json(self, json_path: Optional[Path] = None) -> int:
        """Load sample FAQs into SQLite if the FAQs table is currently empty."""
        path = Path(json_path or Config.FAQS_JSON_PATH)
        if not path.exists():
            return 0

        with self.get_connection() as conn:
            count = conn.execute("SELECT COUNT(*) FROM FAQs;").fetchone()[0]
            if count > 0:
                return 0

            with open(path, "r", encoding="utf-8") as f:
                faqs = json.load(f)

            for item in faqs:
                conn.execute(
                    """
                    INSERT INTO FAQs (
                        id, category, topic, question, answer,
                        variations, keywords, source, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        item["id"],
                        item["category"],
                        item["topic"],
                        item["question"],
                        item["answer"],
                        json.dumps(item.get("alternative_questions", [])),
                        json.dumps(item.get("keywords", [])),
                        item.get("source", "Sample Campus Data"),
                        item.get("last_updated", utc_now_iso()[:10]),
                    ),
                )
            conn.commit()
            return len(faqs)

    def seed_default_admin(self) -> bool:
        """Create the default admin account only if no admin users exist."""
        with self.get_connection() as conn:
            count = conn.execute("SELECT COUNT(*) FROM Admin;").fetchone()[0]
            if count > 0:
                return False

            password_hash = generate_password_hash(Config.DEFAULT_ADMIN_PASSWORD)
            conn.execute(
                "INSERT INTO Admin (username, password_hash) VALUES (?, ?);",
                (Config.DEFAULT_ADMIN_USERNAME, password_hash),
            )
            conn.commit()
            return True

    # ------------------------------------------------------------------
    # Conversation Operations (scoped by session_id for user isolation)
    # ------------------------------------------------------------------

    def create_conversation(
        self, session_id: str, title: str = "New Conversation"
    ) -> Dict[str, Any]:
        """Create a new conversation belonging to a user session."""
        conversation_id = str(uuid.uuid4())
        created_at = utc_now_iso()
        clean_title = (title or "New Conversation").strip()[:80]
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO Conversations (conversation_id, session_id, title, created_at)
                VALUES (?, ?, ?, ?);
                """,
                (conversation_id, session_id, clean_title, created_at),
            )
            conn.commit()
        return {
            "conversation_id": conversation_id,
            "session_id": session_id,
            "title": clean_title,
            "created_at": created_at,
        }

    def get_conversations_by_session(
        self, session_id: str, search_query: str = ""
    ) -> List[Dict[str, Any]]:
        """List all conversations owned by the given session_id."""
        with self.get_connection() as conn:
            if search_query.strip():
                pattern = f"%{search_query.strip()}%"
                rows = conn.execute(
                    """
                    SELECT DISTINCT c.conversation_id, c.session_id, c.title, c.created_at
                    FROM Conversations c
                    LEFT JOIN Messages m ON c.conversation_id = m.conversation_id
                    WHERE c.session_id = ?
                      AND (c.title LIKE ? OR m.user_message LIKE ? OR m.bot_response LIKE ?)
                    ORDER BY c.created_at DESC;
                    """,
                    (session_id, pattern, pattern, pattern),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT conversation_id, session_id, title, created_at
                    FROM Conversations
                    WHERE session_id = ?
                    ORDER BY created_at DESC;
                    """,
                    (session_id,),
                ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(
        self, conversation_id: str, session_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Fetch a single conversation, optionally verifying session ownership."""
        with self.get_connection() as conn:
            if session_id is not None:
                row = conn.execute(
                    """
                    SELECT conversation_id, session_id, title, created_at
                    FROM Conversations
                    WHERE conversation_id = ? AND session_id = ?;
                    """,
                    (conversation_id, session_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT conversation_id, session_id, title, created_at
                    FROM Conversations
                    WHERE conversation_id = ?;
                    """,
                    (conversation_id,),
                ).fetchone()
        return dict(row) if row else None

    def update_conversation_title(
        self, conversation_id: str, session_id: str, title: str
    ) -> bool:
        """Update conversation title if owned by session_id."""
        clean_title = title.strip()[:80] or "New Conversation"
        with self.get_connection() as conn:
            cur = conn.execute(
                """
                UPDATE Conversations
                SET title = ?
                WHERE conversation_id = ? AND session_id = ?;
                """,
                (clean_title, conversation_id, session_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def delete_conversation(self, conversation_id: str, session_id: str) -> bool:
        """Delete a conversation owned by session_id (cascades messages & context)."""
        with self.get_connection() as conn:
            cur = conn.execute(
                """
                DELETE FROM Conversations
                WHERE conversation_id = ? AND session_id = ?;
                """,
                (conversation_id, session_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def clear_conversation_messages(
        self, conversation_id: str, session_id: str
    ) -> bool:
        """Clear all messages and reset context for an owned conversation."""
        conv = self.get_conversation(conversation_id, session_id=session_id)
        if not conv:
            return False
        with self.get_connection() as conn:
            conn.execute(
                "DELETE FROM Messages WHERE conversation_id = ?;",
                (conversation_id,),
            )
            conn.execute(
                "DELETE FROM Conversation_Context WHERE conversation_id = ?;",
                (conversation_id,),
            )
            conn.execute(
                """
                UPDATE Conversations SET title = 'New Conversation'
                WHERE conversation_id = ? AND session_id = ?;
                """,
                (conversation_id, session_id),
            )
            conn.commit()
        return True

    # ------------------------------------------------------------------
    # Message & Feedback Operations
    # ------------------------------------------------------------------

    def save_message(
        self,
        conversation_id: str,
        user_message: str,
        bot_response: str,
        similarity_score: float,
        matched_faq_id: Optional[str],
        response_time: float,
    ) -> Dict[str, Any]:
        """Insert a chat interaction turn into Messages."""
        message_id = str(uuid.uuid4())
        timestamp = utc_now_iso()
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO Messages (
                    message_id, conversation_id, user_message, bot_response,
                    similarity_score, matched_faq_id, response_time, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    message_id,
                    conversation_id,
                    user_message,
                    bot_response,
                    round(float(similarity_score), 4),
                    matched_faq_id,
                    round(float(response_time), 4),
                    timestamp,
                ),
            )
            conn.commit()
        return {
            "message_id": message_id,
            "conversation_id": conversation_id,
            "user_message": user_message,
            "bot_response": bot_response,
            "similarity_score": round(float(similarity_score), 4),
            "matched_faq_id": matched_faq_id,
            "response_time": round(float(response_time), 4),
            "timestamp": timestamp,
        }

    def get_messages_by_conversation(
        self, conversation_id: str
    ) -> List[Dict[str, Any]]:
        """Retrieve ordered messages and any user feedback for a conversation."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT m.message_id, m.conversation_id, m.user_message, m.bot_response,
                       m.similarity_score, m.matched_faq_id, m.response_time, m.timestamp,
                       f.rating AS feedback_rating,
                       faq.category AS matched_category,
                       faq.topic AS matched_topic
                FROM Messages m
                LEFT JOIN Feedback f ON m.message_id = f.message_id
                LEFT JOIN FAQs faq ON m.matched_faq_id = faq.id
                WHERE m.conversation_id = ?
                ORDER BY m.timestamp ASC, m.rowid ASC;
                """,
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_message_with_owner(
        self, message_id: str, session_id: str
    ) -> Optional[Dict[str, Any]]:
        """Verify message exists and belongs to a conversation owned by session_id."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT m.*
                FROM Messages m
                JOIN Conversations c ON m.conversation_id = c.conversation_id
                WHERE m.message_id = ? AND c.session_id = ?;
                """,
                (message_id, session_id),
            ).fetchone()
        return dict(row) if row else None

    def save_feedback(self, message_id: str, rating: str) -> Dict[str, Any]:
        """Insert or update thumbs up/down feedback for a message."""
        feedback_id = str(uuid.uuid4())
        timestamp = utc_now_iso()
        with self.get_connection() as conn:
            existing = conn.execute(
                "SELECT feedback_id FROM Feedback WHERE message_id = ?;",
                (message_id,),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE Feedback SET rating = ?, timestamp = ? WHERE message_id = ?;",
                    (rating, timestamp, message_id),
                )
                feedback_id = existing["feedback_id"]
            else:
                conn.execute(
                    """
                    INSERT INTO Feedback (feedback_id, message_id, rating, timestamp)
                    VALUES (?, ?, ?, ?);
                    """,
                    (feedback_id, message_id, rating, timestamp),
                )
            conn.commit()
        return {
            "feedback_id": feedback_id,
            "message_id": message_id,
            "rating": rating,
            "timestamp": timestamp,
        }

    # ------------------------------------------------------------------
    # Persistent Context Operations
    # ------------------------------------------------------------------

    def get_conversation_context(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Fetch saved short-term context for a conversation."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT conversation_id, current_topic, current_category,
                       last_course, recent_turns, updated_at
                FROM Conversation_Context
                WHERE conversation_id = ?;
                """,
                (conversation_id,),
            ).fetchone()
        if not row:
            return None
        data = dict(row)
        data["recent_turns"] = json.loads(data.get("recent_turns") or "[]")
        return data

    def save_conversation_context(
        self,
        conversation_id: str,
        current_topic: Optional[str],
        current_category: Optional[str],
        last_course: Optional[str],
        recent_turns: List[Dict[str, Any]],
    ) -> None:
        """Persist updated short-term context for a conversation."""
        updated_at = utc_now_iso()
        turns_json = json.dumps(recent_turns[-Config.MAX_CONTEXT_TURNS :])
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO Conversation_Context (
                    conversation_id, current_topic, current_category,
                    last_course, recent_turns, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    current_topic = excluded.current_topic,
                    current_category = excluded.current_category,
                    last_course = excluded.last_course,
                    recent_turns = excluded.recent_turns,
                    updated_at = excluded.updated_at;
                """,
                (
                    conversation_id,
                    current_topic,
                    current_category,
                    last_course,
                    turns_json,
                    updated_at,
                ),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Unanswered Questions Operations
    # ------------------------------------------------------------------

    def log_unanswered_question(
        self, question: str, similarity_score: float
    ) -> int:
        """Store an unanswered/low-confidence question for admin review."""
        timestamp = utc_now_iso()
        with self.get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO Unanswered_Questions (question, similarity_score, status, timestamp)
                VALUES (?, ?, 'pending', ?);
                """,
                (question.strip(), round(float(similarity_score), 4), timestamp),
            )
            conn.commit()
            return cur.lastrowid

    def get_unanswered_questions(
        self, status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List unanswered questions, optionally filtered by status."""
        with self.get_connection() as conn:
            if status and status != "all":
                rows = conn.execute(
                    """
                    SELECT id, question, similarity_score, status, timestamp
                    FROM Unanswered_Questions
                    WHERE status = ?
                    ORDER BY timestamp DESC, id DESC;
                    """,
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, question, similarity_score, status, timestamp
                    FROM Unanswered_Questions
                    ORDER BY timestamp DESC, id DESC;
                    """
                ).fetchall()
        return [dict(row) for row in rows]

    def get_unanswered_by_id(self, item_id: int) -> Optional[Dict[str, Any]]:
        """Fetch a single unanswered question record."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT id, question, similarity_score, status, timestamp FROM Unanswered_Questions WHERE id = ?;",
                (item_id,),
            ).fetchone()
        return dict(row) if row else None

    def update_unanswered_status(self, item_id: int, status: str) -> bool:
        """Update status ('pending', 'resolved', 'dismissed') of an unanswered entry."""
        with self.get_connection() as conn:
            cur = conn.execute(
                "UPDATE Unanswered_Questions SET status = ? WHERE id = ?;",
                (status, item_id),
            )
            conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # FAQ Management Operations
    # ------------------------------------------------------------------

    @staticmethod
    def _deserialize_faq(row: sqlite3.Row) -> Dict[str, Any]:
        """Convert a SQLite FAQ row into a Python dictionary with parsed lists."""
        item = dict(row)
        item["alternative_questions"] = json.loads(item.pop("variations", "[]") or "[]")
        item["keywords"] = json.loads(item.get("keywords", "[]") or "[]")
        item["last_updated"] = item.pop("updated_at", "")
        return item

    def get_all_faqs(
        self, search: str = "", category: str = ""
    ) -> List[Dict[str, Any]]:
        """Return FAQs with optional search query and category filter."""
        query = "SELECT * FROM FAQs WHERE 1=1"
        params: List[Any] = []

        if category and category.lower() != "all":
            query += " AND category = ?"
            params.append(category)

        if search.strip():
            pattern = f"%{search.strip()}%"
            query += (
                " AND (id LIKE ? OR topic LIKE ? OR question LIKE ?"
                " OR answer LIKE ? OR keywords LIKE ?)"
            )
            params.extend([pattern, pattern, pattern, pattern, pattern])

        query += " ORDER BY id ASC;"

        with self.get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._deserialize_faq(row) for row in rows]

    def get_faq_by_id(self, faq_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single FAQ by ID."""
        with self.get_connection() as conn:
            row = conn.execute("SELECT * FROM FAQs WHERE id = ?;", (faq_id,)).fetchone()
        return self._deserialize_faq(row) if row else None

    def get_faq_categories(self) -> List[str]:
        """Return sorted list of unique FAQ categories."""
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT DISTINCT category FROM FAQs ORDER BY category ASC;"
            ).fetchall()
        return [row["category"] for row in rows]

    def get_next_faq_id(self) -> str:
        """Generate the next sequential FAQ-XXX identifier."""
        with self.get_connection() as conn:
            rows = conn.execute("SELECT id FROM FAQs;").fetchall()
        max_num = 0
        for row in rows:
            fid = row["id"]
            if fid.startswith("FAQ-"):
                try:
                    num = int(fid.split("-")[1])
                    if num > max_num:
                        max_num = num
                except (IndexError, ValueError):
                    pass
        return f"FAQ-{max_num + 1:03d}"

    def add_faq(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Insert a new FAQ record."""
        faq_id = data.get("id") or self.get_next_faq_id()
        updated_at = data.get("last_updated") or utc_now_iso()[:10]
        variations = data.get("alternative_questions") or []
        keywords = data.get("keywords") or []
        source = data.get("source") or "Admin Dashboard Entry"

        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO FAQs (
                    id, category, topic, question, answer,
                    variations, keywords, source, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    faq_id,
                    data["category"].strip(),
                    data["topic"].strip(),
                    data["question"].strip(),
                    data["answer"].strip(),
                    json.dumps(variations),
                    json.dumps(keywords),
                    source.strip(),
                    updated_at,
                ),
            )
            conn.commit()
        return self.get_faq_by_id(faq_id)

    def update_faq(self, faq_id: str, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Update an existing FAQ record."""
        existing = self.get_faq_by_id(faq_id)
        if not existing:
            return None

        updated_at = utc_now_iso()[:10]
        variations = data.get("alternative_questions", existing["alternative_questions"])
        keywords = data.get("keywords", existing["keywords"])

        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE FAQs
                SET category = ?, topic = ?, question = ?, answer = ?,
                    variations = ?, keywords = ?, source = ?, updated_at = ?
                WHERE id = ?;
                """,
                (
                    data.get("category", existing["category"]).strip(),
                    data.get("topic", existing["topic"]).strip(),
                    data.get("question", existing["question"]).strip(),
                    data.get("answer", existing["answer"]).strip(),
                    json.dumps(variations),
                    json.dumps(keywords),
                    data.get("source", existing["source"]).strip(),
                    updated_at,
                    faq_id,
                ),
            )
            conn.commit()
        return self.get_faq_by_id(faq_id)

    def delete_faq(self, faq_id: str) -> bool:
        """Delete an FAQ by ID."""
        with self.get_connection() as conn:
            cur = conn.execute("DELETE FROM FAQs WHERE id = ?;", (faq_id,))
            conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Admin Authentication & Analytics Queries
    # ------------------------------------------------------------------

    def verify_admin(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        """Verify admin credentials using secure password hash comparison."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT id, username, password_hash FROM Admin WHERE username = ?;",
                (username.strip(),),
            ).fetchone()
        if row and check_password_hash(row["password_hash"], password):
            return {"id": row["id"], "username": row["username"]}
        return None

    def create_or_update_admin(self, username: str, password: str) -> str:
        """Create a new admin user or update password if username exists."""
        clean_user = username.strip()
        pw_hash = generate_password_hash(password)
        with self.get_connection() as conn:
            existing = conn.execute(
                "SELECT id FROM Admin WHERE username = ?;", (clean_user,)
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE Admin SET password_hash = ? WHERE username = ?;",
                    (pw_hash, clean_user),
                )
                conn.commit()
                return "updated"
            conn.execute(
                "INSERT INTO Admin (username, password_hash) VALUES (?, ?);",
                (clean_user, pw_hash),
            )
            conn.commit()
            return "created"

    def get_dashboard_analytics(self) -> Dict[str, Any]:
        """Compute all dashboard KPIs and chart datasets directly from SQLite."""
        with self.get_connection() as conn:
            total_conversations = conn.execute(
                "SELECT COUNT(*) FROM Conversations;"
            ).fetchone()[0]

            msg_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_questions,
                    SUM(CASE WHEN matched_faq_id IS NOT NULL THEN 1 ELSE 0 END) AS matched_questions,
                    SUM(CASE WHEN matched_faq_id IS NULL THEN 1 ELSE 0 END) AS unanswered_messages,
                    COALESCE(AVG(similarity_score), 0.0) AS avg_similarity,
                    COALESCE(AVG(response_time), 0.0) AS avg_response_time
                FROM Messages;
                """
            ).fetchone()

            pending_unanswered = conn.execute(
                "SELECT COUNT(*) FROM Unanswered_Questions WHERE status = 'pending';"
            ).fetchone()[0]

            fb_stats = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN rating = 'up' THEN 1 ELSE 0 END) AS positive_feedback,
                    SUM(CASE WHEN rating = 'down' THEN 1 ELSE 0 END) AS negative_feedback
                FROM Feedback;
                """
            ).fetchone()

            total_faqs = conn.execute("SELECT COUNT(*) FROM FAQs;").fetchone()[0]

            # Daily chatbot usage (last 14 days with activity)
            daily_rows = conn.execute(
                """
                SELECT SUBSTR(timestamp, 1, 10) AS day, COUNT(*) AS count
                FROM Messages
                GROUP BY SUBSTR(timestamp, 1, 10)
                ORDER BY day ASC
                LIMIT 30;
                """
            ).fetchall()

            # Most frequently asked FAQs
            top_faq_rows = conn.execute(
                """
                SELECT f.id, f.question, f.category, COUNT(m.message_id) AS hit_count
                FROM Messages m
                JOIN FAQs f ON m.matched_faq_id = f.id
                GROUP BY f.id
                ORDER BY hit_count DESC
                LIMIT 7;
                """
            ).fetchall()

            # Category-wise question distribution
            cat_rows = conn.execute(
                """
                SELECT COALESCE(f.category, 'Unmatched') AS category, COUNT(m.message_id) AS count
                FROM Messages m
                LEFT JOIN FAQs f ON m.matched_faq_id = f.id
                GROUP BY COALESCE(f.category, 'Unmatched')
                ORDER BY count DESC;
                """
            ).fetchall()

        total_questions = msg_stats["total_questions"] or 0
        matched_questions = msg_stats["matched_questions"] or 0
        unanswered_messages = msg_stats["unanswered_messages"] or 0

        return {
            "summary": {
                "total_conversations": total_conversations,
                "total_questions": total_questions,
                "matched_questions": matched_questions,
                "unanswered_questions": unanswered_messages,
                "pending_unanswered_review": pending_unanswered,
                "avg_similarity_score": round(float(msg_stats["avg_similarity"] or 0.0), 4),
                "avg_response_time": round(float(msg_stats["avg_response_time"] or 0.0), 4),
                "positive_feedback": fb_stats["positive_feedback"] or 0,
                "negative_feedback": fb_stats["negative_feedback"] or 0,
                "total_faqs": total_faqs,
            },
            "charts": {
                "daily_usage": [dict(r) for r in daily_rows],
                "top_faqs": [dict(r) for r in top_faq_rows],
                "category_distribution": [dict(r) for r in cat_rows],
                "answered_vs_unanswered": {
                    "answered": matched_questions,
                    "unanswered": unanswered_messages,
                },
                "user_satisfaction": {
                    "positive": fb_stats["positive_feedback"] or 0,
                    "negative": fb_stats["negative_feedback"] or 0,
                },
            },
        }

    def get_interaction_logs(self, limit: int = 200) -> List[Dict[str, Any]]:
        """Retrieve detailed interaction logs joined with FAQ and Feedback metadata."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT m.message_id, m.conversation_id, m.user_message, m.bot_response,
                       m.similarity_score, m.matched_faq_id, m.response_time, m.timestamp,
                       f.rating AS feedback_rating,
                       faq.question AS matched_question,
                       faq.category AS matched_category
                FROM Messages m
                LEFT JOIN Feedback f ON m.message_id = f.message_id
                LEFT JOIN FAQs faq ON m.matched_faq_id = faq.id
                ORDER BY m.timestamp DESC, m.rowid DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
