"""
context_manager.py - Session-based short-term conversation memory.

Tracks the active topic, category, and course/entity per conversation
so follow-up questions (e.g., "What is its duration?", "What about its eligibility?")
are resolved accurately without bleeding unrelated previous topics into new questions.
"""

import re
from typing import Any, Dict, List, Optional

from database import DatabaseManager

# Recognizable courses, departments, and campus entities for topic tracking
ENTITY_PATTERNS = {
    "B.Tech": [r"\bb\.?\s*tech\b", r"\bbtech\b", r"\bbachelor of technology\b"],
    "M.Tech": [r"\bm\.?\s*tech\b", r"\bmtech\b", r"\bmaster of technology\b"],
    "BBA": [r"\bbba\b", r"\bbachelor of business administration\b"],
    "MBA": [r"\bmba\b", r"\bmaster of business administration\b"],
    "BCA": [r"\bbca\b", r"\bbachelor of computer applications\b"],
    "MCA": [r"\bmca\b", r"\bmaster of computer applications\b"],
    "ISE": [r"\bise\b", r"\binformation science\b"],
    "CSE": [r"\bcse\b", r"\bcomputer science\b"],
    "AIML": [r"\baiml\b", r"\bartificial intelligence\b", r"\bmachine learning\b"],
    "ECE": [r"\bece\b", r"\belectronics and communication\b"],
    "Mechanical": [r"\bmechanical\b"],
    "Civil": [r"\bcivil\b"],
    "Hostel": [r"\bhostel\b", r"\bmess\b", r"\bdining\b", r"\bdorm\b"],
    "Bus Transportation": [r"\bbus\b", r"\btransport\b", r"\btransportation\b", r"\bshuttle\b"],
    "Library": [r"\blibrary\b", r"\breading hall\b", r"\bbook bank\b"],
    "Placements": [r"\bplacement\b", r"\bplacements\b", r"\brecruiter\b", r"\bpackage\b"],
    "Scholarships": [r"\bscholarship\b", r"\bscholarships\b", r"\bfee waiver\b"],
    "Internships": [r"\binternship\b", r"\binternships\b", r"\bppo\b"],
    "Admissions": [r"\badmission\b", r"\badmissions\b", r"\bapply\b"],
    "Examinations": [r"\bexam\b", r"\bexams\b", r"\bexamination\b", r"\bbacklog\b"],
    "Attendance": [r"\battendance\b", r"\bcondonation\b"],
}

# Pronouns or short ellipses indicating the user may be asking a follow-up
FOLLOW_UP_PRONOUNS = {
    "it",
    "its",
    "it's",
    "this",
    "that",
    "they",
    "their",
    "them",
    "there",
}

FOLLOW_UP_PHRASES = [
    r"\bwhat about\b",
    r"\bhow about\b",
    r"\btell me more\b",
    r"\bmore details\b",
    r"\band its\b",
    r"\bfor it\b",
    r"\bof it\b",
    r"\bfor this\b",
    r"\bof this\b",
    r"\bwhat is the duration\b",
    r"\bwhat is the eligibility\b",
    r"\bwhat are the fees\b",
    r"\bhow much does it cost\b",
]


class ConversationContextManager:
    """Manages short-term conversational state per conversation_id."""

    def __init__(self, db_manager: Optional[DatabaseManager] = None):
        self.db = db_manager
        # In-memory cache keyed by conversation_id for fast access
        self._memory: Dict[str, Dict[str, Any]] = {}

    def _default_state(self) -> Dict[str, Any]:
        return {
            "current_topic": None,
            "current_category": None,
            "last_course": None,
            "recent_turns": [],
        }

    def get_context(self, conversation_id: str) -> Dict[str, Any]:
        """Load context from memory or SQLite for the given conversation."""
        if not conversation_id:
            return self._default_state()

        if conversation_id in self._memory:
            return self._memory[conversation_id]

        if self.db is not None:
            saved = self.db.get_conversation_context(conversation_id)
            if saved:
                state = {
                    "current_topic": saved.get("current_topic"),
                    "current_category": saved.get("current_category"),
                    "last_course": saved.get("last_course"),
                    "recent_turns": saved.get("recent_turns", []),
                }
                self._memory[conversation_id] = state
                return state

        state = self._default_state()
        self._memory[conversation_id] = state
        return state

    def reset_context(self, conversation_id: str) -> None:
        """Clear context when starting or clearing a conversation."""
        if conversation_id in self._memory:
            del self._memory[conversation_id]

    @staticmethod
    def extract_entities(text: str) -> List[str]:
        """Identify explicit courses, departments, or campus topics in text."""
        lowered = text.lower()
        found: List[str] = []
        for entity, patterns in ENTITY_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, lowered):
                    found.append(entity)
                    break
        return found

    def is_follow_up_query(self, query: str, context: Dict[str, Any]) -> bool:
        """
        Determine whether the user's message depends on prior conversation context.
        Returns False if no prior topic exists or if the user explicitly names a new topic.
        """
        active_topic = context.get("last_course") or context.get("current_topic")
        if not active_topic:
            return False

        explicit_entities = self.extract_entities(query)
        # If the user explicitly introduces a new course/facility, treat as topic switch
        if explicit_entities:
            return False

        lowered = query.lower().strip()
        words = re.findall(r"[a-z0-9']+", lowered)

        if any(w in FOLLOW_UP_PRONOUNS for w in words):
            return True

        for phrase in FOLLOW_UP_PHRASES:
            if re.search(phrase, lowered):
                return True

        # Very short attribute-style questions like "duration?", "eligibility?", "fees?"
        attribute_keywords = {
            "duration",
            "eligibility",
            "criteria",
            "fees",
            "fee",
            "cost",
            "timings",
            "timing",
            "hours",
            "seats",
            "syllabus",
            "details",
            "process",
            "documents",
            "deadline",
        }
        if len(words) <= 4 and any(w in attribute_keywords for w in words):
            return True

        return False

    def build_contextual_query(
        self, query: str, conversation_id: str
    ) -> Dict[str, Any]:
        """
        Return both the standalone query and an optional context-resolved query
        if the message looks like a follow-up to the active topic.
        """
        context = self.get_context(conversation_id)
        active_topic = context.get("last_course") or context.get("current_topic")
        explicit_entities = self.extract_entities(query)
        is_follow_up = self.is_follow_up_query(query, context)

        contextual_query = query
        if is_follow_up and active_topic:
            # Replace possessive/pronoun references cleanly so semantic search targets the active topic
            rewritten = re.sub(
                r"\b(its|it's|it|this course|this program|this|that)\b",
                active_topic,
                query,
                flags=re.IGNORECASE,
            )
            if rewritten.lower().strip() == query.lower().strip():
                contextual_query = f"{active_topic} {query}".strip()
            else:
                contextual_query = rewritten.strip()

        return {
            "original_query": query,
            "contextual_query": contextual_query,
            "is_follow_up": is_follow_up,
            "active_topic": active_topic,
            "explicit_entities": explicit_entities,
        }

    def update_context(
        self,
        conversation_id: str,
        user_message: str,
        matched_faq: Optional[Dict[str, Any]],
        persist: bool = True,
    ) -> None:
        """Update short-term memory after an interaction turn."""
        if not conversation_id:
            return

        state = self.get_context(conversation_id)
        explicit_entities = self.extract_entities(user_message)

        course_names = {"B.Tech", "M.Tech", "BBA", "MBA", "BCA", "MCA"}
        for ent in explicit_entities:
            if ent in course_names:
                state["last_course"] = ent
                state["current_topic"] = ent
                break

        if matched_faq:
            faq_topic = matched_faq.get("topic")
            faq_category = matched_faq.get("category")

            # Check if the matched FAQ specifies a course/topic
            faq_entities = self.extract_entities(
                f"{faq_topic} {matched_faq.get('question', '')}"
            )
            matched_course = next(
                (e for e in faq_entities if e in course_names), None
            )
            if matched_course:
                state["last_course"] = matched_course
                state["current_topic"] = matched_course
            elif explicit_entities:
                state["current_topic"] = explicit_entities[0]
                if explicit_entities[0] not in course_names:
                    # User switched away from a course to a non-course topic (e.g., Library)
                    state["last_course"] = None
            elif faq_topic:
                state["current_topic"] = faq_topic
                # Clear last_course if topic switched to an unrelated category
                if faq_category not in {
                    "Courses",
                    "Eligibility criteria",
                    "Fee structure",
                    "Admissions",
                }:
                    state["last_course"] = None

            state["current_category"] = faq_category

        turns = state.get("recent_turns", [])
        turns.append(
            {
                "user": user_message,
                "topic": state.get("current_topic"),
                "category": state.get("current_category"),
            }
        )
        state["recent_turns"] = turns[-6:]
        self._memory[conversation_id] = state

        if persist and self.db is not None:
            self.db.save_conversation_context(
                conversation_id=conversation_id,
                current_topic=state.get("current_topic"),
                current_category=state.get("current_category"),
                last_course=state.get("last_course"),
                recent_turns=state["recent_turns"],
            )
