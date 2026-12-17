"""
chatbot.py - Core AI & NLP Semantic Search Engine for CampusAI.

Pipeline:
1. Receive user input and conversation context.
2. Clean, normalize, and lemmatize text using NLTK (preserving negations).
3. Resolve follow-up questions using short-term ConversationContextManager.
4. Generate dense 384-dim sentence embeddings using 'all-MiniLM-L6-v2'.
5. Compute cosine similarity against cached FAQ embeddings (models/embeddings.npy).
6. Route response based on configurable similarity thresholds:
   - >= 0.75: Return matched FAQ answer
   - 0.50 - 0.75: Ask for clarification with related FAQ suggestions
   - < 0.50: Polite fallback response + log to Unanswered_Questions
"""

import difflib
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from config import Config
from context_manager import ConversationContextManager
from database import DatabaseManager
from preprocessing import TextPreprocessor


_MODEL_CACHE: Dict[str, SentenceTransformer] = {}


class CampusAIChatbot:
    """Semantic search college enquiry chatbot powered by Sentence Transformers."""

    def __init__(
        self,
        db_manager: Optional[DatabaseManager] = None,
        model_name: Optional[str] = None,
        high_threshold: Optional[float] = None,
        medium_threshold: Optional[float] = None,
        embeddings_path: Optional[Path] = None,
        embeddings_meta_path: Optional[Path] = None,
        preload_model: bool = True,
    ):
        Config.ensure_directories()
        self.db = db_manager or DatabaseManager()
        self.preprocessor = TextPreprocessor()
        self.context_manager = ConversationContextManager(self.db)

        self.model_name = model_name or Config.EMBEDDING_MODEL_NAME
        self.high_threshold = (
            high_threshold
            if high_threshold is not None
            else Config.HIGH_CONFIDENCE_THRESHOLD
        )
        self.medium_threshold = (
            medium_threshold
            if medium_threshold is not None
            else Config.MEDIUM_CONFIDENCE_THRESHOLD
        )

        self.embeddings_path = Path(embeddings_path or Config.EMBEDDINGS_PATH)
        self.embeddings_meta_path = Path(
            embeddings_meta_path or Config.EMBEDDINGS_META_PATH
        )

        self._model: Optional[SentenceTransformer] = None
        self.faqs: List[Dict[str, Any]] = []
        self.faq_by_id: Dict[str, Dict[str, Any]] = {}
        self.entry_faq_ids: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.corpus_vocab: set = set()
        self.dataset_hash: str = ""

        if preload_model:
            self._load_model()
            self.load_or_build_embeddings()

    def _load_model(self) -> SentenceTransformer:
        """Lazy-load the local SentenceTransformer model (preferring local cache)."""
        if self._model is None:
            if self.model_name in _MODEL_CACHE:
                self._model = _MODEL_CACHE[self.model_name]
                return self._model

            try:
                model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                model = SentenceTransformer(self.model_name)

            _MODEL_CACHE[self.model_name] = model
            self._model = model
        return self._model

    def _compute_faqs_hash(self, faqs: List[Dict[str, Any]]) -> str:
        """Compute deterministic SHA-256 hash of FAQ dataset to detect edits."""
        serializable = [
            {
                "id": f["id"],
                "category": f["category"],
                "topic": f["topic"],
                "question": f["question"],
                "alternative_questions": f.get("alternative_questions", []),
            }
            for f in faqs
        ]
        payload = json.dumps(serializable, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _build_corpus_vocab(self, faqs: List[Dict[str, Any]]) -> set:
        """Build domain vocabulary from FAQ questions, variations, topics, and keywords."""
        vocab = set(self.preprocessor.stop_words) | {
            "what", "which", "when", "where", "who", "why", "how", "is", "are",
            "can", "do", "does", "tell", "about", "its", "it", "this", "that",
            "there", "please", "give", "get", "me", "my", "for", "from", "with",
            "not", "no", "never", "cannot", "without", "much", "many", "long",
            "btech", "mtech", "bba", "mba", "bca", "mca", "wifi", "cgpa", "sgpa",
        }
        for faq in faqs:
            parts = [
                faq.get("question", ""),
                faq.get("topic", ""),
                faq.get("category", ""),
                " ".join(faq.get("alternative_questions", [])),
                " ".join(faq.get("keywords", [])),
            ]
            for text in parts:
                norm = self.preprocessor.normalize_sentence(text)
                for word in re.findall(r"[a-z0-9]+", norm):
                    if len(word) >= 2:
                        vocab.add(word)
        return vocab

    def _correct_obvious_typos(self, normalized_text: str) -> str:
        """
        Correct spelling mistakes against the FAQ domain vocabulary using
        high-cutoff edit similarity so unrelated out-of-scope words remain untouched.
        """
        if not self.corpus_vocab or not normalized_text:
            return normalized_text

        words = normalized_text.split()
        corrected: List[str] = []
        vocab_list = [w for w in self.corpus_vocab if len(w) >= 4]

        for token in words:
            clean = re.sub(r"[^a-z0-9]", "", token)
            if (
                len(clean) >= 5
                and clean.isalpha()
                and clean not in self.corpus_vocab
            ):
                matches = difflib.get_close_matches(
                    clean, vocab_list, n=1, cutoff=0.80
                )
                if matches:
                    corrected.append(token.replace(clean, matches[0]))
                    continue
            corrected.append(token)
        return " ".join(corrected)

    def _prepare_index_entries(
        self, faqs: List[Dict[str, Any]]
    ) -> Tuple[List[str], List[str]]:
        """
        Prepare normalized text strings and corresponding FAQ IDs for embedding.
        Each FAQ indexes its primary question and alternative variations.
        """
        texts: List[str] = []
        faq_ids: List[str] = []

        for faq in faqs:
            fid = faq["id"]
            candidates = [faq["question"]] + list(faq.get("alternative_questions", []))
            for text in candidates:
                norm = self.preprocessor.normalize_sentence(text)
                if norm:
                    texts.append(norm)
                    faq_ids.append(fid)

            # Add compact topic + keywords entry to aid very short queries (e.g., "B.Tech duration?")
            topic = faq.get("topic", "").strip()
            keywords = " ".join(faq.get("keywords", [])[:5])
            if topic and keywords:
                summary_text = self.preprocessor.normalize_sentence(
                    f"{topic} {keywords}"
                )
                if summary_text:
                    texts.append(summary_text)
                    faq_ids.append(fid)

        return texts, faq_ids

    def load_or_build_embeddings(self, force_rebuild: bool = False) -> int:
        """
        Load cached FAQ embeddings from disk if dataset hash matches,
        otherwise encode all FAQs and persist models/embeddings.npy.
        """
        self.faqs = self.db.get_all_faqs()
        self.faq_by_id = {f["id"]: f for f in self.faqs}
        self.corpus_vocab = self._build_corpus_vocab(self.faqs)
        current_hash = self._compute_faqs_hash(self.faqs)

        if not self.faqs:
            self.embeddings = np.zeros((0, 384), dtype=np.float32)
            self.entry_faq_ids = []
            self.dataset_hash = current_hash
            return 0

        if (
            not force_rebuild
            and self.embeddings_path.exists()
            and self.embeddings_meta_path.exists()
        ):
            try:
                with open(self.embeddings_meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("dataset_hash") == current_hash and meta.get(
                    "model_name"
                ) == self.model_name:
                    cached = np.load(self.embeddings_path)
                    if cached.shape[0] == len(meta.get("entry_faq_ids", [])):
                        self.embeddings = cached
                        self.entry_faq_ids = meta["entry_faq_ids"]
                        self.dataset_hash = current_hash
                        return len(self.faqs)
            except Exception:
                # Rebuild cleanly if cache file is corrupt or outdated
                pass

        return self.refresh_embeddings()

    def refresh_embeddings(self) -> int:
        """Recompute and save all FAQ embeddings to disk."""
        self.faqs = self.db.get_all_faqs()
        self.faq_by_id = {f["id"]: f for f in self.faqs}
        self.corpus_vocab = self._build_corpus_vocab(self.faqs)
        self.dataset_hash = self._compute_faqs_hash(self.faqs)

        if not self.faqs:
            self.embeddings = np.zeros((0, 384), dtype=np.float32)
            self.entry_faq_ids = []
            return 0

        texts, faq_ids = self._prepare_index_entries(self.faqs)
        model = self._load_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        self.embeddings = vectors
        self.entry_faq_ids = faq_ids

        self.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.embeddings_path, vectors)
        with open(self.embeddings_meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model_name": self.model_name,
                    "dataset_hash": self.dataset_hash,
                    "faq_count": len(self.faqs),
                    "entry_count": len(faq_ids),
                    "entry_faq_ids": faq_ids,
                },
                f,
                indent=2,
            )
        return len(self.faqs)

    def _ensure_cache_fresh(self) -> None:
        """Verify embeddings match current database FAQs; rebuild if needed."""
        if self.embeddings is None:
            self.load_or_build_embeddings()
            return
        latest_faqs = self.db.get_all_faqs()
        if self._compute_faqs_hash(latest_faqs) != self.dataset_hash:
            self.load_or_build_embeddings(force_rebuild=True)

    def _rank_faqs(self, query_text: str) -> List[Tuple[str, float]]:
        """
        Encode a preprocessed query and compute cosine similarity against
        cached FAQ embeddings. Returns sorted list of (faq_id, max_score).
        """
        if self.embeddings is None or len(self.entry_faq_ids) == 0:
            return []

        prep = self.preprocessor.preprocess(query_text)
        normalized = self._correct_obvious_typos(prep["normalized"])
        if not normalized:
            return []

        model = self._load_model()
        query_vec = model.encode(
            [normalized],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0].astype(np.float32)

        # Since both query_vec and self.embeddings are L2-normalized, dot product = cosine similarity
        similarities = np.dot(self.embeddings, query_vec)

        best_per_faq: Dict[str, float] = {}
        for idx, score in enumerate(similarities):
            fid = self.entry_faq_ids[idx]
            val = float(score)
            if fid not in best_per_faq or val > best_per_faq[fid]:
                best_per_faq[fid] = val

        ranked = sorted(best_per_faq.items(), key=lambda item: item[1], reverse=True)
        return ranked

    def _handle_greeting_or_thanks(self, query: str) -> Optional[str]:
        """Handle brief conversational greetings and farewells cleanly."""
        cleaned = re.sub(r"[^a-z\s]", "", query.lower()).strip()
        greetings = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}
        thanks = {"thanks", "thank you", "thankyou", "ty", "bye", "goodbye"}

        if cleaned in greetings:
            return (
                "Hello! I am CampusAI, the virtual assistant for Greenfield Institute "
                "of Technology & Management (Sample Campus). How can I help you with "
                "admissions, courses, fees, hostels, placements, or campus facilities?"
            )
        if cleaned in thanks:
            return (
                "You're welcome! Feel free to ask if you have any other questions "
                "about the college."
            )
        return None

    def process_query(
        self,
        user_message: str,
        conversation_id: Optional[str] = None,
        persist_to_db: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute the full NLP pipeline on a user query and return the structured response.
        """
        start_time = time.perf_counter()
        clean_input = (user_message or "").strip()

        # Quick conversational greeting check (only if not persisted as FAQ lookup or handled smoothly)
        greeting_reply = self._handle_greeting_or_thanks(clean_input)
        if greeting_reply is not None:
            elapsed = time.perf_counter() - start_time
            saved = None
            if persist_to_db and conversation_id:
                saved = self.db.save_message(
                    conversation_id=conversation_id,
                    user_message=clean_input,
                    bot_response=greeting_reply,
                    similarity_score=1.0,
                    matched_faq_id=None,
                    response_time=elapsed,
                )
            return {
                "message_id": saved["message_id"] if saved else None,
                "conversation_id": conversation_id,
                "user_message": clean_input,
                "bot_response": greeting_reply,
                "status": "greeting",
                "similarity_score": 1.0,
                "matched_faq_id": None,
                "matched_category": "Greeting",
                "matched_topic": "Greeting",
                "suggestions": [],
                "context_used": False,
                "resolved_query": clean_input,
                "response_time": round(elapsed, 4),
                "timestamp": saved["timestamp"] if saved else None,
            }

        self._ensure_cache_fresh()

        # Context resolution for follow-up questions
        ctx_info = (
            self.context_manager.build_contextual_query(clean_input, conversation_id)
            if conversation_id
            else {
                "original_query": clean_input,
                "contextual_query": clean_input,
                "is_follow_up": False,
                "active_topic": None,
                "explicit_entities": [],
            }
        )

        standalone_ranked = self._rank_faqs(clean_input)
        contextual_ranked = (
            self._rank_faqs(ctx_info["contextual_query"])
            if ctx_info["is_follow_up"]
            and ctx_info["contextual_query"] != clean_input
            else standalone_ranked
        )

        # Decide whether to use contextual match or standalone match
        context_used = False
        chosen_ranked = standalone_ranked
        resolved_query = clean_input

        if ctx_info["is_follow_up"] and contextual_ranked:
            ctx_top_score = contextual_ranked[0][1]
            std_top_score = standalone_ranked[0][1] if standalone_ranked else 0.0
            # Use contextual query when it improves or matches meaningfully
            if ctx_top_score >= std_top_score - 0.03:
                chosen_ranked = contextual_ranked
                context_used = True
                resolved_query = ctx_info["contextual_query"]

        best_faq_id: Optional[str] = None
        best_score: float = 0.0
        best_faq: Optional[Dict[str, Any]] = None

        if chosen_ranked:
            best_faq_id, best_score = chosen_ranked[0]
            best_faq = self.faq_by_id.get(best_faq_id)

        suggestions: List[Dict[str, Any]] = []
        matched_faq_id_for_db: Optional[str] = None
        matched_category: Optional[str] = None
        matched_topic: Optional[str] = None

        if best_faq and best_score >= self.high_threshold:
            # High confidence: return exact matched answer
            status = "matched"
            bot_response = best_faq["answer"]
            matched_faq_id_for_db = best_faq["id"]
            matched_category = best_faq["category"]
            matched_topic = best_faq["topic"]

            if conversation_id:
                self.context_manager.update_context(
                    conversation_id, clean_input, best_faq, persist=persist_to_db
                )

        elif best_faq and best_score >= self.medium_threshold:
            # Medium confidence: ask for clarification and suggest related questions
            status = "clarification"
            top_candidates = chosen_ranked[: Config.CLARIFICATION_SUGGESTIONS_COUNT]
            for cand_id, cand_score in top_candidates:
                if cand_score >= self.medium_threshold * 0.85:
                    cand_faq = self.faq_by_id.get(cand_id)
                    if cand_faq:
                        suggestions.append(
                            {
                                "faq_id": cand_faq["id"],
                                "question": cand_faq["question"],
                                "category": cand_faq["category"],
                            }
                        )

            bot_response = (
                "I want to make sure I answer the right question for you. "
                "Could you clarify what you are looking for, or select one of these related topics?"
            )
            matched_category = best_faq["category"]
            matched_topic = best_faq["topic"]

        else:
            # Low confidence: polite fallback & log unanswered question
            status = "fallback"
            bot_response = (
                "I'm sorry, I couldn't find specific college information matching your question. "
                "I can help with admissions, courses (B.Tech, BBA, MBA, BCA, M.Tech, MCA), "
                "fee structure, scholarships, hostels, transportation, placements, exams, and library services. "
                "Please rephrase your question or contact our Sample Admission Helpline at +91-80-5550-1200."
            )
            if persist_to_db:
                self.db.log_unanswered_question(clean_input, best_score)

        elapsed = time.perf_counter() - start_time

        saved_msg = None
        if persist_to_db and conversation_id:
            saved_msg = self.db.save_message(
                conversation_id=conversation_id,
                user_message=clean_input,
                bot_response=bot_response,
                similarity_score=best_score,
                matched_faq_id=matched_faq_id_for_db,
                response_time=elapsed,
            )

        return {
            "message_id": saved_msg["message_id"] if saved_msg else None,
            "conversation_id": conversation_id,
            "user_message": clean_input,
            "bot_response": bot_response,
            "status": status,
            "similarity_score": round(float(best_score), 4),
            "matched_faq_id": matched_faq_id_for_db,
            "matched_category": matched_category,
            "matched_topic": matched_topic,
            "suggestions": suggestions,
            "context_used": context_used,
            "resolved_query": resolved_query,
            "response_time": round(elapsed, 4),
            "timestamp": saved_msg["timestamp"] if saved_msg else None,
        }
