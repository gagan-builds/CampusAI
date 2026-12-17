# CampusAI – Project Viva Questions & Answers (25 Q&As)

A concise viva preparation guide for **CampusAI – Intelligent College Enquiry Chatbot** (B.Tech Information Science & Engineering).

---

### 1. What is CampusAI and what problem does it solve?
**Answer:** CampusAI is an AI-powered college enquiry chatbot built using Python, Flask, NLTK, Sentence Transformers (`all-MiniLM-L6-v2`), and SQLite. It automates answering repetitive student and parent enquiries (admissions, courses, fees, hostels, placements, exams) in natural language with 24/7 availability and context awareness.

### 2. Why did you choose semantic search instead of an `if-else` or keyword-based chatbot?
**Answer:** Keyword and `if-else` chatbots fail when users rephrase a question using synonyms (e.g., *"hostel rent"* vs *"accommodation charges"*). Semantic search converts sentences into dense meaning vectors so conceptually similar questions match accurately regardless of exact wording.

### 3. Why did you avoid paid LLM APIs like OpenAI?
**Answer:** Avoiding external paid APIs ensures zero API cost, complete data privacy (student queries stay local), zero vendor lock-in, and full offline functionality once the `all-MiniLM-L6-v2` model weights are cached locally.

### 4. What is `all-MiniLM-L6-v2` and why is it suitable here?
**Answer:** `all-MiniLM-L6-v2` is a compact, pretrained Sentence Transformer model based on a 6-layer MiniLM architecture. It maps sentences into 384-dimensional embeddings very quickly on CPU, offering an ideal balance of speed and semantic accuracy for real-time web applications.

### 5. What is Cosine Similarity, and how is it calculated?
**Answer:** Cosine similarity measures the cosine of the angle between two vectors: $\frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\|\|\mathbf{B}\|}$. It ranges from -1 to 1 (or 0 to 1 for typical normalized text embeddings). Because our embeddings are L2-normalized, cosine similarity simplifies to a fast vector dot product.

### 6. Why should similarity scores not be shown as accuracy or probability?
**Answer:** Cosine similarity is a geometric distance/angle measure in embedding space, not a calibrated statistical probability. A score of `0.78` does not mean "78% probability of being right"; it simply indicates high vector alignment relative to our empirical thresholds.

### 7. Why did you configure three similarity threshold bands (`>= 0.62`, `0.45–0.62`, `< 0.45`, tuned from `0.75 / 0.50`)?
**Answer:**
- `>= 0.62`: High confidence, so we return the direct answer.
- `0.45–0.62`: Ambiguous or partial match, so we ask for clarification with clickable suggestions instead of guessing.
- `< 0.45`: Likely out-of-scope or unknown, so we return a polite fallback and log it for admin review.
Empirical evaluation on our 60-question test suite showed that initial thresholds (`0.75 / 0.50`) pushed several valid rephrased questions into clarification (74% Top-1 accuracy), whereas tuning to `0.62 / 0.45` raised Top-1 accuracy to 98% with 100% unknown-question detection.

### 8. What preprocessing steps does NLTK perform in `preprocessing.py`?
**Answer:** We lowercase text, expand contractions (`what's` → `what is`), normalize domain terms (`B.Tech` → `btech`), tokenize with `word_tokenize`, filter non-essential stopwords while **preserving negations** (`not`, `no`, `never`, `cannot`), and lemmatize words with `WordNetLemmatizer`.

### 9. Why is it important to preserve negation words during stopword removal?
**Answer:** Standard stopword lists remove words like `no`, `not`, and `without`. Removing them flips the meaning of queries (e.g., *"Are non-veg meals not available?"* becomes *"meals available"*), causing wrong matches.

### 10. How do you handle spelling mistakes in user queries?
**Answer:** After NLTK normalization, out-of-vocabulary tokens (length $\ge 5$) are checked against the FAQ corpus vocabulary using `difflib.get_close_matches` with a strict `0.80` cutoff. This fixes typos like `hostal` → `hostel` or `placments` → `placements` without altering unrelated out-of-scope words.

### 11. How does precomputing and caching `models/embeddings.npy` improve performance?
**Answer:** Encoding 160+ FAQs on every request would add unnecessary latency. By precomputing FAQ embeddings into `models/embeddings.npy` and storing a SHA-256 dataset hash in `embeddings_meta.json`, queries only encode the single user message and compute a fast matrix dot product in milliseconds.

### 12. When are the cached embeddings rebuilt?
**Answer:** Embeddings automatically rebuild whenever an admin adds, edits, or deletes an FAQ, converts an unanswered question to an FAQ, clicks **Refresh AI Embeddings**, or if the database FAQ hash differs from `embeddings_meta.json`.

### 13. How does Context-Aware Conversation work in `context_manager.py`?
**Answer:** `ConversationContextManager` tracks `current_topic`, `current_category`, and `last_course` per `conversation_id` (persisted in SQLite). When a follow-up contains pronouns (`it`, `its`, `this`) or short attributes (`duration?`, `eligibility?`), it rewrites the query with the active topic (e.g., `"What is its duration?"` → `"What is B.Tech duration?"`).

### 14. How do you prevent an old conversation topic from interfering with a new unrelated question?
**Answer:** Before applying context, `is_follow_up_query()` checks whether the user explicitly named a new course or facility (like `Library` or `MBA`). If an explicit new entity is detected, context injection is skipped so topic switching works cleanly.

### 15. How is each user's conversation history isolated from other users?
**Answer:** On first visit, Flask assigns a unique UUID `user_session_id` inside a signed `HttpOnly` session cookie. All SQLite queries for listing, viewing, messaging, clearing, or deleting conversations filter strictly by `WHERE conversation_id = ? AND session_id = ?`.

### 16. Why did you choose SQLite over CSV files or an external database server?
**Answer:** SQLite is serverless, built into Python, requires zero external installation, supports ACID transactions, foreign keys, and parameterized queries, and stores everything in a single portable file (`database/chatbot.db`).

### 17. What tables exist in your SQLite database?
**Answer:** Seven tables: `Conversations`, `Messages`, `FAQs`, `Feedback`, `Unanswered_Questions`, `Admin`, and `Conversation_Context`.

### 18. How do you protect against SQL Injection and unauthorized Admin access?
**Answer:** All database queries use parameterized `?` placeholders rather than string concatenation. Admin routes are protected by an `@admin_required` decorator checking the server-side Flask session, and admin passwords are hashed using Werkzeug's PBKDF2/scrypt password hashing (`generate_password_hash` / `check_password_hash`).

### 19. How does the Admin Dashboard handle unanswered questions?
**Answer:** Questions scoring below `0.50` are logged in `Unanswered_Questions` with status `pending`. Admins can review them in **Logs & Unanswered**, click **Convert to FAQ** to write an official answer, mark the item `resolved`, and automatically refresh AI embeddings.

### 20. What metrics did you use in `evaluate.py` and what do they mean?
**Answer:**
- **Top-1 Retrieval Accuracy:** Fraction of in-scope test questions where the top predicted FAQ matches the expected FAQ.
- **Precision, Recall, F1-Score:** Category-level classification quality weighted/macro averaged across all categories + `Unknown`.
- **Unknown Question Detection Rate:** Fraction of unrelated questions correctly rejected by the fallback threshold.
- **Average Response Time:** Mean inference time per query in milliseconds.

### 21. Why did you include 5 types of test questions in `test_questions.json`?
**Answer:** Using exact FAQ questions would cause data leakage and inflate accuracy. Testing with rephrased questions, spelling mistakes, short queries, multi-turn follow-ups, and unrelated questions measures real-world generalization.

### 22. What is the difference between `Flask` dev server and `Waitress`?
**Answer:** Flask's built-in server (`app.run()`) is single-process and meant only for local development/debugging. **Waitress** is a production-ready, multi-threaded pure-Python WSGI server that runs reliably on Windows (`python app.py --production`).

### 23. How does the frontend achieve responsive design and dark mode without frameworks?
**Answer:** Pure CSS Flexbox/Grid with media queries handles desktop and mobile sidebar drawers, while CSS custom properties (`:root` and `[data-theme="dark"]`) switch colors cleanly and persist the user's choice in `localStorage`.

### 24. What happens if the user clicks Thumbs Up or Thumbs Down?
**Answer:** `chat.js` sends a `POST /api/feedback` request with `message_id` and `rating` (`up` or `down`). The backend verifies message ownership via `session_id`, upserts into the `Feedback` table, and updates the Admin Dashboard satisfaction chart in real time.

### 25. What are the main limitations of CampusAI and how would you improve it?
**Answer:** CampusAI relies on static FAQ entries rather than real-time ERP data, and does not yet parse PDFs automatically. Future improvements include integrating student ERP APIs (for personalized fee/attendance lookup), adding multilingual support, and automating FAQ extraction from college prospectus PDFs.
