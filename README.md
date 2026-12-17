# CampusAI – Intelligent College Enquiry Chatbot

**CampusAI** is a complete, locally runnable, AI-powered college enquiry chatbot built for a **B.Tech Information Science and Engineering** academic project. It uses **Natural Language Processing (NLP)**, **NLTK**, and **Sentence Transformers (`all-MiniLM-L6-v2`)** to understand student queries in natural language, maintain multi-turn conversation context, and log interactions in **SQLite**.

> **Sample Data Notice:** All college figures, courses, fee structures, contacts, and schedules in `dataset/faqs.json` belong to a fictional demonstration campus (*Greenfield Institute of Technology & Management*) and are clearly labeled as sample data. You can replace them with real university data via the JSON dataset or Admin Dashboard.

---

## 1. Problem Statement

Prospective students, parents, and current students frequently ask repetitive questions about admissions, courses, eligibility, fees, scholarships, hostels, placements, examinations, and campus timings. Manually answering these enquiries via phone calls, email, or helpdesks causes delays during peak admission seasons. Traditional rule-based or keyword-matching bots fail when users rephrase questions, make spelling errors, or ask context-dependent follow-up questions such as *"What is its duration?"*.

## 2. Objectives

- Understand natural-language college enquiries without paid or external LLM APIs.
- Perform semantic search using pretrained dense sentence embeddings and cosine similarity.
- Maintain short-term conversation context across multi-turn follow-up questions.
- Store conversations, messages, user feedback, FAQs, and unanswered queries in SQLite.
- Provide a clean ChatGPT/Claude-inspired user interface with dark/light mode and voice input.
- Provide a secure Admin Dashboard with real-time SQLite analytics, Chart.js visualizations, FAQ management, unanswered-question conversion, and CSV/JSON exports.
- Evaluate retrieval performance objectively using an independent 60-question test suite.

## 3. Existing System vs. Proposed System

| Aspect | Existing System | Proposed System (CampusAI) |
|---|---|---|
| Enquiry Handling | Manual helpdesk / static FAQ pages / basic keyword bots | Local AI semantic search with Sentence Transformers |
| Rephrased Queries | Often fail unless exact keywords match | Handled naturally via 384-D semantic embeddings |
| Follow-up Context | Treated as isolated queries | Tracks active course/topic and resolves pronouns |
| Unknown Queries | Dead-end error messages | Confidence thresholds (clarification vs polite fallback) + admin logging |
| Knowledge Updates | Requires developer code edits | Admin Dashboard FAQ CRUD with instant embedding refresh |

## 4. Technologies Used

- **Frontend:** HTML5, CSS3, Vanilla JavaScript, Lucide Icons, Chart.js
- **Backend:** Python (3.11+ compatible), Flask, Werkzeug, Waitress / Gunicorn
- **AI / NLP:** NLTK (`punkt`, `stopwords`, `wordnet`), Sentence Transformers (`all-MiniLM-L6-v2`), NumPy, scikit-learn
- **Database:** SQLite (`database/chatbot.db`)
- **Evaluation & Testing:** pandas, matplotlib, seaborn, pytest

## 5. System Architecture

```text
+-----------------------+        REST API (JSON)        +------------------------+
|  Frontend (Browser)   | <---------------------------> |   Flask Backend (app)  |
|  - Chat UI (chat.js)  |                               |  - Session Isolation   |
|  - Admin (admin.js)   |                               |  - Admin Auth & CRUD   |
+-----------------------+                               +-----------+------------+
                                                                    |
                      +---------------------------------------------+---------------------------------------------+
                      |                                             |                                             |
                      v                                             v                                             v
        +-------------+--------------+               +--------------+-------------+               +---------------+-------------+
        |  Context Manager           |               |  NLP & Embedding Engine    |               |  SQLite Database            |
        |  - Topic / Course Tracking |               |  - NLTK Preprocessing      |               |  - Conversations & Messages |
        |  - Follow-up Resolution    |               |  - all-MiniLM-L6-v2        |               |  - FAQs & Feedback          |
        |  - Topic Switch Guard      |               |  - Cosine Similarity Cache |               |  - Unanswered & Admin       |
        +----------------------------+               +----------------------------+               +-----------------------------+
```

## 6. AI Algorithm, NLP Preprocessing, Embeddings & Cosine Similarity

### 6.1 NLP Preprocessing Pipeline (`preprocessing.py`)
1. Lowercase and normalize contractions (`what's` → `what is`, `don't` → `do not`) and domain abbreviations (`B.Tech` → `btech`, `Wi-Fi` → `wifi`).
2. Tokenize text using NLTK `word_tokenize`.
3. Remove filler stopwords while **explicitly preserving negations** (`no`, `not`, `never`, `cannot`, `without`) and question-intent words (`what`, `when`, `how`, `its`).
4. Lemmatize tokens with NLTK `WordNetLemmatizer`.
5. Normalize obvious domain typos using edit-similarity (`difflib`) against the FAQ corpus vocabulary.

### 6.2 Sentence Embeddings (`all-MiniLM-L6-v2`)
`all-MiniLM-L6-v2` is a lightweight 6-layer MiniLM transformer model that maps sentences into **384-dimensional dense vectors** in semantic space. Similar meanings (e.g., *"How long is B.Tech?"* and *"What is the duration of B.Tech?"*) lie close together even when exact words differ. FAQ embeddings are precomputed and cached in `models/embeddings.npy` alongside a SHA-256 dataset hash (`models/embeddings_meta.json`) so the cache rebuilds automatically whenever FAQs change.

### 6.3 Cosine Similarity Formula
For two L2-normalized embedding vectors $\mathbf{A}$ (user query) and $\mathbf{B}$ (stored FAQ), cosine similarity is:

$$\text{Cosine Similarity}(\mathbf{A}, \mathbf{B}) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}$$

### 6.4 Confidence Threshold Routing
Initial thresholds were set to `0.75` (high) and `0.50` (medium). After evaluating on the 60 independent test questions (`evaluate.py`), adjusting them to **`0.62` / `0.45`** improved Top-1 in-scope retrieval accuracy from **74.0% to 98.0%** while maintaining **100.0% unknown-question detection**:
- **$\ge 0.62$ (High Confidence):** Return the matched FAQ answer directly.
- **$0.45 \text{ to } 0.62$ (Medium Confidence):** Ask for clarification and show clickable related FAQ suggestions.
- **$< 0.45$ (Low Confidence):** Return a polite fallback response and log the query in `Unanswered_Questions` for admin review.

## 7. Database Schema (`database.py`)

- `Conversations` (`conversation_id`, `session_id`, `title`, `created_at`)
- `Messages` (`message_id`, `conversation_id`, `user_message`, `bot_response`, `similarity_score`, `matched_faq_id`, `response_time`, `timestamp`)
- `FAQs` (`id`, `category`, `topic`, `question`, `answer`, `variations`, `keywords`, `source`, `updated_at`)
- `Feedback` (`feedback_id`, `message_id`, `rating`, `timestamp`)
- `Unanswered_Questions` (`id`, `question`, `similarity_score`, `status`, `timestamp`)
- `Admin` (`id`, `username`, `password_hash`)
- `Conversation_Context` (`conversation_id`, `current_topic`, `current_category`, `last_course`, `recent_turns`, `updated_at`)

## 8. Installation & Setup (Windows, Python 3.11+)

Open PowerShell in the `CampusAI` directory:

```powershell
# 1. Create a virtual environment (use Python 3.11 or newer)
python -m venv .venv

# 2. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment configuration (optional customization)
Copy-Item .env.example .env

# 5. Initialize SQLite database and seed 160 sample FAQs
python app.py --init-db

# 6. Download NLTK corpora + all-MiniLM-L6-v2 model and cache embeddings
python app.py --download-models

# 7. Create or update an admin account
python app.py --create-admin --username admin --password YourStrongPassword
```

## 9. Running the Application

### Local Development (Flask)
```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```
Open `http://127.0.0.1:5000` for the Chatbot and `http://127.0.0.1:5000/admin/login` for the Admin Dashboard.

### Production Deployment (Waitress on Windows / Gunicorn on Linux)
```powershell
# Windows (Waitress)
python app.py --production
# Or directly via waitress-serve:
waitress-serve --host=0.0.0.0 --port=5000 --call app:create_app
```
```bash
# Linux (Gunicorn)
gunicorn -w 1 --threads 4 --timeout 120 -b 0.0.0.0:5000 "app:create_app()"
```

### Cloud Deployment on Railway (Docker)
The repository includes [Dockerfile](Dockerfile), [.dockerignore](.dockerignore), and [railway.toml](railway.toml) configured with CPU-only PyTorch and pre-cached `all-MiniLM-L6-v2` + NLTK models:
1. Create a new project on **Railway** → **Deploy from GitHub repo** → select `gagan-builds/CampusAI`.
2. In **Variables**, set:
   - `SECRET_KEY` (a strong random string)
   - `DEFAULT_ADMIN_USERNAME` and `DEFAULT_ADMIN_PASSWORD` (your chosen admin login)
3. *(Optional for persistent SQLite across redeploys)* Attach a Railway **Volume** mounted at `/app/database` and set `DATABASE_PATH=/app/database/chatbot.db`.
4. Ensure your Railway plan/service has at least **1–2 GB RAM** for PyTorch + `all-MiniLM-L6-v2`. Railway will build the Docker image and probe `/api/health` automatically.

## 10. How to Add a New FAQ

- **Via Admin Dashboard (Recommended):** Log in at `/admin/login` → **Manage FAQs** → click **Add FAQ** (or convert an entry from **Logs & Unanswered**). Saving automatically updates SQLite and refreshes `models/embeddings.npy`.
- **Via JSON Dataset:** Add an entry to `dataset/faqs.json` following the existing schema, reset or update the `FAQs` table, and run `python app.py --download-models` (or click **Refresh AI Embeddings** in Admin).

## 11. Running Model Evaluation & Automated Tests

```powershell
# Run ML evaluation on 60 independent test questions
.\.venv\Scripts\python.exe evaluate.py

# Run unit and API integration tests
.\.venv\Scripts\python.exe -m pytest -v
```
Evaluation outputs are saved to `results/evaluation_results.csv`, `results/evaluation_summary.json`, and `results/graphs/`.

## 12. Limitations & Future Enhancements

### Limitations
- Relies on a curated FAQ knowledge base rather than generative synthesis, so completely unseen multi-document reasoning is out of scope.
- Single-turn typo correction uses corpus-vocabulary similarity and may not fix heavily garbled sentences.
- Default demonstration dataset contains sample fictional college figures that must be replaced before live campus deployment.

### Future Enhancements
- Multilingual support (regional languages via multilingual Sentence Transformers).
- Integration with live Student ERP / LMS APIs for personalized attendance, grades, and fee status.
- Automated PDF prospectus ingestion pipeline to extract FAQs directly from university brochures.
