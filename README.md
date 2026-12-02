# GistProbe: Real-Time Unsupervised Web NLP Analyzer

**Built by Ojaswi Gupta** | **Domain:** Natural Language Processing (NLP) & Unsupervised Machine Learning

An end-to-end Machine Learning web application that dynamically crawls any URL, analyzes text using unsupervised machine learning, and surfaces semantic clusters, sentiment scores, and extractive summaries through an interactive web dashboard.

---

## 🌟 Why This Project Stands Out

GistProbe is not a standard wrapper around an API. It is a full-fledged NLP pipeline that builds custom datasets in real-time and applies mathematical heuristics to understand text:

- **Dynamic Dataset Generation:** Uses **Playwright** and **BeautifulSoup** to scrape the DOM dynamically, bypassing basic blocks.
- **Unsupervised Optimization:** Instead of hardcoding K-Means clusters, it dynamically evaluates **k = 2 to 10** and selects the value with the highest **Silhouette Score** for the specific webpage.
- **Intelligent Deduplication:** Uses `SequenceMatcher` to compute string similarity ratios, filtering out paragraphs with >85% overlap to ensure cluster quality.
- **RAG Generative AI Chat:** Integrates **Sentence-Transformers**, **FAISS Vector DB**, and **Groq API (gpt-oss-20b)**. The system vectorizes text, performs mathematical semantic searches, and implements a true Retrieval-Augmented Generation pipeline to answer questions without hallucinations.
- **MLOps Telemetry:** Integrates **Weights & Biases (WandB)** to securely log mathematically optimized k-values, Silhouette Scores, and vocabulary sizes during K-Means loops.
- **Background Automation:** Integrates **Flask-APScheduler** to autonomously re-scrape user-subscribed URLs daily, graphing subjectivity and sentiment shifts over time.
- **Debate Mode (Media Analyst):** Analyzes two URLs side-by-side using Groq LLMs to generate an executive contrast summary, comparing tone, bias, and framing.
- **Enterprise API & Automations:** Features a dedicated `/api/v1/analyze` REST endpoint for easy integration into MS Power Automate and Enterprise workflows.
- **Business Analyst Reporting:** Export comprehensive `.xlsx` reports detailing AI summaries and semantic clusters for offline analysis.
- **Cost-Savings Dashboard:** Automatically tracks and visualizes efficiency metrics. In production, GistProbe routinely reduces 7+ minute human reading tasks to **~12-second AI processing times (a 97% reduction)**.

## ⚙️ System Architecture & Data Flow (Microservice Split)

To overcome memory limitations on free-tier hosting platforms (like Render's 512MB RAM limit), GistProbe utilizes a highly efficient **Decoupled Microservice Architecture**:
- **Frontend UI (Render):** An ultra-lightweight Flask web app that handles OAuth, SQLite Database subscriptions, UI rendering, WordCloud generation, and Audio synthesis.
- **Heavy ML API (Hugging Face Spaces):** A dedicated FastAPI worker running on a 16GB RAM instance that handles the heavy NLP models (PyTorch, SpaCy, scikit-learn) and Playwright headless web crawling.

```mermaid
graph TD
    A[User Inputs URL or APScheduler Triggers] -->|Flask Route| B[Playwright Scraper]
    B -->|Raw HTML| C[BeautifulSoup Parser]
    C -->|Raw Text Nodes| D[Regex & NLTK Cleaner]
    D -->|>85% Similarity Filter| E[Cleaned Dataset]
    
    E --> F[Scikit-learn TF-IDF]
    F --> G[K-Means Clustering]
    G -->|Silhouette Score Optimization| H[Semantic Topic Clusters]
    
    E --> I[TextBlob Sentiment Analysis]
    I --> J[Polarity & Subjectivity Scores]
    
    E --> K[spaCy NER]
    K --> L[vis.js Knowledge Graph]
    
    H & J & L --> M[Flask UI & SQLite Database]
    M <--> N[FAISS Vector DB]
    N <--> Q[Groq Llama-3.1 RAG Engine]
    H --> O[gTTS Text-to-Speech API]
    G --> R[WandB MLOps Tracking]
    O --> P[Downloadable MP3 Audio]
```

### ML Pipeline Stages

| Stage | Component | What Happens |
|---|---|---|
| **1. Crawl** | Playwright & BeautifulSoup | Scrapes the DOM with rotating user-agents & extracts raw text nodes. |
| **2. Clean** | Python (Regex) & NLTK | Removes non-alphanumeric noise, normalizes text, and removes near-duplicates (>85% similarity). |
| **3. Sentiment**| TextBlob | Computes sentiment polarity & subjectivity scoring for every extracted sentence. |
| **4. Cluster** | scikit-learn (TF-IDF & K-Means) | Vectorizes text, computes optimal `k` via Silhouette Score, logs metrics to **WandB**, and assigns sentences to semantic clusters. |
| **5. Entity** | spaCy (en_core_web_sm) | Performs Named Entity Recognition (NER) to map People, Organizations, and Locations. |
| **6. Synthesize**| FAISS & Groq API | Computes Hugging Face embeddings, performs semantic similarity searches, and implements RAG to generate grounded abstractive AI summaries. |

---

## 💾 Database Schema

GistProbe uses **SQLAlchemy** with an SQLite database to cache NLP results and manage automated subscriptions.

**1. `User` Table** (OAuth handled via Authlib Google Login)
- `id` (Integer, Primary Key)
- `email` (String)
- `name` (String)

**2. `URLSubscription` Table** (Handles Background Automation)
- `id` (Integer, Primary Key)
- `user_id` (Foreign Key -> User.id)
- `url` (String)
- `frequency` (String) — *e.g., 'daily', 'weekly'*

**3. `ProbeResult` Table** (Caches expensive ML outputs)
- `id` (Integer, Primary Key)
- `user_id` (Foreign Key -> User.id)
- `url` (String)
- `timestamp` (DateTime)
- `total_items` (Integer)
- `avg_subjectivity` (Float)
- `results_json` (Text) — *Stores JSON blobs of K-Means cluster arrays, SpaCy entity graphs, and TF-IDF metrics for instant loading.*

---

## 🛠️ Tech Stack

**Machine Learning & NLP:**
- `scikit-learn` — TF-IDF Vectorizer, K-Means Clustering, Silhouette Score
- `spaCy` — Named Entity Recognition (NER)
- `NLTK` — Text tokenization & stop words
- `TextBlob` — Sentiment polarity & subjectivity scoring
- `Sentence-Transformers` & `FAISS` — Local embedding generation and Vector Database retrieval
- `Groq API (gpt-oss-20b)` — Conversational RAG agent and media debate analysis
- `Weights & Biases (WandB)` — MLOps experiment tracking and telemetry
- `gTTS API` — Text-to-Speech audio generation

**Backend & Automation:**
- `Python 3.11` & `Flask` — Web framework & orchestration
- `Redis` — Fail-open TTL response caching for `/api/v1/analyze`
- `Flask-APScheduler` — Background job execution for automated tracking
- `Playwright` & `BeautifulSoup4` — Dynamic web crawling
- `SQLAlchemy` — ORM for Database management

**Frontend:**
- `Bootstrap 5` — Responsive layout with custom glassmorphism
- `vis.js` — Interactive physics-based network graphs (Knowledge Graph)
- `Chart.js` — Interactive donut and line charts (Sentiment tracking & Topic Distribution)

---

## 🚀 Advanced Features

### ⏱️ Automated Sentiment Tracking
Users can "subscribe" to specific URLs. A background APScheduler job automatically re-crawls these URLs daily without user intervention, plotting historical shifts in sentiment and subjectivity over time to detect changing narratives.

### 🕸️ Interactive Entity Knowledge Graph
Entities (People, Organizations, Locations) extracted via **spaCy** are mapped into an interactive network graph using **vis.js**. The physics engine groups entities based on sentence co-occurrences.

### 🤖 Chat & Fact Check Mode
Chat directly with the scraped contents using **Groq LLMs**, and instantly generate playable MP3 audio summaries. Enable **Fact Check Mode** to force the AI to cross-reference claims against real-world knowledge.

### ⚖️ URL Debate Mode
Compare two URLs simultaneously. The pipeline extracts entities and clusters from both sites, while the Groq LLM agent generates a Media Analyst Executive Summary contrasting their biases and narrative framing.

### 🛡️ Production Reliability & Fault Tolerance
- **Resilient Web Crawler:** Implemented robust retry logic, exponential backoff for rate limits (429s), and graceful timeout handling. Seamlessly falls back to Playwright headless rendering if static scraping fails.
- **Reverse Proxy Session Tracking:** Bypasses Cloudflare/Render load balancer IP obfuscation by utilizing secure Flask UUID session cookies, preventing FAISS context "amnesia" during RAG chats.
- **Dockerized Deployments:** Containerized via Microsoft's official Playwright Ubuntu images to guarantee OS-level font and binary dependencies in production, managed securely via Gunicorn.
- **Dual-Redundancy Keep-Alive Pipeline:** Engineered a high-availability pinging system using automated **GitHub Actions** cron jobs and **UptimeRobot** HTTP monitors. This dual-layer architecture prevents cloud "cold starts" and guarantees 100% uptime on free-tier Render and Hugging Face infrastructure.
- **Fail-Open Redis API Caching:** Integrated SHA-256 keyed **Redis** caching with a configurable 1-hour TTL on `POST /api/v1/analyze` (`X-Cache: HIT/MISS/BYPASS`), cutting repeat inference latency while failing open cleanly when `REDIS_URL` is unset or unavailable.

### 📈 Real-World Performance Metrics
- **97% Time Reduction:** Compresses standard 7-to-10 minute financial reading workflows into **11–14 second** automated processing windows end-to-end (Crawl + ML Pipeline + DB).
- **High-Fidelity Deduplication:** Automatically discards DOM nodes and paragraphs with **>85% string similarity** to maintain pristine cluster quality.
- **Scale of Extraction:** Reliably parses, vectors, and clusters **80 to 100+ semantic data points** per article in real-time.
- **Low-Latency RAG:** Leverages Groq's high-throughput LPU infrastructure to run semantic FAISS similarity searches and generate RAG conversational answers in **under 2 seconds**.

### 📊 Enterprise Tooling (API, Postman & Excel)
GistProbe exposes a RESTful API (`/api/v1/analyze`) for seamless integration into MS Power Automate or SharePoint workflows. Non-technical users can generate **Business Analyst Excel Reports (.xlsx)** to export semantic clusters and AI summaries offline. For API testing and integration verification, import [`postman/GistProbe.postman_collection.json`](postman/GistProbe.postman_collection.json) directly into **Postman** (supports both local and live Render / Hugging Face endpoints).

---

## 📂 Project Structure

```text
GistProbe/
├── app.py              # Flask routes, pipeline orchestration, Schedulers & DB Models
├── ml_worker/          # Heavy ML API (FastAPI) hosted on Hugging Face Spaces
│   ├── main.py         # FastAPI endpoints (/probe, /retrieve, /similarity, /health)
│   ├── crawler.py      # Playwright & BS4 Web Scraper
│   ├── analyser.py     # Text cleaning, NLTK deduplication & TextBlob sentiment
│   ├── clustering.py   # Scikit-learn TF-IDF, K-Means & Silhouette optimization
│   ├── ner.py          # spaCy Named Entity Recognition engine
│   └── rag.py          # Sentence-Transformers embeddings & FAISS Vector DB
├── postman/
│   └── GistProbe.postman_collection.json # Ready-to-import Postman API test collection
├── wordcloud_gen.py    # TF-IDF visual representation logic
├── audio_gen.py        # gTTS API text-to-speech script & file cleanup
├── tests.py            # Unit tests for the core ML pipeline
├── test_api_cache.py   # Unit tests for fail-open Redis API caching
├── templates/
│   ├── index.html      # Main Dashboard View (33:67 Chatbot/Graph Layout)
│   └── history.html    # Tabular user history and active subscription manager
├── requirements.txt    # Lightweight frontend dependencies
└── ml_worker/requirements.txt # Heavy ML dependencies (PyTorch, SpaCy, Playwright)
```

---

## ⚙️ Local Setup (Run it yourself!)

Follow these exact steps to run the complete NLP pipeline on your local machine. Because of the microservice architecture, you will need to run two separate terminals (one for the ML API and one for the Frontend).

**1. Clone the repository**
```bash
git clone https://github.com/Ojaswi-Gupta/GistProbe.git
cd GistProbe
```

**2. Setup the ML Worker API (Terminal 1)**
```bash
cd ml_worker
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
uvicorn main:app --host 0.0.0.0 --port 8000
```

**3. Setup the Frontend (Terminal 2)**
```bash
# In a new terminal, from the root GistProbe directory:
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**4. Set up Environment Variables**
Create a `.env` file in the root directory and add your API keys. You can get a free API key from the [Groq Console](https://console.groq.com/).
```env
GROQ_API_KEY="your-groq-api-key-here"
FLASK_SECRET_KEY="any-random-string"
# Google OAuth (Optional, only needed if you want to test the login feature)
GOOGLE_CLIENT_ID="optional"
GOOGLE_CLIENT_SECRET="optional"
# ML API URL (Defaults to localhost:8000 if testing locally)
ML_API_URL="http://localhost:8000"
# Redis Cache URL (Optional — endpoint fails open with X-Cache: BYPASS if unset)
REDIS_URL="optional"
```

**5. Start the Frontend Server**
```bash
python app.py
```

**6. Access the App**
Open your browser and navigate to: **http://127.0.0.1:5000**

---

**License:** Created by Ojaswi Gupta. All rights reserved.
