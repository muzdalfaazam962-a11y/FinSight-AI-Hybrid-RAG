# FinSight AI
Hybrid RAG-based financial intelligence and risk analysis — a student research prototype.

## Run on Windows
Use 64-bit Python 3.11 (recommended) or 3.12. Open CMD inside the extracted FinSightAI folder. Run each command separately:
```cmd
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
If Python 3.11 is not installed, try `py -3.12 -m venv venv` or install Python 3.11 from https://www.python.org/downloads/. Check available versions with `py -0p`. Keep the CMD window open. The browser normally opens at http://localhost:8501. Stop with Ctrl+C. For subsequent launches, activate the same environment and run the last command only. Internet is required to download packages and the embedding model on first use, and for Groq generation.

Get a Groq API key at https://console.groq.com/keys and enter it in the sidebar password field. Do not put the key in source code or GitHub. Retrieval and dashboard work without a key after dependencies/model are available. Default model: openai/gpt-oss-20b (change in sidebar if your account does not support it).

## Features
- Four KPIs and four financial charts calculated by Pandas/Plotly from real Apple and Microsoft financial statements for FY2024–2026.
- Ten built-in searchable passages: six company-year financial records and four paraphrased financial risk notes.
- Optional PDF, TXT and CSV uploads. Uploads extend the search corpus only; dashboard remains based on the curated CSV. Scanned PDFs need OCR, not implemented.
- BM25+ lexical search, MiniLM dense embeddings and exact cosine similarity search via FAISS IndexFlatIP.
- Min-max normalization and adjustable weighted score fusion. Top-K passages are sent to Groq with the user's question if a key is provided.
- Evidence display with source references, normalized scores and six-question retrieval benchmark (Recall@3 and MRR@3).

## Architecture
Ingest -> extract -> chunk -> BM25+ and FAISS indexes -> question -> score normalization -> weighted hybrid ranking -> top K -> augmented prompt -> Groq -> answer and evidence.
Separate numerical branch: financial CSV -> Pandas -> deterministic calculations -> Plotly and Streamlit KPIs.

## Data and units
Revenue, net income and borrowing debt are stored in USD millions. Charts and passages use USD billions (divide by 1,000). Borrowing debt is the sum of short-term borrowing (including commercial paper), current term debt and noncurrent term debt; lease liabilities are excluded. Apple and Microsoft fiscal year-end dates differ. The built-in corpus is selected facts and paraphrases, not full reports. Risk notes are reported exposures, not risk forecasts.

Sources: Microsoft FY2025 and FY2026 annual reports; Apple FY2025 and FY2026 10-K filings. Direct links are stored in `data/financials.csv` and `data/risks.json` and displayed in the app.

## Example questions
- What was Apple revenue in fiscal 2026?
- Compare the 2026 net profit margins of Apple and Microsoft.
- What dangers do tariffs present to Apple?
- Microsoft exposure to digital security breaches?
- What was Tesla's revenue in 2026? (out of corpus; answer should acknowledge missing evidence.)

## Evaluation
Use the Retrieval lab and click Run retrieval benchmark. The six labeled questions evaluate ranking only, not LLM answer accuracy. Recall@3 measures the fraction of labeled relevant passages found among the top three. MRR@3 averages the reciprocal rank of the first relevant hit (0 if none). Results depend on the model and corpus. Hybrid is not guaranteed to outperform either individual method. No training/test split, no statistical significance claims.

## Files
- `app.py`: dashboard and Streamlit UI, Groq answer generation.
- `engine.py`: calculations, data extraction, chunking, embedding/indexing, score fusion, benchmark.
- `data/financials.csv`: financial figures with links.
- `data/risks.json`: source-linked risk paraphrases.
- `requirements.txt`: dependencies.
- `.gitignore`: excludes virtual environments, secrets and cache files.
- `.streamlit/config.toml`: dark visual theme.
- `VIVA_GUIDE.md`: explanation and viva questions.
- `test_engine.py`: basic data, extraction, normalization and evaluation tests.

## GitHub
Create a public repository named FinSight-AI-Hybrid-RAG. Upload the project files and folders, not the ZIP or venv. Keep data/ and .streamlit/ folder paths. Alternatively initialize Git in this folder, add and commit, then push to the repository using GitHub's displayed commands. Never publish API keys. To deploy on Streamlit Community Cloud, select your repository and app.py, and add GROQ_API_KEY as an environment secret if desired, or enter a key at runtime. No deployment has been performed or verified.

## Limitations
Small curated corpus, no live financial prices, no automated investment recommendations, no OCR, PDF table extraction may lose structure, no automatic CSV dashboard schema mapping, and model output/citations require human verification. Min-max scores are relative and can be high even on irrelevant queries. No robust relevance threshold or prompt injection guarantee. Uploaded text is processed in the app and relevant snippets are sent to Groq only when generation is requested. First run needs internet and enough RAM/storage for PyTorch and MiniLM. The app is a prototype, not production financial software.
