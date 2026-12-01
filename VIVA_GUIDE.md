# FinSight AI — Viva preparation

## 60-second presentation
My project is FinSight AI, a Hybrid Retrieval-Augmented Generation system for financial intelligence. It uses real historical financial data of Apple and Microsoft and provides a dashboard to compare their revenue, net income, margin and borrowing debt. For document questions, the application extracts text and splits it into overlapping passages. BM25+ retrieves documents using keywords, while MiniLM converts text into numerical embeddings and FAISS retrieves semantically similar passages. I normalize both retrieval scores and combine them using a configurable weighted average. The most relevant passages are supplied to a Groq-hosted language model to generate evidence-based answers. The application displays the retrieved passages and their sources, and evaluates retrieval using Recall@3 and MRR@3. The financial calculations are performed directly in Python, not guessed by the LLM.

## Core concepts
1. RAG: Retrieve relevant external information, augment the question with that context, then generate an answer. It does not retrain the LLM.
2. Hybrid RAG: uses sparse keyword retrieval and dense semantic retrieval together.
3. BM25+: ranks documents by word matches, term frequency, inverse document frequency and document length; it is a BM25 variant. Tokenization here lowercases and extracts alphanumeric terms.
4. Embeddings: numerical vector representations of meaning. MiniLM produces 384-dimensional vectors. The model is pretrained, not trained by this project.
5. FAISS: similarity-search library. IndexFlatIP performs exact inner-product search; for unit-normalized vectors, inner product is cosine similarity.
6. Chunking: split uploaded text into 140-word chunks with 25-word overlap. This preserves some context near boundaries; PDF chunks stay within a page. The model has a token limit, so very token-heavy chunks can be truncated.
7. Min-max normalization: s'=(s-min)/(max-min). If max equals min, all normalized scores are set to zero because the method does not distinguish the documents.
8. Hybrid score: H = alpha*K + (1-alpha)*S. Default alpha is 0.5; if K=0.8 and S=0.6, H=0.7. The slider adjusts the keyword contribution.
9. Top K: number of retrieved chunks sent to the generator. Default 4. Too many may add noise; too few may omit important evidence.
10. Augmented prompt: system guidance plus question and numbered evidence. Groq provides inference; GPT-OSS 20B generates the response. The LLM does not access the full corpus unless those passages are retrieved.
11. Financial calculations: net profit margin = net income / revenue * 100. YoY growth = (current revenue - previous revenue) / previous revenue * 100. Borrowing debt = short-term borrowing + current and noncurrent term debt, excluding leases. The first year has no growth value because earlier data was not included.
12. Evaluation: Recall@3 = relevant passages found in top 3 / all labeled relevant passages. MRR@3 = average of 1/rank of first relevant result, or zero if not found. Six sample queries are not enough to establish general performance.

## Questions and answers
Q: Why use hybrid rather than only semantic search?
A: Keyword search is useful for exact names, dates and financial terms; semantic search helps find related meanings with different wording. Combining them may improve ranking, but it must be measured.

Q: Why FAISS instead of a relational database?
A: FAISS is designed for numerical vector similarity. This prototype uses exact search for a small corpus; a relational database could still store metadata.

Q: Is BM25 a deep learning model?
A: No. It is a statistical retrieval method based on term frequencies and document statistics.

Q: Is this supervised machine learning?
A: No new training is done. We use a pretrained embedding model and LLM plus statistical retrieval. We manually label a small evaluation set.

Q: How is the project different from ordinary ChatGPT?
A: It searches specific company documents and includes evidence in the prompt, with a separate deterministic finance dashboard and retrieval evaluation.

Q: Does RAG eliminate hallucinations?
A: No. It can reduce them. Retrieval may miss relevant evidence and generation may still make unsupported claims. We display sources for checking.

Q: Why Pandas and Plotly?
A: Pandas handles tables and numerical calculations; Plotly makes interactive charts. Streamlit presents these as a web application.

Q: How do you know your application is accurate?
A: Compare numerical dashboard values against filings, measure retrieval on labeled questions, and manually check generated answers. No claim of general accuracy is justified by this small test.

Q: What data is sent externally?
A: When a Groq key is used, the question and retrieved passages are sent to Groq. Embeddings run locally after the model download. Never upload confidential documents without authorization.

Q: What if the answer does not exist in the dataset?
A: The prompt instructs the model to state insufficient evidence; this is not a guarantee. The user can inspect the retrieved passages.

Q: What is the project's novelty?
A: Integration of two retrieval methods, grounded financial QA, deterministic analytics and a comparative retrieval lab in one application. The underlying algorithms are established techniques.

Q: What are your limitations and future work?
A: Small corpus, no OCR, no live data, no automatic table-to-dashboard pipeline, small evaluation set, no validated investment risk prediction. Future work: larger corpus, table-aware parsing, stronger relevance checks, broader evaluation and security testing.
