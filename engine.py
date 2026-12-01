"""Data preparation, hybrid retrieval and simple retrieval evaluation."""
import io
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent


def load_financials():
    df = pd.read_csv(ROOT / 'data' / 'financials.csv').sort_values(['company', 'year'])
    df['margin_pct'] = 100 * df.net_income_m / df.revenue_m
    df['growth_pct'] = 100 * df.groupby('company').revenue_m.pct_change()
    return df


def builtin_documents(df):
    docs = []
    for r in df.itertuples():
        growth = 'Not available for the first dataset year' if pd.isna(r.growth_pct) else f'{r.growth_pct:.2f}%'
        docs.append(dict(id=f'{r.company.lower()}-{r.year}', source=f'{r.company} FY{r.year} financial statements', url=r.source,
                         text=f'{r.company} fiscal year {r.year}, ended {r.fiscal_end}. Revenue (net sales) USD {r.revenue_m/1000:.3f} billion. Net income (profit) USD {r.net_income_m/1000:.3f} billion. Borrowing debt USD {r.debt_m/1000:.3f} billion (reported short-term borrowings plus current and noncurrent term debt, excluding lease liabilities). Net profit margin {r.margin_pct:.2f}%. Year-over-year revenue growth: {growth}.'))
    docs.extend(json.loads((ROOT / 'data' / 'risks.json').read_text(encoding='utf-8')))
    return docs


def chunk_text(text, size=140, overlap=25):
    if not 0 <= overlap < size:
        raise ValueError('Overlap must be smaller than chunk size.')
    words = text.split()
    for start in range(0, len(words), size-overlap):
        yield ' '.join(words[start:start+size])
        if start+size >= len(words):
            break


def extract_upload(name, content):
    ext = Path(name).suffix.lower()
    if ext == '.pdf':
        reader = PdfReader(io.BytesIO(content))
        if len(reader.pages) > 250:
            raise ValueError('Maximum 250 PDF pages per file in this prototype.')
        sections = [(f'page {i}', p.extract_text() or '') for i,p in enumerate(reader.pages,1)]
    elif ext == '.csv':
        df = pd.read_csv(io.BytesIO(content))
        if len(df) > 2000:
            raise ValueError('Maximum 2,000 CSV rows per file.')
        sections = [(f'row {i}', '; '.join(f'{k}: {v}' for k,v in r.items())) for i,r in enumerate(df.to_dict('records'),1)]
    elif ext == '.txt':
        sections = [('text', content.decode('utf-8-sig'))]
    else:
        raise ValueError('Unsupported file type.')
    docs = []
    for label, text in sections:
        for j,chunk in enumerate(chunk_text(text),1):
            docs.append(dict(id=f'upload:{name}:{label}:{j}', source=f'{name} — {label}, chunk {j}', url='', text=chunk))
    return docs


def tokens(text):
    return re.findall(r'[a-z0-9]+', text.lower())


def normalize(scores):
    x = np.asarray(scores, dtype=float)
    low, high = x.min(), x.max()
    return (x-low)/(high-low) if high-low > 1e-12 else np.zeros_like(x)


class HybridRetriever:
    def __init__(self, docs, model):
        import faiss
        from rank_bm25 import BM25Plus
        self.docs, self.model = docs, model
        texts = [d['text'] for d in docs]
        # BM25+ is a variant of BM25 that works well with small passages.
        self.bm25 = BM25Plus([tokens(t) for t in texts])
        vectors = np.ascontiguousarray(model.encode(texts, normalize_embeddings=True), dtype=np.float32)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def scores(self, question, weight=0.5):
        keyword = normalize(self.bm25.get_scores(tokens(question)))
        query = np.ascontiguousarray(self.model.encode([question], normalize_embeddings=True), dtype=np.float32)
        similarities, ids = self.index.search(query, len(self.docs))
        raw = np.empty(len(self.docs))
        raw[ids[0]] = similarities[0]
        semantic = normalize(raw)
        return keyword, semantic, weight*keyword + (1-weight)*semantic

    def retrieve(self, question, weight=0.5, k=4, mode='Hybrid'):
        keyword, semantic, hybrid = self.scores(question, weight)
        chosen = {'Keyword':keyword, 'Semantic':semantic, 'Hybrid':hybrid}[mode]
        order = np.argsort(-chosen, kind='stable')[:k]
        return [dict(**self.docs[i], keyword=float(keyword[i]), semantic=float(semantic[i]), hybrid=float(hybrid[i]), score=float(chosen[i])) for i in order]


BENCHMARK = [
    ('What was Apple revenue in fiscal 2026?', {'apple-2026'}),
    ('Microsoft net profit for 2024?', {'microsoft-2024'}),
    ('How much borrowing debt did Apple report in 2025?', {'apple-2025'}),
    ('What dangers do tariffs present to Apple?', {'apple-trade'}),
    ('Microsoft exposure to digital security breaches?', {'microsoft-cyber'}),
    ('Compare the 2026 profit margins of Apple and Microsoft.', {'apple-2026','microsoft-2026'}),
]


def evaluate(retriever, weight, k=3):
    rows = []
    for question, expected in BENCHMARK:
        for mode in ('Keyword', 'Semantic', 'Hybrid'):
            hits = retriever.retrieve(question, weight, k, mode)
            ids = [d['id'] for d in hits]
            recall = len(expected.intersection(ids))/len(expected)
            rr = next((1/rank for rank, docid in enumerate(ids,1) if docid in expected), 0.0)
            rows.append({'question':question,'method':mode,'recall':recall,'reciprocal_rank':rr,'retrieved':', '.join(ids)})
    return pd.DataFrame(rows)
