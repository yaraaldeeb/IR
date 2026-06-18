from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List
import uvicorn
import os
import json
import pickle
import numpy as np
import nltk
import faiss
import requests as http_requests
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict

# ==============================================================================
BASE_DIR = r"D:\IR_PROJECT_2026"
MODELS_DIR = os.path.join(BASE_DIR, "Models")
STATIC_DIR = os.path.join(BASE_DIR, "static")
PORT = 8002

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

app = FastAPI(title="IR System API Gateway", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==============================================================================
# تحميل النماذج المحفوظة
# ==============================================================================
class ModelLoader:
    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.bm25_stats = None
        self.embeddings = None
        self.word2vec_model = None
        self.tfidf_vectorizer = None
        self.inverted_index = None
        self.doc_ids = None
        self.doc_id_to_idx = {}
        self.faiss_index = None
        self.faiss_doc_ids = None
        self.load_all_models()
    
    def load_all_models(self):
        print("📥 Loading models...")
        
        bm25_path = os.path.join(self.models_dir, "bm25_rep_stats.pkl")
        if os.path.exists(bm25_path):
            with open(bm25_path, 'rb') as f:
                self.bm25_stats = pickle.load(f)
                self.doc_ids = self.bm25_stats['doc_ids']
                for idx, doc_id in enumerate(self.doc_ids):
                    self.doc_id_to_idx[doc_id] = idx
            print(f"   ✅ BM25 loaded ")
        
        emb_path = os.path.join(self.models_dir, "document_embeddings_w2v.npy")
        if os.path.exists(emb_path):
            self.embeddings = np.load(emb_path)
            print(f"   ✅ Embeddings loaded ")
        
        w2v_path = os.path.join(self.models_dir, "word2vec_model.model")
        if os.path.exists(w2v_path):
            try:
                from gensim.models import Word2Vec
                self.word2vec_model = Word2Vec.load(w2v_path)
                print(f"   ✅ Word2Vec loaded")
            except Exception as e:
                print(f"   ⚠️ Word2Vec error: {e}")
        
        tfidf_path = os.path.join(self.models_dir, "tfidf_vectorizer.pkl")
        if os.path.exists(tfidf_path):
            with open(tfidf_path, 'rb') as f:
                self.tfidf_vectorizer = pickle.load(f)
            print(f"   ✅ TF-IDF Vectorizer loaded")
        
        index_path = os.path.join(self.models_dir, "inverted_index.pkl")
        if os.path.exists(index_path):
            with open(index_path, 'rb') as f:
                self.inverted_index = pickle.load(f)
            print(f"   ✅ Inverted Index loaded  ")
        else:
            print(f"   ⚠️ Inverted Index not found")
        
        faiss_path = os.path.join(self.models_dir, "vector_index.faiss")
        if os.path.exists(faiss_path):
            self.faiss_index = faiss.read_index(faiss_path)
            print(f"   ✅ FAISS Index loaded ")
        else:
            print(f"   ⚠️ FAISS Index not found")
        
        doc_ids_path = os.path.join(self.models_dir, "doc_ids_w2v_mapping.pkl")
        if os.path.exists(doc_ids_path):
            with open(doc_ids_path, 'rb') as f:
                self.faiss_doc_ids = pickle.load(f)
            print(f"   ✅ FAISS Doc IDs loaded ")
        else:
            print(f"   ⚠️ FAISS Doc IDs not found")

loader = ModelLoader(MODELS_DIR)

# ==============================================================================
# معالجة الاستعلام
# ==============================================================================
def process_query(query_text: str) -> dict:
    text = query_text.lower()
    tokens = nltk.word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    processed_tokens = [lemmatizer.lemmatize(w) for w in tokens 
                        if w not in stop_words and len(w) > 2]
    
    embedding = None
    if loader.word2vec_model and processed_tokens:
        vectors = [loader.word2vec_model.wv[w] for w in processed_tokens 
                   if w in loader.word2vec_model.wv]
        if vectors:
            embedding = np.mean(vectors, axis=0)
    
    return {'tokens': processed_tokens, 'embedding': embedding}

# ==============================================================================
# خوارزميات البحث
# ==============================================================================
def get_candidate_docs_from_index(tokens: list) -> set:
    if loader.inverted_index is None:
        return set(range(loader.bm25_stats['num_docs']))
    
    candidate_docs = set()
    for token in tokens:
        if token in loader.inverted_index:
            docs_for_token = loader.inverted_index[token]
            if isinstance(docs_for_token, list):
                for doc_id in docs_for_token:
                    if doc_id in loader.doc_id_to_idx:
                        candidate_docs.add(loader.doc_id_to_idx[doc_id])
            else:
                candidate_docs.add(docs_for_token)
    
    return candidate_docs if candidate_docs else set(range(loader.bm25_stats['num_docs']))

def search_bm25(tokens: list, k1: float = 1.5, b: float = 0.75, top_k: int = 10) -> list:
    if not loader.bm25_stats:
        return []
    
    candidate_indices = get_candidate_docs_from_index(tokens)
    scores = {}
    for idx in candidate_indices:
        score = 0.0
        doc_len = loader.bm25_stats['doc_lengths'][idx]
        tf = loader.bm25_stats['doc_term_freqs'][idx]
        
        for token in tokens:
            if token in loader.bm25_stats['idf']:
                term_freq = tf.get(token, 0)
                if term_freq > 0:
                    numerator = term_freq * (k1 + 1)
                    denominator = term_freq + k1 * (1 - b + b * (doc_len / loader.bm25_stats['avgdl']))
                    score += loader.bm25_stats['idf'][token] * (numerator / denominator)
        
        if score > 0:
            scores[idx] = score
    
    sorted_indices = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]
    return [{'rank': rank, 'doc_id': loader.doc_ids[idx], 'bm25_score': float(scores[idx])}
            for rank, idx in enumerate(sorted_indices, 1)]

def search_tfidf(tokens: list, top_k: int = 10) -> list:
    if not loader.bm25_stats:
        return []
    
    candidate_indices = get_candidate_docs_from_index(tokens)
    scores = {}
    for idx in candidate_indices:
        score = 0.0
        tf = loader.bm25_stats['doc_term_freqs'][idx]
        
        for token in tokens:
            if token in loader.bm25_stats['idf']:
                term_freq = tf.get(token, 0)
                if term_freq > 0:
                    score += term_freq * loader.bm25_stats['idf'][token]
        
        if score > 0:
            scores[idx] = score
    
    if scores:
        max_score = max(scores.values())
        if max_score > 0:
            scores = {idx: score / max_score for idx, score in scores.items()}
    
    sorted_indices = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]
    return [{'rank': rank, 'doc_id': loader.doc_ids[idx], 'tfidf_score': float(scores[idx])}
            for rank, idx in enumerate(sorted_indices, 1)]

def search_embedding(embedding: np.ndarray, top_k: int = 10) -> list:
    if loader.embeddings is None or embedding is None:
        return []
    
    similarities = cosine_similarity([embedding], loader.embeddings)[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [{'rank': rank, 'doc_id': loader.doc_ids[idx], 'embedding_score': float(similarities[idx])}
            for rank, idx in enumerate(top_indices, 1)]

def search_with_faiss(embedding: np.ndarray, top_k: int = 10) -> list:
    if loader.faiss_index is None or loader.faiss_doc_ids is None:
        return search_embedding(embedding, top_k)
    if embedding is None:
        return []
    if embedding.ndim == 1:
        embedding = embedding.reshape(1, -1)
    
    distances, indices = loader.faiss_index.search(embedding.astype(np.float32), top_k)
    results = []
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), 1):
        if idx != -1 and idx < len(loader.faiss_doc_ids):
            results.append({
                'rank': rank,
                'doc_id': loader.faiss_doc_ids[idx],
                'vector_score': float(dist),
                'embedding_score': float(dist)
            })
    return results

def search_parallel_rrf(tokens: list, embedding: np.ndarray, 
                        k1: float = 1.5, b: float = 0.75, top_k: int = 10) -> list:
    candidate_indices = get_candidate_docs_from_index(tokens)
    
    bm25_scores = {}
    for idx in candidate_indices:
        score = 0.0
        doc_len = loader.bm25_stats['doc_lengths'][idx]
        tf = loader.bm25_stats['doc_term_freqs'][idx]
        
        for token in tokens:
            if token in loader.bm25_stats['idf']:
                term_freq = tf.get(token, 0)
                if term_freq > 0:
                    numerator = term_freq * (k1 + 1)
                    denominator = term_freq + k1 * (1 - b + b * (doc_len / loader.bm25_stats['avgdl']))
                    score += loader.bm25_stats['idf'][token] * (numerator / denominator)
        
        if score > 0:
            bm25_scores[idx] = score
    
    emb_scores = {}
    if embedding is not None and loader.embeddings is not None:
        candidate_embeddings = loader.embeddings[list(candidate_indices)]
        candidate_similarities = cosine_similarity([embedding], candidate_embeddings)[0]
        for i, idx in enumerate(candidate_indices):
            emb_scores[idx] = float(candidate_similarities[i])
    
    rrf_scores = defaultdict(float)
    k = 60
    
    sorted_bm25 = sorted(bm25_scores.keys(), key=lambda x: bm25_scores[x], reverse=True)
    for rank, idx in enumerate(sorted_bm25, 1):
        rrf_scores[idx] += 1.0 / (k + rank)
    
    sorted_emb = sorted(emb_scores.keys(), key=lambda x: emb_scores[x], reverse=True)
    for rank, idx in enumerate(sorted_emb, 1):
        rrf_scores[idx] += 1.0 / (k + rank)
    
    sorted_indices = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]
    return [{'rank': rank, 'doc_id': loader.doc_ids[idx],
             'final_score': float(rrf_scores[idx]),
             'bm25_score': float(bm25_scores.get(idx, 0)),
             'embedding_score': float(emb_scores.get(idx, 0))}
            for rank, idx in enumerate(sorted_indices, 1) if rrf_scores[idx] > 0]

def search_serial_cascade(tokens: list, embedding: np.ndarray,
                          k1: float = 1.5, b: float = 0.75, 
                          candidate_size: int = 1000, top_k: int = 10) -> list:
    candidate_indices = get_candidate_docs_from_index(tokens)
    
    bm25_scores = {}
    for idx in candidate_indices:
        score = 0.0
        doc_len = loader.bm25_stats['doc_lengths'][idx]
        tf = loader.bm25_stats['doc_term_freqs'][idx]
        
        for token in tokens:
            if token in loader.bm25_stats['idf']:
                term_freq = tf.get(token, 0)
                if term_freq > 0:
                    numerator = term_freq * (k1 + 1)
                    denominator = term_freq + k1 * (1 - b + b * (doc_len / loader.bm25_stats['avgdl']))
                    score += loader.bm25_stats['idf'][token] * (numerator / denominator)
        
        if score > 0:
            bm25_scores[idx] = score
    
    sorted_candidates = sorted(bm25_scores.keys(), key=lambda x: bm25_scores[x], reverse=True)[:candidate_size]
    
    if embedding is None or loader.embeddings is None:
        return [{'rank': rank, 'doc_id': loader.doc_ids[idx], 'bm25_score': float(bm25_scores[idx])}
                for rank, idx in enumerate(sorted_candidates[:top_k], 1)]
    
    candidate_embeddings = loader.embeddings[sorted_candidates]
    similarities = cosine_similarity([embedding], candidate_embeddings)[0]
    sorted_by_emb = sorted(range(len(sorted_candidates)), key=lambda x: similarities[x], reverse=True)[:top_k]
    final_indices = [sorted_candidates[i] for i in sorted_by_emb]
    
    return [{'rank': rank, 'doc_id': loader.doc_ids[idx],
             'final_score': float(similarities[sorted_by_emb[rank-1]]),
             'bm25_score': float(bm25_scores[idx]),
             'embedding_score': float(similarities[sorted_by_emb[rank-1]])}
            for rank, idx in enumerate(final_indices, 1)]

# ==============================================================================
# ✅ ميزة Web Crawling
# ==============================================================================
class CrawlingService:
    SITES = {
        "bbc": {"url": "https://www.bbc.com/news", "name": "BBC News", "selectors": ["h3", "h2", ".gs-c-promo-heading__title"]},
        "aljazeera": {"url": "https://www.aljazeera.com", "name": "Al Jazeera", "selectors": ["h3", "h2", "article h3"]},
        "cnn": {"url": "https://www.cnn.com", "name": "CNN", "selectors": ["h3", "h2", ".cd__headline-text"]},
        "reuters": {"url": "https://www.reuters.com", "name": "Reuters", "selectors": ["h3", "h2", "[data-testid='Heading']"]},
        "guardian": {"url": "https://www.theguardian.com", "name": "The Guardian", "selectors": ["h3", "h2", "h1"]}
    }
    
    @staticmethod
    def crawl_site(site_key: str, max_items: int = 10) -> dict:
        if site_key not in CrawlingService.SITES:
            return {"status": "error", "message": f"Unknown site: {site_key}"}
        
        site = CrawlingService.SITES[site_key]
        url = site["url"]
        
        try:
            print(f"🕷️ Crawling {site['name']}...")
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
            response = http_requests.get(url, headers=headers, timeout=15)
            
            if response.status_code != 200:
                return {"status": "error", "message": f"HTTP {response.status_code}"}
            
            soup = BeautifulSoup(response.content, 'html.parser')
            items = []
            seen = set()
            
            for selector in site["selectors"]:
                elements = soup.select(selector)
                for elem in elements:
                    if len(items) >= max_items:
                        break
                    text = elem.get_text(strip=True)
                    if (len(text) > 20 and len(text) < 300 and text not in seen):
                        seen.add(text)
                        items.append({"title": text, "source": site["name"]})
                if len(items) >= max_items:
                    break
            
            print(f"   ✅ Extracted {len(items)} items")
            return {"status": "success", "site_name": site["name"], "url": url, "items_count": len(items), "items": items}
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    @staticmethod
    def crawl_all_sites(max_per_site: int = 5) -> dict:
        all_items = []
        results = {}
        for site_key in CrawlingService.SITES:
            result = CrawlingService.crawl_site(site_key, max_per_site)
            results[site_key] = result
            if result.get("status") == "success":
                all_items.extend(result["items"])
        return {"status": "success", "total_items": len(all_items), "sites_results": results, "all_items": all_items}
    
    @staticmethod
    def crawl_custom_url(url: str, max_items: int = 10) -> dict:
        try:
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
            response = http_requests.get(url, headers=headers, timeout=15)
            if response.status_code != 200:
                return {"status": "error", "message": f"HTTP {response.status_code}"}
            
            soup = BeautifulSoup(response.content, 'html.parser')
            items = []
            seen = set()
            for tag in ['h1', 'h2', 'h3', 'h4']:
                for elem in soup.find_all(tag):
                    if len(items) >= max_items:
                        break
                    text = elem.get_text(strip=True)
                    if (len(text) > 20 and len(text) < 300 and text not in seen):
                        seen.add(text)
                        items.append({"title": text})
            return {"status": "success", "url": url, "items_count": len(items), "items": items}
        except Exception as e:
            return {"status": "error", "message": str(e)}

# ==============================================================================
# Request/Response Models
# ==============================================================================
class SearchRequest(BaseModel):
    query: str
    representation_model: Optional[str] = "bm25"
    use_refinement: Optional[bool] = False
    use_vector_store: Optional[bool] = False
    top_k: Optional[int] = 10
    k1: Optional[float] = None
    b: Optional[float] = None
    fusion_method: Optional[str] = None
    candidate_size: Optional[int] = None

class SearchResponse(BaseModel):
    status: str
    query: str
    processed_query: str
    representation_model: str
    results_count: int
    results: list

class CrawlRequest(BaseModel):
    site: Optional[str] = None
    url: Optional[str] = None
    max_items: int = 10

# ==============================================================================
# Endpoints
# ==============================================================================
@app.get("/")
async def root():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "IR System"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "port": PORT,
        "services": {
            "bm25": loader.bm25_stats is not None,
            "embeddings": loader.embeddings is not None,
            "word2vec": loader.word2vec_model is not None,
            "tfidf": loader.tfidf_vectorizer is not None,
            "inverted_index": loader.inverted_index is not None,
            "faiss_vector_store": loader.faiss_index is not None
        }
    }

@app.get("/vector-store/stats")
async def vector_store_stats():
    if loader.faiss_index is None:
        return {"status": "not_loaded"}
    return {
        "status": "loaded",
        "total_vectors": loader.faiss_index.ntotal,
        "dimension": loader.faiss_index.d,
        "index_type": type(loader.faiss_index).__name__
    }

# Crawling Endpoints
@app.get("/crawl/sites")
async def get_supported_sites():
    return {
        "status": "success",
        "sites": [{"key": k, "name": v["name"], "url": v["url"]} for k, v in CrawlingService.SITES.items()]
    }

@app.post("/crawl")
async def crawl_website(request: CrawlRequest):
    print(f"\n🕷️ Crawling Request:")
    if request.url:
        result = CrawlingService.crawl_custom_url(request.url, request.max_items)
    elif request.site:
        result = CrawlingService.crawl_site(request.site, request.max_items)
    else:
        result = CrawlingService.crawl_all_sites(request.max_items)
    return result

@app.post("/crawl/all")
async def crawl_all_websites():
    result = CrawlingService.crawl_all_sites(max_per_site=5)
    return result

# Search Endpoint
@app.post("/search", response_model=SearchResponse)
async def search_documents(request: SearchRequest):
    try:
        print(f"\n🔍 Search Request:")
        print(f"   Query: {request.query}")
        print(f"   Model: {request.representation_model}")
        print(f"   Use Vector Store: {request.use_vector_store}")
        
        query_rep = process_query(request.query)
        tokens = query_rep['tokens']
        embedding = query_rep['embedding']
        
        k1 = request.k1 if request.k1 is not None else 1.5
        b = request.b if request.b is not None else 0.75
        top_k = request.top_k if request.top_k is not None else 10
        candidate_size = request.candidate_size if request.candidate_size is not None else 1000
        
        results = []
        
        if request.use_vector_store and request.representation_model in ['embedding', 'hybrid_parallel', 'hybrid_serial']:
            results = search_with_faiss(embedding, top_k)
            print(f"   ✅ Using Vector Store (FAISS)")
        elif request.representation_model == "bm25":
            results = search_bm25(tokens, k1, b, top_k)
            print(f"   ✅ BM25 (k1={k1}, b={b})")
        elif request.representation_model == "tfidf":
            results = search_tfidf(tokens, top_k)
            print(f"   ✅ TF-IDF")
        elif request.representation_model == "embedding":
            results = search_embedding(embedding, top_k)
            print(f"   ✅ Embedding")
        elif request.representation_model == "hybrid_parallel":
            results = search_parallel_rrf(tokens, embedding, k1, b, top_k)
            print(f"   ✅ Hybrid Parallel")
        elif request.representation_model == "hybrid_serial":
            results = search_serial_cascade(tokens, embedding, k1, b, candidate_size, top_k)
            print(f"   ✅ Hybrid Serial")
        
        print(f"   ✅ Found {len(results)} results")
        
        return SearchResponse(
            status="success",
            query=request.query,
            processed_query=" ".join(tokens),
            representation_model=request.representation_model,
            results_count=len(results),
            results=results
        )
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ==============================================================================
if __name__ == "__main__":
    if not os.path.exists(STATIC_DIR):
        os.makedirs(STATIC_DIR)
    
    print("\n" + "=" * 70)
    print("🚀 Starting IR System API Gateway...")
    print("=" * 70)
    print(f"📁 Base Directory: {BASE_DIR}")
    print(f"📦 Models Directory: {MODELS_DIR}")
    print(f"📁 Static Directory: {STATIC_DIR}")
    print(f"🌐 UI: http://127.0.0.1:{PORT}/")
    print(f"📡 API: http://127.0.0.1:{PORT}/search")
    print(f"🕷️ Crawling: http://127.0.0.1:{PORT}/crawl")
    print(f"📊 Vector Store: http://127.0.0.1:{PORT}/vector-store/stats")
    print(f"📚 Docs: http://127.0.0.1:{PORT}/docs")
    print("=" * 70)
    
    uvicorn.run(app, host="0.0.0.0", port=PORT, reload=False)