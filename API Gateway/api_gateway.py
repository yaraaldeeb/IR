from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
import uvicorn
import os
import pickle
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict

# ==============================================================================
BASE_DIR = r"D:\IR_PROJECT_2026"
MODELS_DIR = os.path.join(BASE_DIR, "Models")
STATIC_DIR = os.path.join(BASE_DIR, "static")
PORT = 8002
# ==============================================================================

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
        self.inverted_index = None  # ✅ الـ Index
        self.doc_ids = None
        self.doc_id_to_idx = {}  # ✅ mapping من doc_id إلى index
        self.load_all_models()
    
    def load_all_models(self):
        print("📥 Loading models...")
        
        # BM25 stats
        bm25_path = os.path.join(self.models_dir, "bm25_rep_stats.pkl")
        if os.path.exists(bm25_path):
            with open(bm25_path, 'rb') as f:
                self.bm25_stats = pickle.load(f)
                self.doc_ids = self.bm25_stats['doc_ids']
                # بناء mapping من doc_id إلى index
                for idx, doc_id in enumerate(self.doc_ids):
                    self.doc_id_to_idx[doc_id] = idx
            print(f"   ✅ BM25 loaded ({self.bm25_stats['num_docs']:,} docs)")
        
        # Embeddings
        emb_path = os.path.join(self.models_dir, "document_embeddings_w2v.npy")
        if os.path.exists(emb_path):
            self.embeddings = np.load(emb_path)
            print(f"   ✅ Embeddings loaded ({self.embeddings.shape})")
        
        # Word2Vec
        w2v_path = os.path.join(self.models_dir, "word2vec_model.model")
        if os.path.exists(w2v_path):
            try:
                from gensim.models import Word2Vec
                self.word2vec_model = Word2Vec.load(w2v_path)
                print(f"   ✅ Word2Vec loaded")
            except Exception as e:
                print(f"   ⚠️ Word2Vec error: {e}")
        
        # TF-IDF Vectorizer
        tfidf_path = os.path.join(self.models_dir, "tfidf_vectorizer.pkl")
        if os.path.exists(tfidf_path):
            with open(tfidf_path, 'rb') as f:
                self.tfidf_vectorizer = pickle.load(f)
            print(f"   ✅ TF-IDF Vectorizer loaded")
        
        # ✅ Inverted Index - الأهم!
        index_path = os.path.join(self.models_dir, "inverted_index.pkl")
        if os.path.exists(index_path):
            with open(index_path, 'rb') as f:
                self.inverted_index = pickle.load(f)
            print(f"   ✅ Inverted Index loaded ({len(self.inverted_index)} terms)")
        else:
            print(f"   ⚠️ Inverted Index not found - will use brute force")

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
# ✅ خوارزميات البحث باستخدام الـ Index
# ==============================================================================
def get_candidate_docs_from_index(tokens: list) -> set:
    """
    استخدام الـ Inverted Index لإيجاد الوثائق المرشحة
    بدلاً من المرور على جميع الوثائق
    """
    if loader.inverted_index is None:
        # Fallback: إذا لم يوجد Index، نرجع جميع الوثائق
        return set(range(loader.bm25_stats['num_docs']))
    
    candidate_docs = set()
    for token in tokens:
        if token in loader.inverted_index:
            # الـ Index يحتوي على doc_ids أو indices
            docs_for_token = loader.inverted_index[token]
            if isinstance(docs_for_token, list):
                for doc_id in docs_for_token:
                    if doc_id in loader.doc_id_to_idx:
                        candidate_docs.add(loader.doc_id_to_idx[doc_id])
            else:
                # إذا كان index مباشرة
                candidate_docs.add(docs_for_token)
    
    return candidate_docs if candidate_docs else set(range(loader.bm25_stats['num_docs']))

def search_bm25_with_index(tokens: list, k1: float = 1.5, b: float = 0.75, top_k: int = 10) -> list:
    """BM25 باستخدام الـ Index"""
    if not loader.bm25_stats:
        return []
    
    # ✅ الحصول على الوثائق المرشحة من الـ Index
    candidate_indices = get_candidate_docs_from_index(tokens)
    
    # حساب الدرجات للوثائق المرشحة فقط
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
    
    # ترتيب النتائج
    sorted_indices = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]
    
    return [{'rank': rank, 'doc_id': loader.doc_ids[idx], 'bm25_score': float(scores[idx])}
            for rank, idx in enumerate(sorted_indices, 1)]

def search_bm25_brute(tokens: list, k1: float = 1.5, b: float = 0.75, top_k: int = 10) -> list:
    """BM25 brute force (fallback)"""
    if not loader.bm25_stats:
        return []
    
    scores = np.zeros(loader.bm25_stats['num_docs'])
    for i in range(loader.bm25_stats['num_docs']):
        score = 0.0
        doc_len = loader.bm25_stats['doc_lengths'][i]
        tf = loader.bm25_stats['doc_term_freqs'][i]
        
        for token in tokens:
            if token in loader.bm25_stats['idf']:
                term_freq = tf.get(token, 0)
                numerator = term_freq * (k1 + 1)
                denominator = term_freq + k1 * (1 - b + b * (doc_len / loader.bm25_stats['avgdl']))
                score += loader.bm25_stats['idf'][token] * (numerator / denominator)
        
        scores[i] = score
    
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [{'rank': rank, 'doc_id': loader.doc_ids[idx], 'bm25_score': float(scores[idx])}
            for rank, idx in enumerate(top_indices, 1) if scores[idx] > 0]

def search_bm25(tokens: list, k1: float = 1.5, b: float = 0.75, top_k: int = 10) -> list:
    """BM25 - يستخدم الـ Index إذا متوفر"""
    if loader.inverted_index is not None:
        return search_bm25_with_index(tokens, k1, b, top_k)
    else:
        return search_bm25_brute(tokens, k1, b, top_k)

def search_tfidf(tokens: list, top_k: int = 10) -> list:
    """TF-IDF باستخدام الـ Index"""
    if not loader.bm25_stats:
        return []
    
    # ✅ استخدام الـ Index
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
    
    # تطبيع
    if scores:
        max_score = max(scores.values())
        if max_score > 0:
            scores = {idx: score / max_score for idx, score in scores.items()}
    
    sorted_indices = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]
    
    return [{'rank': rank, 'doc_id': loader.doc_ids[idx], 'tfidf_score': float(scores[idx])}
            for rank, idx in enumerate(sorted_indices, 1)]

def search_embedding(embedding: np.ndarray, top_k: int = 10) -> list:
    """Embedding - يستخدم الـ Index لتحديد المرشحين أولاً"""
    if loader.embeddings is None or embedding is None:
        return []
    
    # ✅ استخدام الـ Index لتقليل عدد الوثائق
    if loader.inverted_index is not None:
        # نحتاج tokens للـ Index، لكن هنا لدينا embedding فقط
        # نستخدم جميع الوثائق (أو يمكن تحسين هذا لاحقاً)
        pass
    
    similarities = cosine_similarity([embedding], loader.embeddings)[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    return [{'rank': rank, 'doc_id': loader.doc_ids[idx], 'embedding_score': float(similarities[idx])}
            for rank, idx in enumerate(top_indices, 1)]

def search_parallel_rrf(tokens: list, embedding: np.ndarray, 
                        k1: float = 1.5, b: float = 0.75, top_k: int = 10) -> list:
    """Hybrid Parallel مع RRF - يستخدم الـ Index"""
    # ✅ الحصول على المرشحين من الـ Index
    candidate_indices = get_candidate_docs_from_index(tokens)
    
    # BM25 scores للمرشحين فقط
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
    
    # Embedding scores للمرشحين
    emb_scores = {}
    if embedding is not None and loader.embeddings is not None:
        candidate_embeddings = loader.embeddings[list(candidate_indices)]
        candidate_similarities = cosine_similarity([embedding], candidate_embeddings)[0]
        for i, idx in enumerate(candidate_indices):
            emb_scores[idx] = float(candidate_similarities[i])
    
    # RRF Fusion
    rrf_scores = defaultdict(float)
    k = 60
    
    # RRF من BM25
    sorted_bm25 = sorted(bm25_scores.keys(), key=lambda x: bm25_scores[x], reverse=True)
    for rank, idx in enumerate(sorted_bm25, 1):
        rrf_scores[idx] += 1.0 / (k + rank)
    
    # RRF من Embedding
    sorted_emb = sorted(emb_scores.keys(), key=lambda x: emb_scores[x], reverse=True)
    for rank, idx in enumerate(sorted_emb, 1):
        rrf_scores[idx] += 1.0 / (k + rank)
    
    # ترتيب نهائي
    sorted_indices = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]
    
    return [{'rank': rank, 'doc_id': loader.doc_ids[idx],
             'final_score': float(rrf_scores[idx]),
             'bm25_score': float(bm25_scores.get(idx, 0)),
             'embedding_score': float(emb_scores.get(idx, 0))}
            for rank, idx in enumerate(sorted_indices, 1) if rrf_scores[idx] > 0]

def search_serial_cascade(tokens: list, embedding: np.ndarray,
                          k1: float = 1.5, b: float = 0.75, 
                          candidate_size: int = 1000, top_k: int = 10) -> list:
    """Hybrid Serial - المرحلة 1: BM25 مع Index، المرحلة 2: Embedding"""
    # ✅ المرحلة 1: BM25 مع الـ Index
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
    
    # اختيار أفضل candidate_size مرشح
    sorted_candidates = sorted(bm25_scores.keys(), key=lambda x: bm25_scores[x], reverse=True)[:candidate_size]
    
    # ✅ المرحلة 2: Embedding لإعادة الترتيب
    if embedding is None or loader.embeddings is None:
        return [{'rank': rank, 'doc_id': loader.doc_ids[idx], 'bm25_score': float(bm25_scores[idx])}
                for rank, idx in enumerate(sorted_candidates[:top_k], 1)]
    
    candidate_embeddings = loader.embeddings[sorted_candidates]
    similarities = cosine_similarity([embedding], candidate_embeddings)[0]
    
    # ترتيب حسب Embedding
    sorted_by_emb = sorted(range(len(sorted_candidates)), key=lambda x: similarities[x], reverse=True)[:top_k]
    final_indices = [sorted_candidates[i] for i in sorted_by_emb]
    
    return [{'rank': rank, 'doc_id': loader.doc_ids[idx],
             'final_score': float(similarities[sorted_by_emb[rank-1]]),
             'bm25_score': float(bm25_scores[idx]),
             'embedding_score': float(similarities[sorted_by_emb[rank-1]])}
            for rank, idx in enumerate(final_indices, 1)]

# ==============================================================================
# Request/Response Models
# ==============================================================================
class SearchRequest(BaseModel):
    query: str
    representation_model: Optional[str] = "bm25"
    use_refinement: Optional[bool] = False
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

# ==============================================================================
# Endpoints
# ==============================================================================
@app.get("/")
async def root():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "IR System - Put index.html in static folder"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "port": PORT,
        "models_dir": MODELS_DIR,
        "services": {
            "bm25": loader.bm25_stats is not None,
            "embeddings": loader.embeddings is not None,
            "word2vec": loader.word2vec_model is not None,
            "tfidf": loader.tfidf_vectorizer is not None,
            "inverted_index": loader.inverted_index is not None  # ✅
        }
    }

@app.post("/search", response_model=SearchResponse)
async def search_documents(request: SearchRequest):
    try:
        print(f"\n🔍 Search Request:")
        print(f"   Query: {request.query}")
        print(f"   Model: {request.representation_model}")
        
        query_rep = process_query(request.query)
        tokens = query_rep['tokens']
        embedding = query_rep['embedding']
        
        print(f"   Tokens: {tokens}")
        print(f"   Using Index: {loader.inverted_index is not None}")
        
        k1 = request.k1 if request.k1 is not None else 1.5
        b = request.b if request.b is not None else 0.75
        top_k = request.top_k if request.top_k is not None else 10
        candidate_size = request.candidate_size if request.candidate_size is not None else 1000
        
        results = []
        
        if request.representation_model == "bm25":
            results = search_bm25(tokens, k1, b, top_k)
            print(f"   ✅ BM25 with Index (k1={k1}, b={b})")
            
        elif request.representation_model == "tfidf":
            results = search_tfidf(tokens, top_k)
            print(f"   ✅ TF-IDF with Index")
            
        elif request.representation_model == "embedding":
            results = search_embedding(embedding, top_k)
            print(f"   ✅ Embedding")
            
        elif request.representation_model == "hybrid_parallel":
            results = search_parallel_rrf(tokens, embedding, k1, b, top_k)
            print(f"   ✅ Hybrid Parallel with Index")
            
        elif request.representation_model == "hybrid_serial":
            results = search_serial_cascade(tokens, embedding, k1, b, candidate_size, top_k)
            print(f"   ✅ Hybrid Serial with Index")
        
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
# تشغيل الـ Server
# ==============================================================================
if __name__ == "__main__":
    if not os.path.exists(STATIC_DIR):
        os.makedirs(STATIC_DIR)
        print(f"📁 Created static directory: {STATIC_DIR}")
    
    print("\n" + "=" * 70)
    print(" Starting IR System API Gateway...")
    print("=" * 70)
    print(f" Base Directory: {BASE_DIR}")
    print(f"📦 Models Directory: {MODELS_DIR}")
    print(f"📁 Static Directory: {STATIC_DIR}")
    print(f"🌐 UI: http://127.0.0.1:{PORT}/")
    print(f" API: http://127.0.0.1:{PORT}/search")
    print(f"📚 Docs: http://127.0.0.1:{PORT}/docs")
    print("=" * 70)
    
    uvicorn.run(app, host="0.0.0.0", port=PORT, reload=False)