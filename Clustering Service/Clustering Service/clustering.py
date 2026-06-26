import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

def run_clustering(documents, n_clusters=3):
    vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
    X = vectorizer.fit_transform(documents)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    
    print(f"\n=== نتائج التجميع إلى {n_clusters} مجموعات ===")
    for i in range(n_clusters):
        cluster_docs = [doc for idx, doc in enumerate(documents) if labels[idx] == i]
        print(f"\nالمجموعة {i+1} (عدد المستندات: {len(cluster_docs)}):")
        for doc in cluster_docs[:3]:  # عرض أول 3 مستندات فقط
            print(f"  - {doc[:100]}...")
    return labels

if __name__ == "__main__":
    sample_docs = [
        "Apple releases new iPhone with advanced AI features",
        "Manchester United wins the Premier League title",
        "NASA discovers water on Mars",
        "Tesla announces self-driving electric car update",
        "Climate change policies impact global economy",
        "Samsung unveils new Galaxy smartphone with 5G",
        "Liverpool beats Chelsea in FA Cup final",
        "Google launches new AI chatbot"
    ]
    run_clustering(sample_docs, n_clusters=3)