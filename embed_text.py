#@@ embed.texts
import json, os, sys
import numpy as np
from common import load_data, OUT, EMB
from fetch_plots import clean_title, year_of

def movie_texts(d):
    """One text per movie: title, year, genres, plus the plot if we fetched it."""
    path = OUT + "plots.json"
    plots = json.load(open(path)) if os.path.exists(path) else {}
    texts = []
    for _, row in d.m.iterrows():
        t = f"{clean_title(row.title)} ({year_of(row.title)}). "
        t += "Genres: " + ", ".join(row.genres.split("|")) + ". "
        t += plots.get(str(row.i), "")
        texts.append(t.strip())
    return texts

#@@ embed.sbert
def embed_sbert(texts):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")        # 384-dimensional vectors
    return model.encode(texts, batch_size=64, normalize_embeddings=True,
                        show_progress_bar=True)

#@@ embed.tfidf
def embed_tfidf(texts, dim=384):
    """No-download fallback: TF-IDF + SVD gives 384-d vectors from the same texts."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    Z = TruncatedSVD(n_components=dim, random_state=0).fit_transform(X)
    return Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(min=1e-9)

#@@ embed.main
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "sbert"   # "sbert" or "tfidf"
    d = load_data()
    texts = movie_texts(d)
    emb = embed_sbert(texts) if mode == "sbert" else embed_tfidf(texts)
    os.makedirs("out", exist_ok=True)
    np.save(EMB, emb.astype(np.float32))
    print("saved", EMB, emb.shape)
    print("example text:", texts[0])
