#@@ app.load
import numpy as np, pandas as pd, streamlit as st, torch

st.set_page_config(page_title="Movie Recommender", layout="wide")

@st.cache_resource
def load():
    items = pd.read_csv("artifacts/items.csv")
    emb = torch.tensor(np.load("artifacts/item_emb.npy"))
    S = torch.tensor(np.load("artifacts/knn_sim.npy").astype(np.float32))
    return items, emb, S

items, emb, S = load()
genres = [set(g.split("|")) for g in items.genres]
pop = torch.tensor(items["pop"].values, dtype=torch.float32)

def user_vector(liked):                       # new user = average of the picked movies
    return emb[liked].mean(0)

#@@ app.recommend
def recommend(method, liked, k=10):
    if method == "Final model":
        s = emb @ user_vector(liked)
    elif method == "Item-kNN baseline":
        s = S[liked].sum(0)
    else:
        s = pop.clone()
    s = s.clone(); s[liked] = -1e9            # never recommend what they picked
    rows = []
    for j in s.topk(k).indices.tolist():
        if method == "Popularity baseline":
            why = f"Rated by {int(pop[j])} users overall"
        else:
            sim = (S[j, liked] if method == "Item-kNN baseline" else
                   torch.nn.functional.cosine_similarity(emb[j][None], emb[liked]))
            near = liked[int(sim.argmax())]
            shared = sorted(genres[j] & genres[near])
            why = (f"Because you liked {items.title[near]}"
                   + (f" (shared genres: {', '.join(shared)})" if shared else ""))
        rows.append((items.title[j], items.genres[j].replace("|", ", "), why))
    return rows

def show(method, liked):
    st.subheader(method)
    for rank, (title, g, why) in enumerate(recommend(method, liked), 1):
        st.markdown(f"**{rank}. {title}**  \n{g}  \n*{why}*")

#@@ app.ui
st.title("Movie Recommender Demo")
st.caption("Hybrid two-tower model (ID + genre + text) trained on MovieLens-1M.")
picked = st.multiselect("Pick 5 movies you like (3 to 10 works)", items.title.tolist(),
                        max_selections=10)
compare = st.checkbox("Compare all three recommenders side by side")
METHODS = ["Final model", "Item-kNN baseline", "Popularity baseline"]
method = st.radio("Recommender", METHODS, horizontal=True, disabled=compare)

if len(picked) < 3:
    st.info("Choose at least 3 movies to get recommendations.")
else:
    liked = items.index[items.title.isin(picked)].tolist()
    if compare:
        for col, m in zip(st.columns(3), METHODS):
            with col:
                show(m, liked)
    else:
        show(method, liked)
