# Hybrid Movie Recommender (MovieLens 1M)

A two-tower recommender that scores a movie for a user from the user's learned vector and the movie's vector. A movie's vector is the sum of an ID part, a genre part and a text part (trained with BPR loss). The project compares it with popularity, item-kNN and plain matrix-factorization baselines, tests it on movies hidden from training (cold start), and includes a Streamlit demo.

![Demo: recommendations for five animated family movies](docs/demo_recommendations.png)

Side-by-side comparison with the baselines: [docs/demo_comparison.png](docs/demo_comparison.png).

## Requirements

- **Python** 3.10 or newer (developed and tested on 3.13). CPU only, no GPU needed. About 8 GB RAM and 3 GB disk.
- **Packages:**

  ```
  torch
  numpy
  pandas
  scikit-learn
  matplotlib
  streamlit
  ```

  Install with `pip install -r requirements.txt`.
  Tested versions: torch 2.15.0, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, matplotlib 3.11.2, streamlit 1.67.0.
- **Optional** (only for real plot summaries, see below): `pip install -r requirements-optional.txt` (`requests`, `sentence-transformers`).
- **Data (not included):** download the MovieLens 1M dataset from GroupLens (grouplens.org/datasets/movielens/1m/) and unzip it so that `ml-1m/ratings.dat` and `ml-1m/movies.dat` sit next to the `.py` files. Use is subject to the GroupLens terms.

## How to run

Run every command from the project folder (the one containing these files and `ml-1m/`).

```bash
python embed_text.py tfidf          # 1. text vectors -> out/text_emb.npy (seconds)
python run_experiments.py tune      # 2. pick settings on validation data  (~25 min)
python run_experiments.py warm      # 3. 5-seed comparison on the test set (~1 h)
python run_experiments.py cold      # 4. cold-start test on hidden movies  (~1-1.5 h)
python make_artifacts.py            # 5. train demo model, save files in artifacts/ (~15-50 min)
streamlit run app.py                # 6. open the demo in your browser
python make_figures.py              # 7. figures and results table in out/
```

Times are for a 2-core CPU. `python run_experiments.py all` runs steps 2-4 in one go. Stages 2-4 each save their results only when they finish.

**Practice run (about 7 minutes, results are not meaningful, just checks everything works):**

```bash
QUICK=1 python run_experiments.py all                 # Mac / Linux
$env:QUICK="1"; python run_experiments.py all; Remove-Item Env:QUICK   # Windows PowerShell
```

Practice results go to `out_quick/`, so they never overwrite real results. Do not use `QUICK` for `make_artifacts.py`.

**Optional upgrade (real plot text):** `pip install -r requirements-optional.txt`, set the environment variable `TMDB_API_KEY` to a free TMDB API key, then run `python fetch_plots.py` and `python embed_text.py sbert`, and repeat steps 2-7. This path was not run end to end during development; all reported numbers use the TF-IDF text vectors from step 1.

## Where the code is

| File | What it contains |
|---|---|
| `common.py` | **Core code.** Data loading and time-based split (`load_data`), evaluation (`evaluate`, `diversity`), baselines, the model (`TwoTower`) and the **training loop** (`train_model`). |
| `run_experiments.py` | **Training experiments:** `run_tune`, `run_warm` (5 seeds) and `run_cold` (hidden-movie test). |
| `embed_text.py`, `fetch_plots.py` | Build the movie text vectors; optional TMDB plot download. |
| `make_artifacts.py` | Trains the final model once, runs the new-user check (`check_foldin`) and exports the demo files to `artifacts/`. |
| `app.py` | **Demo / inference.** Streamlit app: pick 3-10 movies, get 10 recommendations with explanations (`user_vector`, `recommend`), compare against the baselines. |
| `make_figures.py` | Report figures and results table. |

`results/` holds a copy of the reference run's results and figures, and `docs/` holds demo screenshots. **Outputs** of your own runs are written to `out/`: `text_emb.npy`, `tune.json`, `warm.json`, `cold.json`, `foldin_check.json`, `fig_warm.png`, `fig_cold.png`, `results_table.md`. The demo files are in `artifacts/`: `items.csv`, `item_emb.npy`, `knn_sim.npy`.

## Results from the reference run (TF-IDF text, test set, mean over 5 seeds)

| Model | HR@10 | NDCG@10 |
|---|---|---|
| Popularity | 0.037 | 0.018 |
| Item-kNN | 0.067 | 0.035 |
| MF-BPR | 0.078 | 0.038 |
| Hybrid (ID+genre) | 0.077 | 0.038 |
| Final (ID+genre+text) | 0.074 | 0.036 |

On 370 movies hidden from training, the genre-only model reaches HR@10 of about 0.145 and genre+text about 0.18, against about 0.03 for random scores. See `results/warm.json` and `results/cold.json` for all values.

Your numbers will be close but not identical, because of randomness and library versions.

Note: the lines starting with `#@@` in the code are section markers used to generate documentation; they are comments and harmless.
