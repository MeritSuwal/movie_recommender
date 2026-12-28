# MovieLens Hybrid Movie Recommender

A Streamlit web application powered by a **hybrid multi-stage recommender** trained on MovieLens 25M. It combines four complementary base retrieval signals with an 11-feature **LightGBM LambdaRank** reranker and supports both **existing MovieLens users** and **anonymous new users** with an ordered watch history.

![Model Comparison](results/model_comparison_v6.png)

## Highlights

- **4 base recommendation signals:**
  - **EASE + ItemKNN** collaborative filtering ensemble (`results/ensemble_B_sparse.npz`)
  - **Content KNN** similarity using `sentence-transformers/all-MiniLM-L6-v2` embeddings (`results/content_knn_ft.npz`)
  - **SASRec** Transformer sequential recommender with content residual fusion (`results/sasrec_state_dict.pt`)
  - **LightGCN** graph collaborative filtering embeddings (`results/lightgcn_user_embeddings.npy`, `results/lightgcn_item_embeddings.npy`)
- **Dual-mode LambdaRank stacking:**
  - **Existing MovieLens user** (`stacker.pkl`): scores any `userId` in `results/user_ids.npy` using the original propagated LightGCN user embeddings and all base signals.
  - **New user** (`stacker_profile.pkl`): accepts an ordered watch history, runs SASRec over the chronological sequence, averages trained final LightGCN item embeddings as an inductive user approximation, and reranks with a separately trained profile stacker.
- **TMDB poster integration:** Fetches and caches movie posters locally in `poster_cache.json` (gracefully falls back to placeholders if no API key is configured).
- **Crash-free Windows/Streamlit inference:** Includes `lgbm_numpy.py`, a pure-NumPy LightGBM tree evaluator that avoids OpenMP access-violation crashes when PyTorch and LightGBM share a process.

## Evaluation Results

From `results/results_summary_v6.csv`:

| Model | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | Precision@10 | HitRate@10 | Coverage | Novelty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stacked** | **0.0824** | **0.1422** | **0.0673** | **0.0927** | **0.0412** | **0.3151** | 0.3008 | 9.93 |
| AdaptiveHybrid | 0.0694 | 0.1147 | 0.0583 | 0.0776 | 0.0347 | 0.2639 | 0.0914 | 8.91 |
| Hybrid | 0.0693 | 0.1149 | 0.0579 | 0.0773 | 0.0346 | 0.2624 | 0.0902 | 8.89 |
| EASE | 0.0686 | 0.1155 | 0.0574 | 0.0773 | 0.0343 | 0.2722 | 0.1251 | 9.37 |
| Ensemble | 0.0685 | 0.1150 | 0.0570 | 0.0768 | 0.0343 | 0.2605 | 0.0878 | 8.88 |
| ItemKNN | 0.0591 | 0.1033 | 0.0489 | 0.0678 | 0.0295 | 0.2257 | 0.0557 | 8.75 |
| LightGCN | 0.0527 | 0.0917 | 0.0427 | 0.0593 | 0.0263 | 0.2020 | 0.0270 | 8.27 |
| PureSVD | 0.0494 | 0.0834 | 0.0406 | 0.0551 | 0.0247 | 0.2061 | 0.1063 | 10.66 |
| Popularity | 0.0436 | 0.0753 | 0.0364 | 0.0498 | 0.0218 | 0.1727 | 0.0082 | 7.99 |
| SASRec | 0.0265 | 0.0470 | 0.0215 | 0.0302 | 0.0132 | 0.1056 | 0.4609 | 11.06 |
| Content | 0.0155 | 0.0277 | 0.0124 | 0.0176 | 0.0078 | 0.0728 | 0.1957 | 12.88 |

## Quickstart

### 1. Install dependencies

```bash
conda create -n movie-recommender python=3.11 -y
conda activate movie-recommender
pip install -r requirements.txt
```

### 2. Configure TMDB API key (optional, for movie posters)

`app.py` looks for the TMDB API key (v3 key or v4 read-access token) in this order:

1. Sidebar password input
2. `TMDB_API_KEY` environment variable
3. Streamlit secrets (`.streamlit/secrets.toml`)

To configure it locally, create `.streamlit/secrets.toml` (already listed in `.gitignore`):

```toml
TMDB_API_KEY = "your_tmdb_api_key_or_read_token"
```

When deploying on **Streamlit Community Cloud**, add the same entry under **Settings → Secrets**.

### 3. Run the app

```bash
streamlit run app.py
```

## Project Structure

```text
.
├── app.py                              # Streamlit UI and dual-mode inference pipeline
├── lgbm_numpy.py                       # Pure-NumPy LightGBM tree inference helper
├── recommend-v2_profile_stacking.ipynb # Training notebook (Kaggle / GPU)
├── requirements.txt                    # Python dependencies
├── movies.csv                          # MovieLens full movie catalog (display & search)
├── links.csv                           # MovieLens → IMDb / TMDB ID mapping
├── poster_cache.json                   # Local cache of fetched TMDB poster URLs
├── .streamlit/secrets.toml             # Local TMDB secret (gitignored)
└── results/
    ├── ensemble_B_sparse.npz           # Sparse EASE + ItemKNN ensemble matrix
    ├── content_knn_ft.npz              # Sparse content KNN similarity matrix
    ├── sasrec_state_dict.pt            # SASRec PyTorch checkpoint
    ├── lightgcn_state_dict.pt          # LightGCN checkpoint (reproducibility)
    ├── lightgcn_user_embeddings.npy    # Propagated LightGCN user embeddings
    ├── lightgcn_item_embeddings.npy    # Propagated LightGCN item embeddings
    ├── stacker.pkl                     # LambdaRank stacker for existing users
    ├── stacker_profile.pkl             # LambdaRank profile stacker for new users
    ├── X_train.npz                     # Sparse training interaction matrix
    ├── train_sequences.npz             # Chronological training sequences for SASRec
    ├── item_ids.npy                    # Trained item ID mapping
    ├── user_ids.npy                    # Trained user ID mapping
    ├── item_pop.npy                    # Item popularity scores
    ├── item_meta.csv                   # Metadata for trained items
    ├── model_config_v6.json            # Model and ensemble hyperparameters
    ├── results_summary_v6.csv          # Evaluation metrics table
    ├── model_comparison_v6.png         # Comparison plot
    └── __huggingface_repos__.json      # SentenceTransformer model provenance
```

## Retraining

To retrain all base models and both LambdaRank stackers from scratch:

1. Open `recommend-v2_profile_stacking.ipynb` in a GPU environment (e.g., Kaggle) with the MovieLens 25M files (`ratings.csv`, `movies.csv`, `tags.csv`) available at `DATA_DIR`.
2. Run all cells through the final Save section.
3. Replace `results/` with the exported folder.
4. Keep `movies.csv` and `links.csv` beside `app.py`.

## Notes & Constraints

- **Trained subset only:** While `movies.csv` holds the full catalog for browsing, recommendations are scored only over the trained item subset exported in `results/item_ids.npy` (`MAX_ITEMS=20_000` in the notebook).
- **Order matters in New-user mode:** Add films in watch order because SASRec models the sequence chronologically.
- **Inductive LightGCN approximation:** New-user LightGCN scores average the trained final item embeddings from the supplied history rather than learning a new graph node. `stacker_profile.pkl` is trained using this exact approximation.
- **Large artifacts:** Some files in `results/` (e.g., `lightgcn_state_dict.pt`, `lightgcn_user_embeddings.npy`) are large binaries; use Git LFS if hosting on GitHub with strict file-size limits.
