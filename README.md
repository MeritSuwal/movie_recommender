# MovieLens stacked recommender — dual inference modes

## What changed

This upgrade is based on the uploaded `recommend-v2 (6).ipynb` v6/v7 notebook.
It preserves the notebook's original four base signals and 11-feature LambdaRank
reranker for existing MovieLens users, and adds a second LambdaRank model trained
for anonymous watch-history profiles.

- Existing-user path: EASE+ItemKNN ensemble, fine-tuned content KNN, SASRec
  sequence scores, original LightGCN user embeddings, original `stacker.pkl`.
- New-user path: profile-vector EASE+ItemKNN, content KNN, SASRec over the
  supplied chronological sequence, mean of trained final LightGCN item vectors,
  and a separately trained `stacker_profile.pkl`.
- The profile stacker is trained on the notebook's `tune_users` and `X_val`,
  using the same candidate union, 11 features, LambdaRank objective, parameter
  grid and NDCG@10 selection pattern.

The new-user LightGCN representation is an inductive approximation: it averages
trained final item embeddings from the supplied history. It is not the learned
embedding of a new graph node. The profile stacker is trained using this exact
approximation, which is much more defensible than passing zero scores into the
original stacker.

## Apply and run

1. Back up your original notebook and results folder.
2. Open `recommend-v2_profile_stacking.ipynb` in the same Kaggle environment
   used for training. The notebook still expects the original MovieLens 25M
   `ratings.csv`, `movies.csv`, and `tags.csv` at the configured `DATA_DIR`.
3. Run the notebook from the top through the final Save section. This retrains
   the original models as before and additionally trains `profile_stacker`.
   It will take substantial GPU/CPU time; this is not a lightweight export-only
   patch because the profile ranker must be trained on validation profiles.
4. Copy the entire new output folder into this project as `results/`.
5. Put the full MovieLens `movies.csv` beside `app.py`.
6. Install and launch:

```bash
conda create -n movie-recommender python=3.11 -y
conda activate movie-recommender
pip install -r requirements.txt
streamlit run app.py
```

## Expected results folder

```text
results/
  ensemble_B_sparse.npz
  content_knn_ft.npz
  item_ids.npy
  user_ids.npy
  item_meta.csv
  model_config_v6.json
  sasrec_state_dict.pt
  lightgcn_state_dict.pt
  lightgcn_user_embeddings.npy
  lightgcn_item_embeddings.npy
  X_train.npz
  item_pop.npy
  train_sequences.npz
  stacker.pkl
  stacker_profile.pkl
```

`lightgcn_state_dict.pt` is retained for reproducibility; serving uses the
exported final propagated embeddings. The SASRec class in `app.py` mirrors the
notebook architecture and loads its state dict, including the persistent
content residual buffer.

## Important constraints

- The app recommends only among the notebook's trained `MAX_ITEMS=20_000`
  item subset. The full `movies.csv` is loaded for catalog display and search,
  but catalogue-only items cannot be scored by these trained matrices.
- New-user watch history is ordered. Add films in watch order because SASRec
  consumes the sequence.
- Existing MovieLens user mode requires a userId present in `user_ids.npy`.
- Existing-user LightGCN scores use the original propagated user embeddings.
- New-user LightGCN scores use the profile mean of item embeddings. This is an
  approximation, and its separately trained stacker is evaluated in the
  notebook as `NewUserProfileStacked`.
- The notebook's original stacker remains saved as `stacker.pkl`; the additional
  new-user stacker is saved as `stacker_profile.pkl`.
