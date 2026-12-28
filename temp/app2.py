from __future__ import annotations

from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

st.set_page_config(page_title="MovieLens Hybrid Recommender", page_icon="🎬", layout="wide")
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MOVIES_CSV = BASE_DIR / "movies.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SASRec(nn.Module):
    """Architecture copied from recommend-v2 v7; weights loaded from checkpoint."""
    def __init__(self, n_items, max_len, dim, n_blocks, n_heads, dropout, prenorm=True):
        super().__init__()
        self.item_id_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.register_buffer("content_fixed", torch.zeros(n_items + 1, dim, dtype=torch.float32))
        self.content_gate = nn.Parameter(torch.tensor(0.0))
        self.pos_emb = nn.Embedding(max_len, dim)
        self.emb_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=n_heads, dim_feedforward=dim * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=prenorm,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_blocks)
        self.ln = nn.LayerNorm(dim)
        self.max_len = max_len
        self.n_items = n_items

    def item_table(self):
        return self.item_id_emb.weight + torch.sigmoid(self.content_gate) * self.content_fixed

    def forward(self, seq):
        b, length = seq.shape
        pos = torch.arange(length, device=seq.device).unsqueeze(0).expand(b, length)
        x = F.embedding(seq, self.item_table(), padding_idx=0) + self.pos_emb(pos)
        x = self.emb_dropout(x)
        pad_mask = seq == 0
        causal_mask = torch.triu(torch.ones(length, length, device=seq.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(x, mask=causal_mask, src_key_padding_mask=pad_mask)
        return self.ln(h)

    def all_item_logits(self, h):
        return h @ self.item_table()[1:].T


def _load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner="Loading MovieLens model artifacts...")
def load_artifacts():
    required = [
        "ensemble_B_sparse.npz", "content_knn_ft.npz", "item_ids.npy", "user_ids.npy",
        "item_meta.csv", "model_config_v6.json", "X_train.npz", "item_pop.npy",
        "train_sequences.npz", "lightgcn_user_embeddings.npy", "lightgcn_item_embeddings.npy",
        "stacker.pkl", "sasrec_state_dict.pt",
    ]
    missing = [name for name in required if not (RESULTS_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing upgraded inference artifacts: " + ", ".join(missing) +
            ". Run the patched notebook through its final Save section first."
        )

    B = sp.load_npz(RESULTS_DIR / "ensemble_B_sparse.npz").tocsr().astype(np.float32)
    S = sp.load_npz(RESULTS_DIR / "content_knn_ft.npz").tocsr().astype(np.float32)
    item_ids = np.load(RESULTS_DIR / "item_ids.npy").astype(np.int64)
    user_ids = np.load(RESULTS_DIR / "user_ids.npy").astype(np.int64)
    X_train = sp.load_npz(RESULTS_DIR / "X_train.npz").tocsr().astype(np.float32)
    item_pop = np.load(RESULTS_DIR / "item_pop.npy").astype(np.float32)
    seq_data = np.load(RESULTS_DIR / "train_sequences.npz")
    seq_values = seq_data["values"].astype(np.int32)
    seq_offsets = seq_data["offsets"].astype(np.int64)
    sequences = [seq_values[seq_offsets[i]:seq_offsets[i + 1]].astype(int).tolist()
                 for i in range(len(seq_offsets) - 1)]
    user_emb = np.load(RESULTS_DIR / "lightgcn_user_embeddings.npy").astype(np.float32)
    item_emb = np.load(RESULTS_DIR / "lightgcn_item_embeddings.npy").astype(np.float32)
    meta = pd.read_csv(RESULTS_DIR / "item_meta.csv")
    meta["movieId"] = meta["movieId"].astype(np.int64)
    meta = meta.set_index("movieId").reindex(item_ids).reset_index()
    if meta["title"].isna().any():
        raise ValueError("item_meta.csv is not aligned with item_ids.npy")
    with open(RESULTS_DIR / "model_config_v6.json", encoding="utf-8") as f:
        config = json.load(f)
    # Reuse the working existing-user LambdaRank stacker for both modes.
    # This avoids depending on the separately saved stacker_profile.pkl.
    stacker_existing = _load_pickle(RESULTS_DIR / "stacker.pkl")
    if not isinstance(stacker_existing, dict) or "model" not in stacker_existing or "mode" not in stacker_existing:
        raise ValueError("stacker.pkl must be a dictionary containing 'model' and 'mode'.")
    if stacker_existing["mode"] == "ranker":
        expected_features = getattr(stacker_existing["model"], "n_features_in_", None)
        if expected_features is not None and int(expected_features) != 11:
            raise ValueError(
                f"stacker.pkl expects {expected_features} features; this app generates 11. "
                "Use the matching stacker artifact."
            )

    sc = config["sasrec_config"]
    sasrec = SASRec(
        n_items=len(item_ids), max_len=int(sc["max_len"]), dim=int(sc["dim"]),
        n_blocks=int(sc["n_blocks"]), n_heads=int(sc["n_heads"]),
        dropout=float(sc["dropout"]), prenorm=bool(sc.get("prenorm", True)),
    ).to(DEVICE)
    try:
        state = torch.load(RESULTS_DIR / "sasrec_state_dict.pt", map_location=DEVICE, weights_only=True)
    except TypeError:
        state = torch.load(RESULTS_DIR / "sasrec_state_dict.pt", map_location=DEVICE)
    sasrec.load_state_dict(state, strict=True)
    sasrec.eval()

    n_items = len(item_ids)
    if not (B.shape == S.shape == (n_items, n_items)):
        raise ValueError(f"Item matrix shape mismatch: B={B.shape}, S={S.shape}, n_items={n_items}")
    if X_train.shape != (len(user_ids), n_items):
        raise ValueError(f"X_train shape {X_train.shape} does not match user/item mappings")
    if len(sequences) != len(user_ids) or user_emb.shape[0] != len(user_ids) or item_emb.shape[0] != n_items:
        raise ValueError("User/item embedding or sequence dimensions do not match mappings")

    return {
        "B": B, "S": S, "item_ids": item_ids, "user_ids": user_ids,
        "X_train": X_train, "item_pop": item_pop, "sequences": sequences,
        "user_emb": user_emb, "item_emb": item_emb, "meta": meta, "config": config,
        "stacker_existing": stacker_existing,
        "sasrec": sasrec,
    }


@st.cache_data(show_spinner=False)
def load_catalog(path: str):
    df = pd.read_csv(path)
    required = {"movieId", "title", "genres"}
    if not required.issubset(df.columns):
        raise ValueError("movies.csv must contain movieId, title, genres")
    df = df[["movieId", "title", "genres"]].copy()
    df["movieId"] = pd.to_numeric(df["movieId"], errors="coerce")
    df = df.dropna(subset=["movieId"])
    df["movieId"] = df["movieId"].astype(np.int64)
    df["genres"] = df["genres"].fillna("(no genres listed)")
    return df.drop_duplicates("movieId").sort_values("title").reset_index(drop=True)


def sasrec_scores(sasrec, history_indices, max_len):
    seq = [int(i) + 1 for i in history_indices][-max_len:]
    if not seq:
        raise ValueError("At least one in-model movie is required for SASRec")
    inp = [0] * (max_len - len(seq)) + seq
    x = torch.tensor([inp], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        h = sasrec(x)
        logits = sasrec.all_item_logits(h[:, -1, :])
    return logits[0].detach().cpu().numpy().astype(np.float32)


def _topk(scores, k, seen):
    scores = np.asarray(scores, dtype=np.float32).copy()
    if len(seen):
        scores[np.asarray(seen, dtype=np.int64)] = -np.inf
    kk = min(int(k), max(1, len(scores) - len(seen)))
    idx = np.argpartition(-scores, kk - 1)[:kk]
    idx = idx[np.argsort(-scores[idx])]
    return idx, scores


def _rank_features(idx_sorted, candidates, k):
    ranks = np.full(len(candidates), k + 1, dtype=np.float32)
    lookup = {int(item): rank + 1 for rank, item in enumerate(idx_sorted)}
    for j, item in enumerate(candidates):
        if int(item) in lookup:
            ranks[j] = lookup[int(item)]
    return ranks


def _stack_features(scores_by_model, candidate_lists, candidates, item_pop, hist_len, k, k_content):
    idx_ens, idx_sas, idx_lgc, idx_ct = candidate_lists
    sc_ens, sc_sas, sc_lgc, sc_ct = scores_by_model
    r_ens = _rank_features(idx_ens, candidates, k)
    r_sas = _rank_features(idx_sas, candidates, k)
    r_lgc = _rank_features(idx_lgc, candidates, k)
    r_ct = _rank_features(idx_ct, candidates, k_content)
    agree = ((r_ens <= k).astype(np.float32) + (r_sas <= k).astype(np.float32) +
             (r_lgc <= k).astype(np.float32) + (r_ct <= k_content).astype(np.float32))
    return np.stack([
        sc_ens[candidates], sc_sas[candidates], sc_lgc[candidates], sc_ct[candidates],
        r_ens, r_sas, r_lgc, r_ct, agree,
        np.log1p(item_pop[candidates]),
        np.full(len(candidates), np.log1p(hist_len), dtype=np.float32),
    ], axis=1).astype(np.float32)


def recommend_profile(history_ids, artifacts, k_out=10, mode="new"):
    print("CHECKPOINT 1: recommend_profile entered", flush=True)

    item_to_idx = {
        int(mid): i for i, mid in enumerate(artifacts["item_ids"])
    }

    history_indices = [
        item_to_idx[int(mid)]
        for mid in history_ids
        if int(mid) in item_to_idx
    ]

    history_indices = list(dict.fromkeys(history_indices))

    if not history_indices:
        raise ValueError(
            "The watch history contains no movies from the trained 20,000-item model."
        )

    profile = sp.csr_matrix(
        (
            np.ones(len(history_indices), dtype=np.float32),
            (
                np.zeros(len(history_indices), dtype=np.int32),
                np.asarray(history_indices, dtype=np.int32),
            ),
        ),
        shape=(1, len(artifacts["item_ids"])),
        dtype=np.float32,
    )

    sc_ens = np.asarray(
        (profile @ artifacts["B"]).toarray()
    ).ravel().astype(np.float32)

    sc_ct = np.asarray(
        (profile @ artifacts["S"]).toarray()
    ).ravel().astype(np.float32)

    sc_sas = sasrec_scores(
        artifacts["sasrec"],
        history_indices,
        int(artifacts["config"]["sasrec_config"]["max_len"]),
    )

    item_emb = artifacts["item_emb"]
    profile_emb = item_emb[np.asarray(history_indices)].mean(axis=0)
    sc_lgc = profile_emb @ item_emb.T

    cfg = artifacts["config"].get("stacker_config", {})
    k_base = int(cfg.get("candidates_per_model", 120))
    k_content = int(cfg.get("content_candidates", 100))

    idx_ens, sc_ens = _topk(sc_ens, k_base, history_indices)
    idx_sas, sc_sas = _topk(sc_sas, k_base, history_indices)
    idx_lgc, sc_lgc = _topk(sc_lgc, k_base, history_indices)
    idx_ct, sc_ct = _topk(sc_ct, k_content, history_indices)

    candidates = np.union1d(
        np.union1d(idx_ens, idx_sas),
        np.union1d(idx_lgc, idx_ct),
    )

    print("CHECKPOINT 2: Building stacker features", flush=True)

    features = _stack_features(
        (sc_ens, sc_sas, sc_lgc, sc_ct),
        (idx_ens, idx_sas, idx_lgc, idx_ct),
        candidates,
        artifacts["item_pop"],
        len(history_indices),
        k_base,
        k_content,
    )

    print("CHECKPOINT 3: Features built", flush=True)

    # Use the existing trained stacker for both profile types.
    bundle = artifacts["stacker_existing"]
    model = bundle["model"]
    stack_mode = bundle["mode"]

    if stack_mode == "ranker":
        X = np.ascontiguousarray(
            np.asarray(features, dtype=np.float32)
        )

        expected_features = model.n_features_in_

        if X.ndim != 2:
            raise ValueError(
                f"Expected a 2D feature matrix, got {X.ndim}D."
            )

        if X.shape[1] != expected_features:
            raise ValueError(
                f"Stacker expects {expected_features} features, "
                f"but received {X.shape[1]}."
            )

        if not np.isfinite(X).all():
            raise ValueError("Features contain NaN or infinity.")

        print("CHECKPOINT 4: About to predict", flush=True)
        print("Feature shape:", X.shape, flush=True)
        print("Feature dtype:", X.dtype, flush=True)

        final_scores = model.predict(X)

        print("CHECKPOINT 5: Prediction completed", flush=True)

    else:
        final_scores = model.predict_proba(features)[:, 1]

    if final_scores is None:
        raise RuntimeError("Stacker prediction did not produce scores.")

    order = np.argsort(-final_scores)[:min(k_out, len(candidates))]
    chosen = candidates[order]

    out = artifacts["meta"].iloc[chosen][
        ["movieId", "title", "genres"]
    ].copy().reset_index(drop=True)

    out["score"] = final_scores[order]

    return out, history_indices


def recommend_existing_user(user_id, artifacts, k_out=10):
    user_to_idx = {int(uid): i for i, uid in enumerate(artifacts["user_ids"])}
    if int(user_id) not in user_to_idx:
        raise KeyError(f"MovieLens userId {user_id} is not present in this trained dataset")
    u = user_to_idx[int(user_id)]
    X = artifacts["X_train"]
    seen = X[u].indices.astype(np.int64)
    history = artifacts["sequences"][u]
    profile = X[u]
    sc_ens = np.asarray((profile @ artifacts["B"]).toarray()).ravel().astype(np.float32)
    sc_ct = np.asarray((profile @ artifacts["S"]).toarray()).ravel().astype(np.float32)
    sc_sas = sasrec_scores(artifacts["sasrec"], history, int(artifacts["config"]["sasrec_config"]["max_len"]))
    sc_lgc = artifacts["user_emb"][u] @ artifacts["item_emb"].T
    cfg = artifacts["config"].get("stacker_config", {})
    k_base = int(cfg.get("candidates_per_model", 120))
    k_content = int(cfg.get("content_candidates", 100))
    idx_ens, sc_ens = _topk(sc_ens, k_base, seen)
    idx_sas, sc_sas = _topk(sc_sas, k_base, seen)
    idx_lgc, sc_lgc = _topk(sc_lgc, k_base, seen)
    idx_ct, sc_ct = _topk(sc_ct, k_content, seen)
    candidates = np.union1d(np.union1d(idx_ens, idx_sas), np.union1d(idx_lgc, idx_ct))
    features = _stack_features(
        (sc_ens, sc_sas, sc_lgc, sc_ct), (idx_ens, idx_sas, idx_lgc, idx_ct),
        candidates, artifacts["item_pop"], len(seen), k_base, k_content,
    )

    features = np.asarray(features, dtype=np.float32)

    print("\n--- FEATURE VALIDATION ---", flush=True)
    print("Shape:", features.shape)

    feature_names = [
        "ensemble_score",
        "sasrec_score",
        "lightgcn_score",
        "content_score",
        "ensemble_rank",
        "sasrec_rank",
        "lightgcn_rank",
        "content_rank",
        "popularity",
        "history_similarity",
        "candidate_feature",
    ]

    for i in range(features.shape[1]):
        col = features[:, i]

        print(
            f"{feature_names[i]}: "
            f"NaN={np.isnan(col).sum()}, "
            f"+Inf={np.isposinf(col).sum()}, "
            f"-Inf={np.isneginf(col).sum()}, "
            f"min={np.nanmin(col) if np.isfinite(col).any() else 'N/A'}, "
            f"max={np.nanmax(col) if np.isfinite(col).any() else 'N/A'}",
            flush=True
        )

    bad_rows, bad_cols = np.where(~np.isfinite(features))

    print("Invalid values:", len(bad_rows))
    print("Affected feature indices:", np.unique(bad_cols))
    print("First invalid positions:", list(zip(bad_rows[:20], bad_cols[:20])))


    bundle = artifacts["stacker_existing"]

    if final_scores is None:
        raise RuntimeError(
            "Stacker prediction did not complete. "
            "Check the earlier traceback."
    ) 

    if bundle["mode"] == "ranker":
        final_scores = bundle["model"].predict(features)
    else:
        final_scores = bundle["model"].predict_proba(features)[:, 1]
    order = np.argsort(-final_scores)[:min(k_out, len(candidates))]
    chosen = candidates[order]
    out = artifacts["meta"].iloc[chosen][["movieId", "title", "genres"]].copy().reset_index(drop=True)
    out["score"] = final_scores[order]
    hist_meta = artifacts["meta"].iloc[history[-12:]][["title", "genres"]].reset_index(drop=True)
    return out, hist_meta


st.title("🎬 MovieLens Hybrid Movie Recommender")
st.caption("EASE + ItemKNN · Content KNN · SASRec · LightGCN · Shared LambdaRank stacker")

try:
    a = load_artifacts()
    catalog = load_catalog(str(MOVIES_CSV))
except Exception as exc:
    st.error(str(exc))
    st.info("Place movies.csv beside app.py and the upgraded model exports inside results/.")
    st.stop()

trained_ids = set(map(int, a["item_ids"]))
model_catalog = catalog[catalog["movieId"].isin(trained_ids)].copy()
c1, c2, c3 = st.columns(3)
c1.metric("Full MovieLens catalogue", f"{len(catalog):,}")
c2.metric("Movies in trained model", f"{len(model_catalog):,}")
c3.metric("Trained MovieLens users", f"{len(a['user_ids']):,}")

mode = st.radio("Recommendation profile", ["New user (watch history)", "Existing MovieLens user"], horizontal=True)
k_out = st.slider("Number of recommendations", 5, 50, 10, 5)

if mode == "Existing MovieLens user":
    uid = st.number_input("MovieLens userId", min_value=1, max_value=int(a["user_ids"].max()), value=int(a["user_ids"][0]), step=1)
    if st.button("Recommend for this user", type="primary"):
        try:
            recs, hist = recommend_existing_user(int(uid), a, k_out)
            st.session_state["last_recs"] = recs
            st.session_state["last_history"] = hist
            st.session_state["last_mode"] = "existing"
        except Exception as exc:
            st.error(str(exc))
else:
    st.write("Add watched movies in chronological order. The order is used by SASRec.")
    if "new_history" not in st.session_state:
        st.session_state["new_history"] = []
    labels = model_catalog.apply(lambda r: f"{r['title']}  ·  ID {int(r['movieId'])}", axis=1).tolist()
    label_to_id = dict(zip(labels, model_catalog["movieId"].astype(int)))
    selected = st.selectbox("Find a watched movie", options=[""] + labels, index=0)
    add_col, clear_col = st.columns([1, 5])
    with add_col:
        if st.button("Add movie", disabled=(not selected or label_to_id.get(selected) in st.session_state["new_history"])):
            st.session_state["new_history"].append(label_to_id[selected])
            st.rerun()
    with clear_col:
        if st.button("Clear watch history", disabled=not st.session_state["new_history"]):
            st.session_state["new_history"] = []
            st.rerun()
    if st.session_state["new_history"]:
        hdf = catalog[catalog["movieId"].isin(st.session_state["new_history"])].set_index("movieId")
        ordered = hdf.reindex(st.session_state["new_history"]).reset_index()
        ordered.insert(0, "Order", np.arange(1, len(ordered) + 1))
        st.dataframe(ordered, use_container_width=True, hide_index=True)
        st.caption("To correct the order, clear the history and add the movies again in the intended sequence.")
    if st.button("Generate recommendations", type="primary", disabled=not st.session_state["new_history"]):
        try:
            recs, hist_idx = recommend_profile(st.session_state["new_history"], a, k_out, mode="new")
            st.session_state["last_recs"] = recs
            st.session_state["last_history"] = hist_idx
            st.session_state["last_mode"] = "new"
        except Exception as exc:
            st.error(str(exc))

if "last_recs" in st.session_state:
    st.subheader("Recommended movies")
    st.dataframe(st.session_state["last_recs"], use_container_width=True, hide_index=True)
    st.download_button(
        "Download recommendations CSV",
        data=st.session_state["last_recs"].to_csv(index=False).encode("utf-8"),
        file_name="movie_recommendations.csv", mime="text/csv",
    )

with st.expander("Model details and limitations"):
    st.markdown("""
    - **Existing users:** original MovieLens user indices, original LightGCN user embeddings, chronological SASRec histories, and the original notebook LambdaRank stacker.
    - **New users:** item-history EASE/ItemKNN and content scores, chronological SASRec scores, and an inductive LightGCN profile vector formed by averaging the trained final item embeddings for watched movies. The same existing-user LambdaRank stacker is reused to rank these candidates; no profile stacker or additional training is required.
    - The shared LambdaRank stacker uses 11 features: four base scores, four within-model ranks, model agreement, log item popularity, and log history length. Since it was trained on existing-user data, cold-start ranking quality may differ and should be evaluated separately.
    - The app only recommends from the notebook's trained 20,000-item subset. The full MovieLens catalogue is loaded for lookup and coverage reporting, but catalogue-only movies are not eligible for these trained models.
    - The LightGCN new-user vector is an inductive approximation, not a newly trained graph node. Its stacker is trained on simulated profiles using the same approximation.
    """)
