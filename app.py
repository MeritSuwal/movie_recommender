from __future__ import annotations

import os

# Must be set before torch / lightgbm are imported. PyTorch and LightGBM each
# ship an OpenMP runtime; loading both in one process (very common on Windows
# + Streamlit) can hard-crash or hang inside LGBMRanker.predict().
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

from lgbm_numpy import booster_to_numpy_trees, predict_numpy

try:
    import lightgbm  # noqa: F401  (needed so stacker pickles can be unpickled)
except ImportError:  # pragma: no cover
    lightgbm = None

st.set_page_config(page_title="MovieLens Hybrid Recommender", page_icon="🎬", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MOVIES_CSV = BASE_DIR / "movies.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_STACK_FEATURES = 11

# Paste your TMDB API key (or read-access token) between the quotes to hard-code it.
# Leave empty to use the sidebar box, the TMDB_API_KEY env var, or Streamlit secrets.
TMDB_API_KEY = ""


# ----------------------------------------------------------------------------
# SASRec (must match the notebook architecture exactly so the state_dict loads)
# ----------------------------------------------------------------------------
class SASRec(nn.Module):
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

    def forward_unpadded(self, seq):
        """Encode a sequence with NO padding, using the position indices it would
        have had when left-padded to max_len. Real positions never attend to pad
        keys, so this equals the padded forward() for those positions, but it
        avoids fully-masked attention rows (which give NaN on some PyTorch builds)."""
        b, length = seq.shape
        pos = torch.arange(self.max_len - length, self.max_len, device=seq.device).unsqueeze(0).expand(b, length)
        x = F.embedding(seq, self.item_table(), padding_idx=0) + self.pos_emb(pos)
        x = self.emb_dropout(x)
        causal_mask = torch.triu(torch.ones(length, length, device=seq.device, dtype=torch.bool), diagonal=1)
        return self.ln(self.encoder(x, mask=causal_mask))

    def all_item_logits(self, h):
        return h @ self.item_table()[1:].T


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def _load_pickle(path: Path):
    if lightgbm is None:
        raise ImportError("lightgbm is required to load the stacker pickles: pip install lightgbm")
    with open(path, "rb") as f:
        return pickle.load(f)


def _validate_stacker(bundle, name: str):
    if not isinstance(bundle, dict) or "model" not in bundle or "mode" not in bundle:
        raise ValueError(f"{name} must be a dict with 'model' and 'mode'.")
    n_feat = getattr(bundle["model"], "n_features_in_", None)
    if n_feat is not None and int(n_feat) != N_STACK_FEATURES:
        raise ValueError(f"{name} expects {n_feat} features; the app builds {N_STACK_FEATURES}.")
    if bundle["mode"] == "ranker" and os.environ.get("USE_NATIVE_LGBM") != "1":
        # Native LightGBM predict() crashes (access violation) next to PyTorch on some
        # Windows setups, so score with a NumPy copy of the trees instead.
        bundle["np_trees"] = booster_to_numpy_trees(bundle["model"])
    return bundle


@st.cache_resource(show_spinner="Loading MovieLens model artifacts...")
def load_artifacts():
    required = [
        "ensemble_B_sparse.npz", "content_knn_ft.npz", "item_ids.npy", "user_ids.npy",
        "item_meta.csv", "model_config_v6.json", "X_train.npz", "item_pop.npy",
        "train_sequences.npz", "lightgcn_user_embeddings.npy", "lightgcn_item_embeddings.npy",
        "stacker.pkl", "sasrec_state_dict.pt",
    ]
    missing = [n for n in required if not (RESULTS_DIR / n).exists()]
    if missing:
        raise FileNotFoundError("Missing artifacts in results/: " + ", ".join(missing))

    B = sp.load_npz(RESULTS_DIR / "ensemble_B_sparse.npz").tocsr().astype(np.float32)
    S = sp.load_npz(RESULTS_DIR / "content_knn_ft.npz").tocsr().astype(np.float32)
    item_ids = np.load(RESULTS_DIR / "item_ids.npy").astype(np.int64)
    user_ids = np.load(RESULTS_DIR / "user_ids.npy").astype(np.int64)
    X_train = sp.load_npz(RESULTS_DIR / "X_train.npz").tocsr().astype(np.float32)
    item_pop = np.load(RESULTS_DIR / "item_pop.npy").astype(np.float32)

    seq_data = np.load(RESULTS_DIR / "train_sequences.npz")
    vals, offs = seq_data["values"].astype(np.int64), seq_data["offsets"].astype(np.int64)
    sequences = [vals[offs[i]:offs[i + 1]].tolist() for i in range(len(offs) - 1)]

    user_emb = np.load(RESULTS_DIR / "lightgcn_user_embeddings.npy").astype(np.float32)
    item_emb = np.load(RESULTS_DIR / "lightgcn_item_embeddings.npy").astype(np.float32)

    meta = pd.read_csv(RESULTS_DIR / "item_meta.csv")
    meta["movieId"] = meta["movieId"].astype(np.int64)
    meta = meta.set_index("movieId").reindex(item_ids).reset_index()
    if meta["title"].isna().any():
        raise ValueError("item_meta.csv is not aligned with item_ids.npy")

    with open(RESULTS_DIR / "model_config_v6.json", encoding="utf-8") as f:
        config = json.load(f)

    # Existing-user stacker (required) and new-user profile stacker (optional).
    stacker_existing = _validate_stacker(_load_pickle(RESULTS_DIR / "stacker.pkl"), "stacker.pkl")
    stacker_profile, profile_warning = None, None
    profile_path = RESULTS_DIR / "stacker_profile.pkl"
    if profile_path.exists():
        try:
            stacker_profile = _validate_stacker(_load_pickle(profile_path), "stacker_profile.pkl")
        except Exception as exc:  # fall back to the existing-user stacker
            profile_warning = f"stacker_profile.pkl could not be used ({exc}); using stacker.pkl for new users."
    else:
        profile_warning = "stacker_profile.pkl not found; using stacker.pkl for new users."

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

    n_items, n_users = len(item_ids), len(user_ids)
    if not (B.shape == S.shape == (n_items, n_items)):
        raise ValueError(f"Item matrix mismatch: B={B.shape}, S={S.shape}, n_items={n_items}")
    if X_train.shape != (n_users, n_items):
        raise ValueError(f"X_train shape {X_train.shape} != ({n_users}, {n_items})")
    if len(sequences) != n_users or user_emb.shape[0] != n_users or item_emb.shape[0] != n_items:
        raise ValueError("Embedding / sequence sizes do not match the user and item mappings")

    return {
        "B": B, "S": S, "item_ids": item_ids, "user_ids": user_ids, "X_train": X_train,
        "item_pop": item_pop, "sequences": sequences, "user_emb": user_emb,
        "item_emb": item_emb, "meta": meta, "config": config, "sasrec": sasrec,
        "stacker_existing": stacker_existing,
        "stacker_profile": stacker_profile or stacker_existing,
        "profile_stacker_is_dedicated": stacker_profile is not None,
        "profile_warning": profile_warning,
    }


@st.cache_data(show_spinner=False)
def load_catalog(path: str):
    df = pd.read_csv(path)
    if not {"movieId", "title", "genres"}.issubset(df.columns):
        raise ValueError("movies.csv must contain movieId, title, genres")
    df = df[["movieId", "title", "genres"]].copy()
    df["movieId"] = pd.to_numeric(df["movieId"], errors="coerce")
    df = df.dropna(subset=["movieId"])
    df["movieId"] = df["movieId"].astype(np.int64)
    df["genres"] = df["genres"].fillna("(no genres listed)")
    return df.drop_duplicates("movieId").sort_values("title").reset_index(drop=True)


# ----------------------------------------------------------------------------
# Scoring helpers (mirror the notebook's get_topk_scores / _rank_features)
# ----------------------------------------------------------------------------
def sasrec_scores(sasrec, history_indices, max_len):
    seq = [int(i) + 1 for i in history_indices][-max_len:]
    if not seq:
        raise ValueError("At least one in-model movie is required for SASRec")
    x = torch.tensor([seq], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        logits = sasrec.all_item_logits(sasrec.forward_unpadded(x)[:, -1, :])
    out = logits[0].detach().cpu().numpy().astype(np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError("SASRec produced non-finite scores")
    return out


def _topk(scores, k, seen):
    """Return (top-k indices best-first, score vector with seen items = -inf)."""
    scores = np.asarray(scores, dtype=np.float32).copy()
    seen = np.asarray(seen, dtype=np.int64)
    if len(seen):
        scores[seen] = -np.inf
    kk = max(1, min(int(k), len(scores) - len(np.unique(seen)) - 1))
    idx = np.argpartition(-scores, kk - 1)[:kk]
    return idx[np.argsort(-scores[idx])], scores


def _rank_features(idx_sorted, candidates, k, n_items):
    rank_map = np.full(n_items, k + 1, dtype=np.float32)
    rank_map[idx_sorted] = np.arange(1, len(idx_sorted) + 1, dtype=np.float32)
    return rank_map[candidates]


def _stack_features(scores, top_lists, candidates, item_pop, hist_len, k, k_content):
    sc_ens, sc_sas, sc_lgc, sc_ct = scores
    idx_ens, idx_sas, idx_lgc, idx_ct = top_lists
    n = len(item_pop)
    r_ens = _rank_features(idx_ens, candidates, k, n)
    r_sas = _rank_features(idx_sas, candidates, k, n)
    r_lgc = _rank_features(idx_lgc, candidates, k, n)
    r_ct = _rank_features(idx_ct, candidates, k_content, n)
    agree = ((r_ens <= k).astype(np.float32) + (r_sas <= k).astype(np.float32)
             + (r_lgc <= k).astype(np.float32) + (r_ct <= k_content).astype(np.float32))
    # Column order == STACK_FEATURE_NAMES in the notebook.
    return np.stack([
        sc_ens[candidates], sc_sas[candidates], sc_lgc[candidates], sc_ct[candidates],
        r_ens, r_sas, r_lgc, r_ct, agree,
        np.log1p(item_pop[candidates]),
        np.full(len(candidates), np.log1p(hist_len), dtype=np.float32),
    ], axis=1).astype(np.float32)


def _predict_stacker(bundle, features):
    X = np.ascontiguousarray(features, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != N_STACK_FEATURES:
        raise ValueError(f"Expected (n, {N_STACK_FEATURES}) features, got {X.shape}")
    if not np.isfinite(X).all():
        bad = np.unique(np.where(~np.isfinite(X))[1]).tolist()
        raise ValueError(f"Non-finite stacker features in columns {bad}")
    model = bundle["model"]
    if bundle["mode"] == "ranker" and bundle.get("np_trees") is not None:
        return predict_numpy(bundle["np_trees"], X)
    if bundle["mode"] == "ranker":
        booster = getattr(model, "booster_", None)
        if booster is not None:
            # num_threads=1 avoids the torch/LightGBM OpenMP clash inside Streamlit.
            return np.asarray(booster.predict(X, num_threads=1))
        return np.asarray(model.predict(X))
    return np.asarray(model.predict_proba(X)[:, 1])


def _stacked_recommend(*, profile_row, history_seq, seen, lgc_scores, a, stacker_bundle, k_out):
    """Shared pipeline for both user types: 4 base models -> candidate union -> stacker."""
    cfg = a["config"].get("stacker_config", {})
    k_base = int(cfg.get("candidates_per_model", 120))
    k_content = int(cfg.get("content_candidates", 100))
    max_len = int(a["config"]["sasrec_config"]["max_len"])

    sc_ens = np.asarray((profile_row @ a["B"]).toarray()).ravel().astype(np.float32)
    sc_ct = np.asarray((profile_row @ a["S"]).toarray()).ravel().astype(np.float32)
    sc_sas = sasrec_scores(a["sasrec"], history_seq, max_len)

    idx_ens, sc_ens = _topk(sc_ens, k_base, seen)
    idx_sas, sc_sas = _topk(sc_sas, k_base, seen)
    idx_lgc, sc_lgc = _topk(lgc_scores, k_base, seen)
    idx_ct, sc_ct = _topk(sc_ct, k_content, seen)

    candidates = np.union1d(np.union1d(idx_ens, idx_sas), np.union1d(idx_lgc, idx_ct))
    features = _stack_features(
        (sc_ens, sc_sas, sc_lgc, sc_ct), (idx_ens, idx_sas, idx_lgc, idx_ct),
        candidates, a["item_pop"], len(seen), k_base, k_content,
    )
    final = _predict_stacker(stacker_bundle, features)

    order = np.argsort(-final)[:min(k_out, len(candidates))]
    out = a["meta"].iloc[candidates[order]][["movieId", "title", "genres"]].reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out["score"] = final[order]
    return out


def recommend_existing_user(user_id, a, k_out=10):
    u2i = {int(u): i for i, u in enumerate(a["user_ids"])}
    if int(user_id) not in u2i:
        raise KeyError(f"MovieLens userId {user_id} is not in the trained dataset")
    u = u2i[int(user_id)]
    X = a["X_train"]
    seen = X[u].indices.astype(np.int64)
    history = a["sequences"][u]
    recs = _stacked_recommend(
        profile_row=X[u], history_seq=history, seen=seen,
        lgc_scores=a["user_emb"][u] @ a["item_emb"].T,   # learned LightGCN user node
        a=a, stacker_bundle=a["stacker_existing"], k_out=k_out,
    )
    hist_meta = a["meta"].iloc[history[-12:]][["movieId", "title", "genres"]].reset_index(drop=True)
    return recs, hist_meta


def recommend_profile(history_ids, a, k_out=10):
    item_to_idx = {int(m): i for i, m in enumerate(a["item_ids"])}
    hist = list(dict.fromkeys(item_to_idx[int(m)] for m in history_ids if int(m) in item_to_idx))
    if not hist:
        raise ValueError("None of the selected movies are in the trained 20,000-item model.")

    n_items = len(a["item_ids"])
    profile = sp.csr_matrix(
        (np.ones(len(hist), dtype=np.float32),
         (np.zeros(len(hist), dtype=np.int32), np.asarray(hist, dtype=np.int32))),
        shape=(1, n_items), dtype=np.float32,
    )
    # Inductive LightGCN user vector = mean of the watched items' final embeddings
    # (identical to ProfileLightGCNModel in the notebook).
    item_emb = a["item_emb"]
    lgc_scores = item_emb[np.asarray(hist)].mean(axis=0) @ item_emb.T

    recs = _stacked_recommend(
        profile_row=profile, history_seq=hist, seen=np.asarray(hist, dtype=np.int64),
        lgc_scores=lgc_scores, a=a, stacker_bundle=a["stacker_profile"], k_out=k_out,
    )
    hist_meta = a["meta"].iloc[hist][["movieId", "title", "genres"]].reset_index(drop=True)
    return recs, hist_meta


# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Posters (optional: TMDB API key + links.csv from the MovieLens download)
# ----------------------------------------------------------------------------
import html
import re
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor

import requests

POSTER_BASE = "https://image.tmdb.org/t/p/w342"
POSTER_CACHE_FILE = BASE_DIR / "poster_cache.json"


@st.cache_resource
def _poster_store():
    data = {}
    if POSTER_CACHE_FILE.exists():
        try:
            with open(POSTER_CACHE_FILE, encoding="utf-8") as f:
                data = {int(k): v for k, v in json.load(f).items()}
        except Exception:
            data = {}
    return {"data": data, "lock": threading.Lock(), "error": None}


@st.cache_data(show_spinner=False)
def load_tmdb_map():
    for p in (BASE_DIR / "links.csv", RESULTS_DIR / "links.csv"):
        if p.exists():
            df = pd.read_csv(p, usecols=["movieId", "tmdbId"]).dropna()
            return dict(zip(df["movieId"].astype(int), df["tmdbId"].astype(int)))
    return {}


def _tmdb_key():
    key = st.session_state.get("tmdb_key") or TMDB_API_KEY or os.environ.get("TMDB_API_KEY")
    if not key:
        try:
            key = st.secrets.get("TMDB_API_KEY")
        except Exception:
            key = None
    return (key or "").strip() or None


def _fetch_one(tmdb_id, key):
    headers, params = {}, {}
    if key.startswith("eyJ"):                       # v4 read-access token
        headers["Authorization"] = f"Bearer {key}"
    else:                                           # v3 API key
        params["api_key"] = key
    r = requests.get(f"https://api.themoviedb.org/3/movie/{tmdb_id}",
                     headers=headers, params=params, timeout=6)
    if r.status_code == 404:
        return ""
    r.raise_for_status()
    p = r.json().get("poster_path")
    return POSTER_BASE + p if p else ""


def get_poster_urls(movie_ids, tmdb_map):
    """movieId -> poster URL (only for movies where one was found)."""
    key = _tmdb_key()
    if not key or not tmdb_map:
        return {}
    store = _poster_store()
    need = sorted({int(tmdb_map[int(m)]) for m in movie_ids
                   if int(m) in tmdb_map and int(tmdb_map[int(m)]) not in store["data"]})
    if need:
        def work(t):
            try:
                return t, _fetch_one(t, key), None
            except Exception as exc:
                return t, None, str(exc)
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(work, need))
        with store["lock"]:
            errs = [e for _, _, e in results if e]
            store["error"] = errs[0] if errs and len(errs) == len(results) else None
            ok = False
            for t, u, _ in results:
                if u is not None:
                    store["data"][t] = u
                    ok = True
            if ok:
                try:
                    with open(POSTER_CACHE_FILE, "w", encoding="utf-8") as f:
                        json.dump(store["data"], f)
                except Exception:
                    pass
    out = {}
    for m in movie_ids:
        t = tmdb_map.get(int(m))
        u = store["data"].get(int(t)) if t is not None else None
        if u:
            out[int(m)] = u
    return out


# ----------------------------------------------------------------------------
# Presentation helpers
# ----------------------------------------------------------------------------
CSS = """
<style>
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(165px,1fr));gap:22px 18px;margin:.5rem 0 1.2rem}
.mc{display:flex;flex-direction:column;gap:5px;min-width:0}
.poster{position:relative;aspect-ratio:2/3;border-radius:14px;overflow:hidden;
  box-shadow:0 6px 18px rgba(0,0,0,.30);transition:transform .15s ease,box-shadow .15s ease;background:#222}
.poster:hover{transform:translateY(-4px);box-shadow:0 10px 24px rgba(0,0,0,.42)}
.poster img{width:100%;height:100%;object-fit:cover;display:block}
.ph{width:100%;height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;
  padding:14px;text-align:center;color:#fff;font-weight:600;font-size:.88rem;line-height:1.25;box-sizing:border-box}
.ph span{font-size:2.2rem;margin-bottom:8px}
.badge{position:absolute;top:8px;left:8px;z-index:2;background:rgba(0,0,0,.72);color:#fff;border-radius:999px;
  padding:2px 10px;font-size:.78rem;font-weight:700}
.match{position:absolute;top:8px;right:8px;z-index:2;color:#fff;border-radius:999px;padding:2px 10px;
  font-size:.74rem;font-weight:700;background:linear-gradient(135deg,#ff4b4b,#ff8a4b)}
.mt{font-weight:650;font-size:.92rem;line-height:1.25;display:-webkit-box;-webkit-line-clamp:2;
  -webkit-box-orient:vertical;overflow:hidden}
.my{opacity:.6;font-size:.78rem;margin-top:-2px}
.chips{display:flex;flex-wrap:wrap;gap:4px}
.chip{font-size:.66rem;padding:1px 8px;border-radius:999px;background:rgba(128,128,128,.16);
  border:1px solid rgba(128,128,128,.28);white-space:nowrap}
.hero{font-size:2.3rem;font-weight:800;line-height:1.1;margin:0 0 .2rem;
  background:linear-gradient(90deg,#ff4b4b,#ff9a4b);-webkit-background-clip:text;background-clip:text;
  -webkit-text-fill-color:transparent}
.sub{opacity:.7;margin-bottom:1rem}
.step{font-size:1.15rem;font-weight:700;margin:1.2rem 0 .3rem}
div[data-testid="stButton"] button{border-radius:10px}
</style>
"""


def split_title(raw):
    m = re.match(r"^(.*?)\s*\((\d{4})\)\s*$", raw)
    name, year = (m.group(1), m.group(2)) if m else (raw, "")
    m2 = re.match(r"^(.*), (The|A|An)$", name)
    if m2:
        name = f"{m2.group(2)} {m2.group(1)}"
    return name, year


def poster_html(title, genres, url, badge=None, match=None):
    name, year = split_title(title)
    hue = zlib.crc32(title.encode("utf-8")) % 360
    if url:
        inner = f'<img src="{html.escape(url, quote=True)}" alt="{html.escape(name, quote=True)}" loading="lazy">'
    else:
        inner = (f'<div class="ph" style="background:linear-gradient(160deg,hsl({hue},55%,34%),'
                 f'hsl({(hue + 40) % 360},60%,16%))"><span>🎬</span>{html.escape(name)}</div>')
    b = f'<div class="badge">{badge}</div>' if badge is not None else ""
    mt = (f'<div class="match" title="Relative match within this list">{match}%</div>'
          if match is not None else "")
    chips = "".join(f'<span class="chip">{html.escape(g)}</span>' for g in str(genres).split("|")[:3])
    return (f'<div class="mc"><div class="poster">{b}{mt}{inner}</div>'
            f'<div class="mt" title="{html.escape(name, quote=True)}">{html.escape(name)}</div>'
            f'<div class="my">{year}</div><div class="chips">{chips}</div></div>')


def render_rec_cards(df, tmdb_map):
    urls = get_poster_urls(df["movieId"].tolist(), tmdb_map)
    s = df["score"].to_numpy(dtype=float)
    span = s.max() - s.min()
    norm = (s - s.min()) / span if span > 1e-9 else np.ones_like(s)
    match = (60 + 39 * norm).round().astype(int)       # display scaling only
    cards = [poster_html(r.title, r.genres, urls.get(int(r.movieId)), badge=f"#{r.rank}", match=int(match[i]))
             for i, r in enumerate(df.itertuples())]
    st.markdown('<div class="grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def render_history_strip(hist_df, tmdb_map):
    urls = get_poster_urls(hist_df["movieId"].tolist(), tmdb_map)
    cards = [poster_html(r.title, r.genres, urls.get(int(r.movieId)), badge=i + 1)
             for i, r in enumerate(hist_df.itertuples())]
    st.markdown('<div class="grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def btn(label, **kw):
    try:
        return st.button(label, width="stretch", **kw)
    except TypeError:
        return st.button(label, use_container_width=True, **kw)


def show_df(df):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="hero">🎬 MovieLens Recommender</div>'
            '<div class="sub">EASE + ItemKNN · Content KNN · SASRec · LightGCN · LambdaRank stacker</div>',
            unsafe_allow_html=True)

try:
    a = load_artifacts()
    catalog = load_catalog(str(MOVIES_CSV))
except Exception as exc:
    st.error(f"{type(exc).__name__}: {exc}")
    st.info("Place movies.csv beside app.py and the model exports inside results/.")
    st.stop()

tmdb_map = load_tmdb_map()

with st.sidebar:
    st.header("Settings")
    k_out = st.slider("Recommendations", 5, 50, 12, 1)
    st.subheader("Posters")
    st.text_input("TMDB API key / read token", type="password", key="tmdb_key",
                  help="Free at themoviedb.org → Settings → API. You can also set the TMDB_API_KEY "
                       "environment variable or a Streamlit secret.")
    if not tmdb_map:
        st.caption("⚠️ `links.csv` not found. Copy it from the MovieLens download next to `app.py`.")
    elif not _tmdb_key():
        st.caption("Add a TMDB key to show real posters. Placeholders are used until then.")
    elif _poster_store()["error"]:
        st.caption(f"⚠️ TMDB request failed: {_poster_store()['error']}")
    else:
        st.caption("✅ Posters enabled (cached in poster_cache.json).")
    st.divider()
    st.metric("Movies in trained model", f"{len(a['item_ids']):,}")
    st.metric("Trained MovieLens users", f"{len(a['user_ids']):,}")
    st.metric("Full catalogue", f"{len(catalog):,}")

if "model_df" not in a:
    mdf = a["meta"][["movieId", "title", "genres"]].copy()
    mdf["pop"] = a["item_pop"]
    mdf["search"] = mdf["title"].str.lower()
    a["model_df"] = mdf
    a["model_idx"] = mdf.set_index("movieId")
    a["all_genres"] = sorted({g for gs in mdf["genres"].unique() for g in str(gs).split("|")}
                             - {"(no genres listed)"})
model_df, model_idx = a["model_df"], a["model_idx"]

st.session_state.setdefault("new_history", [])


def add_movie(mid):
    if mid not in st.session_state["new_history"]:
        st.session_state["new_history"].append(mid)


def remove_movie(i):
    st.session_state["new_history"].pop(i)


def move_movie(i, d):
    h = st.session_state["new_history"]
    j = i + d
    if 0 <= j < len(h):
        h[i], h[j] = h[j], h[i]


def clear_history():
    st.session_state["new_history"] = []
    st.session_state.pop("last_recs", None)


MODE_NEW, MODE_EXISTING = "✨ New user", "👤 Existing MovieLens user"
mode = st.radio("Who are we recommending for?", [MODE_NEW, MODE_EXISTING], horizontal=True)
mode_key = "new" if mode == MODE_NEW else "existing"

if mode == MODE_EXISTING:
    c1, c2 = st.columns([2, 1])
    uid = c1.number_input("MovieLens userId", min_value=1, max_value=int(a["user_ids"].max()),
                          value=int(a["user_ids"][0]), step=1)
    c2.write("")
    c2.write("")
    if c2.button("Recommend", type="primary"):
        try:
            with st.spinner("Ranking candidates..."):
                recs, hist = recommend_existing_user(int(uid), a, k_out)
            st.session_state.update(last_recs=recs, last_history=hist, last_mode="existing")
        except Exception as exc:
            st.error(f"{type(exc).__name__}: {exc}")
else:
    st.markdown('<div class="step">1 · Find movies you have watched</div>', unsafe_allow_html=True)
    f1, f2 = st.columns([3, 1])
    q = f1.text_input("Search", placeholder="Search by title…  e.g. matrix, toy story",
                      label_visibility="collapsed")
    genre = f2.selectbox("Genre", ["All genres"] + a["all_genres"], label_visibility="collapsed")

    res = model_df
    if q.strip():
        res = res[res["search"].str.contains(q.strip().lower(), regex=False)]
    if genre != "All genres":
        res = res[res["genres"].str.contains(genre, regex=False)]
    res = res.nlargest(12, "pop")

    st.caption("Popular picks" if not q.strip() and genre == "All genres"
               else f"Top {len(res)} matches (most popular first)")
    if res.empty:
        st.info("No movies match that search in the trained model.")
    else:
        urls = get_poster_urls(res["movieId"].tolist(), tmdb_map)
        rows = list(res.itertuples())
        for start in range(0, len(rows), 6):
            cols = st.columns(6)
            for col, r in zip(cols, rows[start:start + 6]):
                with col:
                    st.markdown(poster_html(r.title, r.genres, urls.get(int(r.movieId))),
                                unsafe_allow_html=True)
                    added = int(r.movieId) in st.session_state["new_history"]
                    btn("✓ Added" if added else "＋ Add", key=f"add_{r.movieId}", disabled=added,
                        on_click=add_movie, args=(int(r.movieId),))

    hist = st.session_state["new_history"]
    h1, h2 = st.columns([5, 1])
    h1.markdown(f'<div class="step">2 · Your watch history ({len(hist)})</div>', unsafe_allow_html=True)
    if hist:
        h2.button("Clear all", on_click=clear_history)
        urls = get_poster_urls(hist, tmdb_map)
        per_row = 8
        for start in range(0, len(hist), per_row):
            cols = st.columns(per_row)
            for j, mid in enumerate(hist[start:start + per_row]):
                i = start + j
                row = model_idx.loc[mid]
                with cols[j]:
                    st.markdown(poster_html(row["title"], row["genres"], urls.get(mid), badge=i + 1),
                                unsafe_allow_html=True)
                    b1, b2, b3 = st.columns(3)
                    b1.button("◀", key=f"l_{mid}", disabled=i == 0, on_click=move_movie, args=(i, -1))
                    b2.button("✕", key=f"r_{mid}", on_click=remove_movie, args=(i,))
                    b3.button("▶", key=f"g_{mid}", disabled=i == len(hist) - 1, on_click=move_movie, args=(i, 1))
        st.caption("Order matters: SASRec reads the sequence oldest → newest. Use ◀ ▶ to reorder.")
    else:
        st.caption("Nothing added yet. Pick a few movies above (5–10 gives much better results).")

    st.markdown('<div class="step">3 · Get recommendations</div>', unsafe_allow_html=True)
    if st.button("Generate recommendations", type="primary", disabled=not hist):
        try:
            with st.spinner("Ranking candidates..."):
                recs, hist_meta = recommend_profile(hist, a, k_out)
            st.session_state.update(last_recs=recs, last_history=hist_meta, last_mode="new")
        except Exception as exc:
            st.error(f"{type(exc).__name__}: {exc}")

if "last_recs" in st.session_state and st.session_state.get("last_mode") == mode_key:
    st.markdown('<div class="step">🍿 Recommended for you</div>', unsafe_allow_html=True)
    render_rec_cards(st.session_state["last_recs"], tmdb_map)
    if mode_key == "existing":
        with st.expander("Recent watch history used for this user"):
            render_history_strip(st.session_state["last_history"], tmdb_map)
    with st.expander("Table view"):
        show_df(st.session_state["last_recs"])
    st.download_button(
        "Download recommendations CSV",
        data=st.session_state["last_recs"].to_csv(index=False).encode("utf-8"),
        file_name="movie_recommendations.csv", mime="text/csv",
    )

with st.expander("Model details and limitations"):
    new_ranker = ("a dedicated profile LambdaRank stacker (`stacker_profile.pkl`)"
                  if a["profile_stacker_is_dedicated"] else "the existing-user stacker (`stacker.pkl`)")
    st.markdown(f"""
- **Existing users:** learned LightGCN user embedding, chronological SASRec history, and the original LambdaRank stacker (`stacker.pkl`).
- **New users:** EASE/ItemKNN and content scores from the watched-item profile, SASRec over the ordered history, and an inductive LightGCN vector (mean of watched items' embeddings). Ranked with {new_ranker}.
- Both paths use the same 11 stacker features. The percentage on each card is the stacker score rescaled within the list (60–99) for display only; it is not a probability.
- Only the trained 20,000-item subset is recommendable. Cold-start quality may differ from existing-user quality.
- Posters come from TMDB and are not part of the model. This product uses the TMDB API but is not endorsed or certified by TMDB.
""")
