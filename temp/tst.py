import pickle, sys, numpy as np
from lgbm_numpy import booster_to_numpy_trees, predict_numpy

for name in ("stacker.pkl", "stacker_profile.pkl"):
    try:
        with open(f"results/{name}", "rb") as f:
            b = pickle.load(f)
    except Exception as e:
        print(name, "-> could not load:", e); continue
    m = b["model"]
    trees = booster_to_numpy_trees(m)
    rng = np.random.default_rng(0)
    n = 500
    X = np.column_stack([
        rng.normal(size=(n, 4)), rng.integers(1, 121, size=(n, 4)),
        rng.integers(0, 5, size=(n, 1)), rng.uniform(0, 10, size=(n, 1)),
        rng.uniform(2, 7, size=(n, 1)),
    ]).astype(np.float32)
    ref = m.booster_.predict(X, num_threads=1)
    mine = predict_numpy(trees, X)
    print(f"{name}: trees={len(trees)}  max|diff|={np.abs(ref - mine).max():.3e}")