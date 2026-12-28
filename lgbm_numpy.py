"""Pure-NumPy inference for a trained LightGBM model (numeric splits only).

Avoids calling LightGBM's native predict() inside Streamlit, where it can crash
with 'access violation reading 0x0000000000000000' when PyTorch's OpenMP runtime
is also loaded. Raw scores = sum of leaf values, identical to LGBMRanker.predict.
"""
from __future__ import annotations
import numpy as np

_ZERO_EPS = 1e-35  # LightGBM's kZeroThreshold


class _Tree:
    __slots__ = ("feat", "thr", "left", "right", "dleft", "mzero", "leaves", "const")


def _flatten(tree_structure: dict) -> _Tree:
    t = _Tree()
    feat, thr, left, right, dleft, mzero, leaves = [], [], [], [], [], [], []
    if "split_feature" not in tree_structure:          # single-leaf tree
        t.const = float(tree_structure.get("leaf_value", 0.0))
        t.feat = t.thr = t.left = t.right = t.dleft = t.mzero = t.leaves = None
        return t

    def walk(node):
        if "split_feature" not in node:                 # leaf -> negative code
            leaves.append(float(node["leaf_value"]))
            return -len(leaves)
        if node.get("decision_type", "<=") != "<=":
            raise NotImplementedError(f"unsupported split type {node.get('decision_type')!r}")
        i = len(feat)
        feat.append(int(node["split_feature"])); thr.append(float(node["threshold"]))
        dleft.append(bool(node.get("default_left", True)))
        mzero.append(node.get("missing_type", "None") == "Zero")
        left.append(0); right.append(0)
        left[i] = walk(node["left_child"])
        right[i] = walk(node["right_child"])
        return i

    walk(tree_structure)
    t.const = None
    t.feat = np.asarray(feat, np.int64); t.thr = np.asarray(thr, np.float64)
    t.left = np.asarray(left, np.int64); t.right = np.asarray(right, np.int64)
    t.dleft = np.asarray(dleft, bool); t.mzero = np.asarray(mzero, bool)
    t.leaves = np.asarray(leaves, np.float64)
    return t


def booster_to_numpy_trees(model) -> list:
    booster = getattr(model, "booster_", model)
    dump = booster.dump_model()                         # uses best_iteration if set
    return [_flatten(ti["tree_structure"]) for ti in dump["tree_info"]]


def predict_numpy(trees: list, X) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for t in trees:
        if t.const is not None:
            out += t.const
            continue
        node = np.zeros(n, dtype=np.int64)
        active = np.ones(n, dtype=bool)
        while active.any():
            idx = np.flatnonzero(active)
            nd = node[idx]
            x = X[idx, t.feat[nd]]
            go_left = x <= t.thr[nd]
            miss = t.mzero[nd] & (np.abs(x) <= _ZERO_EPS)
            go_left = np.where(miss, t.dleft[nd], go_left)
            nxt = np.where(go_left, t.left[nd], t.right[nd])
            node[idx] = nxt
            active[idx] = nxt >= 0
        out += t.leaves[-node - 1]
    return out
