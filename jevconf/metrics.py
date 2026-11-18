"""Calibration / discrimination metrics and temperature scaling on probability vectors."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

EPS = 1e-8


def bin_edges(width: float = 0.05) -> np.ndarray:
    return np.round(np.arange(0.0, 1.0 + width / 2, width), 10)


def reliability(conf: np.ndarray, correct: np.ndarray, width: float = 0.05):
    """Per-bin (n, mean conf, accuracy) with bins [0,.05),...,[.95,1]. Returns (table, ECE)."""
    edges = bin_edges(width)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=False), 0, len(edges) - 2)
    rows, ece = [], 0.0
    n = len(conf)
    for b in range(len(edges) - 1):
        m = idx == b
        nb = int(m.sum())
        if nb == 0:
            rows.append((edges[b], edges[b + 1], 0, np.nan, np.nan)); continue
        mc, acc = float(conf[m].mean()), float(correct[m].mean())
        ece += nb / n * abs(acc - mc)
        rows.append((edges[b], edges[b + 1], nb, mc, acc))
    return rows, ece


def ece(conf, correct, width=0.05) -> float:
    return reliability(np.asarray(conf), np.asarray(correct), width)[1]


def brier(conf, correct) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    return float(np.mean((conf - correct) ** 2))


def nll_binary(conf, correct) -> float:
    c = np.clip(np.asarray(conf, float), EPS, 1 - EPS); y = np.asarray(correct, float)
    return float(-np.mean(y * np.log(c) + (1 - y) * np.log(1 - c)))


def nll_multiclass(p_correct) -> float:
    return float(-np.mean(np.log(np.clip(np.asarray(p_correct, float), EPS, 1))))


def auroc(score, correct) -> float:
    y = np.asarray(correct)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, np.asarray(score, float)))


def norm_entropy(P: np.ndarray) -> np.ndarray:
    P = np.clip(np.asarray(P, float), EPS, 1)
    P = P / P.sum(axis=1, keepdims=True)
    return -(P * np.log(P)).sum(axis=1) / np.log(P.shape[1])


def margin(P: np.ndarray) -> np.ndarray:
    s = np.sort(np.asarray(P, float), axis=1)
    return s[:, -1] - s[:, -2]


def temp_scale(P: np.ndarray, T: float) -> np.ndarray:
    """Softmax(log(p+eps)/T), row-wise."""
    L = np.log(np.asarray(P, float) + EPS) / T
    L -= L.max(axis=1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(axis=1, keepdims=True)


def fit_temperature(P: np.ndarray, correct_idx: np.ndarray, objective: str = "ece") -> float:
    """Fit T on a calibration set. objective: 'ece' (as in the paper) or 'nll'."""
    P = np.asarray(P, float); correct_idx = np.asarray(correct_idx, int)

    def loss(logT):
        Q = temp_scale(P, float(np.exp(logT)))
        if objective == "nll":
            return nll_multiclass(Q[np.arange(len(Q)), correct_idx])
        chosen = Q.argmax(axis=1)
        return ece(Q.max(axis=1), (chosen == correct_idx).astype(float))

    res = minimize_scalar(loss, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))
