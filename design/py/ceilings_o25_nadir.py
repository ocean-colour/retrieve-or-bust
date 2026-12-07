#!/usr/bin/env python
"""
Ceilings of the O25 form at nadir, and the θs polynomial -- M9 task 3,
``claude_prompts/RT/rt_fit_o25_nadir.md``. Nothing ships from here and
nothing is thresholded: every number is a measurement for task 4.

Under the objectives JXP kept after task 2 (Q26 (c): P2, P2c, PACE5), on the
realisation split (4,000 training realisations, 1,000 held out), nadir, suns
0–70° (80° and 87.75° reported apart), all 451 bands, in ``Rrs``:

1. **What the four-coefficient form gives up** (Q17 (b)), each as one
   closed-form weighted fit beside the node table of ``run_o25_nadir.py``:

   - a free G per (sun, band): a λ-dependent G;
   - G's per B_p bin: a phase-function input; plus the node table's signed
     residual against B_p at fixed (ω_w, ω_p);
   - cubic terms ω_w³, ω_p³, the cross term ω_w ω_p, and both;
   - G's linear in the diffuse fraction H: the sky as an input; plus the
     node table's signed residual against H.

2. **The water model** (Q9): the node tables evaluated with
   ``conventions.bb_w`` (clamped, and with its red tail extrapolated past
   750 nm) instead of the files' bb_w.

3. **The θs polynomial** (Q3, Q21): each G a Legendre polynomial in
   cos θs_w (θs_w = asin(sin θs / 1.34)), fitted jointly to the eight
   window suns, degrees 1–5; for each degree the θs = 0 sun weighted 1×, 2×,
   4×, 8× the others, or constrained to its node value exactly. The joint
   fit is exact and cheap: each sun's weighted least-squares problem is
   reduced to its 4 × 4 QR factor, and the polynomial is fitted to those.

Writes ``design/o25_nadir/ceilings_*.csv``, ``poly_*.csv``,
``ceilings_report.md`` and ``poly_fig_delta.png``.

    python design/py/ceilings_o25_nadir.py
    python design/py/ceilings_o25_nadir.py --check
    python design/py/ceilings_o25_nadir.py --quick --out-dir /tmp/x
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_o25_nadir as R  # noqa: E402

from robust.pace import noise as N  # noqa: E402
from robust.rt import conventions as C  # noqa: E402
from robust.rt import o25 as O25  # noqa: E402
from robust.rt import validation as V  # noqa: E402
from robust.rt.data import pb24 as P  # noqa: E402
from robust.rt.data import pb24_cache as PC  # noqa: E402

OUT = R.OUT
#: Q26 (c).
OBJECTIVES = ("P2", "P2c", "PACE5")
DEGREES = (1, 2, 3, 4, 5)
#: θs = 0 treatments: a weight relative to the other suns, or "exact".
THETA0 = (1, 2, 4, 8, "exact")
#: Bins of the residual analyses.
H_EDGES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
N_ALBEDO_CELLS = 10  # per albedo axis, equal-count over the held-out points
TOL_PP = 0.05  # the Q3 prediction's tolerance (reported, not applied)

NODE = "node table (4 G's per sun)"
FORMS = {
    NODE: ("ww", "ww2", "wp", "wp2"),
    "+ cubic (ω_w³, ω_p³)": ("ww", "ww2", "wp", "wp2", "ww3", "wp3"),
    "+ cross (ω_w ω_p)": ("ww", "ww2", "wp", "wp2", "wwwp"),
    "+ cubic + cross": ("ww", "ww2", "wp", "wp2", "ww3", "wp3", "wwwp"),
}
H_FORM = "G's linear in H (8 per sun)"
PER_BAND = "free G per (sun, band) (4 per sun and band)"
BP_BINS = "G's per B_p bin (4 per sun and bin)"
CEILINGS = (*FORMS, H_FORM, PER_BAND, BP_BINS)

PREDICTION = (
    "With equal sun weights, a cubic in cos θs_w is within 0.05 pp of the node "
    "table's held-out median at every sun 0–70° (Q3)."
)


# ---------------------------------------------------------------- bases -----
def columns(w_bw, w_bp, names) -> np.ndarray:
    """``(..., K)`` basis columns by name."""
    table = {
        "ww": lambda: w_bw,
        "ww2": lambda: w_bw**2,
        "wp": lambda: w_bp,
        "wp2": lambda: w_bp**2,
        "ww3": lambda: w_bw**3,
        "wp3": lambda: w_bp**3,
        "wwwp": lambda: w_bw * w_bp,
    }
    return np.stack([table[n]() for n in names], axis=-1)


def wlstsq(X, y, w):
    """``argmin Σ w (X β − y)²`` over the points with ``w > 0``; ``None`` if
    fewer weighted points than columns."""
    X = X.reshape(-1, X.shape[-1])
    y, w = y.reshape(-1), w.reshape(-1)
    keep = w > 0
    if keep.sum() < X.shape[1]:
        return None
    s = np.sqrt(w[keep])
    beta, *_ = np.linalg.lstsq(X[keep] * s[:, None], y[keep] * s, rcond=None)
    return beta


def weights(T, objective, sigma):
    return O25.o25_objective_weights(objective, T.Rrs, sigma[None, None, :])


# -------------------------------------------------------------- ceilings ----
def fit_form(Ttr, w, names, *, with_H=False):
    """Per sun: β ``(S, K)`` of a basis (doubled with ×H when ``with_H``)."""
    w_bw, w_bp = O25.o25_albedos(Ttr.a, Ttr.bb_w, Ttr.bb_p)
    base = columns(w_bw, w_bp, names)  # (n, W, K)
    out = []
    for k in range(Ttr.theta_s.size):
        X = base
        if with_H:
            X = np.concatenate([base, base * Ttr.H[:, k, :, None]], axis=-1)
        out.append(wlstsq(X, Ttr.Rrs[:, k], w[:, k]))
    return np.array(out)


def predict_form(Tte, beta, names, *, with_H=False):
    w_bw, w_bp = O25.o25_albedos(Tte.a, Tte.bb_w, Tte.bb_p)
    base = columns(w_bw, w_bp, names)  # (n, W, K)
    out = np.empty(Tte.shape)
    for k in range(Tte.theta_s.size):
        X = base
        if with_H:
            X = np.concatenate([base, base * Tte.H[:, k, :, None]], axis=-1)
        out[:, k] = X @ beta[k]
    return out


def fit_per_band(Ttr, w, node_G):
    """``(S, W, 4)``: a free G per (sun, band); the node G where a band has
    fewer than four weighted points (PACE5 outside 400–699 nm)."""
    w_bw, w_bp = O25.o25_albedos(Ttr.a, Ttr.bb_w, Ttr.bb_p)
    base = columns(w_bw, w_bp, FORMS[NODE])
    S, W = Ttr.theta_s.size, Ttr.wave.size
    G = np.empty((S, W, 4))
    fallback = 0
    for k in range(S):
        for j in range(W):
            b = wlstsq(base[:, j], Ttr.Rrs[:, k, j], w[:, k, j])
            if b is None:
                b, fallback = node_G[k], fallback + 1
            G[k, j] = b
    return G, fallback


def predict_per_band(Tte, G):
    w_bw, w_bp = O25.o25_albedos(Tte.a, Tte.bb_w, Tte.bb_p)
    base = columns(w_bw, w_bp, FORMS[NODE])  # (n, W, 4)
    return np.einsum("nwk,swk->nsw", base, G)


def bp_index(T):
    return V.bin_index(T.B_p, V.NADIR_BP_EDGES)  # (n, W)


def fit_bp_bins(Ttr, w, node_G):
    """``(n_bin, S, 4)``: node tables per B_p bin; the node G for a bin with
    fewer than four weighted points."""
    w_bw, w_bp = O25.o25_albedos(Ttr.a, Ttr.bb_w, Ttr.bb_p)
    base = columns(w_bw, w_bp, FORMS[NODE])
    idx = bp_index(Ttr)
    n_bin = len(V.NADIR_BP_EDGES) - 1
    G = np.empty((n_bin, Ttr.theta_s.size, 4))
    counts = np.zeros((n_bin, Ttr.theta_s.size), int)
    for b in range(n_bin):
        for k in range(Ttr.theta_s.size):
            wk = np.where(idx == b, w[:, k], 0.0)
            counts[b, k] = int(np.count_nonzero(wk))
            beta = wlstsq(base, Ttr.Rrs[:, k], wk)
            G[b, k] = node_G[k] if beta is None else beta
    return G, counts


def predict_bp_bins(Tte, G):
    w_bw, w_bp = O25.o25_albedos(Tte.a, Tte.bb_w, Tte.bb_p)
    base = columns(w_bw, w_bp, FORMS[NODE])  # (n, W, 4)
    idx = bp_index(Tte)  # (n, W)
    Gp = G[idx]  # (n, W, S, 4)
    return np.einsum("nwk,nwsk->nsw", base, Gp)


# --------------------------------------------------------------- scoring ----
def summary(pred, T) -> dict:
    """Window stats, every sun's median, band-group and B_p-bin medians."""
    win = T.window[None, :, None]
    out = {"window": V.error_stats(pred, T.Rrs, win)}
    out["per_theta_s"] = [
        V.error_stats(pred[:, k], T.Rrs[:, k])["median_abs"]
        for k in range(T.theta_s.size)
    ]
    lam = V.bin_index(T.wave, R.WAVE_EDGES)
    out["per_band_group"] = [
        V.error_stats(
            pred[:, T.window][..., lam == i], T.Rrs[:, T.window][..., lam == i]
        )["median_abs"]
        for i in range(len(R.WAVE_EDGES) - 1)
    ]
    bp = np.broadcast_to(bp_index(T)[:, None, :], T.shape)
    out["per_bp_bin"] = [
        V.error_stats(pred, T.Rrs, win & (bp == i))["median_abs"]
        for i in range(len(V.NADIR_BP_EDGES) - 1)
    ]
    return out


def per_sun_medians(pred, T) -> list:
    return [
        V.error_stats(pred[:, k], T.Rrs[:, k])["median_abs"]
        for k in range(T.theta_s.size)
    ]


def residual_analysis(pred, T) -> dict:
    """Signed residual ``pred/R − 1`` of a node table, held out, window suns:
    against H (raw, and less each (sun, band)'s median) and against B_p (raw,
    and less each (ω_w, ω_p) cell's median)."""
    import pandas as pd

    win = T.window
    r = (pred / T.Rrs - 1.0)[:, win]  # (n, Sw, W)
    out = {}
    H = T.H[:, win]
    # PB24's H is a function of (θs, λ) alone (one sky for every
    # realisation), so the H residual cannot be adjusted for (sun, band):
    # it is reported raw, with the spread that shows why.
    out["H_spread_across_realisations"] = float(np.max(H.max(0) - H.min(0)))
    hi = V.bin_index(H, H_EDGES)
    out["H"] = []
    for i, label in enumerate(V.bin_labels("H", H_EDGES)):
        m = hi == i
        out["H"].append(
            {
                "bin": label,
                "n": int(m.sum()),
                "median_signed": float(np.median(r[m])) if m.any() else None,
                "median_signed_adjusted": None,
            }
        )
    w_bw, w_bp = O25.o25_albedos(T.a, T.bb_w, T.bb_p)
    shape = r.shape
    ww = np.broadcast_to(w_bw[:, None, :], shape).reshape(-1)
    wp = np.broadcast_to(w_bp[:, None, :], shape).reshape(-1)
    q = np.linspace(0, 1, N_ALBEDO_CELLS + 1)[1:-1]
    cw = np.searchsorted(np.quantile(ww, q), ww, side="right")
    cp = np.searchsorted(np.quantile(wp, q), wp, side="right")
    cell = cw * N_ALBEDO_CELLS + cp
    rf = r.reshape(-1)
    med = pd.Series(rf).groupby(cell).transform("median").to_numpy()
    adj = rf - med
    bpi = np.broadcast_to(bp_index(T)[:, None, :], shape).reshape(-1)
    out["B_p"] = []
    for i, label in enumerate(V.bin_labels("B_p", V.NADIR_BP_EDGES)):
        m = bpi == i
        out["B_p"].append(
            {
                "bin": label,
                "n": int(m.sum()),
                "median_signed": float(np.median(rf[m])) if m.any() else None,
                "median_signed_adjusted": float(np.median(adj[m])) if m.any() else None,
            }
        )
    return out


# --------------------------------------------------------------- bb_w (Q9) --
def bbw_cost(Tte, node_G) -> dict:
    """The node table evaluated with ``conventions.bb_w`` in place of the
    files' bb_w (both clamp and extrapolate past 750 nm)."""
    out = {}
    for mode in ("clamp", "extrapolate"):
        bbw = np.asarray(C.bb_w(Tte.wave, mode=mode), dtype=np.float64)[None, :]
        bbw = np.broadcast_to(bbw, Tte.bb_w.shape)
        w_bw, w_bp = O25.o25_albedos(Tte.a, bbw, Tte.bb_p)
        pred = O25.Rrs_o25_nodes(node_G[:, None, :], w_bw[:, None, :], w_bp[:, None, :])
        ratio = bbw / Tte.bb_w
        out[mode] = {
            "summary": summary(pred, Tte),
            "ratio_min_median_max": [
                float(ratio.min()),
                float(np.median(ratio)),
                float(ratio.max()),
            ],
        }
    return out


# ---------------------------------------------------------- the polynomial --
def mu_of(theta_s) -> np.ndarray:
    """``cos θs_w``, the refracted sun."""
    return np.cos(np.radians(P.theta_air_to_water(theta_s)))


def legendre(t, d) -> np.ndarray:
    """``P_0 … P_d(t)``, stacked last."""
    return np.polynomial.legendre.legvander(np.asarray(t, dtype=float), d)


def sun_factors(Ttr, w):
    """Per sun: the 4 × 4 R factor and ``Qᵀ y`` of its weighted node fit, and
    the node G (``R⁻¹ Qᵀ y``)."""
    w_bw, w_bp = O25.o25_albedos(Ttr.a, Ttr.bb_w, Ttr.bb_p)
    base = columns(w_bw, w_bp, FORMS[NODE]).reshape(-1, 4)
    Rs, qs, G = [], [], []
    for k in range(Ttr.theta_s.size):
        wk, y = w[:, k].reshape(-1), Ttr.Rrs[:, k].reshape(-1)
        keep = wk > 0
        s = np.sqrt(wk[keep])
        Q, Rk = np.linalg.qr(base[keep] * s[:, None])
        q = Q.T @ (y[keep] * s)
        Rs.append(Rk)
        qs.append(q)
        G.append(np.linalg.solve(Rk, q))
    return np.array(Rs), np.array(qs), np.array(G)


def fit_poly(Rs, qs, G_node, t, window, degree, theta0):
    """Legendre coefficients ``(4, degree + 1)`` of each G in ``t``.

    Minimises ``Σ_k c_k ||R_k (M_k θ) − q_k||²`` over the window suns, which
    equals the joint weighted fit to every training point; ``c_0 = theta0``
    (the θs = 0 sun, index 0) and 1 elsewhere, or with ``theta0 == "exact"``
    the θs = 0 G's equal their node values exactly (null-space method)."""
    L = legendre(t, degree)  # (S, d+1)
    M = np.stack([np.kron(np.eye(4), L[k][None, :]) for k in range(len(t))])
    suns = np.flatnonzero(window)
    c = np.ones(len(t))
    if theta0 != "exact":
        c[0] = float(theta0)
    A = np.concatenate([np.sqrt(c[k]) * Rs[k] @ M[k] for k in suns])
    b = np.concatenate([np.sqrt(c[k]) * qs[k] for k in suns])
    if theta0 == "exact":
        M0 = M[0]
        theta_p = np.linalg.lstsq(M0, G_node[0], rcond=None)[0]
        Qc, _ = np.linalg.qr(M0.T, mode="complete")
        Z = Qc[:, 4:]
        phi = np.linalg.lstsq(A @ Z, b - A @ theta_p, rcond=None)[0]
        theta = theta_p + Z @ phi
    else:
        theta = np.linalg.lstsq(A, b, rcond=None)[0]
    return theta.reshape(4, degree + 1)


def eval_poly(coef, t) -> np.ndarray:
    """``(S, 4)`` G's at ``t``."""
    L = legendre(t, coef.shape[1] - 1)
    return L @ coef.T


# ------------------------------------------------------------------ run -----
def run(*, quick, cache_dir=None, progress=True):
    t0 = time.time()

    def say(msg):
        if progress:
            print(f"[{time.time() - t0:5.0f} s] {msg}", flush=True)

    cache = PC.open_cache(cache_dir)
    all_ids = np.asarray(cache.realisations, dtype=int)
    train_ids, test_ids = R.split_ids("realisation", quick)
    if not np.isin(np.concatenate([train_ids, test_ids]), all_ids).all():
        train_ids = np.intersect1d(train_ids, all_ids)
        test_ids = np.intersect1d(test_ids, all_ids)
        print(f"cache holds {all_ids.size} realisations; splits restricted to them")
    say(f"loading {train_ids.size + test_ids.size} realisations")
    A = P.load_nadir(cache, np.union1d(train_ids, test_ids))
    Ttr, Tte = A.take(train_ids), A.take(test_ids)
    sigma = N.sigma_typical_at(A.wave)
    mu = mu_of(A.theta_s)
    lo, hi = mu[A.window].min(), mu[A.window].max()
    t = (2.0 * mu - (lo + hi)) / (hi - lo)

    results = {
        "quick": quick,
        "n_train": int(train_ids.size),
        "n_test": int(test_ids.size),
        "train_digest": C.realisation_digest(train_ids),
        "theta_s": A.theta_s,
        "window": A.window,
        "mu": mu,
        "t": t,
        "mu_domain": [lo, hi],
        "wave_groups": V.bin_labels("λ", R.WAVE_EDGES),
        "bp_bins": V.bin_labels("B_p", V.NADIR_BP_EDGES),
        "objectives": {},
    }
    for objective in OBJECTIVES:
        say(f"{objective}: ceilings")
        w = weights(Ttr, objective, sigma)
        res = {"ceilings": {}, "n_coef": {}}
        betas = {}
        for name, names in FORMS.items():
            betas[name] = fit_form(Ttr, w, names)
            res["ceilings"][name] = summary(predict_form(Tte, betas[name], names), Tte)
            res["n_coef"][name] = 10 * len(names)
        node_G = betas[NODE]
        node_pred = predict_form(Tte, node_G, FORMS[NODE])
        bH = fit_form(Ttr, w, FORMS[NODE], with_H=True)
        res["ceilings"][H_FORM] = summary(
            predict_form(Tte, bH, FORMS[NODE], with_H=True), Tte
        )
        res["n_coef"][H_FORM] = 80
        Gb, fallback = fit_per_band(Ttr, w, node_G)
        res["ceilings"][PER_BAND] = summary(predict_per_band(Tte, Gb), Tte)
        res["n_coef"][PER_BAND] = int(Gb.size)
        res["per_band_fallback_cells"] = fallback
        Gp, counts = fit_bp_bins(Ttr, w, node_G)
        res["ceilings"][BP_BINS] = summary(predict_bp_bins(Tte, Gp), Tte)
        res["n_coef"][BP_BINS] = int(Gp.size)
        res["bp_bin_training_points"] = counts.sum(axis=1)
        res["residuals"] = residual_analysis(node_pred, Tte)
        say(f"{objective}: bb_w and the polynomial")
        res["bbw"] = bbw_cost(Tte, node_G)
        Rs, qs, G_node = sun_factors(Ttr, w)
        res["node_G"] = G_node
        res["node_G_agrees_with_lstsq"] = float(np.max(np.abs(G_node / node_G - 1.0)))
        res["node_per_sun"] = per_sun_medians(node_pred, Tte)
        res["node_window"] = V.error_stats(
            node_pred, Tte.Rrs, Tte.window[None, :, None]
        )
        poly = []
        for d in DEGREES:
            for th0 in THETA0:
                coef = fit_poly(Rs, qs, G_node, t, A.window, d, th0)
                G = eval_poly(coef, t)
                pred = O25.Rrs_o25_nodes(
                    G[:, None, :],
                    *(
                        x[:, None, :]
                        for x in O25.o25_albedos(Tte.a, Tte.bb_w, Tte.bb_p)
                    ),
                )
                per_sun = per_sun_medians(pred, Tte)
                delta = [
                    p - q for p, q in zip(per_sun, res["node_per_sun"], strict=True)
                ]
                win = [abs(x) for x, inw in zip(delta, A.window, strict=True) if inw]
                poly.append(
                    {
                        "degree": d,
                        "theta0": th0,
                        "coef": coef,
                        "G": G,
                        "window": V.error_stats(
                            pred, Tte.Rrs, Tte.window[None, :, None]
                        ),
                        "per_sun": per_sun,
                        "delta_per_sun": delta,
                        "max_abs_delta_window": max(win),
                        "G0_minus_node": G[0] - G_node[0],
                    }
                )
        res["poly"] = poly
        results["objectives"][objective] = res
    say("done")
    return results


# -------------------------------------------------------------- outputs -----
def pc(v, nd=4):
    return "" if v is None else f"{100 * v:.{nd}f}"


def csvs(res) -> dict[str, str]:
    ts = [f"{t:g}" for t in res["theta_s"]]
    files = {}

    header = [
        "objective",
        "model",
        "n_coef",
        "median_pct",
        "q90_pct",
        "rrms_pct",
        "delta_median_vs_node_pp",
        "theta_s_0_median_pct",
        *[f"median_pct {g}" for g in res["wave_groups"]],
        *[f"median_pct {b}" for b in res["bp_bins"]],
    ]
    rows = []
    for o, r in res["objectives"].items():
        node_med = r["ceilings"][NODE]["window"]["median_abs"]
        for name, s in r["ceilings"].items():
            w = s["window"]
            rows.append(
                [
                    o,
                    name,
                    r["n_coef"][name],
                    pc(w["median_abs"]),
                    pc(w["q90_abs"]),
                    pc(w["rrms_finite"]),
                    pc(w["median_abs"] - node_med),
                    pc(s["per_theta_s"][0]),
                    *[pc(v) for v in s["per_band_group"]],
                    *[pc(v) for v in s["per_bp_bin"]],
                ]
            )
    files["ceilings_scores.csv"] = R.to_csv(header, rows)

    header = [
        "objective",
        "variable",
        "bin",
        "n_points",
        "median_signed_pct",
        "median_signed_adjusted_pct",
        "adjusted_for",
    ]
    rows = []
    for o, r in res["objectives"].items():
        for var, adj in (
            ("H", "none: H is a function of (θs, λ) alone in PB24"),
            ("B_p", "each (ω_w, ω_p) cell's median"),
        ):
            for b in r["residuals"][var]:
                rows.append(
                    [
                        o,
                        var,
                        b["bin"],
                        b["n"],
                        pc(b["median_signed"]),
                        pc(b["median_signed_adjusted"]),
                        adj,
                    ]
                )
    files["ceilings_residuals.csv"] = R.to_csv(header, rows)

    header = [
        "objective",
        "bb_w",
        "median_pct",
        "q90_pct",
        "theta_s_0_median_pct",
        "delta_median_vs_files_pp",
        "ratio_min",
        "ratio_median",
        "ratio_max",
        *[f"median_pct {g}" for g in res["wave_groups"]],
    ]
    rows = []
    for o, r in res["objectives"].items():
        base = r["ceilings"][NODE]
        rows.append(
            [
                o,
                "the files' bbw",
                pc(base["window"]["median_abs"]),
                pc(base["window"]["q90_abs"]),
                pc(base["per_theta_s"][0]),
                pc(0.0),
                1,
                1,
                1,
                *[pc(v) for v in base["per_band_group"]],
            ]
        )
        for mode, v in r["bbw"].items():
            s = v["summary"]
            rows.append(
                [
                    o,
                    f"conventions.bb_w (mode={mode})",
                    pc(s["window"]["median_abs"]),
                    pc(s["window"]["q90_abs"]),
                    pc(s["per_theta_s"][0]),
                    pc(s["window"]["median_abs"] - base["window"]["median_abs"]),
                    *(f"{x:.6f}" for x in v["ratio_min_median_max"]),
                    *[pc(x) for x in s["per_band_group"]],
                ]
            )
    files["ceilings_bbw.csv"] = R.to_csv(header, rows)

    header = [
        "objective",
        "degree",
        "theta0",
        "median_pct",
        "q90_pct",
        "rrms_pct",
        "max_abs_delta_window_pp",
        *[f"median_pct {t}" for t in ts],
        *[f"delta_pp {t}" for t in ts],
    ]
    rows = []
    for o, r in res["objectives"].items():
        w = r["node_window"]
        rows.append(
            [
                o,
                "node",
                "",
                pc(w["median_abs"]),
                pc(w["q90_abs"]),
                pc(w["rrms_finite"]),
                "",
                *[pc(v) for v in r["node_per_sun"]],
                *[""] * len(ts),
            ]
        )
        for p in r["poly"]:
            w = p["window"]
            rows.append(
                [
                    o,
                    p["degree"],
                    p["theta0"],
                    pc(w["median_abs"]),
                    pc(w["q90_abs"]),
                    pc(w["rrms_finite"]),
                    pc(p["max_abs_delta_window"]),
                    *[pc(v) for v in p["per_sun"]],
                    *[pc(v) for v in p["delta_per_sun"]],
                ]
            )
    files["poly_scores.csv"] = R.to_csv(header, rows)

    header = [
        "objective",
        "degree",
        "theta0",
        "G",
        "mu_lo",
        "mu_hi",
        *[f"c{j}" for j in range(max(DEGREES) + 1)],
    ]
    rows = []
    names = ("Gw0", "Gw1", "Gp0", "Gp1")
    lo, hi = res["mu_domain"]
    for o, r in res["objectives"].items():
        for p in r["poly"]:
            for g in range(4):
                c = [f"{v:.12e}" for v in p["coef"][g]]
                rows.append(
                    [
                        o,
                        p["degree"],
                        p["theta0"],
                        names[g],
                        f"{lo:.12f}",
                        f"{hi:.12f}",
                        *c,
                        *[""] * (max(DEGREES) + 1 - len(c)),
                    ]
                )
    files["poly_coefficients.csv"] = R.to_csv(header, rows)

    header = ["objective", "theta_s", "mu", "t", "Gw0", "Gw1", "Gp0", "Gp1"]
    rows = []
    for o, r in res["objectives"].items():
        for k, tsk in enumerate(res["theta_s"]):
            rows.append(
                [
                    o,
                    f"{tsk:g}",
                    f"{res['mu'][k]:.12f}",
                    f"{res['t'][k]:.12f}",
                    *[f"{v:.12e}" for v in r["node_G"][k]],
                ]
            )
    files["poly_node_tables.csv"] = R.to_csv(header, rows)
    return files


def report(res) -> str:
    L = []
    add = L.append
    add("# Ceilings of the O25 form at nadir, and the θs polynomial (M9 task 3)\n")
    add(
        "*Generated by `design/py/ceilings_o25_nadir.py`. Do not edit by hand. "
        "Every number is in the `ceilings_*.csv` and `poly_*.csv` beside it.*\n"
    )
    if res["quick"]:
        add("**QUICK RUN on a subsample: not the committed numbers.**\n")
    add(
        f"Nadir, PB24, realisation split: fitted on {res['n_train']} training "
        f"realisations (digest `{res['train_digest']}`), scored on "
        f"{res['n_test']} held out, window suns 0–70°, all bands, `Rrs`, median "
        "|relative error| in % unless stated. Objectives P2, P2c and PACE5 "
        "(Q26 (c)). Nothing is thresholded here (task 4 decides).\n"
    )
    add("## Prediction (written before the fit)\n")
    add(f"- {PREDICTION}\n")
    add("**Outcome.**\n")
    for o, r in res["objectives"].items():
        p = next(x for x in r["poly"] if x["degree"] == 3 and x["theta0"] == 1)
        ok = p["max_abs_delta_window"] <= TOL_PP / 100
        add(
            f"- {o}: the equal-weight cubic's largest |Δ| over 0–70° is "
            f"{100 * p['max_abs_delta_window']:.3f} pp: "
            + ("**as predicted**." if ok else "**not as predicted**.")
        )
    add("")

    add("## 1. What the four-coefficient form gives up\n")
    for o, r in res["objectives"].items():
        node_med = r["ceilings"][NODE]["window"]["median_abs"]
        add(f"### {o}\n")
        add(
            "| model | numbers | median | q90 | Δ median (pp) | θs = 0 | "
            + " | ".join(g[1:] for g in res["wave_groups"])
            + " |"
        )
        add("|---|---|---|---|---|---|" + "---|" * len(res["wave_groups"]))
        for name, s in r["ceilings"].items():
            w = s["window"]
            add(
                f"| {name} | {r['n_coef'][name]} | {pc(w['median_abs'], 2)} | "
                f"{pc(w['q90_abs'], 2)} | {100 * (w['median_abs'] - node_med):+.2f} | "
                f"{pc(s['per_theta_s'][0], 2)} | "
                + " | ".join(pc(v, 2) for v in s["per_band_group"])
                + " |"
            )
        add("")
        add("By B_p bin (median %), node table against G's per B_p bin:\n")
        add("| model | " + " | ".join(b[3:] for b in res["bp_bins"]) + " |")
        add("|---|" + "---|" * len(res["bp_bins"]))
        for name in (NODE, BP_BINS):
            add(
                f"| {name} | "
                + " | ".join(pc(v, 2) for v in r["ceilings"][name]["per_bp_bin"])
                + " |"
            )
        add("")
        if r["per_band_fallback_cells"]:
            add(
                f"*The free per-(sun, band) fit keeps the node G in "
                f"{r['per_band_fallback_cells']} (sun, band) cells with no "
                "weighted points (outside the PACE bands).*\n"
            )

    add("## 2. The node table's residual against B_p and H\n")
    first = next(iter(res["objectives"].values()))
    h_spread = first["residuals"]["H_spread_across_realisations"]
    add(
        "Signed median of `pred/R − 1` (%), held out, window suns. For B_p, "
        "*adjusted* subtracts the median residual of each point's (ω_w, ω_p) "
        f"cell ({N_ALBEDO_CELLS} × {N_ALBEDO_CELLS} equal-count cells), so it "
        "shows what B_p adds at fixed albedos. **H cannot be adjusted the same "
        "way:** in PB24 it is a function of (θs, λ) alone, one sky for every "
        "realisation (largest spread across realisations at a fixed sun and "
        f"band: {h_spread:.1e}"
        "). Its residual is therefore the band and sun residual under another "
        "name, and the ceiling *G's linear in H* (section 1) is a smooth "
        "spectral factor per sun, not a test of the sky.\n"
    )
    for var in ("B_p", "H"):
        add(f"**Against {var}.**\n")
        bins = [
            b["bin"] for b in next(iter(res["objectives"].values()))["residuals"][var]
        ]
        add("| objective | | " + " | ".join(b[len(var) :] for b in bins) + " |")
        add("|---|---|" + "---|" * len(bins))
        for o, r in res["objectives"].items():
            rows = r["residuals"][var]
            add(
                f"| {o} | raw | "
                + " | ".join(pc(b["median_signed"], 2) for b in rows)
                + " |"
            )
            if var == "B_p":
                add(
                    f"| {o} | adjusted | "
                    + " | ".join(pc(b["median_signed_adjusted"], 2) for b in rows)
                    + " |"
                )
        add(
            "| | share of points | "
            + " | ".join(
                f"{100 * b['n'] / max(sum(x['n'] for x in rows), 1):.1f}%" for b in rows
            )
            + " |\n"
        )

    add("## 3. The water model (Q9)\n")
    add(
        "| objective | bb_w | median | Δ (pp) | q90 | θs = 0 | "
        "ratio to the files' (min / median / max) |"
    )
    add("|---|---|---|---|---|---|---|")
    for o, r in res["objectives"].items():
        base = r["ceilings"][NODE]["window"]
        add(
            f"| {o} | the files' bbw | {pc(base['median_abs'], 2)} | – | "
            f"{pc(base['q90_abs'], 2)} | "
            f"{pc(r['ceilings'][NODE]['per_theta_s'][0], 2)} | 1 |"
        )
        for mode, v in r["bbw"].items():
            s = v["summary"]
            add(
                f"| {o} | `conventions.bb_w`, {mode} | "
                f"{pc(s['window']['median_abs'], 2)} | "
                f"{100 * (s['window']['median_abs'] - base['median_abs']):+.2f} | "
                f"{pc(s['window']['q90_abs'], 2)} | {pc(s['per_theta_s'][0], 2)} | "
                + " / ".join(f"{x:.4f}" for x in v["ratio_min_median_max"])
                + " |"
            )
    add("")

    add("## 4. The θs polynomial\n")
    lo, hi = res["mu_domain"]
    add(
        f"Each G a Legendre series in t = (2µ − µ₇₀ − µ₀)/(µ₀ − µ₇₀), µ = cos θs_w "
        f"(µ from {lo:.4f} at 70° to {hi:.4f} at 0°), fitted jointly to the eight "
        "window suns. 80° and 87.75° are extrapolation "
        f"(t = {res['t'][-2]:.3f}, {res['t'][-1]:.3f}). Δ is the polynomial's "
        "held-out median less the node table's, per sun, in pp.\n"
    )
    ts = [f"{t:g}°" for t in res["theta_s"]]
    for o, r in res["objectives"].items():
        add(f"### {o}\n")
        add(
            "| degree | θs = 0 | max \\|Δ\\| 0–70° | window median | "
            + " | ".join(ts)
            + " |"
        )
        add("|---|---|---|---|" + "---|" * len(ts))
        add(
            f"| node | – | – | {pc(r['node_window']['median_abs'], 3)} | "
            + " | ".join(pc(v, 3) for v in r["node_per_sun"])
            + " |"
        )
        for p in r["poly"]:
            th = "exact" if p["theta0"] == "exact" else f"{p['theta0']}×"
            add(
                f"| {p['degree']} | {th} | {100 * p['max_abs_delta_window']:.3f} | "
                f"{pc(p['window']['median_abs'], 3)} | "
                + " | ".join(f"{100 * d:+.3f}" for d in p["delta_per_sun"])
                + " |"
            )
        add("")
    add(
        "Per-sun medians and the Legendre coefficients are in `poly_scores.csv` "
        "and `poly_coefficients.csv`; the node G's are in `poly_node_tables.csv`.\n"
    )
    add("## Reproducibility\n")
    agree = max(r["node_G_agrees_with_lstsq"] for r in res["objectives"].values())
    add(
        f"- The per-sun QR factors give the node G's of the direct `lstsq` to "
        f"{agree:.1e} (relative), so the joint polynomial fit is the fit to "
        "every training point.\n- `--check` reruns and compares every file "
        "byte for byte.\n"
    )
    return "\n".join(L) + "\n"


FIGURE = "poly_fig_delta.png"


def figure(res, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    objs = list(res["objectives"])
    fig, axes = plt.subplots(2, len(objs), figsize=(4 * len(objs), 6.4), sharex=True)
    axes = np.atleast_2d(axes)
    ts = np.asarray(res["theta_s"])
    colors = ("#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00")
    styles = ("-", "--", "-.", ":", (0, (5, 1, 1, 1)))
    for c, o in enumerate(objs):
        r = res["objectives"][o]
        for i, d in enumerate(DEGREES):
            p = next(x for x in r["poly"] if x["degree"] == d and x["theta0"] == 1)
            axes[0, c].plot(
                ts,
                100 * np.asarray(p["delta_per_sun"]),
                color=colors[i],
                linestyle=styles[i],
                marker="o",
                markersize=3,
                linewidth=1.5,
                label=f"degree {d}",
            )
        for i, th in enumerate(THETA0):
            p = next(x for x in r["poly"] if x["degree"] == 3 and x["theta0"] == th)
            lab = "exact" if th == "exact" else f"{th}×"
            axes[1, c].plot(
                ts,
                100 * np.asarray(p["delta_per_sun"]),
                color=colors[i],
                linestyle=styles[i],
                marker="o",
                markersize=3,
                linewidth=1.5,
                label=f"θs = 0 {lab}",
            )
        axes[0, c].set_title(f"{o}: degrees, equal weights", fontsize=9)
        axes[1, c].set_title(f"{o}: cubic, θs = 0 treatment", fontsize=9)
        for ax in axes[:, c]:
            ax.axhspan(-TOL_PP, TOL_PP, color="#eeeeee", zorder=0)
            ax.axvspan(72, 90, color="#f7f7f7", zorder=0)
            ax.axhline(0, color="#999999", linewidth=0.8)
            ax.grid(True, color="#dddddd", linewidth=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=7)
        axes[1, c].set_xlabel("θs (°); shaded: outside the window", fontsize=8)
    axes[0, 0].set_ylabel("Δ median vs node table (pp)", fontsize=8)
    axes[1, 0].set_ylabel("Δ median vs node table (pp)", fontsize=8)
    axes[0, 0].legend(fontsize=7, frameon=False)
    axes[1, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(
        f"The θs polynomial against the node table, held out (grey band: ±{TOL_PP} pp)",
        fontsize=9,
    )
    fig.tight_layout()
    R.save_png(fig, out / FIGURE)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    if args.quick and args.out_dir == OUT:
        parser.error("--quick fits on a subsample; pass --out-dir")
    if args.quick and args.check:
        parser.error("--check compares the committed files; it cannot be --quick")
    res = R._clean(
        run(quick=args.quick, cache_dir=args.cache_dir, progress=not args.quiet)
    )
    files = csvs(res)
    files["ceilings_report.md"] = report(res)
    if not args.quiet:
        print(files["ceilings_report.md"])
    if args.check:
        stale = [
            n
            for n, text in files.items()
            if not (args.out_dir / n).is_file()
            or (args.out_dir / n).read_text() != text
        ]
        if not args.no_figures:
            with tempfile.TemporaryDirectory() as tmp:
                figure(res, Path(tmp))
                ref = args.out_dir / FIGURE
                if (
                    not ref.is_file()
                    or ref.read_bytes() != (Path(tmp) / FIGURE).read_bytes()
                ):
                    stale.append(FIGURE)
        print("check:", "identical" if not stale else f"DIFFERS: {stale}")
        return 1 if stale else 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (args.out_dir / name).write_text(text)
    if not args.no_figures:
        figure(res, args.out_dir)
    print(f"wrote {sorted(files)} to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
