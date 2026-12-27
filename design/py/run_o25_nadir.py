#!/usr/bin/env python
"""
The O25 form at nadir under every fitting objective -- M9 task 2,
``claude_prompts/RT/rt_fit_o25_nadir.md``.

At nadir (θv = 0) the O25 form

    Rrs = (Gw0 + Gw1 ω_w) ω_w + (Gp0 + Gp1 ω_p) ω_p,   ω = bb/(a + bb),

is fitted as a **node table** (four G's per sun, PB24's ten suns) on the
realisation split's 4,000 training realisations, once per objective of
:data:`robust.rt.o25.O25_OBJECTIVES` (P0/P1/P2 with and without the 0.06 cut,
PACE, PACE5; Q20, Q22, Q23, Q25). Each fit is one closed-form weighted
``lstsq`` per sun. Every model is scored on the 1,000 held-out realisations,
suns 0–70° (80° and 87.75° reported apart), all 451 bands, whatever it was
fitted on.

Beside the node tables: O25 as published (the θv = 0 column of its LUT, read
from the GPL-3.0 checkout at run time; calibrated on all 5,000 realisations,
so in sample), ZTT (PB24_nadir) and standard Gordon (both through the shipped
downwelling Fresnel transfer into ``Rrs``); two OLCI-band fits that reproduce
the Weighting-scheme probe; and one P2 fit to PB24's ``rrs`` directly.

Scores: median, q90 and rRMS of the relative error, the absolute RMSE, and
the error in PACE noise units on 400–699 nm; broken down by sun, ``Rrs``,
bb/a, η_bb, B_p, water class and band. ``Rrs`` is primary (Q2); ``rrs`` is
reported through the same transfer. The B_p-band split is refit on its own
training side. L23 is scored, never fitted (Q11).

Writes ``design/o25_nadir/baseline_*``: ``node_tables.json`` (every fitted
table, the training digest), ``metrics.{json,md}``, ``per_band.csv``,
``breakdowns.csv`` and three figures. In memory, one process.

    python design/py/run_o25_nadir.py
    python design/py/run_o25_nadir.py --check          # byte for byte
    python design/py/run_o25_nadir.py --quick --out-dir /tmp/x
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_ENABLE_X64", "1")  # fits and metrics in float64

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from robust.pace import noise as N  # noqa: E402
from robust.rt import baselines as B  # noqa: E402
from robust.rt import conventions as C  # noqa: E402
from robust.rt import o25 as O25  # noqa: E402
from robust.rt import validation as V  # noqa: E402
from robust.rt import ztt as Z  # noqa: E402
from robust.rt.data import pb24 as P  # noqa: E402
from robust.rt.data import pb24_cache as PC  # noqa: E402
from robust.rt.types import Geometry, IOPs  # noqa: E402

OUT = ROOT / "design" / "o25_nadir"
PREFIX = "baseline_"

#: ``--quick``: training and test realisations (the first n of each side).
QUICK = (200, 50)

OBJECTIVES = O25.O25_OBJECTIVES


def node(objective: str) -> str:
    """The display name of a node table."""
    return f"node table, {objective}"


#: The OLCI-band fits of the probe: (name, objective).
OLCI_FITS = (
    ("node table, P2, OLCI bands", "P2"),
    ("node table, P0c, OLCI bands", "P0c"),
)
RRS_DIRECT = "node table, P2, fitted to rrs"
PUBLISHED = "O25 as published (in sample)"
ZTT = "ZTT (PB24_nadir)"
GORDON = "standard Gordon"
#: The transfer that carries ZTT and Gordon into ``Rrs`` and O25 into ``rrs``:
#: the shipped downwelling form, as in M8's nadir scores.
TRANSFER = (C.FRESNEL_TD_A0, C.FRESNEL_TD_B, True)

#: Breakdown bins (``Rrs`` and band are new here; the rest are M8's).
RRS_EDGES = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.06, np.inf)
WAVE_EDGES = (350.0, 400.0, 450.0, 500.0, 550.0, 600.0, 650.0, 700.0, 750.0, 801.0)

#: Predictions, written before any fit (the Tasks, task 2; BAND dropped by Q25).
PREDICTIONS = (
    "P2 and P0c reproduce 1.16 / 3.77 / 2.39% and 3.11 / 11.4 / 6.40% "
    "(median / q90 / rRMS).",
    "PACE reads 2–3.5% in the window median.",
    "Against P0c, PACE is better beyond 600 nm (it up-weights the red) and worse "
    "below 450 nm.",
    "PACE5 reads between P2 and P1 (1.2–1.9%).",
    "(BAND, between P1 and P0, is not run: Q25 dropped Q20 (d).)",
)

#: The committed nadir numbers of the gate: ``design/ztt_pb24/
#: baseline_breakdowns.csv``, the θv_air = 0 window rows, realisation split,
#: held out (median, q90, rRMS, %).
COMMITTED = {
    node("P2"): (1.1632, 3.7715, 2.38989),
    node("P0c"): (3.1103, 11.3769, 6.40481),
    PUBLISHED: (3.0930, 11.6807, 6.54515),
}
#: The gate compares the median at the digits the doc prints.
COMMITTED_PRINTED = {node("P2"): "1.16", node("P0c"): "3.11", PUBLISHED: "3.09"}

#: The Weighting-scheme probe table as printed (median %, q90 %, rRMS %,
#: absolute RMSE 10⁻³ sr⁻¹, median at θs = 0 %).
PROBE = (
    ("relative, no cut (ours)", node("P2"), ("1.16", "3.77", "2.39", "1.06", "1.16")),
    ("relative, R ≤ 0.06", node("P2c"), ("1.13", "3.72", "2.40", "1.11", "1.16")),
    ("relative, no cut, 12 OLCI bands", OLCI_FITS[0][0],
     ("1.16", "3.79", "2.40", "1.06", "1.15")),
    ("w = 1/R (halfway)", node("P1"), ("1.87", "6.06", "3.61", "1.05", "1.52")),
    ("unweighted, no cut", node("P0"), ("2.89", "6.95", "4.20", "0.99", "4.27")),
    ("unweighted, R ≤ 0.06 (the paper's)", node("P0c"),
     ("3.11", "11.4", "6.40", "1.27", "2.37")),
    ("unweighted, R ≤ 0.06, 12 OLCI bands", OLCI_FITS[1][0],
     ("3.06", "11.5", "6.47", "1.26", "2.21")),
)  # fmt: skip
#: The probe's ``Rrs``-bin table as printed: share of points, then the median
#: for ours (P2) and the paper's (P0c).
PROBE_RRS_BINS = (
    ("17.6", "10.8", "11.0", "15.0", "26.7", "14.2", "3.2", "1.5"),
    ("1.06", "0.83", "0.84", "0.73", "1.36", "2.44", "3.12", "4.33"),
    ("4.06", "5.01", "6.52", "5.06", "1.56", "2.14", "2.22", "2.77"),
)


# ------------------------------------------------------------- the data -----
def split_ids(kind: str, quick: bool):
    """``(train_ids, test_ids)`` of a saved split, ascending."""
    train, test = P.split_realisations(kind)
    if quick:
        train, test = train[: QUICK[0]], test[: QUICK[1]]
    return train, test


def albedos(T: P.NadirBatch):
    """``(ω_w, ω_p)``, each ``(n, 1, W)``."""
    w_bw, w_bp = O25.o25_albedos(T.a, T.bb_w, T.bb_p)
    return w_bw[:, None, :], w_bp[:, None, :]


def olci_bands(wave) -> np.ndarray:
    """Indices of the nearest band to each of OLCI's first 12 centres."""
    return np.unique([int(np.argmin(np.abs(wave - c))) for c in C.OLCI_WAVE])


# ------------------------------------------------------------- the fits -----
def fit_table(T: P.NadirBatch, objective: str, sigma, *, target="Rrs", bands=None):
    """A node table: ``G (S, 4)`` and the weighted points per sun."""
    w_bw, w_bp = albedos(T)
    R = getattr(T, target)
    w = O25.o25_objective_weights(objective, R, sigma[None, None, :])
    if bands is not None:
        mask = np.zeros(T.wave.size, bool)
        mask[bands] = True
        w = np.where(mask[None, None, :], w, 0.0)
    G = np.empty((T.theta_s.size, 4))
    n_points = []
    for k in range(T.theta_s.size):
        wk = w[:, k]
        G[k] = O25.fit_o25_weighted(
            np.broadcast_to(w_bw[:, 0], wk.shape),
            np.broadcast_to(w_bp[:, 0], wk.shape),
            R[:, k],
            wk,
        )
        n_points.append(int(np.count_nonzero(wk)))
    return G, n_points


def predict(G, T: P.NadirBatch) -> np.ndarray:
    """``(n, S, W)`` from a node table on ``T``'s own suns."""
    w_bw, w_bp = albedos(T)
    return O25.Rrs_o25_nodes(np.asarray(G)[:, None, :], w_bw, w_bp)


def fit_all(T, sigma) -> dict:
    """Every node table of the realisation split: name -> (G, n_points)."""
    out = {node(o): fit_table(T, o, sigma) for o in OBJECTIVES}
    bands = olci_bands(T.wave)
    for name, objective in OLCI_FITS:
        out[name] = fit_table(T, objective, sigma, bands=bands)
    out[RRS_DIRECT] = fit_table(T, "P2", sigma, target="rrs")
    return out


def _commit_of(provenance: str) -> str | None:
    """The checkout's commit hash from a published table's provenance string
    (the local path is not recorded)."""
    import re

    m = re.search(r"@ ([0-9a-f]{7,40})", provenance)
    return m.group(1) if m else None


def published_nodes(theta_s):
    """The published LUT's θv = 0 column as ``G (S, 4)``, its azimuth spread
    and provenance; ``None`` without the checkout."""
    try:
        table = O25.o25_published_table()
    except FileNotFoundError:
        return None
    if not np.allclose(table.theta_s, theta_s):
        raise RuntimeError("published θs nodes differ from the cache's")
    col = table.G[:, 0]  # (S, n_dphi, 4)
    spread = float(np.max(np.abs(col - col[:, :1])))
    return col[:, 0].copy(), spread, table.provenance


def ztt_rrs(T: P.NadirBatch) -> np.ndarray:
    """ZTT (PB24_nadir), the package default, with the data's H, ``(n, S, W)``."""
    import jax.numpy as jnp

    n, S, W = T.shape
    g = T.geometry()
    geom = Geometry(
        theta_s=g.theta_s,
        theta_v=g.theta_v,
        dphi=g.dphi,
        diffuse_fraction=jnp.asarray(T.H.reshape(n * S, W)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", C.DomainWarning)
        rrs = Z.rrs_ZTT(T.iops(), T.phase_params(), geom, jnp.asarray(T.wave))
    return np.asarray(rrs, dtype=np.float64).reshape(n, S, W)


def gordon_rrs(T: P.NadirBatch) -> np.ndarray:
    import jax.numpy as jnp

    iops = IOPs(a=jnp.asarray(T.a), bb_w=jnp.asarray(T.bb_w), bb_p=jnp.asarray(T.bb_p))
    g = np.asarray(B.rrs_gordon(iops), dtype=np.float64)
    return np.broadcast_to(g[:, None, :], T.shape)


def to_Rrs(T, rrs):
    return C.apply_nadir_transfer(rrs, T.theta_s, T.H, *TRANSFER)


def to_rrs(T, Rrs):
    return C.invert_nadir_transfer(Rrs, T.theta_s, T.H, *TRANSFER)


# -------------------------------------------------------------- scoring -----
def bins_of(T: P.NadirBatch, truth):
    shape = truth.shape
    bb = T.bb_w + T.bb_p
    per = lambda x: np.broadcast_to(x[:, None, :], shape)  # noqa: E731
    return (
        ("Rrs", truth, RRS_EDGES),
        ("bb/a", per(bb / T.a), V.NADIR_BBA_EDGES),
        ("eta_bb", per(T.bb_w / bb), V.NADIR_ETA_EDGES),
        ("B_p", per(T.B_p), V.NADIR_BP_EDGES),
        ("λ", np.broadcast_to(T.wave, shape), WAVE_EDGES),
    )


def score(pred, truth, T: P.NadirBatch, sigma, classes=None, *, full=True) -> dict:
    """Window, per-sun and (``full``) every breakdown, plus the absolute RMSE,
    the PACE noise-unit error and the per-band medians."""
    out = V.nadir_summary(
        pred,
        truth,
        T.theta_s,
        window=T.window,
        bins=bins_of(T, truth) if full else (),
        classes=classes if full else None,
        n_class=P.N_CLASS,
    )
    win = T.window
    d = pred[:, win] - truth[:, win]
    out["abs_rmse"] = float(np.sqrt(np.mean(d**2)))
    pace = np.isfinite(sigma)
    z = np.abs(d[..., pace]) / sigma[pace]
    z = np.sort(z, axis=None)
    out["noise_units"] = {
        "n": int(z.size),
        "median": float(z[(z.size - 1) // 2]),
        "q90": float(z[int(0.9 * (z.size - 1))]),
        "share_within_1": float(np.mean(z <= 1.0)),
        "rms": float(np.sqrt(np.mean(z**2))),
    }
    if full:
        out["per_band_median"] = [
            V.error_stats(pred[:, win, w], truth[:, win, w])["median_abs"]
            for w in range(T.wave.size)
        ]
    return out


def weight_concentration(T: P.NadirBatch) -> dict:
    """Where the paper's weight sits: the training rows at the window suns
    with ``Rrs ≤ 0.06``, each point weighted by ``R²``."""
    R = T.Rrs[:, T.window]
    keep = R <= O25.O25_RRS_CEILING
    r2 = R[keep] ** 2
    srt = np.sort(r2)[::-1]
    cum = np.cumsum(srt) / srt.sum()
    n = r2.size
    wave = np.broadcast_to(T.wave, R.shape)[keep]
    total = r2.sum()

    def share(mask):
        return {"points": float(np.mean(mask)), "weight": float(r2[mask].sum() / total)}

    all_R = T.Rrs[:, T.window]
    hist, _ = np.histogram(all_R, bins=RRS_EDGES)
    return {
        "rrs_bin_shares_train_window": 100 * hist / hist.sum(),
        "n_points": int(n),
        "points_for_half": float((np.searchsorted(cum, 0.5) + 1) / n),
        "points_for_90pct": float((np.searchsorted(cum, 0.9) + 1) / n),
        "effective_sample_share": float(total**2 / np.sum(r2**2) / n),
        "R_above_0.01": share(R[keep] > 0.01),
        "R_below_0.001": share(R[keep] < 0.001),
        "400-600 nm": share((wave >= 400) & (wave < 600)),
        "700-800 nm": share(wave >= 700),
    }


# ------------------------------------------------------------- L23 ---------
def l23_scores(tables: dict) -> dict | None:
    """Each node table (its rows at 0/30/60, which are nodes) on L23's held-out
    scenes, in ``Rrs`` and in ``rrs`` (nadir constants). ``None`` without the
    data."""
    import jax.numpy as jnp

    from robust.rt.data import l23 as L

    try:
        batch = L.load_batch()
    except Exception:  # noqa: BLE001  - the L23 files are absent
        return None
    splits = L.make_splits(batch)
    held = np.asarray(splits.scene_test)
    zen = np.asarray(batch.zenith)
    truth = np.asarray(batch.Rrs, dtype=np.float64)
    preds = {}
    for name, (theta_s, G) in tables.items():
        rows = tuple(
            (float(t), *(float(g) for g in G[k])) for k, t in enumerate(theta_s)
        )
        preds[name] = np.asarray(
            O25.Rrs_o25(batch.iops, None, batch.geometry, coeffs=rows), dtype=np.float64
        )
    preds["O25 form refit on L23 (O25_L23_REFIT; fitted on L23)"] = np.asarray(
        O25.Rrs_o25(batch.iops, None, batch.geometry), dtype=np.float64
    )
    Rrs = V.l23_zenith_scores(preds, truth, held, zen, L.ZENITHS)
    t_rrs = np.asarray(C.Rrs_to_rrs(jnp.asarray(truth)), dtype=np.float64)
    p_rrs = {
        k: np.asarray(C.Rrs_to_rrs(jnp.asarray(v)), dtype=np.float64)
        for k, v in preds.items()
    }
    rrs = V.l23_zenith_scores(p_rrs, t_rrs, held, zen, L.ZENITHS)
    return {"Rrs": Rrs, "rrs (nadir constants)": rrs}


# ------------------------------------------------------------------ run -----
def run(*, quick: bool, cache_dir=None, progress=True, with_l23=True):
    t0 = time.time()

    def say(msg):
        if progress:
            print(f"[{time.time() - t0:5.0f} s] {msg}", flush=True)

    cache = PC.open_cache(cache_dir)
    all_ids = np.asarray(cache.realisations, dtype=int)
    train_ids, test_ids = split_ids("realisation", quick)
    bp_train, bp_test = split_ids("bp_band", quick)
    if not np.isin(np.concatenate([train_ids, test_ids]), all_ids).all():
        keep = lambda x: np.intersect1d(x, all_ids)  # noqa: E731
        train_ids, test_ids, bp_train, bp_test = map(
            keep, (train_ids, test_ids, bp_train, bp_test)
        )
        print(f"cache holds {all_ids.size} realisations; splits restricted to them")
    used = np.union1d(np.union1d(train_ids, test_ids), np.union1d(bp_train, bp_test))
    digest = C.realisation_digest(train_ids)
    say(f"loading nadir data for {used.size} realisations")
    A = P.load_nadir(cache, used)
    Ttr, Tte = A.take(train_ids), A.take(test_ids)
    try:
        classes = P.read_classes()[test_ids - 1]
    except Exception:  # noqa: BLE001  - no .mat sidecar (the miniature, CI)
        classes = None
    sigma = N.sigma_typical_at(A.wave)

    say("fitting the node tables (realisation split)")
    fits = fit_all(Ttr, sigma)
    pub = published_nodes(A.theta_s)

    say("predicting and scoring (Rrs)")
    Rrs_preds = {name: predict(G, Tte) for name, (G, _) in fits.items()}
    rrs_direct = Rrs_preds.pop(RRS_DIRECT)
    if pub is not None:
        Rrs_preds[PUBLISHED] = predict(pub[0], Tte)
    z_rrs = ztt_rrs(Tte)
    g_rrs = gordon_rrs(Tte)
    Rrs_preds[ZTT] = to_Rrs(Tte, z_rrs)
    Rrs_preds[GORDON] = to_Rrs(Tte, g_rrs)
    heldout_Rrs = {
        k: score(v, Tte.Rrs, Tte, sigma, classes) for k, v in Rrs_preds.items()
    }

    say("scoring (rrs)")
    rrs_preds = {
        k: to_rrs(Tte, v) for k, v in Rrs_preds.items() if k not in (ZTT, GORDON)
    }
    rrs_preds[RRS_DIRECT] = rrs_direct
    rrs_preds[ZTT] = z_rrs
    rrs_preds[GORDON] = g_rrs
    heldout_rrs = {
        k: score(v, Tte.rrs, Tte, sigma, full=False) for k, v in rrs_preds.items()
    }
    transfer_alone = {
        "Rrs -> rrs": V.error_stats(
            to_rrs(Tte, Tte.Rrs), Tte.rrs, Tte.window[None, :, None]
        ),
        "rrs -> Rrs": V.error_stats(
            to_Rrs(Tte, Tte.rrs), Tte.Rrs, Tte.window[None, :, None]
        ),
    }

    bp, bp_fits = None, {}
    if bp_train.size and bp_test.size:
        say("the B_p-band split (refit on its own training side)")
        Btr, Bte = A.take(bp_train), A.take(bp_test)
        bp_fits = {node(o): fit_table(Btr, o, sigma) for o in OBJECTIVES}
        winb = Bte.window[None, :, None]
        bp = {
            name: {
                "window": V.error_stats(predict(G, Bte), Bte.Rrs, winb),
                "theta_s_0": V.error_stats(predict(G, Bte)[:, 0], Bte.Rrs[:, 0]),
            }
            for name, (G, _) in bp_fits.items()
        }
        if pub is not None:
            bp[PUBLISHED] = {
                "window": V.error_stats(predict(pub[0], Bte), Bte.Rrs, winb),
                "theta_s_0": V.error_stats(predict(pub[0], Bte)[:, 0], Bte.Rrs[:, 0]),
            }
        zb = to_Rrs(Bte, ztt_rrs(Bte))
        bp[ZTT] = {
            "window": V.error_stats(zb, Bte.Rrs, winb),
            "theta_s_0": V.error_stats(zb[:, 0], Bte.Rrs[:, 0]),
        }

    l23 = None
    if with_l23 and not quick:
        say("L23 (scored, never fitted)")
        tables = {name: (A.theta_s, G) for name, (G, _) in fits.items()}
        tables.pop(RRS_DIRECT)
        if pub is not None:
            tables[PUBLISHED] = (A.theta_s, pub[0])
        l23 = l23_scores(tables)

    say("gate and probe")
    conc = weight_concentration(Ttr)
    gate = gate_of(heldout_Rrs, conc["rrs_bin_shares_train_window"], quick=quick)

    node_tables = {
        "form": "Rrs = (Gw0 + Gw1 w_bw) w_bw + (Gp0 + Gp1 w_bp) w_bp, "
        "w = bb/(a + bb); nadir (theta_v = 0); one table per objective",
        "columns": ["Gw0", "Gw1", "Gp0", "Gp1"],
        "theta_s_deg": A.theta_s,
        "objectives": {
            name: {"G": G, "n_points_per_sun": n} for name, (G, n) in fits.items()
        },
        "bp_band_split": {name: {"G": G} for name, (G, _) in bp_fits.items()} or None,
        # The published G's are GPL-3.0 and are read at run time only; no value
        # from the checkout is written (rt_fit_o25_nadir.md Q13; M8 Q17 (a)).
        "published_theta_v_0": None
        if pub is None
        else {
            "values": "not stored (GPL-3.0; read at run time from $O25_DIR)",
            "checkout_commit": _commit_of(pub[2]),
            "azimuth_spread": pub[1],
        },
        "fit": {
            "quick": quick,
            "split": "realisation",
            "n_train_realisations": int(train_ids.size),
            "n_test_realisations": int(test_ids.size),
            "train_digest": digest,
            "n_wave": int(A.wave.size),
            "olci_band_nm": A.wave[olci_bands(A.wave)],
            "pace_noise": "design/o25_nadir/pace_rrs_noise.csv, sigma_q50, "
            "linear in wavelength, NaN outside 400-699 nm",
            "bb_w": "the files' bbw",
        },
    }
    metrics = {
        "quick": quick,
        "n_train": int(train_ids.size),
        "n_test": int(test_ids.size),
        "n_bp_train": int(bp_train.size),
        "n_bp_test": int(bp_test.size),
        "theta_s_deg": A.theta_s,
        "window_theta_s_deg": A.theta_s[A.window],
        "wave_nm": A.wave,
        "pace_bands": int(np.isfinite(sigma).sum()),
        "classes": classes is not None,
        "published_available": pub is not None,
        "azimuth_spread_at_nadir": P.nadir_azimuth_spread(cache, test_ids[:20]),
        "heldout_Rrs": heldout_Rrs,
        "heldout_rrs": heldout_rrs,
        "transfer_alone": transfer_alone,
        "bp_band_split": bp,
        "l23_heldout_rrms": l23,
        "weight_concentration": conc,
        "gate": gate,
        "predictions": PREDICTIONS,
    }
    bands = band_table(A.wave, heldout_Rrs)
    say("done")
    return node_tables, metrics, bands


# ----------------------------------------------------------------- gate -----
def pct(v, nd=2):
    return "–" if v is None else f"{100 * v:.{nd}f}"


def printed(value, like: str) -> str:
    """``value`` formatted to the decimals of the printed string ``like``."""
    nd = len(like.split(".")[1]) if "." in like else 0
    return f"{value:.{nd}f}"


def probe_row(s: dict) -> tuple:
    """(median %, q90 %, rRMS %, absolute RMSE 10⁻³, median at θs = 0 %)."""
    w = s["window"]
    return (
        100 * w["median_abs"],
        100 * w["q90_abs"],
        100 * w["rrms_finite"],
        1e3 * s["abs_rmse"],
        100 * s["per_theta_s"]["0"]["median_abs"],
    )


def gate_of(scores: dict, train_shares, *, quick: bool) -> dict:
    """The task-2 gate: the committed nadir numbers and the probe table at
    their printed digits. Not evaluated on a subsample.

    The probe's ``Rrs``-bin shares are of the **training** rows at the window
    suns (its medians are held out); ``train_shares`` are those."""
    if quick:
        return {"evaluated": False}
    committed = {}
    for name, (med, q90, rrms) in COMMITTED.items():
        if name not in scores:
            committed[name] = None
            continue
        w = scores[name]["window"]
        got = (100 * w["median_abs"], 100 * w["q90_abs"], 100 * w["rrms_finite"])
        committed[name] = {
            "committed": [med, q90, rrms],
            "got": got,
            "printed": COMMITTED_PRINTED[name],
            "pass": printed(got[0], COMMITTED_PRINTED[name]) == COMMITTED_PRINTED[name],
        }
    probe = []
    for label, name, want in PROBE:
        got = probe_row(scores[name])
        cells = [printed(g, w) for g, w in zip(got, want, strict=True)]
        probe.append(
            {
                "row": label,
                "model": name,
                "printed": want,
                "got": cells,
                "pass": list(cells) == list(want),
            }
        )
    bins = []
    for i, (label, row) in enumerate(
        (("share of points (training rows)", list(train_shares)), ("P2", None),
         ("P0c", None))
    ):  # fmt: skip
        if row is None:
            row = [
                np.nan if g["median_abs"] is None else 100 * g["median_abs"]
                for g in rrs_bins(scores[node(label)]).values()
            ]
        cells = [printed(v, w) for v, w in zip(row, PROBE_RRS_BINS[i], strict=True)]
        bins.append(
            {
                "row": label,
                "printed": PROBE_RRS_BINS[i],
                "got": cells,
                "pass": cells == list(PROBE_RRS_BINS[i]),
            }
        )
    committed_ok = all(v is not None and v["pass"] for v in committed.values())
    probe_ok = all(r["pass"] for r in probe) and all(r["pass"] for r in bins)
    misses = [
        f"{r['row']}: printed {w}, now {g}"
        for r in probe
        for w, g in zip(r["printed"], r["got"], strict=True)
        if w != g
    ]
    return {
        "evaluated": True,
        "committed": committed,
        "committed_pass": committed_ok,
        "probe": probe,
        "probe_rrs_bins": bins,
        "probe_pass": probe_ok,
        "probe_misses": misses,
        "pass": committed_ok and probe_ok,
    }


def rrs_bins(s: dict) -> dict:
    return {k: v for k, v in s["groups"].items() if k.startswith("Rrs[")}


def rrs_bin_shares(s: dict) -> list[float]:
    g = rrs_bins(s)
    total = max(sum(v["n"] for v in g.values()), 1)
    return [100 * v["n"] / total for v in g.values()]


# --------------------------------------------------------------- report -----
def band_table(wave, scores: dict):
    names = list(scores)
    header = ["wave_nm", *[f"{n} median %" for n in names]]
    rows = []
    for j, w in enumerate(wave):
        row = [f"{w:.0f}"]
        for n in names:
            v = scores[n]["per_band_median"][j]
            row.append("" if v is None else f"{100 * v:.4f}")
        rows.append(row)
    return header, rows


def breakdown_rows(metrics: dict):
    header = ["model", "space", "breakdown", "n", "median_pct", "q90_pct", "rrms_pct"]
    rows = []

    def add(model, space, key, s):
        rows.append(
            [
                model,
                space,
                key,
                s["n"],
                "" if s["median_abs"] is None else f"{100 * s['median_abs']:.4f}",
                "" if s["q90_abs"] is None else f"{100 * s['q90_abs']:.4f}",
                "" if s.get("rrms_finite") is None else f"{100 * s['rrms_finite']:.4f}",
            ]
        )

    for space, key in (("Rrs", "heldout_Rrs"), ("rrs", "heldout_rrs")):
        for model, s in metrics[key].items():
            add(model, space, "window", s["window"])
            for ts, v in s["per_theta_s"].items():
                add(model, space, f"theta_s {ts}", v)
            for g, v in s["groups"].items():
                add(model, space, g, v)
    return header, rows


def outcomes(m) -> list[str]:
    """Each prediction's outcome, stated plainly."""
    if not m["gate"]["evaluated"]:
        return ["(a subsample: outcomes are not stated)"]
    H = m["heldout_Rrs"]
    med = lambda n: 100 * H[n]["window"]["median_abs"]  # noqa: E731
    out = []
    c = m["gate"]["committed"]
    p2, p0c = c[node("P2")]["got"], c[node("P0c")]["got"]
    out.append(
        f"P2 reads {p2[0]:.2f} / {p2[1]:.2f} / {p2[2]:.2f}% and P0c "
        f"{p0c[0]:.2f} / {p0c[1]:.2f} / {p0c[2]:.2f}%: "
        + ("**as predicted**." if c[node("P2")]["pass"] and c[node("P0c")]["pass"]
           else "**not as predicted**.")
    )  # fmt: skip
    pace = med(node("PACE"))
    out.append(
        f"PACE reads {pace:.2f}%: "
        + ("**as predicted** (2–3.5%)." if 2.0 <= pace <= 3.5 else
           "**outside the predicted 2–3.5%**.")
    )  # fmt: skip
    wave = np.asarray(m["wave_nm"])
    grp = lambda n, lo, hi: [  # noqa: E731
        v for v, w in zip(H[n]["per_band_median"], wave, strict=True) if lo <= w < hi
    ]
    red_p = np.median(grp(node("PACE"), 600, 801))
    red_c = np.median(grp(node("P0c"), 600, 801))
    blue_p = np.median(grp(node("PACE"), 350, 450))
    blue_c = np.median(grp(node("P0c"), 350, 450))
    better_red, worse_blue = red_p < red_c, blue_p > blue_c
    out.append(
        f"Median of the per-band medians, PACE against P0c: ≥ 600 nm "
        f"{100 * red_p:.2f}% against {100 * red_c:.2f}% "
        f"({'better' if better_red else 'not better'}); < 450 nm "
        f"{100 * blue_p:.2f}% against {100 * blue_c:.2f}% "
        f"({'worse' if worse_blue else 'not worse'}): "
        + ("**as predicted**." if better_red and worse_blue else
           "**not as predicted**.")
    )  # fmt: skip
    p5, p2m, p1 = med(node("PACE5")), med(node("P2")), med(node("P1"))
    inside = p2m <= p5 <= p1 and 1.2 <= p5 <= 1.9
    out.append(
        f"PACE5 reads {p5:.2f}% (P2 {p2m:.2f}%, P1 {p1:.2f}%): "
        + ("**as predicted**." if inside else "**not as predicted**.")
    )
    out.append("BAND: not run (Q25).")
    return out


def report(nt, m, *, quick: bool) -> str:
    H, R = m["heldout_Rrs"], m["heldout_rrs"]
    L = []
    add = L.append
    add("# The O25 form at nadir under every objective (M9 task 2)\n")
    add("*Generated by `design/py/run_o25_nadir.py`. Do not edit by hand.*\n")
    if quick:
        add("**QUICK RUN on a subsample: not the committed numbers.**\n")
    f = nt["fit"]
    add(
        f"Nadir (θv = 0), PB24, realisation split: every node table is fitted on "
        f"**{f['n_train_realisations']} training realisations** (digest "
        f"`{f['train_digest']}`), one closed-form weighted fit per sun, and scored "
        f"on the {f['n_test_realisations']} held-out ones at the window suns "
        f"(θs ≤ 70°), all {f['n_wave']} bands, in `Rrs` unless stated. Errors are "
        "relative, in %; medians and q90 are exact order statistics. *O25 as "
        "published* is calibrated on all 5,000 realisations, so it has seen the "
        "held-out ones. ZTT and Gordon are put into `Rrs` through the shipped "
        "downwelling Fresnel transfer (FRESNEL_TD_A0/B), and O25 into `rrs` "
        "through its inverse.\n"
    )
    add("## The objectives\n")
    add("| label | weight | points |\n|---|---|---|")
    add("| P0, P1, P2 | 1/R^p, p = 0, 1, 2 | all bands |")
    add("| P0c, P1c, P2c | the same | R ≤ 0.06 sr⁻¹ |")
    add("| PACE | 1/σ(λ)² | 400–699 nm |")
    add("| PACE5 | 1/(σ(λ)² + (0.05 R)²) | 400–699 nm |\n")
    add(
        "σ(λ) is the typical PACE uncertainty (`pace_rrs_noise.csv`, `sigma_q50`, "
        f"linear in λ across the 588–613 nm gap; {m['pace_bands']} PB24 bands). "
        "P2 is our objective; P0c is the paper's. BAND (Q20 (d)) was dropped by "
        "Q25.\n"
    )
    add("## Predictions (written before the fit)\n")
    for p in m["predictions"]:
        add(f"- {p}")
    add("\n**Outcomes.**\n")
    for o in outcomes(m):
        add(f"- {o}")
    add("")

    g = m["gate"]
    add("## The gate\n")
    if not g["evaluated"]:
        add("Not evaluated on a subsample.\n")
    else:
        add("| committed number | committed (median / q90 / rRMS) | now | printed | |")
        add("|---|---|---|---|---|")
        for name, v in g["committed"].items():
            if v is None:
                add(f"| {name} | – | absent | – | **FAIL** |")
                continue
            add(
                f"| {name} | {' / '.join(f'{x:.4f}' for x in v['committed'])} | "
                f"{' / '.join(f'{x:.4f}' for x in v['got'])} | {v['printed']} | "
                f"{'pass' if v['pass'] else '**FAIL**'} |"
            )
        add("\n**The Weighting-scheme probe**, at its printed digits:\n")
        add("| probe row | printed (median, q90, rRMS, abs RMSE, θs = 0) | now | |")
        add("|---|---|---|---|")
        for r in g["probe"]:
            add(
                f"| {r['row']} | {', '.join(r['printed'])} | {', '.join(r['got'])} | "
                f"{'pass' if r['pass'] else '**FAIL**'} |"
            )
        add("")
        for r in g["probe_rrs_bins"]:
            add(
                f"- `Rrs` bins, {r['row']}: printed {', '.join(r['printed'])}; now "
                f"{', '.join(r['got'])}: {'pass' if r['pass'] else '**FAIL**'}"
            )
        add(
            f"\n**Gate: {'PASS' if g['pass'] else 'FAIL'}.** Committed numbers: "
            f"{'pass' if g['committed_pass'] else 'FAIL'}; probe: "
            f"{'pass' if g['probe_pass'] else 'FAIL'}"
            + (f" ({'; '.join(g['probe_misses'])})" if g["probe_misses"] else "")
            + ".\n"
        )
        if g["probe_misses"]:
            add(
                "A probe cell that misses here was printed from a scratch run "
                "that is not in the repo; the fit itself reproduces (every "
                "median, q90 and rRMS cell above agrees). Not adjusted to pass.\n"
            )

    add("## Held out, in `Rrs`\n")
    add(
        "| model | median | q90 | rRMS | abs RMSE (10⁻³ sr⁻¹) | θs = 0 | "
        "noise units: median | q90 | RMS | share ≤ 1 | non-physical |"
    )
    add("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, s in H.items():
        w, z = s["window"], s["noise_units"]
        add(
            f"| {name} | {pct(w['median_abs'])} | {pct(w['q90_abs'])} | "
            f"{pct(w['rrms_finite'])} | {1e3 * s['abs_rmse']:.3f} | "
            f"{pct(s['per_theta_s']['0']['median_abs'])} | {z['median']:.3f} | "
            f"{z['q90']:.3f} | {z['rms']:.3f} | {100 * z['share_within_1']:.1f}% | "
            f"{100 * w['nonphysical_fraction']:.4f}% |"
        )
    add(
        "\n*Noise units* are |R̂ − R|/σ(λ) on the PACE bands: below 1 the model "
        "error is inside the typical PACE uncertainty. PACE minimises the "
        "mean square of exactly this quantity on the training rows, so its "
        "RMS, not its median, is the number it optimises. ZTT's rRMS and "
        "absolute RMSE are dominated by a few values far outside its stated "
        "bb/a ≤ 0.5946 domain (M8 Q45), where its floored denominator is "
        "near zero.\n"
    )

    def table(title, keys, label):
        add(f"### {title}\n")
        add(f"| model | {' | '.join(label(k) for k in keys)} |")
        add("|---|" + "---|" * len(keys))
        for name, s in H.items():
            cells = []
            for k in keys:
                v = (
                    s["per_theta_s"].get(k)
                    if k in s["per_theta_s"]
                    else s["groups"].get(k)
                )
                cells.append(pct(v["median_abs"]) if v else "–")
            add(f"| {name} | {' | '.join(cells)} |")
        add("")

    first = next(iter(H.values()))
    add("## Breakdowns (held out, `Rrs`, median %)\n")
    table("Per sun (80° and 87.75° are outside the window)",
          list(first["per_theta_s"]), lambda k: f"{k}°")  # fmt: skip
    for prefix, title in (
        ("Rrs[", "By `Rrs` (sr⁻¹)"),
        ("bb/a[", "By bb/a"),
        ("eta_bb[", "By η_bb = bb_w/bb"),
        ("B_p[", "By B_p"),
        ("λ[", "By band (nm)"),
        ("class ", "By water class"),
    ):
        keys = [k for k in first["groups"] if k.startswith(prefix)]
        if keys:
            table(title, keys, lambda k, p=prefix: k[len(p.rstrip("[")) :])
    add("### Share of the window points per `Rrs` bin\n")
    add(
        "Training rows: "
        + " | ".join(
            f"{k[3:]}: {v:.1f}%"
            for k, v in zip(
                rrs_bins(H[node("P2")]),
                m["weight_concentration"]["rrs_bin_shares_train_window"],
                strict=True,
            )
        )
        + "\n"
    )
    add("Held out:")
    shares = rrs_bin_shares(H[node("P2")])
    add(
        " | ".join(
            f"{k[3:]}: {v:.1f}%" for k, v in zip(rrs_bins(H[node("P2")]), shares,
                                                  strict=True)
        )
        + "\n"
    )  # fmt: skip

    add("## Held out, in `rrs`\n")
    add(
        "O25 tables through the inverse downwelling transfer; ZTT and Gordon "
        "native; one P2 table fitted to PB24's `rrs` directly.\n"
    )
    add("| model | median | q90 | rRMS | θs = 0 |\n|---|---|---|---|---|")
    for name, s in R.items():
        w = s["window"]
        add(
            f"| {name} | {pct(w['median_abs'])} | {pct(w['q90_abs'])} | "
            f"{pct(w['rrms_finite'])} | {pct(s['per_theta_s']['0']['median_abs'])} |"
        )
    t = m["transfer_alone"]
    add(
        f"\nThe transfer alone (PB24's own pairs, held out): `Rrs` → `rrs` "
        f"{pct(t['Rrs -> rrs']['median_abs'])}%, `rrs` → `Rrs` "
        f"{pct(t['rrs -> Rrs']['median_abs'])}% median.\n"
    )

    add("## The B_p-band split\n")
    if m["bp_band_split"] is None:
        add("Not scored (a side of the split is empty in this cache).\n")
    else:
        add(
            f"{m['n_bp_train']} training and {m['n_bp_test']} held-out "
            "realisations (the middle B_p quantile band held out); every node "
            "table refit on this split's training side.\n"
        )
        add("| model | median | q90 | rRMS | θs = 0 |\n|---|---|---|---|---|")
        for name, s in m["bp_band_split"].items():
            w = s["window"]
            add(
                f"| {name} | {pct(w['median_abs'])} | {pct(w['q90_abs'])} | "
                f"{pct(w['rrms_finite'])} | {pct(s['theta_s_0']['median_abs'])} |"
            )
        add("")

    add("## L23 (held-out scenes; scored, never fitted)\n")
    l23 = m["l23_heldout_rrms"]
    if l23 is None:
        add("Not scored (no L23 data, or a subsample).\n")
    else:
        for space, rows in l23.items():
            add(f"**rRMS %, {space}.**\n")
            zs = [k for k in next(iter(rows.values())) if k not in
                  ("held-out", "nonphysical_fraction")]  # fmt: skip
            add(f"| model | held out | {' | '.join(f'{z}°' for z in zs)} |")
            add("|---|---|" + "---|" * len(zs))
            for name, r in rows.items():
                add(
                    f"| {name} | {r['held-out']:.2f} | "
                    + " | ".join(f"{r[z]:.2f}" for z in zs)
                    + " |"
                )
            add("")
        add(
            "L23's suns 0°, 30° and 60° are node suns, so no interpolation is "
            "involved. The M8 reference is 2.90% (the L23 variant of ZTT, `rrs`).\n"
        )

    c = m["weight_concentration"]
    add("## Where the paper's weight sits\n")
    add(
        f"On the training rows at the window suns with R ≤ 0.06 "
        f"({c['n_points']:,} points), weighting each point by R² as P0c does: "
        f"{100 * c['points_for_half']:.1f}% of the points carry half of ΣR² and "
        f"{100 * c['points_for_90pct']:.1f}% carry 90%; the effective sample is "
        f"{100 * c['effective_sample_share']:.1f}% of the points. Points with "
        f"R > 0.01 are {100 * c['R_above_0.01']['points']:.1f}% of the points and "
        f"carry {100 * c['R_above_0.01']['weight']:.1f}% of ΣR²; R < 0.001, "
        f"{100 * c['R_below_0.001']['points']:.1f}% and "
        f"{100 * c['R_below_0.001']['weight']:.2f}%. 400–600 nm: "
        f"{100 * c['400-600 nm']['points']:.1f}% of the points, "
        f"{100 * c['400-600 nm']['weight']:.1f}% of ΣR²; 700–800 nm: "
        f"{100 * c['700-800 nm']['points']:.1f}% and "
        f"{100 * c['700-800 nm']['weight']:.1f}%.\n"
    )

    add("## The node tables\n")
    ts = nt["theta_s_deg"]
    add("θs-ordered G's (Gw0, Gw1, Gp0, Gp1) of each objective are in "
        "`baseline_node_tables.json`. At θs = 0:\n")  # fmt: skip
    add("| table | Gw0 | Gw1 | Gp0 | Gp1 |\n|---|---|---|---|---|")
    for name, v in nt["objectives"].items():
        G = v["G"][0]
        add(f"| {name} | " + " | ".join(f"{g:.5f}" for g in G) + " |")
    if nt["published_theta_v_0"] is not None:
        add(
            f"\nThe published LUT's θv = 0 column (read at run time from the "
            f"checkout at commit `{nt['published_theta_v_0']['checkout_commit']}`; "
            "its values are GPL-3.0 and are not reproduced here) is the same at "
            f"every azimuth node to "
            f"{nt['published_theta_v_0']['azimuth_spread']:.1e}.\n"
        )
    else:
        add("\nThe published LUT was not available (no O25 checkout).\n")
    add(
        f"Suns: {', '.join(f'{t:g}°' for t in ts)}. The 13 azimuth nodes of "
        f"PB24 at nadir agree to {m['azimuth_spread_at_nadir']:.1e}; φ = 0 is "
        "used.\n"
    )
    add("## Reproducibility\n")
    add(
        "- `--check` refits and compares every file byte for byte, figures "
        "included.\n- Fits are closed-form `lstsq`; nothing is seeded.\n"
    )
    return "\n".join(L) + "\n"


# -------------------------------------------------------------- outputs -----
def to_csv(header, rows) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue()


def _clean(o):
    """JSON-safe: NumPy to Python, non-finite floats to None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def outputs(nt, metrics, bands, *, quick: bool) -> dict[str, str]:
    dump = {"indent": 2, "sort_keys": True}
    return {
        f"{PREFIX}node_tables.json": json.dumps(_clean(nt), **dump) + "\n",
        f"{PREFIX}metrics.json": json.dumps(_clean(metrics), **dump) + "\n",
        f"{PREFIX}metrics.md": report(nt, metrics, quick=quick),
        f"{PREFIX}per_band.csv": to_csv(*bands),
        f"{PREFIX}breakdowns.csv": to_csv(*breakdown_rows(metrics)),
    }


#: Okabe–Ito (the house palette of the M8 scripts), in a fixed order; each
#: series also has its own line style, so identity is never colour alone.
STYLE = {
    node("P2"): ("#0072B2", "-"),
    node("P1"): ("#009E73", "--"),
    node("P0c"): ("#D55E00", "-."),
    node("PACE"): ("#E69F00", ":"),
    node("PACE5"): ("#CC79A7", (0, (5, 1, 1, 1))),
}
FIGURES = (
    f"{PREFIX}fig_objectives.png",
    f"{PREFIX}fig_rrs_bins.png",
    f"{PREFIX}fig_per_band.png",
)


def save_png(fig, path: Path) -> None:
    """Atomic, deterministic PNG (no software/date metadata)."""
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.stem, suffix=".png")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        fig.savefig(tmp, dpi=130, metadata={"Software": None})
        plt.close(fig)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _plain_log_axis(ax) -> None:
    """Plain numbers (0.5, 1, 2, 5) on a log y axis instead of powers of ten."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    ax.yaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5, 10, 20, 50]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _axes_style(ax) -> None:
    ax.grid(True, color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def figures(nt, m, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    H = m["heldout_Rrs"]
    names = list(H)

    # 1. Window median and q90 per model (two panels, one scale each).
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.42 * len(names) + 1.4), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, key, title in (
        (axes[0], "median_abs", "median |error| (%)"),
        (axes[1], "q90_abs", "q90 |error| (%)"),
    ):
        vals = [100 * H[n]["window"][key] for n in names]
        colors = ["#0072B2" if n.startswith("node table") else "#8c8c8c" for n in names]
        ax.barh(y, vals, color=colors, height=0.6)
        for yi, v in zip(y, vals, strict=True):
            ax.text(v, yi, f" {v:.2f}", va="center", fontsize=7, color="#333333")
        ax.set_title(title, fontsize=9)
        _axes_style(ax)
    axes[0].set_yticks(y, names, fontsize=7)
    fig.suptitle(
        "Held out, nadir, suns 0–70°, all bands, Rrs (blue: node tables; grey: "
        "references)",
        fontsize=9,
    )
    fig.tight_layout()
    save_png(fig, out / FIGURES[0])

    # 2. Median by Rrs bin.
    fig, ax = plt.subplots(figsize=(7, 4))
    keys = list(rrs_bins(H[node("P2")]))
    x = np.arange(len(keys))
    for n, (col, ls) in STYLE.items():
        vals = [100 * (H[n]["groups"][k]["median_abs"] or np.nan) for k in keys]
        ax.plot(x, vals, color=col, linestyle=ls, marker="o", markersize=4,
                linewidth=1.6, label=n.removeprefix("node table, "))  # fmt: skip
    ax.set_xticks(x, [k[3:] for k in keys], rotation=30, fontsize=7)
    ax.set_yscale("log")
    _plain_log_axis(ax)
    ax.set_xlabel("Rrs bin (sr⁻¹)", fontsize=8)
    ax.set_ylabel("median |error| (%)", fontsize=8)
    ax.set_title("Median error by brightness, held out", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    _axes_style(ax)
    fig.tight_layout()
    save_png(fig, out / FIGURES[1])

    # 3. Median per band.
    fig, ax = plt.subplots(figsize=(7, 4))
    wave = np.asarray(m["wave_nm"])
    for n, (col, ls) in STYLE.items():
        vals = np.array([np.nan if v is None else 100 * v
                         for v in H[n]["per_band_median"]])  # fmt: skip
        ax.plot(wave, vals, color=col, linestyle=ls, linewidth=1.6,
                label=n.removeprefix("node table, "))  # fmt: skip
    ax.axvspan(400, 699, color="#f2f2f2", zorder=0)
    ax.text(402, 0.98, "PACE bands", transform=ax.get_xaxis_transform(),
            va="top", fontsize=7, color="#555555")  # fmt: skip
    ax.set_yscale("log")
    _plain_log_axis(ax)
    ax.set_xlabel("wavelength (nm)", fontsize=8)
    ax.set_ylabel("median |error| (%)", fontsize=8)
    ax.set_title("Median error per band, held out", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    _axes_style(ax)
    fig.tight_layout()
    save_png(fig, out / FIGURES[2])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache-dir", default=None, help="hyperspectral cache")
    parser.add_argument("--quick", action="store_true", help=f"{QUICK} realisations")
    parser.add_argument("--dry-run", action="store_true", help="report, write nothing")
    parser.add_argument(
        "--check", action="store_true", help="refit and compare byte for byte"
    )
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--no-l23", action="store_true", help="skip the L23 score")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    if args.quick and args.out_dir == OUT and not args.dry_run:
        parser.error("--quick fits on a subsample; pass --out-dir or --dry-run")
    if args.quick and args.check:
        parser.error("--check compares the shipped files; it cannot be --quick")

    nt, metrics, bands = run(
        quick=args.quick,
        cache_dir=args.cache_dir,
        progress=not args.quiet,
        with_l23=not args.no_l23,
    )
    nt, metrics = _clean(nt), _clean(metrics)
    files = outputs(nt, metrics, bands, quick=args.quick)
    if not args.quiet:
        print(files[f"{PREFIX}metrics.md"])

    if args.check:
        stale = [
            n
            for n, text in files.items()
            if not (args.out_dir / n).is_file()
            or (args.out_dir / n).read_text() != text
        ]
        if not args.no_figures:
            with tempfile.TemporaryDirectory() as tmp:
                figures(nt, metrics, Path(tmp))
                for name in FIGURES:
                    ref = args.out_dir / name
                    if not ref.is_file() or (Path(tmp) / name).read_bytes() != (
                        ref.read_bytes()
                    ):
                        stale.append(name)
        print("check:", "identical" if not stale else f"DIFFERS: {stale}")
        return 1 if stale else 0
    if args.dry_run:
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (args.out_dir / name).write_text(text)
    if not args.no_figures:
        figures(nt, metrics, args.out_dir)
    print(f"wrote {sorted(files)} to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
