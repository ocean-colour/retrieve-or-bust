#!/usr/bin/env python
"""
The acceptance gate of "O25 (PB24_nadir)" -- M9 task 6,
``claude_prompts/RT/rt_fit_o25_nadir.md``.

The shipped model (``robust.rt.o25.Rrs_o25_nadir`` / ``rrs_o25_nadir``, the
constants of task 5) is scored exactly as task 2 scored the node tables: the
scoring, breakdowns and L23 code are ``run_o25_nadir.py``'s own functions,
imported, so task 2's committed files stay byte-identical. Beside it, the P2
node table it replaces (refit here; it must reproduce task 2's numbers to the
last digit), O25 as published (the θv = 0 column, in sample) and ZTT
(PB24_nadir).

- **The gate** (Q10 as relaxed by Q18, restated by Q30 (a)), at nadir, suns
  0-70°, realisation split held out, all 451 bands, in ``Rrs``: window
  median ≤ 1.21% and θs = 0 median ≤ 1.21% (each also within 0.05 pp of the
  node table's); q90 ≤ 4%; no non-physical value; L23 held-out rRMS below
  2.90% pooled and at each of 0°/30°/60°. No tuning to pass.
- **Reported, never gated:** ``rrs`` (through the shipped downwelling
  transfer, as the package's ``rrs_o25_nadir`` does), 80° and 87.75°, the
  B_p-band split (the shipped form refit on that split's own training side),
  every breakdown, the error in PACE noise units.

The model is evaluated through the package (float64), not re-implemented.

Writes ``design/o25_nadir/acceptance_{metrics.json, metrics.md,
breakdowns.csv, per_band.csv, fig_per_sun.png}``.

    python design/py/accept_o25_nadir.py
    python design/py/accept_o25_nadir.py --check
    python design/py/accept_o25_nadir.py --quick --out-dir /tmp/x
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ceilings_o25_nadir as CE  # noqa: E402
import run_o25_nadir as R  # noqa: E402

from robust.pace import noise as N  # noqa: E402
from robust.rt import conventions as C  # noqa: E402
from robust.rt import o25 as O25  # noqa: E402
from robust.rt import validation as V  # noqa: E402
from robust.rt.data import pb24 as P  # noqa: E402
from robust.rt.data import pb24_cache as PC  # noqa: E402
from robust.rt.types import Geometry, IOPs  # noqa: E402

OUT = R.OUT
PREFIX = "acceptance_"
SHIPPED = O25.O25_PB24_NADIR_NAME
NODE = R.node("P2")
PUBLISHED = R.PUBLISHED
ZTT = R.ZTT
FIGURE = f"{PREFIX}fig_per_sun.png"

#: Q30 (a).
GATE_MEDIAN_MAX = 0.0121
GATE_TOL_PP = 0.05
GATE_Q90_MAX = 0.04
GATE_L23_MAX = 2.90  # rRMS %, pooled and per sun

#: Written before the run (from task 3's P2 cubic, θs = 0 exact).
PREDICTIONS = (
    "Window median 1.165% and q90 3.78% (task 3's P2 cubic, θs = 0 exact), "
    "θs = 0 median 1.163% (the node table's: the constraint makes them equal); "
    "the gate passes on PB24.",
    "L23 held out within 0.05 pp of the P2 node table (1.45% pooled; 0.86 / "
    "1.12 / 2.07% at 0° / 30° / 60°): every L23 sun is a node sun, where the "
    "cubic differs from the table by at most 0.04 pp on PB24.",
    "rrs (shipped downwelling transfer) within 0.05 pp of the node table's "
    "1.68%; 80° and 87.75° about +0.96 and +1.62 pp worse than the table "
    "(task 3); the B_p-band split within 0.05 pp of the node table's 0.96%.",
)


# --------------------------------------------------------------- the model --
def shipped_Rrs(T: P.NadirBatch, coeffs=O25.O25_PB24_NADIR_LEGENDRE) -> np.ndarray:
    """``(n, S, W)`` ``Rrs`` through :func:`robust.rt.o25.Rrs_o25_nadir`.

    The IOPs are ``(n, 1, W)`` and the suns ``(1, S)``; the model broadcasts.
    The DomainWarning for 80° and 87.75° is expected and silenced."""
    import jax.numpy as jnp

    iops, geom = _inputs(T)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", C.DomainWarning)
        out = O25.Rrs_o25_nadir(iops, None, geom, coeffs=coeffs)
    return np.asarray(jnp.broadcast_to(out, T.shape), dtype=np.float64)


def shipped_rrs(T: P.NadirBatch) -> np.ndarray:
    """``(n, S, W)`` ``rrs`` through :func:`robust.rt.o25.rrs_o25_nadir`
    (its default transfer, with PB24's diffuse fraction)."""
    import jax.numpy as jnp

    iops, geom = _inputs(T, H=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", C.DomainWarning)
        out = O25.rrs_o25_nadir(iops, None, geom)
    return np.asarray(jnp.broadcast_to(out, T.shape), dtype=np.float64)


def _inputs(T: P.NadirBatch, *, H=False):
    import jax.numpy as jnp

    iops = IOPs(
        a=jnp.asarray(T.a[:, None, :]),
        bb_w=jnp.asarray(T.bb_w[:, None, :]),
        bb_p=jnp.asarray(T.bb_p[:, None, :]),
    )
    th = jnp.asarray(T.theta_s[None, :])
    zero = jnp.zeros_like(th)
    geom = Geometry(
        theta_s=th,
        theta_v=zero,
        dphi=zero,
        diffuse_fraction=jnp.asarray(T.H) if H else None,
    )
    return iops, geom


def refit_shipped_form(Ttr: P.NadirBatch, mu_range) -> np.ndarray:
    """The shipped form (P2, cubic, θs = 0 exact) refit on other training
    rows: task 5's fit, ``(4, 4)`` Legendre coefficients."""
    w = O25.o25_objective_weights("P2", Ttr.Rrs)
    Rs, qs, G_node = CE.sun_factors(Ttr, w)
    lo, hi = mu_range
    t = (2.0 * CE.mu_of(Ttr.theta_s) - (lo + hi)) / (hi - lo)
    return CE.fit_poly(Rs, qs, G_node, t, Ttr.window, 3, "exact")


# --------------------------------------------------------------------- L23 --
def l23_scores(node_G, theta_s) -> dict | None:
    """The shipped model and the P2 node table on L23's held-out scenes, in
    ``Rrs`` and in ``rrs`` (nadir constants), as task 2 scored them."""
    import jax.numpy as jnp

    from robust.rt.data import l23 as L

    try:
        batch = L.load_batch()
    except Exception:  # noqa: BLE001  - the L23 files are absent
        return None
    held = np.asarray(L.make_splits(batch).scene_test)
    zen = np.asarray(batch.zenith)
    truth = np.asarray(batch.Rrs, dtype=np.float64)
    rows = tuple(
        (float(t), *(float(g) for g in node_G[k])) for k, t in enumerate(theta_s)
    )
    preds = {
        SHIPPED: np.asarray(
            O25.Rrs_o25_nadir(batch.iops, None, batch.geometry), dtype=np.float64
        ),
        NODE: np.asarray(
            O25.Rrs_o25(batch.iops, None, batch.geometry, coeffs=rows),
            dtype=np.float64,
        ),
    }
    Rrs = V.l23_zenith_scores(preds, truth, held, zen, L.ZENITHS)
    t_rrs = np.asarray(C.Rrs_to_rrs(jnp.asarray(truth)), dtype=np.float64)
    p_rrs = {
        k: np.asarray(C.Rrs_to_rrs(jnp.asarray(v)), dtype=np.float64)
        for k, v in preds.items()
    }
    rrs = V.l23_zenith_scores(p_rrs, t_rrs, held, zen, L.ZENITHS)
    return {"Rrs": Rrs, "rrs (nadir constants)": rrs, "zeniths": list(L.ZENITHS)}


# -------------------------------------------------------------------- gate --
def gate_of(m: dict) -> dict:
    """The Q30 (a) gate on the held-out ``Rrs`` scores and L23."""
    s, n = m["heldout_Rrs"][SHIPPED], m["heldout_Rrs"][NODE]
    win, z0 = s["window"]["median_abs"], s["per_theta_s"]["0"]["median_abs"]
    nwin, nz0 = n["window"]["median_abs"], n["per_theta_s"]["0"]["median_abs"]
    tol = GATE_TOL_PP / 100
    clauses = {
        "window median ≤ 1.21%": win <= GATE_MEDIAN_MAX,
        "window median within 0.05 pp of the node table": win <= nwin + tol,
        "θs = 0 median ≤ 1.21%": z0 <= GATE_MEDIAN_MAX,
        "θs = 0 median within 0.05 pp of the node table": z0 <= nz0 + tol,
        "q90 ≤ 4%": s["window"]["q90_abs"] <= GATE_Q90_MAX,
        "no non-physical value (every sun)": all(
            v["nonphysical_fraction"] == 0 for v in s["per_theta_s"].values()
        ),
    }
    l23 = m["l23_heldout_rrms"]
    if l23 is None:
        clauses["L23 (not evaluated: no data)"] = None
    else:
        row = l23["Rrs"][SHIPPED]
        clauses["L23 pooled < 2.90%"] = row["held-out"] < GATE_L23_MAX
        for z in l23["zeniths"]:
            clauses[f"L23 at {z:g}° < 2.90%"] = row[f"{z}"] < GATE_L23_MAX
        clauses["L23 no non-physical value"] = row["nonphysical_fraction"] == 0
    evaluated = not m["quick"] and l23 is not None
    return {
        "evaluated": evaluated,
        "clauses": clauses,
        "pass": evaluated and all(clauses.values()),
    }


# --------------------------------------------------------------------- run --
def run(*, quick: bool, cache_dir=None, progress=True, with_l23=True) -> dict:
    import jax

    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "accept_o25_nadir evaluates the package model and needs float64 "
            "(JAX_ENABLE_X64=1 before JAX is imported, or jax_enable_x64 on)"
        )
    t0 = time.time()

    def say(msg):
        if progress:
            print(f"[{time.time() - t0:5.0f} s] {msg}", flush=True)

    cache = PC.open_cache(cache_dir)
    all_ids = np.asarray(cache.realisations, dtype=int)
    train_ids, test_ids = R.split_ids("realisation", quick)
    bp_train, bp_test = R.split_ids("bp_band", quick)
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

    say("the P2 node table (refit) and the shipped model")
    node_G, _ = R.fit_table(Ttr, "P2", sigma)
    pub = R.published_nodes(A.theta_s)
    Rrs_preds = {SHIPPED: shipped_Rrs(Tte), NODE: R.predict(node_G, Tte)}
    if pub is not None:
        Rrs_preds[PUBLISHED] = R.predict(pub[0], Tte)
    z_rrs = R.ztt_rrs(Tte)
    Rrs_preds[ZTT] = R.to_Rrs(Tte, z_rrs)
    say("scoring (Rrs)")
    heldout_Rrs = {
        k: R.score(v, Tte.Rrs, Tte, sigma, classes) for k, v in Rrs_preds.items()
    }

    say("scoring (rrs)")
    rrs_preds = {SHIPPED: shipped_rrs(Tte)}
    script_rrs = R.to_rrs(Tte, Rrs_preds[SHIPPED])
    package_vs_script = float(np.max(np.abs(rrs_preds[SHIPPED] / script_rrs - 1.0)))
    for k in (NODE, PUBLISHED):
        if k in Rrs_preds:
            rrs_preds[k] = R.to_rrs(Tte, Rrs_preds[k])
    rrs_preds[ZTT] = z_rrs
    heldout_rrs = {
        k: R.score(v, Tte.rrs, Tte, sigma, full=False) for k, v in rrs_preds.items()
    }

    bp = None
    if bp_train.size and bp_test.size:
        say("the B_p-band split (both forms refit on its own training side)")
        Btr, Bte = A.take(bp_train), A.take(bp_test)
        bp_coef = refit_shipped_form(Btr, O25.O25_PB24_NADIR_MU_RANGE)
        bp_node, _ = R.fit_table(Btr, "P2", sigma)
        winb = Bte.window[None, :, None]
        bp = {"coefficients": bp_coef}
        for name, pred in (
            (SHIPPED, shipped_Rrs(Bte, coeffs=bp_coef)),
            (NODE, R.predict(bp_node, Bte)),
        ):
            bp[name] = {
                "window": V.error_stats(pred, Bte.Rrs, winb),
                "theta_s_0": V.error_stats(pred[:, 0], Bte.Rrs[:, 0]),
            }

    l23 = None
    if with_l23 and not quick:
        say("L23 (scored, never fitted)")
        l23 = l23_scores(node_G, A.theta_s)

    committed = json.loads((OUT / "baseline_metrics.json").read_text())
    reproduces = None
    if not quick and digest == O25.O25_PB24_NADIR_TRAINING_DIGEST:
        old = committed["heldout_Rrs"][NODE]
        reproduces = (
            R._clean(heldout_Rrs[NODE]["window"]) == old["window"]
            and R._clean(heldout_Rrs[NODE]["per_theta_s"]) == old["per_theta_s"]
        )

    metrics = {
        "quick": quick,
        "n_train": int(train_ids.size),
        "n_test": int(test_ids.size),
        "n_bp_train": int(bp_train.size),
        "n_bp_test": int(bp_test.size),
        "train_digest": digest,
        "shipped_training_digest": O25.O25_PB24_NADIR_TRAINING_DIGEST,
        "theta_s_deg": A.theta_s,
        "window_theta_s_deg": A.theta_s[A.window],
        "wave_nm": A.wave,
        "classes": classes is not None,
        "published_available": pub is not None,
        "node_table_reproduces_task2": reproduces,
        "rrs_package_vs_script_transfer_max_rel": package_vs_script,
        "heldout_Rrs": heldout_Rrs,
        "heldout_rrs": heldout_rrs,
        "bp_band_split": bp,
        "l23_heldout_rrms": l23,
        "predictions": PREDICTIONS,
    }
    metrics = R._clean(metrics)
    metrics["gate"] = gate_of(metrics)
    say("done")
    return metrics


# ------------------------------------------------------------------ report --
def pct(v, nd=2):
    return R.pct(v, nd)


def report(m: dict) -> str:
    s, n = m["heldout_Rrs"][SHIPPED], m["heldout_Rrs"][NODE]
    g = m["gate"]
    models = list(m["heldout_Rrs"])
    L = [
        f"# {SHIPPED}: the acceptance gate (M9 task 6)",
        "",
        "*Generated by `design/py/accept_o25_nadir.py`. Do not edit by hand. "
        "Every number is in `acceptance_metrics.json`.*",
        "",
        f"Held out: the realisation split's {m['n_test']} test realisations "
        f"(the model was fitted on the {m['n_train']} training ones, digest "
        f"`{m['shipped_training_digest']}`), nadir, all {len(m['wave_nm'])} "
        "bands, `Rrs`, median |relative error| in % unless stated; window "
        "suns 0–70°. The shipped model is evaluated through the package "
        "(`robust.rt.o25.Rrs_o25_nadir`, float64). Scoring, breakdowns and "
        "L23 are `run_o25_nadir.py`'s own functions.",
        "",
        "## Predictions (written before the run)",
        "",
        *[f"- {p}" for p in m["predictions"]],
        "",
        "## The gate (Q30 (a))",
        "",
    ]
    if not g["evaluated"]:
        L.append("**Not evaluated** (`--quick`, or no L23 data).")
    else:
        L.append(f"**{'PASS' if g['pass'] else 'FAIL'}.**")
    L += ["", "| clause | value | result |", "|---|---|---|"]
    l23 = m["l23_heldout_rrms"]
    values = {
        "window median ≤ 1.21%": pct(s["window"]["median_abs"], 3),
        "window median within 0.05 pp of the node table": (
            f"{pct(s['window']['median_abs'], 3)} vs "
            f"{pct(n['window']['median_abs'], 3)} + 0.05"
        ),
        "θs = 0 median ≤ 1.21%": pct(s["per_theta_s"]["0"]["median_abs"], 3),
        "θs = 0 median within 0.05 pp of the node table": (
            f"{pct(s['per_theta_s']['0']['median_abs'], 3)} vs "
            f"{pct(n['per_theta_s']['0']['median_abs'], 3)} + 0.05"
        ),
        "q90 ≤ 4%": pct(s["window"]["q90_abs"], 2),
        "no non-physical value (every sun)": "max share "
        + f"{max(v['nonphysical_fraction'] for v in s['per_theta_s'].values()):g}",
    }
    if l23 is not None:
        row = l23["Rrs"][SHIPPED]
        values["L23 pooled < 2.90%"] = f"{row['held-out']:.2f}"
        for z in l23["zeniths"]:
            values[f"L23 at {z:g}° < 2.90%"] = f"{row[f'{z}']:.2f}"
        values["L23 no non-physical value"] = f"{row['nonphysical_fraction']:g}"
    for clause, ok in g["clauses"].items():
        verdict = "–" if ok is None else ("pass" if ok else "**FAIL**")
        L.append(f"| {clause} | {values.get(clause, '–')} | {verdict} |")
    rep = m["node_table_reproduces_task2"]
    L += [
        "",
        "The node table refit here reproduces task 2's committed scores "
        + (
            "exactly (window and every sun)."
            if rep
            else "– not compared."
            if rep is None
            else "**not exactly** (see the JSON)."
        ),
        "",
        "## Held out, every model",
        "",
        "| model | space | median | q90 | rRMS | abs. RMSE (10⁻³ sr⁻¹) | θs = 0 "
        "| 80° | 87.75° | noise units: median / share ≤ 1σ |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for space, key in (("Rrs", "heldout_Rrs"), ("rrs", "heldout_rrs")):
        for name, v in m[key].items():
            w, p = v["window"], v["per_theta_s"]
            nu = v["noise_units"]
            L.append(
                f"| {name} | {space} | {pct(w['median_abs'])} | "
                f"{pct(w['q90_abs'])} | {pct(w['rrms_finite'])} | "
                f"{1e3 * v['abs_rmse']:.2f} | {pct(p['0']['median_abs'])} | "
                f"{pct(p['80']['median_abs'])} | {pct(p['87.75']['median_abs'])} "
                f"| {nu['median']:.3f} / {100 * nu['share_within_1']:.1f}% |"
            )
    L += [
        "",
        f"*`rrs` of the shipped model is through `rrs_o25_nadir`'s default "
        "transfer (the shipped downwelling Fresnel pair with PB24's H); it "
        "equals task 2's NumPy transfer to "
        f"{m['rrs_package_vs_script_transfer_max_rel']:.1e} (relative). "
        "ZTT's rRMS is set by values far outside its bb/a domain; see "
        "`baseline_metrics.md`.*",
        "",
        "## Per sun (`Rrs`, median %)",
        "",
        "| model | " + " | ".join(f"{t:g}°" for t in m["theta_s_deg"]) + " |",
        "|---|" + "---|" * len(m["theta_s_deg"]),
    ]
    for name in models:
        p = m["heldout_Rrs"][name]["per_theta_s"]
        L.append(
            f"| {name} | "
            + " | ".join(pct(p[f"{t:g}"]["median_abs"], 3) for t in m["theta_s_deg"])
            + " |"
        )
    groups = [k for k in s["groups"] if not k.startswith("class")]
    classes = sorted(
        (k for k in s["groups"] if k.startswith("class")),
        key=lambda k: int(k.split()[1]),
    )
    L += [
        "",
        "## Breakdowns (`Rrs`, median %, window suns)",
        "",
        "| group | share | " + " | ".join(models) + " |",
        "|---|---|" + "---|" * len(models),
    ]
    total = s["window"]["n"]
    for k in groups + classes:
        cells = [
            pct(m["heldout_Rrs"][name]["groups"][k]["median_abs"]) for name in models
        ]
        share = 100 * s["groups"][k]["n"] / total
        L.append(f"| {k} | {share:.1f}% | " + " | ".join(cells) + " |")
    L += ["", "## The B_p-band split (each form refit on its own training side)", ""]
    bp = m["bp_band_split"]
    if bp is None:
        L.append("Not scored (no B_p-band test side in these data).")
    else:
        L += [
            f"{m['n_bp_train']} training, {m['n_bp_test']} held-out realisations.",
            "",
            "| model | window median | q90 | θs = 0 |",
            "|---|---|---|---|",
        ]
        for name in (SHIPPED, NODE):
            v = bp[name]
            L.append(
                f"| {name} | {pct(v['window']['median_abs'])} | "
                f"{pct(v['window']['q90_abs'])} | "
                f"{pct(v['theta_s_0']['median_abs'])} |"
            )
    L += ["", "## L23 (held-out scenes; scored, never fitted)", ""]
    if l23 is None:
        L.append("Not scored (no L23 data, or `--quick`).")
    else:
        zs = l23["zeniths"]
        for space in ("Rrs", "rrs (nadir constants)"):
            rows = l23[space]
            L += [
                f"**rRMS %, {space}.**",
                "",
                "| model | held out | " + " | ".join(f"{z:g}°" for z in zs) + " |",
                "|---|---|" + "---|" * len(zs),
            ]
            for name, row in rows.items():
                L.append(
                    f"| {name} | {row['held-out']:.2f} | "
                    + " | ".join(f"{row[f'{z}']:.2f}" for z in zs)
                    + " |"
                )
            L.append("")
        L.append(
            "L23's suns are node suns of PB24, so the node table needs no "
            "interpolation there. The bar is 2.90% (the L23 variant of ZTT)."
        )
    L += [
        "",
        "## Reproducibility",
        "",
        "- `--check` reruns and compares every file byte for byte, the figure "
        "included.",
        "",
    ]
    return "\n".join(L)


def outputs(m: dict) -> dict[str, str]:
    dump = {"indent": 2, "sort_keys": True}
    bands = R.band_table(m["wave_nm"], m["heldout_Rrs"])
    return {
        f"{PREFIX}metrics.json": json.dumps(m, **dump) + "\n",
        f"{PREFIX}metrics.md": report(m),
        f"{PREFIX}breakdowns.csv": R.to_csv(*R.breakdown_rows(m)),
        f"{PREFIX}per_band.csv": R.to_csv(*bands),
    }


# ------------------------------------------------------------------ figure --
STYLE = {
    SHIPPED: ("#0072B2", "-", "o"),
    NODE: ("#009E73", "--", "s"),
    PUBLISHED: ("#D55E00", "-.", "^"),
    ZTT: ("#CC79A7", ":", "D"),
}


def figure(m: dict, out: Path) -> None:
    """Per-sun held-out median (``Rrs``) for every model; the window shaded."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = np.asarray(m["theta_s_deg"])
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.axvspan(-2, 72, color="#f2f2f2", zorder=0)
    ax.text(35, 0.95, "fitted window (0–70°)", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, color="#555555")  # fmt: skip
    for name, (color, ls, marker) in STYLE.items():
        if name not in m["heldout_Rrs"]:
            continue
        p = m["heldout_Rrs"][name]["per_theta_s"]
        y = [100 * p[f"{t:g}"]["median_abs"] for t in th]
        ax.plot(th, y, color=color, linestyle=ls, marker=marker, markersize=5,
                linewidth=2, label=name)  # fmt: skip
    ax.set_yscale("log")
    R._plain_log_axis(ax)
    ax.hlines(100 * GATE_MEDIAN_MAX, -2, 72, color="#555555", linewidth=0.8)
    ax.text(1, 100 * GATE_MEDIAN_MAX, " 1.21% gate", va="bottom", fontsize=8,
            color="#555555")  # fmt: skip
    ax.set_xlabel("solar zenith θs (°)")
    ax.set_ylabel("median |relative error|, Rrs (%)")
    ax.set_xlim(-2, 90)
    R._axes_style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.9))
    fig.tight_layout()
    R.save_png(fig, out / FIGURE)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--no-l23", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    if args.quick and args.out_dir == OUT:
        parser.error("--quick fits on a subsample; pass --out-dir")
    if args.quick and args.check:
        parser.error("--check compares the committed files; it cannot be --quick")
    m = run(
        quick=args.quick,
        cache_dir=args.cache_dir,
        progress=not args.quiet,
        with_l23=not args.no_l23,
    )
    files = outputs(m)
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
                figure(m, Path(tmp))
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
        figure(m, args.out_dir)
    print(f"wrote {sorted(files)} to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
