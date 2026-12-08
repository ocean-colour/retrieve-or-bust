#!/usr/bin/env python
"""
Fit "O25 (PB24_nadir)" -- M9 task 5, ``claude_prompts/RT/rt_fit_o25_nadir.md``.

The model JXP chose in task 4 (Q27-Q32): the published four-coefficient O25
form (Pitarch et al. 2025, *Remote Sens. Environ.* **329**, 114920),

    Rrs = (Gw0 + Gw1 ω_w) ω_w + (Gp0 + Gp1 ω_p) ω_p,

at θv = 0, wavelength-independent, with no phase-function input, and two
changes from the paper:

- **the objective** is P2, relative least squares (w = 1/Rrs², every band;
  Q27 (a));
- **the G's are cubics** in µ = cos θs_w (θs_w = asin(sin θs / 1.34)), as a
  Legendre series in t = (2µ − µ₇₀ − µ₀)/(µ₀ − µ₇₀), fitted jointly to the
  eight window suns 0-70° (Q28 (a)), with the θs = 0 G's constrained to
  equal their per-node fit exactly (Q29 (d)).

The fit is task 3's (``ceilings_o25_nadir.py``: ``sun_factors`` and
``fit_poly``) on the realisation split's 4,000 training realisations, all 451
bands, the files' own bb_w (Q9). It is closed form: each sun's weighted
problem reduced to its 4 × 4 QR factor, the polynomial fitted to those, and
the θs = 0 constraint by the null-space method.

Writes to ``design/o25_nadir/``:

- ``pb24_nadir_coefficients.json`` -- the 16 Legendre coefficients, the µ
  range, the per-node G's beside the polynomial's, provenance and the
  training digest (the leak guard). ``robust.rt.o25`` ships these numbers
  and a test checks they are equal.
- ``pb24_nadir_probes.json`` -- seeded held-out (realisation, sun, band)
  points with every input and the model's ``Rrs`` and ``rrs``, so the tests
  re-evaluate the package model without the data.
- ``pb24_nadir_fit.md`` -- a short generated report. Held-out scores are
  task 6's.

Nothing from the GPL-3.0 O25 checkout is read or written.

    python design/py/fit_o25_nadir.py
    python design/py/fit_o25_nadir.py --check
    python design/py/fit_o25_nadir.py --quick --out-dir /tmp/x
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ceilings_o25_nadir as CE  # noqa: E402
import run_o25_nadir as R  # noqa: E402

from robust.rt import conventions as C  # noqa: E402
from robust.rt import o25 as O25  # noqa: E402
from robust.rt.data import pb24 as P  # noqa: E402
from robust.rt.data import pb24_cache as PC  # noqa: E402

OUT = R.OUT
PREFIX = "pb24_nadir_"
NAME = "O25 (PB24_nadir)"
#: Q27 (a), Q28 (a), Q29 (d).
OBJECTIVE = "P2"
DEGREE = 3
THETA0 = "exact"
G_NAMES = ("Gw0", "Gw1", "Gp0", "Gp1")
#: The date the shipped constants were fitted (fixed, so ``--check`` is
#: byte-identical on another day).
FIT_DATE = "2026-12-07"
PROBE_SEED = 2512
N_PROBES = 30
CITATION = (
    "Pitarch, J., et al. (2025), Remote Sens. Environ. 329, 114920 (the "
    "form, Eqs. 3-4); coefficients fitted here on PB24 (Pitarch et al. "
    "2025a), not the published LUTs"
)


def legendre_t(theta_s, mu_range) -> np.ndarray:
    """``t`` of each sun: µ = cos θs_w mapped to [−1, 1] over ``mu_range``."""
    lo, hi = mu_range
    return (2.0 * CE.mu_of(theta_s) - (lo + hi)) / (hi - lo)


def task3_coefficients(path: Path):
    """Task 3's (P2, cubic, θs = 0 exact) row of ``poly_coefficients.csv``,
    ``(4, 4)``, or ``None`` if the file is absent. Printed to 13 significant
    digits."""
    if not path.is_file():
        return None
    rows = {}
    lines = path.read_text().splitlines()
    head = lines[0].split(",")
    for line in lines[1:]:
        cell = dict(zip(head, line.split(","), strict=True))
        if (cell["objective"], cell["degree"], cell["theta0"]) == (
            OBJECTIVE,
            str(DEGREE),
            THETA0,
        ):
            rows[cell["G"]] = [float(cell[f"c{i}"]) for i in range(DEGREE + 1)]
    return np.array([rows[g] for g in G_NAMES]) if len(rows) == 4 else None


def probes(Tte, coef, mu_range) -> list[dict]:
    """Seeded held-out points: inputs, G's, and the model in ``Rrs`` and
    (through the shipped downwelling transfer with PB24's H) ``rrs``.

    The suns cycle through all ten nodes, so 80° and 87.75° (extrapolation)
    are included."""
    rng = np.random.default_rng(PROBE_SEED)
    rows = rng.integers(0, Tte.ids.size, N_PROBES)
    bands = rng.integers(0, Tte.wave.size, N_PROBES)
    suns = np.arange(N_PROBES) % Tte.theta_s.size
    t = legendre_t(Tte.theta_s, mu_range)
    G = CE.eval_poly(coef, t)  # (S, 4)
    w_bw, w_bp = O25.o25_albedos(Tte.a, Tte.bb_w, Tte.bb_p)
    # The shipped downwelling transfer (C.NADIR_TRANSFER_SHIPPED_TD), the one
    # task 2's ``rrs`` scores use.
    A0, Bc = C.FRESNEL_TD_A0, C.FRESNEL_TD_B
    out = []
    for r, k, w in zip(rows, suns, bands, strict=True):
        r, k, w = int(r), int(k), int(w)
        Rrs = float(O25.Rrs_o25_nodes(G[k], w_bw[r, w], w_bp[r, w]))
        H = float(Tte.H[r, k, w])
        rrs = float(
            C.invert_nadir_transfer(
                np.array([[[Rrs]]]),
                np.array([Tte.theta_s[k]]),
                np.array([[[H]]]),
                A0,
                Bc,
                True,
            )[0, 0, 0]
        )
        out.append(
            {
                "realisation": int(Tte.ids[r]),
                "theta_s": float(Tte.theta_s[k]),
                "wave_nm": float(Tte.wave[w]),
                "a": float(Tte.a[r, w]),
                "bb_w": float(Tte.bb_w[r, w]),
                "bb_p": float(Tte.bb_p[r, w]),
                "H": H,
                "G": [float(v) for v in G[k]],
                "Rrs_model": Rrs,
                "rrs_model": rrs,
                "Rrs_PB24": float(Tte.Rrs[r, k, w]),
                "rrs_PB24": float(Tte.rrs[r, k, w]),
            }
        )
    return out


def run(*, quick: bool, cache_dir=None, progress=True) -> dict:
    """Load, fit, and assemble the coefficients and probes."""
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
    mu = CE.mu_of(A.theta_s)
    mu_range = (float(mu[A.window].min()), float(mu[A.window].max()))
    t = legendre_t(A.theta_s, mu_range)

    say(f"fitting {OBJECTIVE}, degree {DEGREE}, θs = 0 {THETA0}")
    w = O25.o25_objective_weights(OBJECTIVE, Ttr.Rrs)
    n_points = [int(np.count_nonzero(w[:, k])) for k in range(A.theta_s.size)]
    Rs, qs, G_node = CE.sun_factors(Ttr, w)
    coef = CE.fit_poly(Rs, qs, G_node, t, A.window, DEGREE, THETA0)
    G_poly = CE.eval_poly(coef, t)

    # Task 3 fitted on the full training side; compare only on the same rows.
    digest = C.realisation_digest(train_ids)
    full = digest == O25.O25_PB24_NADIR_TRAINING_DIGEST
    ref = task3_coefficients(OUT / "poly_coefficients.csv") if full else None
    agrees = None
    if ref is not None:
        agrees = float(np.max(np.abs(coef - ref) / np.abs(ref)))

    coefficients = {
        "name": NAME,
        "about": (
            "O25 four-coefficient form at nadir (theta_v = 0), wavelength-"
            "independent, no phase-function input; each G a cubic in "
            "mu = cos(theta_s_w), theta_s_w = asin(sin(theta_s)/n), as a "
            "Legendre series in t = (2 mu - mu_lo - mu_hi)/(mu_hi - mu_lo); "
            "fitted jointly to the window suns by relative least squares "
            "(w = 1/Rrs^2, all bands), the theta_s = 0 G's equal to their "
            "per-node fit exactly. Rows of 'legendre' are Gw0, Gw1, Gp0, Gp1; "
            "columns are P_0..P_3."
        ),
        "citation": CITATION,
        "objective": OBJECTIVE,
        "degree": DEGREE,
        "theta0": THETA0,
        "refractive_index": P.REFRACTIVE_INDEX,
        "mu_range": list(mu_range),
        "theta_s_max_deg": float(A.theta_s[A.window].max()),
        "G_names": list(G_NAMES),
        "legendre": coef,
        "theta_s_deg": A.theta_s,
        "window": A.window,
        "G_node": G_node,
        "G_poly_at_nodes": G_poly,
        "theta0_poly_minus_node": G_poly[0] - G_node[0],
        "agrees_with_task3_max_rel": agrees,
        "fit": {
            "date": FIT_DATE,
            "quick": quick,
            "split": "realisations, design/ztt_pb24/splits.json",
            "n_train_realisations": int(train_ids.size),
            "n_test_realisations": int(test_ids.size),
            "train_digest": digest,
            "n_wave": int(A.wave.size),
            "wave_range_nm": [float(A.wave[0]), float(A.wave[-1])],
            "n_points_per_sun": n_points,
            "bb_w": "the files' own bb_w (Q9)",
            "script": "design/py/fit_o25_nadir.py",
        },
    }
    say("probes")
    return {"coefficients": coefficients, "probes": probes(Tte, coef, mu_range)}


def report(c: dict) -> str:
    """The generated markdown report."""
    f = c["fit"]
    L = [
        f"# {NAME}: the fit (M9 task 5)",
        "",
        "*Generated by `design/py/fit_o25_nadir.py`. Do not edit by hand. "
        "The numbers are in `pb24_nadir_coefficients.json`; held-out scores "
        "are task 6's.*",
        "",
        f"Objective {c['objective']} (w = 1/Rrs², all {f['n_wave']} bands, "
        f"{f['wave_range_nm'][0]:g}–{f['wave_range_nm'][1]:g} nm), "
        f"{f['n_train_realisations']} training realisations (digest "
        f"`{f['train_digest']}`), nadir, the files' bb_w. Each G is a "
        f"degree-{c['degree']} Legendre series in t = (2µ − µ_lo − µ_hi)/"
        f"(µ_hi − µ_lo), µ = cos θs_w, µ from {c['mu_range'][0]:.10f} "
        f"(θs = {c['theta_s_max_deg']:g}°) to {c['mu_range'][1]:.10f} "
        "(θs = 0), fitted jointly to the window suns; the θs = 0 G's are "
        "constrained to their per-node fit.",
        "",
        "## Prediction (written before the fit)",
        "",
        "- The coefficients equal task 3's (P2, cubic, θs = 0 exact) row of "
        "`poly_coefficients.csv` to its printed 13 significant digits.",
        "- The polynomial's θs = 0 G's equal the node fit's to round-off "
        "(< 1e-15 absolute).",
        "",
        "**Outcome.**",
        "",
    ]
    a = c["agrees_with_task3_max_rel"]
    if a is None:
        L.append(
            "- Task 3's coefficients were not compared (not the full training "
            "side, or the file is absent)."
        )
    else:
        verdict = "**as predicted**" if a < 5e-13 else "**not as predicted**"
        L.append(f"- Largest relative difference from task 3: {a:.1e}: {verdict}.")
    d0 = max(abs(v) for v in c["theta0_poly_minus_node"])
    verdict = "**as predicted**" if d0 < 1e-15 else "**not as predicted**"
    L.append(f"- Largest |G_poly(0) − G_node(0)|: {d0:.1e}: {verdict}.")
    L += [
        "",
        "## The coefficients",
        "",
        "| G | P_0 | P_1 | P_2 | P_3 |",
        "|---|---|---|---|---|",
    ]
    for g, row in zip(c["G_names"], c["legendre"], strict=True):
        L.append(f"| {g} | " + " | ".join(f"{v:.12e}" for v in row) + " |")
    L += [
        "",
        "## The G's at the node suns: polynomial against the per-node fit",
        "",
        "| θs (°) | | " + " | ".join(c["G_names"]) + " |",
        "|---|---|---|---|---|---|",
    ]
    for th, win, gp, gn in zip(
        c["theta_s_deg"],
        c["window"],
        c["G_poly_at_nodes"],
        c["G_node"],
        strict=True,
    ):
        tag = "" if win else " (extrapolated)"
        L.append(
            f"| {th:g}{tag} | poly / node | "
            + " | ".join(f"{p:.6f} / {n:.6f}" for p, n in zip(gp, gn, strict=True))
            + " |"
        )
    L += [
        "",
        "## Reproducibility",
        "",
        "- `--check` reruns and compares every file byte for byte.",
        "- `robust.rt.o25` ships the coefficients; `test_o25_pb24_nadir.py` "
        "checks they equal this JSON and re-evaluates the probes through the "
        "package without the data.",
        "",
    ]
    return "\n".join(L)


def outputs(res: dict) -> dict[str, str]:
    dump = {"indent": 2, "sort_keys": True}
    c = R._clean(res["coefficients"])
    return {
        f"{PREFIX}coefficients.json": json.dumps(c, **dump) + "\n",
        f"{PREFIX}probes.json": json.dumps(R._clean(res["probes"]), **dump) + "\n",
        f"{PREFIX}fit.md": report(c),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    if args.quick and args.out_dir == OUT:
        parser.error("--quick fits on a subsample; pass --out-dir")
    if args.quick and args.check:
        parser.error("--check compares the committed files; it cannot be --quick")
    files = outputs(
        run(quick=args.quick, cache_dir=args.cache_dir, progress=not args.quiet)
    )
    if not args.quiet:
        print(files[f"{PREFIX}fit.md"])
    if args.check:
        stale = [
            n
            for n, text in files.items()
            if not (args.out_dir / n).is_file()
            or (args.out_dir / n).read_text() != text
        ]
        print("check:", "identical" if not stale else f"DIFFERS: {stale}")
        return 1 if stale else 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (args.out_dir / name).write_text(text)
    print(f"wrote {sorted(files)} to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
