"""
Tests for M9 task 2 (``rt_fit_o25_nadir.md``): the O25 fitting objectives and
the nadir baseline script.

- :func:`robust.rt.o25.o25_objective_weights` gives each objective's weights;
  :func:`~robust.rt.o25.fit_o25_weighted` recovers a known table under every
  weighting and agrees with :func:`~robust.rt.o25.fit_o25_table`;
  :func:`~robust.rt.o25.Rrs_o25_nodes` is :func:`~robust.rt.o25.Rrs_o25`.
- :func:`robust.pace.noise.sigma_typical_at` reads the committed table and is
  NaN outside it; :func:`robust.rt.conventions.invert_nadir_transfer` inverts
  the nadir transfer.
- ``design/py/run_o25_nadir.py`` runs end to end on the cache miniature and
  passes its ``--check``; the committed outputs (when present) record the
  realisation split's training digest and a passed gate.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from robust.pace import noise as N
from robust.rt import conventions as C
from robust.rt import o25 as O25
from robust.rt import ztt as Z
from robust.rt.types import Geometry, IOPs

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "design" / "o25_nadir"
SCRIPT = REPO / "design" / "py" / "run_o25_nadir.py"
G_TRUE = np.array([0.0587, 0.0249, 0.0402, 0.1231])


def synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.02, 2.0, n)
    bb_w = rng.uniform(5e-4, 4e-3, n)
    bb_p = rng.uniform(1e-4, 0.3, n)
    w_bw, w_bp = O25.o25_albedos(a, bb_w, bb_p)
    return a, bb_w, bb_p, w_bw, w_bp, O25.Rrs_o25_nodes(G_TRUE, w_bw, w_bp)


# ------------------------------------------------------------ the weights ---
def test_objective_weights():
    R = np.array([0.001, 0.01, 0.1])
    np.testing.assert_array_equal(O25.o25_objective_weights("P0", R), [1, 1, 1])
    np.testing.assert_allclose(O25.o25_objective_weights("P1", R), 1 / R)
    np.testing.assert_allclose(O25.o25_objective_weights("P2", R), 1 / R**2)
    np.testing.assert_allclose(
        O25.o25_objective_weights("P2c", R), [1e6, 1e4, 0.0], rtol=1e-12
    )
    np.testing.assert_array_equal(O25.o25_objective_weights("P0c", R), [1, 1, 0])
    sigma = np.array([1e-4, np.nan, 2e-4])
    np.testing.assert_allclose(
        O25.o25_objective_weights("PACE", R, sigma), [1e8, 0.0, 2.5e7]
    )
    np.testing.assert_allclose(
        O25.o25_objective_weights("PACE5", R, sigma),
        [1 / (1e-8 + (5e-5) ** 2), 0.0, 1 / (4e-8 + 0.005**2)],
    )
    assert set(O25.O25_OBJECTIVES) == {
        "P0", "P1", "P2", "P0c", "P1c", "P2c", "PACE", "PACE5",
    }  # fmt: skip
    with pytest.raises(ValueError, match="unknown"):
        O25.o25_objective_weights("BAND", R)
    with pytest.raises(ValueError, match="sigma"):
        O25.o25_objective_weights("PACE", R)
    with pytest.raises(ValueError, match="R > 0"):
        O25.o25_objective_weights("P2", np.array([0.0, 1.0]))


@pytest.mark.parametrize("objective", O25.O25_OBJECTIVES)
def test_weighted_fit_recovers_an_exact_table(objective):
    *_, w_bw, w_bp, R = synthetic()
    sigma = np.where(np.arange(R.size) % 3 == 0, np.nan, 1e-4)
    w = O25.o25_objective_weights(objective, R, sigma)
    assert np.count_nonzero(w) >= 4
    np.testing.assert_allclose(
        O25.fit_o25_weighted(w_bw, w_bp, R, w), G_TRUE, rtol=1e-9
    )


def test_weighted_fit_drops_zero_weights_and_matches_fit_o25_table(jax_x64):
    a, bb_w, bb_p, w_bw, w_bp, R = synthetic(seed=1)
    noisy = R * (1 + 0.02 * np.random.default_rng(2).standard_normal(R.size))
    # A wild point with zero weight changes nothing.
    w = O25.o25_objective_weights("P2", noisy)
    base = O25.fit_o25_weighted(w_bw, w_bp, noisy, w)
    wild = np.append(noisy, 10.0)
    got = O25.fit_o25_weighted(
        np.append(w_bw, 0.5), np.append(w_bp, 0.5), wild, np.append(w, 0.0)
    )
    np.testing.assert_allclose(got, base, rtol=1e-12)
    # P2 is fit_o25_table's weighted fit, P0c its paper recipe.
    iops = IOPs(a=a[:, None], bb_w=bb_w[:, None], bb_p=bb_p[:, None])
    geom = Geometry(
        theta_s=jnp.zeros(R.size), theta_v=jnp.zeros(R.size), dphi=jnp.zeros(R.size)
    )
    train = np.ones(R.size, bool)
    for kwargs, objective in (
        ({"weighted": True}, "P2"),
        ({"weighted": False, "rrs_max": 0.06}, "P0c"),
    ):
        table = O25.fit_o25_table(iops, noisy[:, None], geom, train=train, **kwargs)
        mine = O25.fit_o25_weighted(
            w_bw, w_bp, noisy, O25.o25_objective_weights(objective, noisy)
        )
        np.testing.assert_allclose(mine, table.G[0, 0, 0], rtol=1e-9)


def test_weighted_fit_needs_four_points():
    with pytest.raises(ValueError, match="four"):
        O25.fit_o25_weighted(np.ones(5), np.ones(5), np.ones(5), [1, 1, 1, 0, 0])


def test_nodes_form_is_Rrs_o25(jax_x64):
    a, bb_w, bb_p, w_bw, w_bp, _ = synthetic(n=6)
    G = np.array([G_TRUE, G_TRUE * 1.1])  # two suns
    rows = tuple((t, *g) for t, g in zip((0.0, 30.0), G, strict=True))
    iops = IOPs(a=jnp.asarray(a[:, None]), bb_w=jnp.asarray(bb_w[:, None]),
                bb_p=jnp.asarray(bb_p[:, None]))  # fmt: skip
    for k, t in enumerate((0.0, 30.0)):
        ref = O25.Rrs_o25(iops, None, Geometry.nadir(jnp.full(6, t)), coeffs=rows)
        mine = O25.Rrs_o25_nodes(G[k], w_bw, w_bp)
        np.testing.assert_allclose(mine, np.asarray(ref)[:, 0], rtol=1e-13)


# --------------------------------------------------- noise and transfer ----
def test_sigma_typical_at_reads_the_committed_table():
    if not N.PACE_NOISE_CSV.is_file():
        pytest.skip("no committed PACE noise table")
    wave, sigma = N.read_sigma_typical()
    assert wave[0] == 400.0 and wave[-1] == 699.0
    got = N.sigma_typical_at(np.array([350.0, 400.0, 600.0, 699.0, 700.0, 800.0]))
    assert np.isnan(got[0]) and np.isnan(got[4]) and np.isnan(got[5])
    assert got[1] == sigma[0] and got[3] == sigma[-1]
    # 600 nm sits in the 588-613 nm gap: linear between its neighbours.
    lo, hi = np.flatnonzero(wave < 600)[-1], np.flatnonzero(wave > 600)[0]
    assert wave[hi] - wave[lo] > 20
    t = (600 - wave[lo]) / (wave[hi] - wave[lo])
    assert got[2] == pytest.approx((1 - t) * sigma[lo] + t * sigma[hi], rel=1e-12)
    assert N.sigma_typical_at(wave[:3]).tolist() == sigma[:3].tolist()


@pytest.mark.parametrize("downwelling", [False, True])
def test_invert_nadir_transfer(downwelling):
    rng = np.random.default_rng(3)
    rrs = rng.uniform(1e-4, 0.05, (4, 3, 5))
    H = rng.uniform(0.1, 0.6, rrs.shape)
    theta_s = np.array([0.0, 30.0, 60.0])
    Rrs = C.apply_nadir_transfer(rrs, theta_s, H, 0.52, 1.73, downwelling)
    back = C.invert_nadir_transfer(Rrs, theta_s, H, 0.52, 1.73, downwelling)
    np.testing.assert_allclose(back, rrs, rtol=1e-13)


# ------------------------------------------------------------ the script ---
@pytest.fixture(scope="module")
def script():
    """The script as a module (restoring ``JAX_ENABLE_X64`` afterwards)."""
    before = os.environ.get("JAX_ENABLE_X64")
    spec = importlib.util.spec_from_file_location("run_o25_nadir", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if before is None:
        os.environ.pop("JAX_ENABLE_X64", None)
    else:
        os.environ["JAX_ENABLE_X64"] = before
    return module


def test_script_runs_on_the_miniature_and_passes_its_check(
    script, pb24_cache_dir, tmp_path
):
    """End to end on the committed 3-realisation cache (no ``$OS_COLOR``):
    train {1, 2500}, held out {993}; then ``--check`` byte for byte."""
    out = tmp_path / "out"
    argv = [
        "--cache-dir", str(pb24_cache_dir), "--out-dir", str(out),
        "--no-figures", "--no-l23", "--quiet",
    ]  # fmt: skip
    assert script.main(argv) == 0
    nt = json.loads((out / "baseline_node_tables.json").read_text())
    assert nt["fit"]["n_train_realisations"] == 2
    assert nt["fit"]["n_test_realisations"] == 1
    assert nt["fit"]["n_wave"] == 46
    for objective in O25.O25_OBJECTIVES:
        G = np.asarray(nt["objectives"][f"node table, {objective}"]["G"])
        assert G.shape == (10, 4) and np.all(np.isfinite(G))
    # The PACE objectives fit only the PACE bands (400-690 nm at 10 nm).
    assert nt["objectives"]["node table, PACE"]["n_points_per_sun"] == [2 * 30] * 10
    m = json.loads((out / "baseline_metrics.json").read_text())
    assert m["heldout_Rrs"]["node table, P2"]["window"]["nonphysical_fraction"] == 0
    assert m["bp_band_split"] is None  # the miniature has no B_p-band test side
    assert (out / "baseline_per_band.csv").read_text().count("\n") == 47
    assert script.main([*argv, "--check"]) == 0


# ---------------------------------------------------- the committed run ----
@pytest.fixture(scope="module")
def committed():
    path = OUT / "baseline_node_tables.json"
    if not path.is_file():
        pytest.skip(f"no committed run at {path}")
    return (
        json.loads(path.read_text()),
        json.loads((OUT / "baseline_metrics.json").read_text()),
    )


def test_committed_run_is_the_realisation_split_and_records_its_gate(committed):
    """The committed numbers reproduce; the probe misses one printed digit
    (P2c's absolute RMSE, 1.1045e-3 printed as 1.11), recorded, not tuned."""
    nt, m = committed
    f = nt["fit"]
    assert f["quick"] is False and f["n_wave"] == 451
    assert f["n_train_realisations"] == 4000 and f["n_test_realisations"] == 1000
    assert f["train_digest"] == Z.ZTT_PB24_TRAINING_DIGEST  # the leak guard
    g = m["gate"]
    assert g["evaluated"] and g["committed_pass"]
    assert g["probe_misses"] == ["relative, R ≤ 0.06: printed 1.11, now 1.10"]
    assert set(nt["objectives"]) >= {f"node table, {o}" for o in O25.O25_OBJECTIVES}


def test_committed_tables_reproduce_their_probe_numbers(committed, jax_x64):
    """The committed P2 table, re-evaluated without the data, is the table the
    metrics were scored with: its θs = 0 row through ``Rrs_o25`` equals the
    nodes form on synthetic IOPs (a guard on the JSON's column order)."""
    nt, _ = committed
    G = np.asarray(nt["objectives"]["node table, P2"]["G"])
    a, bb_w, bb_p, w_bw, w_bp, _ = synthetic(n=5, seed=4)
    rows = tuple((t, *g) for t, g in zip(nt["theta_s_deg"], G, strict=True))
    iops = IOPs(a=jnp.asarray(a[:, None]), bb_w=jnp.asarray(bb_w[:, None]),
                bb_p=jnp.asarray(bb_p[:, None]))  # fmt: skip
    ref = O25.Rrs_o25(iops, None, Geometry.nadir(jnp.zeros(5)), coeffs=rows)
    np.testing.assert_allclose(
        O25.Rrs_o25_nodes(G[0], w_bw, w_bp), np.asarray(ref)[:, 0], rtol=1e-13
    )


# ------------------------------------------------ task 3: the polynomial ---
CEILINGS = REPO / "design" / "py" / "ceilings_o25_nadir.py"


@pytest.fixture(scope="module")
def ceilings():
    before = os.environ.get("JAX_ENABLE_X64")
    sys.path.insert(0, str(CEILINGS.parent))
    spec = importlib.util.spec_from_file_location("ceilings_o25_nadir", CEILINGS)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if before is None:
        os.environ.pop("JAX_ENABLE_X64", None)
    else:
        os.environ["JAX_ENABLE_X64"] = before
    return module


def _sun_problems(G_of_t, t, n=300, seed=5, noise=0.01):
    """Per sun: albedos, noisy targets from ``G_of_t``, P2 weights, and the
    QR factors the script builds."""
    rng = np.random.default_rng(seed)
    out = []
    for k, tk in enumerate(t):
        *_, w_bw, w_bp, _ = synthetic(n=n, seed=seed + k)
        R = O25.Rrs_o25_nodes(G_of_t(tk), w_bw, w_bp)
        R = R * (1 + noise * rng.standard_normal(n))
        out.append((w_bw, w_bp, R, 1 / R**2))
    return out


def _factors(problems):
    Rs, qs, G = [], [], []
    for w_bw, w_bp, R, w in problems:
        s = np.sqrt(w)
        X = np.stack([w_bw, w_bw**2, w_bp, w_bp**2], -1) * s[:, None]
        Q, Rk = np.linalg.qr(X)
        Rs.append(Rk)
        qs.append(Q.T @ (R * s))
        G.append(np.linalg.solve(Rk, qs[-1]))
    return np.array(Rs), np.array(qs), np.array(G)


def test_joint_fit_from_factors_is_the_fit_to_every_point(ceilings):
    t = np.linspace(1, -1, 8)
    probs = _sun_problems(lambda tk: G_TRUE * (1 + 0.1 * tk), t)
    Rs, qs, G = _factors(probs)
    window = np.ones(8, bool)
    for th0 in (1, 4):
        coef = ceilings.fit_poly(Rs, qs, G, t, window, 2, th0)
        # Direct: stack every point with its weight (× th0 at sun 0).
        L = ceilings.legendre(t, 2)
        rows, ys = [], []
        for k, (w_bw, w_bp, R, w) in enumerate(probs):
            c = th0 if k == 0 else 1.0
            s = np.sqrt(c * w)
            base = np.stack([w_bw, w_bw**2, w_bp, w_bp**2], -1)
            rows.append(np.kron(base, L[k][None, :]) * s[:, None])
            ys.append(R * s)
        direct = np.linalg.lstsq(np.concatenate(rows), np.concatenate(ys), rcond=None)
        np.testing.assert_allclose(coef.reshape(-1), direct[0], rtol=1e-8)


def test_polynomial_recovers_a_cubic_and_honours_the_exact_constraint(ceilings):
    t = np.linspace(1, -1, 8)
    truth = lambda tk: G_TRUE * (1 + 0.1 * tk - 0.05 * tk**2 + 0.02 * tk**3)  # noqa: E731
    Rs, qs, G = _factors(_sun_problems(truth, t, noise=0.0))
    window = np.ones(8, bool)
    G3 = ceilings.eval_poly(ceilings.fit_poly(Rs, qs, G, t, window, 3, 1), t)
    np.testing.assert_allclose(G3, np.array([truth(x) for x in t]), rtol=1e-8)
    for d in (1, 2):
        Ge = ceilings.eval_poly(ceilings.fit_poly(Rs, qs, G, t, window, d, "exact"), t)
        np.testing.assert_allclose(Ge[0], G[0], rtol=1e-10)
    # Weighting sun 0 more pulls the low-degree fit towards its node value.
    gaps = [
        np.abs(
            ceilings.eval_poly(ceilings.fit_poly(Rs, qs, G, t, window, 1, w), t)[0]
            - G[0]
        ).sum()
        for w in (1, 2, 4, 8)
    ]
    assert gaps == sorted(gaps, reverse=True)


def test_ceilings_script_runs_on_the_miniature_and_passes_its_check(
    ceilings, pb24_cache_dir, tmp_path
):
    out = tmp_path / "out"
    argv = ["--cache-dir", str(pb24_cache_dir), "--out-dir", str(out),
            "--no-figures", "--quiet"]  # fmt: skip
    assert ceilings.main(argv) == 0
    text = (out / "poly_scores.csv").read_text()
    # 3 objectives × (node + 5 degrees × 5 treatments) rows + header.
    assert text.count("\n") == 1 + 3 * (1 + 25)
    assert ceilings.main([*argv, "--check"]) == 0
