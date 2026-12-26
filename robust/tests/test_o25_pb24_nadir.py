"""
Tests for "O25 (PB24_nadir)" (M9 task 5, ``rt_fit_o25_nadir.md`` Q27-Q32).

- The shipped constants equal the committed fit
  (``design/o25_nadir/pb24_nadir_coefficients.json``); the leak guard is the
  realisation split's training digest.
- The committed probes re-evaluate through :func:`Rrs_o25_nadir` /
  :func:`rrs_o25_nadir` without the data to 1e-12; the θs = 0 G's are the
  per-node fit's (the exact constraint of Q29 (d)).
- float64 gradients in ``a``, ``bb_w``, ``bb_p`` and ``theta_s`` agree with
  central finite differences, at the ten node suns and between them.
- ``phase_params`` and ``wave`` are ignored; ``DomainWarning`` off-nadir and
  above 70° on concrete inputs only; ``geometry=None`` raises.
- The fit script runs end to end on the committed cache miniature and passes
  its ``--check``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robust.rt import conventions as C
from robust.rt import o25 as O25
from robust.rt.data import pb24 as P
from robust.rt.types import Geometry, IOPs, PhaseParams

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "design" / "o25_nadir"
SCRIPT = REPO / "design" / "py" / "fit_o25_nadir.py"
NODE_SUNS = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 87.75)


@pytest.fixture(scope="module")
def fit():
    path = OUT / "pb24_nadir_coefficients.json"
    if not path.is_file():
        pytest.skip(f"no committed fit at {path}")
    return (
        json.loads(path.read_text()),
        json.loads((OUT / "pb24_nadir_probes.json").read_text()),
    )


def _nadir(theta_s, H=None):
    theta_s = jnp.asarray(theta_s, dtype=jnp.float64)
    zero = jnp.zeros_like(theta_s)
    return Geometry(theta_s=theta_s, theta_v=zero, dphi=zero, diffuse_fraction=H)


def _iops(n=6, w=5, seed=0):
    """IOPs spanning clear to turbid water, ``(n, w)``, float64."""
    rng = np.random.default_rng(seed)
    a = 10 ** rng.uniform(-2.0, 0.5, (n, w))
    bb_w = 10 ** rng.uniform(-4.0, -2.5, (n, w))
    bb_p = 10 ** rng.uniform(-4.0, -1.0, (n, w))
    return a, bb_w, bb_p


# ------------------------------------------------- constants and leak guard --
def test_shipped_constants_equal_the_committed_fit(fit):
    c, _ = fit
    assert c["name"] == O25.O25_PB24_NADIR_NAME
    assert (c["objective"], c["degree"], c["theta0"]) == ("P2", 3, "exact")
    assert c["G_names"] == ["Gw0", "Gw1", "Gp0", "Gp1"]
    # Exact equality: the constants are the JSON's floats, repr for repr.
    assert [list(r) for r in O25.O25_PB24_NADIR_LEGENDRE] == c["legendre"]
    assert list(O25.O25_PB24_NADIR_MU_RANGE) == c["mu_range"]
    assert c["refractive_index"] == C.REFRACTIVE_INDEX
    assert c["theta_s_max_deg"] == O25.O25_PB24_NADIR_THETA_S_MAX
    f = c["fit"]
    assert f["quick"] is False and f["n_wave"] == 451
    assert f["n_train_realisations"] == O25.O25_PB24_NADIR_N_TRAINING
    assert f["train_digest"] == O25.O25_PB24_NADIR_TRAINING_DIGEST
    # The fit is task 3's (P2, cubic, exact) row, to its printed digits.
    assert c["agrees_with_task3_max_rel"] < 5e-13


def test_leak_guard_is_the_realisation_split_training_side():
    train, test = P.split_realisations("realisation")
    assert train.size == O25.O25_PB24_NADIR_N_TRAINING
    assert C.realisation_digest(train) == O25.O25_PB24_NADIR_TRAINING_DIGEST
    every = np.concatenate([train, test])
    assert C.realisation_digest(every) != O25.O25_PB24_NADIR_TRAINING_DIGEST
    assert (
        C.realisation_digest(np.append(train, test[0]))
        != O25.O25_PB24_NADIR_TRAINING_DIGEST
    )


def test_mu_range_is_the_window_suns():
    """``µ_lo`` is cos θs_w at 70° and ``µ_hi`` at 0°."""
    lo, hi = O25.O25_PB24_NADIR_MU_RANGE
    mu70 = np.cos(np.radians(P.theta_air_to_water(70.0)))
    assert lo == pytest.approx(float(mu70), rel=1e-15)
    assert hi == 1.0


# ------------------------------------------------------ the probes, no data --
def test_probes_reproduce_through_the_package(fit, jax_x64):
    _, probes = fit
    assert len(probes) == 30
    assert {p["theta_s"] for p in probes} == set(NODE_SUNS)
    th = jnp.array([p["theta_s"] for p in probes])

    def col(k):
        return jnp.array([[p[k]] for p in probes])

    iops = IOPs(a=col("a"), bb_w=col("bb_w"), bb_p=col("bb_p"))
    geom = _nadir(th, H=col("H"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", C.DomainWarning)  # 80°, 87.75° probes
        Rrs = np.asarray(O25.Rrs_o25_nadir(iops, None, geom))[:, 0]
        rrs = np.asarray(O25.rrs_o25_nadir(iops, None, geom))[:, 0]
    G = np.stack([np.asarray(g) for g in O25.o25_pb24_nadir_coefficients(th)], -1)
    np.testing.assert_allclose(G, [p["G"] for p in probes], rtol=1e-12)
    np.testing.assert_allclose(Rrs, [p["Rrs_model"] for p in probes], rtol=1e-12)
    np.testing.assert_allclose(rrs, [p["rrs_model"] for p in probes], rtol=1e-12)


def test_node_values_and_the_exact_theta0_constraint(fit, jax_x64):
    c, _ = fit
    th = jnp.asarray(c["theta_s_deg"])
    assert tuple(c["theta_s_deg"]) == NODE_SUNS
    G = np.stack([np.asarray(g) for g in O25.o25_pb24_nadir_coefficients(th)], -1)
    np.testing.assert_allclose(G, c["G_poly_at_nodes"], rtol=1e-13)
    # Q29 (d): at θs = 0 the model is the per-node fit.
    np.testing.assert_allclose(G[0], c["G_node"][0], rtol=0, atol=1e-15)


def test_matches_the_nodes_form_and_Rrs_o25_with_its_own_table(jax_x64):
    """The same four-coefficient form as :func:`Rrs_o25`: with a θs-only
    table holding the polynomial's values at the node suns, the two agree at
    those suns."""
    a, bb_w, bb_p = _iops(n=10)
    th = jnp.asarray(NODE_SUNS[:8])
    iops = IOPs(a=jnp.asarray(a[:8]), bb_w=jnp.asarray(bb_w[:8]),
                bb_p=jnp.asarray(bb_p[:8]))  # fmt: skip
    G = np.stack([np.asarray(g) for g in O25.o25_pb24_nadir_coefficients(th)], -1)
    table = tuple((float(t), *map(float, g)) for t, g in zip(th, G, strict=True))
    ours = np.asarray(O25.Rrs_o25_nadir(iops, None, _nadir(th)))
    ref = np.asarray(O25.Rrs_o25(iops, None, _nadir(th), coeffs=table))
    np.testing.assert_allclose(ours, ref, rtol=1e-13)
    w_bw, w_bp = O25.o25_albedos(a[:8], bb_w[:8], bb_p[:8])
    np.testing.assert_allclose(
        ours, O25.Rrs_o25_nodes(G[:, None, :], w_bw, w_bp), rtol=1e-13
    )


# --------------------------------------------------------------- gradients --
@pytest.mark.parametrize("theta_s", [*NODE_SUNS, 5.0, 35.0, 65.0])
def test_float64_gradients_match_finite_differences(theta_s, jax_x64):
    a, bb_w, bb_p = (float(x) for x in (0.05, 0.0012, 0.004))

    def f(a, bb_w, bb_p, th):
        iops = IOPs(a=jnp.array([[a]]), bb_w=jnp.array([[bb_w]]),
                    bb_p=jnp.array([[bb_p]]))  # fmt: skip
        geom = _nadir(jnp.atleast_1d(th))
        return O25.Rrs_o25_nadir(iops, None, geom)[0, 0]

    x = (a, bb_w, bb_p, theta_s)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", C.DomainWarning)
        grads = jax.grad(f, argnums=(0, 1, 2, 3))(*x)
        for i, g in enumerate(grads):
            h = 1e-3 if i == 3 else 1e-6 * x[i]
            lo, hi = list(x), list(x)
            lo[i] -= h
            hi[i] += h
            fd = (float(f(*hi)) - float(f(*lo))) / (2 * h)
            assert np.isfinite(float(g))
            # θs = 0 is a stationary point (dµ/dθs = 0): absolute there.
            np.testing.assert_allclose(float(g), fd, rtol=1e-6, atol=1e-13)
    if theta_s == 0.0:
        assert abs(float(grads[3])) < 1e-15


def test_smooth_in_theta_s_no_kinks_at_the_nodes(jax_x64):
    """Unlike the node table, the one-sided slopes agree at every node."""
    G = jax.jacfwd(lambda t: jnp.stack(O25.o25_pb24_nadir_coefficients(t)))
    for node in NODE_SUNS[1:8]:
        left = np.asarray(G(jnp.asarray(node - 1e-7)))
        right = np.asarray(G(jnp.asarray(node + 1e-7)))
        np.testing.assert_allclose(left, right, rtol=1e-6, atol=1e-10)


# ------------------------------------------------------------- the interface --
def test_phase_params_and_wave_are_ignored(jax_x64):
    a, bb_w, bb_p = _iops()
    iops = IOPs(a=jnp.asarray(a), bb_w=jnp.asarray(bb_w), bb_p=jnp.asarray(bb_p))
    geom = _nadir(jnp.linspace(0.0, 60.0, a.shape[0]))
    base = O25.Rrs_o25_nadir(iops, None, geom)
    phase = PhaseParams(B_p=jnp.full(a.shape, 0.02))
    other = O25.Rrs_o25_nadir(iops, phase, geom, jnp.linspace(400, 700, a.shape[1]))
    np.testing.assert_array_equal(np.asarray(base), np.asarray(other))


def test_rrs_uses_the_shipped_downwelling_transfer(jax_x64):
    a, bb_w, bb_p = _iops()
    iops = IOPs(a=jnp.asarray(a), bb_w=jnp.asarray(bb_w), bb_p=jnp.asarray(bb_p))
    H = jnp.asarray(np.random.default_rng(3).uniform(0.05, 0.5, a.shape))
    td = C.default_fresnel_transfer(downwelling=True)
    for geom in (_nadir(jnp.linspace(0, 70, a.shape[0])),
                 _nadir(jnp.linspace(0, 70, a.shape[0]), H=H)):  # fmt: skip
        Rrs = O25.Rrs_o25_nadir(iops, None, geom)
        want = C.Rrs_to_rrs(Rrs, geometry=geom, transfer=td)
        got = O25.rrs_o25_nadir(iops, None, geom)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    # The transfer at nadir is the NumPy nadir transfer of task 2's scores.
    th = np.linspace(0, 70, a.shape[0])
    Rrs = np.asarray(O25.Rrs_o25_nadir(iops, None, _nadir(th, H=H)))
    ref = C.invert_nadir_transfer(  # one "realisation", the rows as its suns
        Rrs[None], th, np.asarray(H)[None],
        C.FRESNEL_TD_A0, C.FRESNEL_TD_B, True,
    )[0]  # fmt: skip
    got = np.asarray(O25.rrs_o25_nadir(iops, None, _nadir(th, H=H)))
    np.testing.assert_allclose(got, ref, rtol=1e-13)


def test_needs_a_geometry():
    a, bb_w, bb_p = _iops()
    iops = IOPs(a=jnp.asarray(a), bb_w=jnp.asarray(bb_w), bb_p=jnp.asarray(bb_p))
    with pytest.raises(ValueError, match="geometry"):
        O25.Rrs_o25_nadir(iops)


def test_domain_warning_off_nadir_and_beyond_70_concrete_only():
    a, bb_w, bb_p = _iops(n=2)
    iops = IOPs(a=jnp.asarray(a), bb_w=jnp.asarray(bb_w), bb_p=jnp.asarray(bb_p))
    inside = Geometry(theta_s=jnp.array([0.0, 70.0]), theta_v=jnp.zeros(2),
                      dphi=jnp.zeros(2))  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("error", C.DomainWarning)
        O25.Rrs_o25_nadir(iops, None, inside)
    off = Geometry(theta_s=jnp.array([30.0, 30.0]), theta_v=jnp.array([0.0, 10.0]),
                   dphi=jnp.zeros(2))  # fmt: skip
    with pytest.warns(C.DomainWarning, match="nadir only"):
        O25.Rrs_o25_nadir(iops, None, off)
    low = Geometry(theta_s=jnp.array([30.0, 80.0]), theta_v=jnp.zeros(2),
                   dphi=jnp.zeros(2))  # fmt: skip
    with pytest.warns(C.DomainWarning, match="70"):
        O25.rrs_o25_nadir(iops, None, low)
    # Traced angles cannot be inspected and pass silently.
    with warnings.catch_warnings():
        warnings.simplefilter("error", C.DomainWarning)
        jax.jit(lambda g: O25.Rrs_o25_nadir(iops, None, g))(low)


# --------------------------------------------------------------- the script --
@pytest.fixture(scope="module")
def script():
    """The fit script as a module (restoring ``JAX_ENABLE_X64`` afterwards)."""
    before = os.environ.get("JAX_ENABLE_X64")
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("fit_o25_nadir", SCRIPT)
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
    out = tmp_path / "out"
    argv = ["--cache-dir", str(pb24_cache_dir), "--out-dir", str(out), "--quiet"]
    assert script.main(argv) == 0
    c = json.loads((out / "pb24_nadir_coefficients.json").read_text())
    assert c["fit"]["n_train_realisations"] == 2
    assert c["fit"]["n_wave"] == 46
    assert c["agrees_with_task3_max_rel"] is None  # not the full training side
    assert np.asarray(c["legendre"]).shape == (4, 4)
    assert max(abs(v) for v in c["theta0_poly_minus_node"]) < 1e-15
    assert len(json.loads((out / "pb24_nadir_probes.json").read_text())) == 30
    assert script.main([*argv, "--check"]) == 0


# ------------------------------------------- task 6: the acceptance gate ----
ACCEPT = REPO / "design" / "py" / "accept_o25_nadir.py"


@pytest.fixture(scope="module")
def accept():
    """The acceptance script as a module (restoring ``JAX_ENABLE_X64``)."""
    before = os.environ.get("JAX_ENABLE_X64")
    sys.path.insert(0, str(ACCEPT.parent))
    spec = importlib.util.spec_from_file_location("accept_o25_nadir", ACCEPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if before is None:
        os.environ.pop("JAX_ENABLE_X64", None)
    else:
        os.environ["JAX_ENABLE_X64"] = before
    return module


def test_acceptance_script_runs_on_the_miniature_and_passes_its_check(
    accept, pb24_cache_dir, tmp_path, jax_x64
):
    out = tmp_path / "out"
    argv = ["--cache-dir", str(pb24_cache_dir), "--out-dir", str(out),
            "--no-figures", "--no-l23", "--quiet"]  # fmt: skip
    assert accept.main(argv) == 0
    m = json.loads((out / "acceptance_metrics.json").read_text())
    assert m["n_train"] == 2 and m["n_test"] == 1
    assert m["gate"]["evaluated"] is False  # no L23 here: never a pass
    assert m["gate"]["pass"] is False
    # The package's rrs is task 2's NumPy transfer.
    assert m["rrs_package_vs_script_transfer_max_rel"] < 1e-13
    s = m["heldout_Rrs"][O25.O25_PB24_NADIR_NAME]
    assert s["window"]["nonphysical_fraction"] == 0
    assert accept.main([*argv, "--check"]) == 0


def test_acceptance_refuses_float32(accept, pb24_cache_dir):
    """The package model is scored in float64 only (float32 moves ``rrs`` by
    ~3e-7, enough to break ``--check``)."""
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(RuntimeError, match="float64"):
            accept.run(quick=False, cache_dir=pb24_cache_dir, progress=False)
    finally:
        jax.config.update("jax_enable_x64", previous)


def test_committed_acceptance_gate_passed():
    """The committed task-6 run: the full split, the node table reproducing
    task 2 exactly, and every Q30 (a) clause passed."""
    path = OUT / "acceptance_metrics.json"
    if not path.is_file():
        pytest.skip(f"no committed run at {path}")
    m = json.loads(path.read_text())
    assert m["quick"] is False and m["n_train"] == 4000 and m["n_test"] == 1000
    assert m["train_digest"] == O25.O25_PB24_NADIR_TRAINING_DIGEST
    assert m["node_table_reproduces_task2"] is True
    g = m["gate"]
    assert g["evaluated"] and g["pass"] and all(g["clauses"].values())
    s = m["heldout_Rrs"][O25.O25_PB24_NADIR_NAME]
    assert s["window"]["median_abs"] <= 0.0121
    assert s["per_theta_s"]["0"]["median_abs"] <= 0.0121
    assert s["window"]["q90_abs"] <= 0.04
    row = m["l23_heldout_rrms"]["Rrs"][O25.O25_PB24_NADIR_NAME]
    assert max(row[k] for k in ("held-out", "0", "30", "60")) < 2.90


# ------------------------------- Q33 (c): the opt-in mode of ``forward`` ----
def _forward_args(H=None):
    from robust.rt.types import PhaseParams as PP

    a, bb_w, bb_p = _iops()
    iops = IOPs(a=jnp.asarray(a), bb_w=jnp.asarray(bb_w), bb_p=jnp.asarray(bb_p))
    phase = PP(B_p=jnp.full(a.shape, 0.015))
    return iops, phase, _nadir(jnp.linspace(0.0, 70.0, a.shape[0]), H=H)


def test_forward_mode_o25_nadir_is_the_model_bit_for_bit(jax_x64):
    from robust.rt import hybrid

    H = jnp.asarray(np.random.default_rng(1).uniform(0.05, 0.5, (6, 5)))
    iops, phase, geom = _forward_args(H)
    np.testing.assert_array_equal(
        np.asarray(hybrid.forward(iops, phase, geom, None, "o25_nadir")),
        np.asarray(O25.Rrs_o25_nadir(iops, phase, geom)),
    )
    np.testing.assert_array_equal(
        np.asarray(hybrid.rrs_forward(iops, phase, geom, None, "o25_nadir")),
        np.asarray(O25.rrs_o25_nadir(iops, phase, geom)),
    )


def test_forward_mode_o25_nadir_needs_no_emulator():
    # Step 8b replaced this test's "elastic only" ValueError pin: the mode now
    # accepts ``inelastic`` (rt_fit_o25_nadir.md IQ1 (b)); the composition is
    # tested in test_o25_nadir_inelastic.py.
    from robust.rt import hybrid
    from robust.rt.types import Inelastic

    iops, phase, geom = _forward_args()
    sentinel = object()  # would fail if the emulator were touched
    out = hybrid.forward(iops, phase, geom, None, "o25_nadir", emulator=sentinel)
    assert np.all(np.isfinite(np.asarray(out)))
    wave = jnp.linspace(450.0, 650.0, iops.a.shape[-1])  # Raman needs the grid
    raman = Inelastic(fluorescence=False)
    for fn in (hybrid.forward, hybrid.rrs_forward):
        out = fn(
            iops,
            phase,
            geom,
            wave,
            "o25_nadir",
            emulator=sentinel,
            inelastic=raman,
            corrections=False,
        )
        assert np.all(np.isfinite(np.asarray(out)))
    with pytest.raises(ValueError, match="on_out_of_domain"):
        hybrid.forward(iops, phase, geom, None, "o25_nadir", on_out_of_domain="x")


def test_forward_mode_o25_nadir_is_differentiable(jax_x64):
    from robust.rt import hybrid

    iops, phase, geom = _forward_args()
    g = jax.grad(lambda i: hybrid.forward(i, phase, geom, None, "o25_nadir").sum())(
        iops
    )
    assert all(np.all(np.isfinite(np.asarray(x))) for x in (g.a, g.bb_w, g.bb_p))
