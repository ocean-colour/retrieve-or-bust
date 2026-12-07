"""
Tests for the nadir machinery promoted into the package in M9 task 1
(``rt_fit_o25_nadir.md`` Q15 (b)).

- :class:`robust.rt.data.pb24.NadirBatch` and :func:`~robust.rt.data.pb24.load_nadir`
  on the committed cache miniature (no ``$OS_COLOR``): the shapes, the IOP
  sums, the nadir reads, ``take``, the flattened containers, and agreement
  with the general PB24 loader at its nadir samples.
- :func:`~robust.rt.data.pb24.split_realisations` on the committed splits.
- The scoring in :mod:`robust.rt.validation` (``error_stats``,
  ``nadir_summary``, ``l23_zenith_scores``) against hand-computed answers.
- The nadir transfer in :mod:`robust.rt.conventions`: it inverts exactly, a
  refit recovers known constants, and the θv-only form equals the shipped
  :class:`~robust.rt.conventions.FresnelTransfer` at nadir.

The M8 script that these came from (``design/py/fit_ztt_pb24_nadir.py``)
keeps its own end-to-end ``--check`` test in ``test_ztt_pb24_nadir.py``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from robust.rt import conventions as C
from robust.rt import validation as V
from robust.rt.data import pb24 as P
from robust.rt.types import Geometry
from robust.tests.conftest import PB24_CACHE_FIXTURE_BANDS, PB24_FIXTURE_REALISATIONS

IDS = np.asarray(PB24_FIXTURE_REALISATIONS)


@pytest.fixture(scope="module")
def cache(pb24_cache_dir):
    from robust.rt.data import pb24_cache

    return pb24_cache.open_cache(pb24_cache_dir)


@pytest.fixture(scope="module")
def nadir(cache):
    return P.load_nadir(cache, IDS)


# ------------------------------------------------------------ the loader ---
def test_shapes_and_grids(nadir):
    n, S, W = nadir.shape
    assert (n, S, W) == (3, 10, len(PB24_CACHE_FIXTURE_BANDS))
    np.testing.assert_array_equal(nadir.ids, IDS)
    np.testing.assert_array_equal(
        nadir.wave, 350.0 + np.asarray(PB24_CACHE_FIXTURE_BANDS, dtype=float)
    )
    assert nadir.theta_s[0] == 0.0 and nadir.theta_s[-1] == 87.75
    np.testing.assert_array_equal(nadir.window, nadir.theta_s <= 70.0)
    assert nadir.window.sum() == 8
    for name in ("rrs", "Rrs", "H", "KLu", "mu_d"):
        assert getattr(nadir, name).shape == (n, S, W), name
        assert getattr(nadir, name).dtype == np.float64
    for name in ("a", "bb_w", "bb_p", "B_p"):
        assert getattr(nadir, name).shape == (n, W), name
    assert nadir.ff_B.shape == nadir.ff_weight.shape == (n, W, 2)


def test_iops_are_the_component_sums(cache, nadir):
    bands = np.asarray(cache.four_d_bands)
    tab = {
        k: np.asarray(cache.table(k, IDS), float)[:, bands] for k in P.NADIR_IOP_FIELDS
    }
    a = tab["aw"] + tab["aph"] + tab["ag"] + tab["aNAP"]
    np.testing.assert_array_equal(nadir.a, a)
    np.testing.assert_array_equal(nadir.bb_w, tab["bbw"])
    np.testing.assert_array_equal(nadir.bb_p, tab["bbph"] + tab["bbNAP"])
    np.testing.assert_array_equal(
        nadir.B_p, (tab["bbph"] + tab["bbNAP"]) / (tab["bph"] + tab["bNAP"])
    )
    np.testing.assert_allclose(nadir.ff_weight.sum(axis=-1), 1.0, rtol=1e-12)


def test_reflectances_are_the_nadir_node(cache, nadir):
    for name in ("rrs", "Rrs"):
        x = np.asarray(cache.four_d(name, IDS, theta=0, phi=0), float)
        np.testing.assert_array_equal(getattr(nadir, name), x.reshape(nadir.shape))
    assert np.all(nadir.rrs > 0) and np.all(nadir.Rrs > 0)
    assert np.all((nadir.H >= 0) & (nadir.H <= 1))
    # The 13 azimuth nodes at nadir are one direction.
    assert P.nadir_azimuth_spread(cache, IDS) == 0.0


def test_agrees_with_the_general_loader_at_nadir(nadir, pb24_small_batch):
    """The window batch's θv = 0 samples are the same numbers (to its float32)."""
    b = pb24_small_batch
    theta_v = np.asarray(b.geometry.theta_v)
    dphi = np.asarray(b.geometry.dphi)
    theta_s = np.asarray(b.geometry.theta_s)
    pick = np.flatnonzero((theta_v == 0.0) & (dphi == 0.0))
    assert pick.size == 3 * 8  # three realisations, eight window suns
    for i in pick:
        r = int(np.flatnonzero(IDS == b.realisation[i])[0])
        k = int(np.flatnonzero(nadir.theta_s == theta_s[i])[0])
        for mine, theirs in (
            (nadir.Rrs[r, k], b.Rrs[i]),
            (nadir.rrs[r, k], b.rrs[i]),
            (nadir.a[r], b.iops.a[i]),
            (nadir.bb_p[r], b.iops.bb_p[i]),
            (nadir.B_p[r], b.phase_params.B_p[i]),
        ):
            np.testing.assert_allclose(mine, np.asarray(theirs), rtol=2e-6)


def test_take_subsets_every_per_realisation_field(nadir):
    sub = nadir.take([2500, 1])
    np.testing.assert_array_equal(sub.ids, [2500, 1])
    for name in P.NadirBatch.PER_REALISATION:
        np.testing.assert_array_equal(
            getattr(sub, name), getattr(nadir, name)[[2, 0]], err_msg=name
        )
    np.testing.assert_array_equal(sub.theta_s, nadir.theta_s)
    np.testing.assert_array_equal(sub.wave, nadir.wave)
    with pytest.raises(KeyError):
        nadir.take([1, 2])
    with pytest.raises(KeyError):
        nadir.take([4999])


def test_load_nadir_needs_ascending_ids(cache):
    with pytest.raises(ValueError, match="ascending"):
        P.load_nadir(cache, [993, 1])


def test_flattened_containers_are_realisation_major(nadir, jax_x64):
    n, S, W = nadir.shape
    iops, phase, geom = nadir.iops(), nadir.phase_params(), nadir.geometry()
    assert iops.a.shape == (n * S, W) and phase.ff_B.shape == (n * S, W, 2)
    assert isinstance(geom, Geometry) and geom.theta_s.shape == (n * S,)
    a = np.asarray(iops.a).reshape(n, S, W)
    np.testing.assert_array_equal(a, np.broadcast_to(nadir.a[:, None, :], (n, S, W)))
    np.testing.assert_array_equal(
        np.asarray(geom.theta_s).reshape(n, S), np.tile(nadir.theta_s, (n, 1))
    )
    assert not np.any(np.asarray(geom.theta_v)) and not np.any(np.asarray(geom.dphi))


# ------------------------------------------------------------ the splits ---
def test_split_realisations_on_the_committed_splits():
    try:
        train, test = P.split_realisations("realisation")
    except FileNotFoundError:
        pytest.skip("no committed splits file")
    assert train.size == 4000 and test.size == 1000
    assert np.intersect1d(train, test).size == 0
    assert np.all(np.diff(train) > 0) and np.all(np.diff(test) > 0)
    bp_train, bp_test = P.split_realisations("bp_band")
    assert bp_train.size + bp_test.size == P.N_REALISATION


# ----------------------------------------------------------- the scoring ---
def test_error_stats_known_answer():
    truth = np.ones(4)
    pred = np.array([1.1, 0.9, 1.0, np.nan])
    s = V.error_stats(pred, truth)
    assert s["n"] == 4
    # sorted |error| = [0, 0.1, 0.1, inf]: lower median at (4 - 1) // 2 = 1.
    assert s["median_abs"] == pytest.approx(0.1)
    assert s["q90_abs"] == pytest.approx(0.1)  # element int(0.9 * 3) = 2
    assert s["rrms_finite"] == pytest.approx(np.sqrt(0.02 / 3))
    assert s["nonphysical_fraction"] == 0.25
    # A non-finite error is counted, not dropped: it can become the median.
    assert V.error_stats(np.array([np.inf, -1.0, 1.0]), np.ones(3))["median_abs"] == 2.0
    masked = V.error_stats(pred, truth, np.array([True, False, True, False]))
    assert masked["n"] == 2 and masked["median_abs"] == 0.0
    assert V.error_stats(pred, truth, np.zeros(4, bool)) == {
        "n": 0,
        "median_abs": None,
        "q90_abs": None,
    }


def test_bin_labels_and_index():
    edges = (0.0, 0.1, 1.0, np.inf)
    assert V.bin_labels("x", edges) == ["x[0, 0.1)", "x[0.1, 1)", "x[1, inf)"]
    np.testing.assert_array_equal(
        V.bin_index(np.array([-1.0, 0.0, 0.1, 0.5, 2.0]), edges), [0, 0, 1, 1, 2]
    )


def test_nadir_summary_known_answer():
    n, S, W = 4, 3, 5
    theta_s = np.array([0.0, 10.0, 80.0])
    truth = np.ones((n, S, W))
    err = np.array([0.01, 0.02, 0.5])  # per sun; the last is outside the window
    pred = truth * (1.0 + err[None, :, None])
    window = np.array([True, True, False])
    values = np.broadcast_to(np.arange(n, dtype=float)[:, None, None], (n, S, W))
    classes = np.array([1, 1, 2, 2])
    out = V.nadir_summary(
        pred, truth, theta_s, window=window, bins=(("v", values, (0.0, 2.0, np.inf)),),
        classes=classes, n_class=3,
    )  # fmt: skip
    assert list(out) == ["window", "per_theta_s", "groups"]
    assert out["window"]["n"] == n * 2 * W
    assert out["window"]["median_abs"] == pytest.approx(0.01)
    assert out["window"]["q90_abs"] == pytest.approx(0.02)
    assert list(out["per_theta_s"]) == ["0", "10", "80"]
    assert out["per_theta_s"]["80"]["median_abs"] == pytest.approx(0.5)
    assert list(out["groups"]) == [
        "v[0, 2)",
        "v[2, inf)",
        "class 1",
        "class 2",
        "class 3",
    ]
    assert out["groups"]["v[0, 2)"]["n"] == 2 * 2 * W
    assert out["groups"]["class 3"]["n"] == 0
    domain = values < 1.0
    out = V.nadir_summary(pred, truth, theta_s, window=window, bins=(), domain=domain)
    assert list(out) == [
        "window", "per_theta_s", "groups", "in_domain", "per_theta_s_in_domain",
    ]  # fmt: skip
    assert out["in_domain"]["n"] == 2 * W
    assert out["in_domain"]["share_of_window"] == 0.25
    assert out["per_theta_s_in_domain"]["80"]["n"] == W
    with pytest.raises(ValueError, match="n_class"):
        V.nadir_summary(pred, truth, theta_s, window=window, bins=(), classes=classes)


def test_l23_zenith_scores_known_answer():
    zenith = np.repeat([0.0, 30.0], 3)
    held = np.array([True, True, False, True, True, True])
    truth = np.ones((6, 4))
    pred = truth * np.where(zenith == 0.0, 1.01, 1.02)[:, None]
    out = V.l23_zenith_scores({"m": pred}, truth, held, zenith, (0.0, 30.0))
    row = out["m"]
    assert list(row) == ["held-out", "0.0", "30.0", "nonphysical_fraction"]
    assert row["0.0"] == pytest.approx(1.0)
    assert row["30.0"] == pytest.approx(2.0)
    assert row["held-out"] == pytest.approx(100 * np.sqrt((2e-4 + 3 * 4e-4) / 5))
    assert row["nonphysical_fraction"] == 0.0


# ------------------------------------------------- the transfer at nadir ---
def _synthetic(seed=0):
    rng = np.random.default_rng(seed)
    n, S, W = 20, 3, 7
    theta_s = np.array([0.0, 30.0, 60.0])
    rrs = rng.uniform(1e-4, 0.05, (n, S, W))
    H = rng.uniform(0.1, 0.6, (n, S, W))
    return rrs, theta_s, H


@pytest.mark.parametrize("downwelling", [False, True])
def test_nadir_transfer_refit_recovers_its_constants(downwelling):
    rrs, theta_s, H = _synthetic()
    A0, B = 0.51, 1.73
    Rrs = C.apply_nadir_transfer(rrs, theta_s, H, A0, B, downwelling)
    fits = C.fit_nadir_transfers(rrs, Rrs, theta_s, H)
    got = fits["downwelling" if downwelling else "theta_v only"]
    assert got["A0"] == pytest.approx(A0, rel=1e-10)
    assert got["B"] == pytest.approx(B, rel=1e-10)
    assert got["n_rows"] == rrs.size and got["n_dropped"] == 0


def test_nadir_transfer_is_the_shipped_transfer_at_nadir(jax_x64):
    rrs, theta_s, H = _synthetic(1)
    n, S, W = rrs.shape
    geom = Geometry(
        theta_s=jnp.asarray(np.tile(theta_s, n)),
        theta_v=jnp.zeros(n * S),
        dphi=jnp.zeros(n * S),
        diffuse_fraction=jnp.asarray(H.reshape(n * S, W)),
    )
    table = C.nadir_transfers(C.fit_nadir_transfers(rrs, rrs, theta_s, H))
    assert list(table)[:2] == [C.NADIR_TRANSFER_SHIPPED, C.NADIR_TRANSFER_SHIPPED_TD]
    for name, downwelling in (
        (C.NADIR_TRANSFER_SHIPPED, False),
        (C.NADIR_TRANSFER_SHIPPED_TD, True),
    ):
        A0, B, dw = table[name]
        assert dw is downwelling
        mine = C.apply_nadir_transfer(rrs, theta_s, H, A0, B, dw)
        ref = C.rrs_to_Rrs(
            jnp.asarray(rrs.reshape(n * S, W)),
            geometry=geom,
            transfer=C.default_fresnel_transfer(downwelling=downwelling),
        )
        np.testing.assert_allclose(mine.reshape(n * S, W), np.asarray(ref), rtol=1e-12)
