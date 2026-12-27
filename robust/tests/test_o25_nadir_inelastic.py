"""
Tests for the inelastic terms on ``mode="o25_nadir"`` (``rt_fit_o25_nadir.md``
step 8b, from JXP's answers to IQ1-IQ6).

On the committed 50-scene L23 inelastic fixture (no ``$OS_COLOR`` needed):

1. ``forward(mode="o25_nadir", inelastic=...)`` equals the hand composition
   ``Rrs_o25_nadir × f_R + φ_C K_fl (1 + δ_F) [+ scale K_cdom]`` to 1e-12 in
   float64: with the trained heads, analytic only, and with CDOM on.
2. ``inelastic=None`` and an all-off ``Inelastic`` return the elastic result
   bit for bit, for ``forward`` and ``rrs_forward``.
3. ``rrs_forward`` is O25's own transfer applied to ``forward``.
4. float64 gradients against central finite differences in ``phi_C``,
   ``a``, ``bb_w``, ``bb_p``, ``a_ph`` and ``theta_s``.
5. The θs > 60° ``DomainWarning`` fires with a process on, not with
   ``inelastic=None``, and never under ``jit``.
6. ``ValueError`` for fluorescence without ``a_ph`` (and CDOM without
   ``a_cdom``), as for ``mode="ztt"``.

The step 6b test that pinned the old "elastic only" ``ValueError`` is
replaced by these (``test_o25_pb24_nadir.py``).
"""

from __future__ import annotations

import dataclasses
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robust.rt import conventions as C
from robust.rt import hybrid, inelastic_corr
from robust.rt import inelastic as INEL
from robust.rt import o25 as O25
from robust.rt.cdom_fl import cdom_kernel
from robust.rt.types import CDOMFl, Inelastic

#: Samples taken from the fixture: a few scenes at each of 0/30/60°.
_TAKE = np.array([0, 1, 2, 50, 51, 52, 100, 101, 102])


def _f64(tree):
    """Cast every array leaf of a pytree to float64."""
    return jax.tree.map(lambda x: jnp.asarray(np.asarray(x), dtype=jnp.float64), tree)


@pytest.fixture
def case(jax_x64, l23_small_inelastic_batch):
    """``(iops, phase, geometry, wave)`` in float64, nine nadir samples."""
    b = l23_small_inelastic_batch
    take = lambda x: jnp.asarray(np.asarray(x)[_TAKE])  # noqa: E731
    iops = _f64(jax.tree.map(take, b.iops))
    phase = _f64(jax.tree.map(take, b.phase_params))
    geom = _f64(jax.tree.map(take, b.geometry))
    wave = jnp.asarray(np.asarray(b.wave), dtype=jnp.float64)
    assert set(np.asarray(geom.theta_s).tolist()) == {0.0, 30.0, 60.0}
    return iops, phase, geom, wave


@pytest.fixture(scope="module")
def heads():
    return inelastic_corr.load_default()


def _hand(iops, geom, wave, inelastic, heads):
    """The composition law written out independently of ``hybrid``."""
    out = O25.Rrs_o25_nadir(iops, None, geom, wave)
    if inelastic.raman:
        f_r = INEL.raman_factor(iops, geom, wave)
        if heads is not None:
            f_r = 1.0 + (f_r - 1.0) * (1.0 + heads.raman.delta(iops, geom, wave))
        out = out * f_r
    if inelastic.fluorescence:
        k = INEL.fluorescence_kernel(iops, geom, wave)
        if heads is not None:
            k = k * (1.0 + heads.fl.delta(iops, geom, wave))
        out = out + jnp.asarray(inelastic.phi_C)[..., None] * k
    if inelastic.cdom_fl is not None:
        out = out + inelastic.cdom_fl.scale * cdom_kernel(iops, geom, wave)
    return out


# ------------------------------------------------------- 1: the composition --
@pytest.mark.parametrize(
    "inel, use_heads",
    [
        (Inelastic(), True),
        (Inelastic(), False),
        (Inelastic(fluorescence=False), True),
        (Inelastic(phi_C=0.035, cdom_fl=CDOMFl(scale=1.3)), True),
    ],
    ids=["raman+fl,heads", "raman+fl,analytic", "raman,heads", "raman+fl+cdom"],
)
def test_forward_equals_hand_composition(case, heads, inel, use_heads):
    iops, phase, geom, wave = case
    corrections = heads if use_heads else False
    got = hybrid.forward(
        iops, phase, geom, wave, "o25_nadir", inelastic=inel, corrections=corrections
    )
    want = _hand(iops, geom, wave, inel, heads if use_heads else None)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-12, atol=0)
    # And it is not the elastic model: the terms are really there.
    elastic = np.asarray(O25.Rrs_o25_nadir(iops, None, geom, wave))
    assert np.all(np.asarray(got) > elastic)


def test_default_corrections_are_the_trained_heads(case, heads):
    iops, phase, geom, wave = case
    default = hybrid.forward(
        iops, phase, geom, wave, "o25_nadir", inelastic=Inelastic()
    )
    explicit = hybrid.forward(
        iops, phase, geom, wave, "o25_nadir", inelastic=Inelastic(), corrections=heads
    )
    np.testing.assert_array_equal(np.asarray(default), np.asarray(explicit))


# ---------------------------------------------- 2: the elastic path, untouched --
@pytest.mark.parametrize(
    "inel", [None, Inelastic(raman=False, fluorescence=False)], ids=["None", "all-off"]
)
def test_elastic_path_is_bit_identical(case, inel):
    iops, phase, geom, wave = case
    np.testing.assert_array_equal(
        np.asarray(
            hybrid.forward(iops, phase, geom, wave, "o25_nadir", inelastic=inel)
        ),
        np.asarray(O25.Rrs_o25_nadir(iops, phase, geom, wave)),
    )
    np.testing.assert_array_equal(
        np.asarray(
            hybrid.rrs_forward(iops, phase, geom, wave, "o25_nadir", inelastic=inel)
        ),
        np.asarray(O25.rrs_o25_nadir(iops, phase, geom, wave)),
    )


# --------------------------------------------------- 3: rrs is O25's transfer --
def test_rrs_forward_is_o25_transfer_of_forward(case):
    iops, phase, geom, wave = case
    H = jnp.full(iops.a.shape, 0.2)
    for g in (geom, dataclasses.replace(geom, diffuse_fraction=H)):
        Rrs = hybrid.forward(iops, phase, g, wave, "o25_nadir", inelastic=Inelastic())
        rrs = hybrid.rrs_forward(
            iops, phase, g, wave, "o25_nadir", inelastic=Inelastic()
        )
        np.testing.assert_array_equal(
            np.asarray(rrs), np.asarray(O25.o25_nadir_Rrs_to_rrs(Rrs, g))
        )
    # The elastic rrs_o25_nadir goes through the same helper.
    np.testing.assert_array_equal(
        np.asarray(O25.rrs_o25_nadir(iops, None, geom, wave)),
        np.asarray(O25.o25_nadir_Rrs_to_rrs(O25.Rrs_o25_nadir(iops, None, geom), geom)),
    )


# ------------------------------------------------------------ 4: gradients --
def _fd_check(fun, x, direction, h, rtol):
    """``jvp`` of a scalar ``fun`` at ``x`` along ``direction`` vs central FD."""
    _, tangent = jax.jvp(fun, (x,), (direction,))
    fd = (fun(x + h * direction) - fun(x - h * direction)) / (2 * h)
    np.testing.assert_allclose(float(tangent), float(fd), rtol=rtol)


@pytest.mark.parametrize("field", ["a", "bb_w", "bb_p", "a_ph"])
def test_gradient_in_iops_matches_finite_differences(case, heads, field):
    iops, phase, geom, wave = case
    inel = Inelastic(cdom_fl=CDOMFl(scale=1.0))
    x0 = getattr(iops, field)
    direction = x0 * jnp.asarray(np.random.default_rng(3).uniform(0.5, 1.5, x0.shape))

    def fun(x):
        i = dataclasses.replace(iops, **{field: x})
        return hybrid.forward(
            i, phase, geom, wave, "o25_nadir", inelastic=inel, corrections=heads
        ).sum()

    _fd_check(fun, x0, direction, h=1e-6, rtol=1e-6)


def test_gradient_in_phi_C_is_the_kernel(case, heads):
    iops, phase, geom, wave = case

    def fun(phi):
        inel = Inelastic(phi_C=phi)
        return hybrid.forward(
            iops, phase, geom, wave, "o25_nadir", inelastic=inel, corrections=heads
        ).sum()

    _fd_check(fun, jnp.asarray(0.02), jnp.asarray(1.0), h=1e-4, rtol=1e-8)
    # Exactly linear in phi_C: the derivative is the corrected kernel's sum.
    k = INEL.fluorescence_kernel(iops, geom, wave) * (
        1.0 + heads.fl.delta(iops, geom, wave)
    )
    np.testing.assert_allclose(
        float(jax.grad(fun)(jnp.asarray(0.02))), float(k.sum()), rtol=1e-12
    )


@pytest.mark.parametrize("theta", [12.0, 45.0])
def test_gradient_in_theta_s_matches_finite_differences(case, heads, theta):
    # Away from the sky's 0/30/60° anchors, where Ed's linear interpolation
    # has kinks.
    iops, phase, geom, wave = case

    def fun(t):
        g = dataclasses.replace(geom, theta_s=jnp.full(geom.theta_s.shape, t))
        return hybrid.forward(
            iops, phase, g, wave, "o25_nadir", inelastic=Inelastic(), corrections=heads
        ).sum()

    _fd_check(fun, jnp.asarray(theta), jnp.asarray(1.0), h=1e-4, rtol=1e-6)


# ------------------------------------------------------ 5: the 60° warning --
def _sun(geom, theta):
    return dataclasses.replace(geom, theta_s=jnp.full(geom.theta_s.shape, theta))


def test_warns_above_60_with_inelastic_only(case, heads):
    iops, phase, geom, wave = case
    high = _sun(geom, 65.0)
    for fn in (hybrid.forward, hybrid.rrs_forward):
        with pytest.warns(C.DomainWarning, match="clamps to 60°"):
            fn(
                iops,
                phase,
                high,
                wave,
                "o25_nadir",
                inelastic=Inelastic(),
                corrections=heads,
            )
        with warnings.catch_warnings():
            warnings.simplefilter("error", C.DomainWarning)
            fn(iops, phase, high, wave, "o25_nadir")  # elastic: 65° ≤ 70°, silent
            # 60° exactly: silent.
            fn(
                iops,
                phase,
                geom,
                wave,
                "o25_nadir",
                inelastic=Inelastic(),
                corrections=heads,
            )


def test_no_warning_under_jit(case, heads):
    iops, phase, geom, wave = case
    f = jax.jit(
        lambda g: hybrid.forward(
            iops, phase, g, wave, "o25_nadir", inelastic=Inelastic(), corrections=heads
        )
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", C.DomainWarning)
        out = f(_sun(geom, 65.0))
    assert np.all(np.isfinite(np.asarray(out)))


# ------------------------------------------------------ 6: input guards --
def test_fluorescence_needs_a_ph_and_cdom_needs_a_cdom(case):
    iops, phase, geom, wave = case
    no_aph = dataclasses.replace(iops, a_ph=None)
    no_cdom = dataclasses.replace(iops, a_cdom=None)
    cdom_only = Inelastic(fluorescence=False, cdom_fl=CDOMFl())
    raman = Inelastic(fluorescence=False)
    for fn in (hybrid.forward, hybrid.rrs_forward):
        with pytest.raises(ValueError, match="requires IOPs.a_ph"):
            fn(no_aph, phase, geom, wave, "o25_nadir", inelastic=Inelastic())
        with pytest.raises(ValueError, match="requires IOPs.a_cdom"):
            fn(no_cdom, phase, geom, wave, "o25_nadir", inelastic=cdom_only)
        # Raman alone needs neither.
        out = fn(
            no_aph, phase, geom, wave, "o25_nadir", inelastic=raman, corrections=False
        )
        assert np.all(np.isfinite(np.asarray(out)))
