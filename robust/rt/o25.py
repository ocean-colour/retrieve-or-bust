"""
O25 (Pitarch et al. 2025): the four-coefficient elastic forward model.

``Rrs = (Gw0 + Gw1 w_bw) w_bw + (Gp0 + Gp1 w_bp) w_bp`` with
``w_bw = bb_w/(a+bb)`` and ``w_bp = bb_p/(a+bb)`` (*Remote Sens. Environ.*
**329**, 114920, Eqs. 3-4). The coefficients are indexed by geometry only;
the form has no wavelength, phase-function or sky input.

**Why a module of its own** (M9 task 1; ``rt_fit_o25_nadir.md`` Q12, Q19 (b)).
O25 entered at M4 as a rival in :mod:`robust.rt.baselines`, beside standard
Gordon. M9 optimises the form for nadir viewing and may ship it as a model we
build on, so every O25 name moved here unchanged and ``baselines`` keeps
Gordon alone. Nothing is re-exported from ``baselines``.

What is here, all moved verbatim from ``baselines`` (M4, M8 tasks 5-6):

- :data:`O25_L23_REFIT`, :func:`o25_coefficients`, :func:`Rrs_o25`,
  :func:`rrs_o25`, :func:`fit_o25` -- the zenith-only table refit on L23 and
  the forward model;
- :class:`O25Table`, :func:`fit_o25_table` -- the table over all three
  geometry angles and its closed-form per-node fitter (``weighted=True`` is
  ours; ``weighted=False, rrs_max=O25_RRS_CEILING`` is the paper's);
- :func:`o25_published_table` and its constants -- the published LUTs, read
  at run time from the GPL-3.0 checkout at ``$O25_DIR`` and never copied in
  (``rt_fit_pb24.md`` Q17 (a)).

**"O25 (PB24_nadir)"** (M9 task 5; ``rt_fit_o25_nadir.md`` Q27-Q32):
:func:`Rrs_o25_nadir` / :func:`rrs_o25_nadir`, the form fitted at nadir on
PB24 by relative least squares with each G a cubic in ``cos θs_w``
(:data:`O25_PB24_NADIR_LEGENDRE`, our coefficients, with provenance and the
training digest). Smooth and differentiable in the IOPs and ``θs``.

**Elastic only.** PB24 and L23 are fitted Raman-free here, and the
functions in this module are elastic (``rt_fit_pb24.md`` Q43). Since
``rt_fit_o25_nadir.md`` step 8b, :func:`robust.rt.hybrid.forward` composes
the inelastic terms (Raman, chlorophyll and CDOM fluorescence) onto
"O25 (PB24_nadir)" in ``Rrs`` when ``mode="o25_nadir"`` is given an
``inelastic`` configuration.
"""

from __future__ import annotations

import os
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from . import conventions

__all__ = [  # noqa: RUF022  - grouped by role
    "O25_L23_REFIT",
    "O25_RRS_CEILING",
    "o25_coefficients",
    "Rrs_o25",
    "rrs_o25",
    "fit_o25",
    "O25Table",
    "fit_o25_table",
    "O25_DIR_ENV",
    "O25_PUBLISHED_FILES",
    "O25_PUBLISHED_THETA_S",
    "O25_PUBLISHED_THETA_V",
    "O25_PUBLISHED_DPHI",
    "o25_checkout_dir",
    "o25_published_table",
    # M9: fitting objectives
    "O25_OBJECTIVES",
    "O25_PACE5_FRACTION",
    "o25_albedos",
    "o25_objective_weights",
    "fit_o25_weighted",
    "Rrs_o25_nodes",
    # M9: the shipped nadir model
    "O25_PB24_NADIR_NAME",
    "O25_PB24_NADIR_LEGENDRE",
    "O25_PB24_NADIR_MU_RANGE",
    "O25_PB24_NADIR_THETA_S_MAX",
    "O25_PB24_NADIR_THETA_V_TOL",
    "O25_PB24_NADIR_N_TRAINING",
    "O25_PB24_NADIR_TRAINING_DIGEST",
    "O25_PB24_NADIR_PROVENANCE",
    "o25_pb24_nadir_coefficients",
    "Rrs_o25_nadir",
    "rrs_o25_nadir",
    "o25_nadir_Rrs_to_rrs",
]


#: O25's four coefficients, refit on L23 — **not** the published values.
#:
#: Rows are ``(theta_s_deg, Gw0, Gw1, Gp0, Gp1)``. Fitted by :func:`fit_o25` on the
#: **``scene_train`` split only** (2656 samples per zenith x 81 lambda), by closed-form
#: relatively-weighted least squares, and embedded here so O25 is usable and testable
#: without ``$OS_COLOR`` — the same reasoning that puts ``BB_W_L23`` in
#: :mod:`robust.rt.conventions`. ``test_o25.py`` refits and checks these numbers
#: reproduce, so the table cannot drift from the code that made it.
#:
#: **Why these are a refit and not Pitarch et al.'s own numbers.** The published ``G``
#: lookup tables are not printed in the paper (it shows them only as plots) and are not
#: in this repo; they live in the authors' code. Re-fitting is the alternative the paper
#: itself uses when it evaluates O25 on L23 (its Fig. 3). So every table and figure must
#: call this **"O25 form, refit on L23"** — it is a strong benchmark, but it is not a
#: statement about the published model, and it has seen our training data.
#: (Since M8 task 5 the published LUTs are read at run time from the GPL-3.0
#: checkout by :func:`o25_published_table`; they are still not stored here.)
#:
#: **The refit has no sensor-zenith or azimuth axis**, because L23 is nadir-only. The
#: real O25 indexes all three geometry angles; ours indexes the solar zenith alone.
O25_L23_REFIT = (
    (0.0, 0.05866762, 0.02490574, 0.04018414, 0.12313511),
    (30.0, 0.05721442, 0.02932806, 0.04007408, 0.15273771),
    (60.0, 0.05249313, 0.03749838, 0.03936996, 0.20619877),
)

#: float: O25's stated validity ceiling -- the quadratic was fitted for ``Rrs``
#: up to this value.
#: L23 reaches 0.0248, well inside it, so nothing here extrapolates in brightness.
O25_RRS_CEILING = 0.06


def o25_coefficients(
    theta_s, coeffs=O25_L23_REFIT
) -> tuple[
    Float[Array, "..."], Float[Array, "..."], Float[Array, "..."], Float[Array, "..."]
]:
    """Interpolate ``(Gw0, Gw1, Gp0, Gp1)`` to a solar zenith.

    O25's coefficients are a lookup table over geometry, so using it at an arbitrary
    angle means interpolating -- which is how the published model is used too.

    Parameters
    ----------
    theta_s : Array
        Solar zenith angle (degrees), any shape.
    coeffs : sequence of tuple, optional
        Rows of ``(theta_s_deg, Gw0, Gw1, Gp0, Gp1)``, ascending in angle. Defaults to
        :data:`O25_L23_REFIT`; pass the published table here to score the real O25.

    Returns
    -------
    tuple of Array
        The four coefficients, broadcast to ``theta_s``'s shape.

    Notes
    -----
    Linear in the angle and **flat outside the tabulated range** -- ``jnp.interp``
    clamps rather than extrapolating a ramp, which is the conservative choice: a linear
    extrapolation of ``Gp1`` past 60 deg grows without bound, while a held value at
    least stays inside the fitted family. Either way it is extrapolation, and the
    honest response is to report it rather than to trust it.

    Differentiable in ``theta_s`` **except at the tabulated angles themselves**,
    where a piecewise-linear lookup has a kink: ``jax.grad`` takes one one-sided
    slope there while a central difference averages both, and the two disagree by
    O(1) (measured: 69% at 30 deg). That is inherent to a lookup-table model rather
    than a defect here -- but it matters, because L23's three solar zeniths *are*
    the nodes, so a finite-difference check on L23 geometry lands on one every time.
    Check the gradient at an intermediate angle instead: at 45 deg it agrees to
    2.7e-10.
    """
    table = jnp.asarray(coeffs)
    angles = table[:, 0]
    theta_s = jnp.asarray(theta_s)
    return tuple(jnp.interp(theta_s, angles, table[:, i]) for i in range(1, 5))


def Rrs_o25(
    iops,
    phase_params=None,
    geometry=None,
    wave: Float[Array, " wave"] | None = None,
    *,
    coeffs=O25_L23_REFIT,
) -> Float[Array, "*batch wave"]:
    """Above-water reflectance from the O25 bivariate quadratic.

    ``Rrs = (Gw0 + Gw1 w_bw) w_bw + (Gp0 + Gp1 w_bp) w_bp``, with
    ``w_bw = bb_w/(a+bb)`` and ``w_bp = bb_p/(a+bb)`` (Pitarch et al. 2025,
    *Remote Sens. Environ.* **329**, 114920, Eqs. 3-4).

    **This is the one comparison model that is defined in ``Rrs``**, not ``rrs``, which
    is why the pair here is the reverse of :func:`~robust.rt.baselines.rrs_gordon` /
    :func:`~robust.rt.baselines.Rrs_gordon`:
    ``Rrs_o25`` is the primitive and :func:`rrs_o25` converts for scoring.

    Parameters
    ----------
    iops : robust.rt.types.IOPs
        Absorption and the water/particle backscattering split. O25 uses the split
        directly -- it is a two-branch model, one branch per backscattering source --
        which is why it costs this project nothing: ``bb_w`` and ``bb_p`` are already
        separate fields (design §3).
    phase_params : optional
        **Ignored.** Not an oversight: O25 has no phase-function input at all. Its
        coefficients were calibrated on a set with *prescribed* Fournier-Forand phase
        functions, so phase-function shape is baked into the fitted numbers rather than
        being adjustable. That is the limitation the ZTT backbone exists to address.
    geometry : robust.rt.types.Geometry
        Solar zenith is **used** (unlike Gordon). ``theta_v`` and ``dphi`` are ignored
        by this refit because L23 is nadir-only; the published model indexes them.
        ``theta_v`` is the **above-water** view zenith, which is what an
        :class:`O25Table` is indexed by (O25 is defined in ``Rrs``, tabulated at
        PB24's above-water nodes), so nothing here refracts it.
    wave : Array, optional
        **Ignored.** The coefficients are wavelength-independent *by construction* --
        λ enters only through the IOPs. This is a design feature of O25, not a
        simplification made here.
    coeffs : sequence of tuple or O25Table, optional
        As :func:`o25_coefficients`, or an :class:`O25Table` indexed by all three
        geometry angles -- which is what the published model does and what a fair
        benchmark on a multi-angular dataset needs.

    Returns
    -------
    Array
        ``Rrs``, sr^-1, shape ``(..., n_wave)``.

    Raises
    ------
    ValueError
        If ``geometry`` is ``None``. Gordon can be called without one because it is
        genuinely zenith-blind; O25 cannot, and silently substituting a default angle
        would produce plausible numbers from the wrong coefficients.
    """
    if geometry is None:
        raise ValueError(
            "Rrs_o25 needs a geometry: its coefficients are indexed by solar zenith. "
            "(rrs_gordon accepts geometry=None because Gordon has no zenith term.)"
        )
    bb = iops.bb
    denom = iops.a + bb
    w_bw = iops.bb_w / denom
    w_bp = iops.bb_p / denom
    if isinstance(coeffs, O25Table):
        Gw0, Gw1, Gp0, Gp1 = coeffs.coefficients(geometry)
    else:
        Gw0, Gw1, Gp0, Gp1 = o25_coefficients(geometry.theta_s, coeffs)
    # theta_s is per-sample; the albedos are per-sample-and-wavelength.
    Gw0, Gw1, Gp0, Gp1 = (g[..., None] for g in (Gw0, Gw1, Gp0, Gp1))
    return (Gw0 + Gw1 * w_bw) * w_bw + (Gp0 + Gp1 * w_bp) * w_bp


def rrs_o25(
    iops,
    phase_params=None,
    geometry=None,
    wave: Float[Array, " wave"] | None = None,
    *,
    coeffs=O25_L23_REFIT,
    transfer=None,
) -> Float[Array, "*batch wave"]:
    """Subsurface reflectance from O25 — :func:`Rrs_o25` through the interface.

    Parameters
    ----------
    iops, phase_params, geometry, wave, coeffs
        As :func:`Rrs_o25`.
    transfer : robust.rt.conventions.TransferLike, optional
        Geometry-aware surface transfer: a ``SurfaceTransfer`` table or (M8
        task 4) a ``FresnelTransfer``. ``None`` (the default) uses the nadir
        constants, which is what M0-M4 measured. See the Notes.

    Returns
    -------
    Array
        ``rrs``, sr^-1, shape ``(..., n_wave)``.

    Notes
    -----
    Scoring happens in ``rrs`` (design §6), so this is the entry point the metrics
    call. Note the asymmetry it introduces: O25's coefficients were fitted against
    ``Rrs``, so the conversion sits *between* the fit and the score. Any table
    reporting O25's rRMS should say so.

    **This is the one scoring path the nadir surface transfer contaminates.**
    ``rrs_gordon`` and ``rrs_ZTT`` are primitives and never touch it; O25 alone is
    defined in ``Rrs``. On a multi-angular dataset, leaving ``transfer=None``
    charges O25 with the interface's error on top of its own -- so pass a
    fitted transfer whenever the geometry leaves nadir, or the benchmark is one
    we broke. (M5 measured that error as a median 33% at ``theta_v = 60``,
    record §7.10, on a mismatched pairing; correctly paired it is 6.8%, M8
    task 3, and ``design/ztt_pb24/surface_fresnel.md`` has the per-angle
    numbers for every transfer.)
    """
    Rrs = Rrs_o25(iops, phase_params, geometry, wave, coeffs=coeffs)
    if transfer is None:
        return conventions.Rrs_to_rrs(Rrs)
    return conventions.Rrs_to_rrs(Rrs, geometry=geometry, transfer=transfer)


def fit_o25(
    iops,
    Rrs: Float[Array, "sample wave"],
    geometry,
    *,
    train,
    zeniths=None,
    weighted: bool = True,
) -> tuple[tuple[float, float, float, float, float], ...]:
    """Fit O25's four coefficients per solar zenith, by least squares.

    **Closed form, not an optimisation.** The model is linear in its coefficients --
    ``Rrs = Gw0 w_bw + Gw1 w_bw^2 + Gp0 w_bp + Gp1 w_bp^2`` -- so this is one
    ``lstsq`` per zenith. There is no seed, no learning rate and no stopping rule, so
    the result is deterministic by construction rather than by care.

    Parameters
    ----------
    iops : robust.rt.types.IOPs
        The full batch.
    Rrs : Array
        Reference **above-water** reflectance, shape ``(n_sample, n_wave)``. O25 is
        defined in ``Rrs``, so it is fitted there.
    geometry : robust.rt.types.Geometry
        Per-sample solar zenith, used to group the fit.
    train : numpy.ndarray
        Boolean mask over the sample axis. **Required**: fitting a comparison model on
        the test split would flatter the model it is being compared against, and it is
        the one direction of bias nobody thinks to check.
    zeniths : sequence of float, optional
        The angles to fit separately.
    weighted : bool, optional
        Weight each residual by ``1/Rrs`` (default), so the objective matches the
        **relatively weighted** rRMS everything here is scored with. ``False``
        reproduces the paper's unweighted fit.

    Returns
    -------
    tuple of tuple
        Rows of ``(theta_s_deg, Gw0, Gw1, Gp0, Gp1)``, suitable for
        :data:`O25_L23_REFIT`.

    Raises
    ------
    ValueError
        If ``train`` selects no samples at one of ``zeniths``.

    Notes
    -----
    **The weighting is not a detail.** Measured on L23: the weighted fit reaches
    0.68-0.73% rRMS while the paper's unweighted fit reaches 2.5-2.7%, because an
    unweighted objective in ``Rrs`` optimises the bright blue and abandons the dark
    red -- exactly the failure mode the project's relative metric exists to expose.
    Fitting a *rival* model with the wrong objective would have made our own hybrid
    look four times better than a fair comparison allows, so the default is the fair
    one and the paper's choice is behind a flag.
    """
    a = np.asarray(iops.a)
    bb_w = np.asarray(iops.bb_w)
    bb_p = np.asarray(iops.bb_p)
    denom = a + bb_w + bb_p
    w_bw, w_bp = bb_w / denom, bb_p / denom
    Rrs = np.asarray(Rrs)
    theta_s = np.asarray(geometry.theta_s)
    train = np.asarray(train)

    present = np.unique(theta_s[train])
    if present.size == 0:
        raise ValueError("fit_o25: the train mask selects no samples at all")
    if zeniths is None:
        zeniths = tuple(float(z) for z in present)
    else:
        # The default used to be (0, 30, 60), which is right for L23 and silently
        # wrong for anything else: on PB24 it fits 3 of the 8 in-window zeniths
        # and interpolates across the other 5 without a word. Naming a subset is
        # now something a caller has to mean.
        uncovered = [z for z in present if not np.any(np.isclose(z, zeniths))]
        if uncovered:
            raise ValueError(
                f"fit_o25: the training data contains solar zeniths "
                f"{[round(z, 2) for z in uncovered]} that `zeniths` does not "
                f"cover, so they would be interpolated across rather than fitted. "
                f"Pass zeniths=None to derive them from the data."
            )

    rows = []
    for zenith in zeniths:
        mask = train & (theta_s == zenith)
        if not mask.any():
            raise ValueError(
                f"fit_o25: the train mask selects no samples at theta_s = {zenith}"
            )
        design = np.stack(
            [w_bw[mask], w_bw[mask] ** 2, w_bp[mask], w_bp[mask] ** 2], axis=-1
        ).reshape(-1, 4)
        target = Rrs[mask].reshape(-1)
        if weighted:
            # min sum(((X b - y)/y)^2) == min sum((X/y . b - 1)^2)
            beta, *_ = np.linalg.lstsq(
                design / target[:, None], np.ones_like(target), rcond=None
            )
        else:
            beta, *_ = np.linalg.lstsq(design, target, rcond=None)
        rows.append((float(zenith), *(float(v) for v in beta)))
    return tuple(rows)


# ------------------------------------------------- O25 over the full geometry -


@dataclass(frozen=True)
class O25Table:
    """O25's four coefficients tabulated against **all three** geometry angles.

    :data:`O25_L23_REFIT` indexes the solar zenith alone, because L23 is
    nadir-only -- there was nothing else to index. The published O25 indexes
    ``theta_s``, ``theta_v`` and ``dphi``, and on PB24 the difference is not
    cosmetic: a zenith-only fit must average 8 x 13 = 104 view geometries into
    four numbers per zenith, which cannot represent a BRDF at all.

    **Why this matters for M5's gate, in the direction that costs us.** PB24 is
    O25's own calibration set, so the *published* O25 is favoured there. But the
    O25 *we can fit* with a zenith-only table is handicapped off-nadir, and a
    hybrid that beat it would be beating our own fitter. This class removes that
    excuse; any remaining margin has to be earned.

    Attributes
    ----------
    theta_s, theta_v, dphi : numpy.ndarray
        Ascending node vectors, degrees.
    G : numpy.ndarray
        Shape ``(n_theta_s, n_theta_v, n_dphi, 4)``, the coefficients
        ``(Gw0, Gw1, Gp0, Gp1)`` at each node.
    provenance : str
        What was fitted, on what.
    """

    theta_s: np.ndarray
    theta_v: np.ndarray
    dphi: np.ndarray
    G: np.ndarray
    provenance: str = ""

    @property
    def shape(self) -> tuple[int, int, int]:
        """``(n_theta_s, n_theta_v, n_dphi)``."""
        return (self.theta_s.size, self.theta_v.size, self.dphi.size)

    @property
    def n_coefficient(self) -> int:
        """Free numbers in the table."""
        return int(np.asarray(self.G).size)

    def coefficients(self, geometry):
        """``(Gw0, Gw1, Gp0, Gp1)`` at a geometry, by trilinear interpolation.

        Parameters
        ----------
        geometry : robust.rt.types.Geometry

        Returns
        -------
        tuple of Array
            Four arrays shaped like ``geometry.theta_s``.

        Notes
        -----
        Clamps outside the nodes and has kinks at them, exactly as
        :func:`o25_coefficients` does in one dimension -- so gradient checks go
        *between* nodes (M4 gotcha 4).
        """
        nodes = (self.theta_s, self.theta_v, self.dphi)
        values = conventions.interp_geometry(self.G, nodes, geometry)
        return tuple(values[..., i] for i in range(4))

    @classmethod
    def from_rows(cls, rows=O25_L23_REFIT, provenance: str = "") -> O25Table:
        """Lift a zenith-only table (:data:`O25_L23_REFIT`'s shape) to this form.

        The lifted table has one ``theta_v`` and one ``dphi`` node, so it
        evaluates to the same numbers the 1-D path gives -- which is what makes
        the two comparable on the same footing.

        Parameters
        ----------
        rows : sequence of tuple
            ``(theta_s_deg, Gw0, Gw1, Gp0, Gp1)``.
        provenance : str, optional

        Returns
        -------
        O25Table
        """
        table = np.asarray(rows, dtype=float)
        return cls(
            theta_s=table[:, 0],
            theta_v=np.array([0.0]),
            dphi=np.array([0.0]),
            G=table[:, 1:].reshape(table.shape[0], 1, 1, 4),
            provenance=provenance or "lifted from a zenith-only table",
        )


def fit_o25_table(
    iops,
    Rrs: Float[Array, "sample wave"],
    geometry,
    *,
    train,
    weighted: bool = True,
    min_samples: int = 40,
    rrs_max: float | None = None,
) -> O25Table:
    """Fit O25's coefficients at every ``(theta_s, theta_v, dphi)`` node.

    The three-dimensional counterpart of :func:`fit_o25`, and the same closed
    form: the model is linear in its four coefficients, so this is one ``lstsq``
    per grid cell -- no seed, no learning rate, no stopping rule.

    Parameters
    ----------
    iops : robust.rt.types.IOPs
    Rrs : Array
        Reference above-water reflectance, shape ``(n_sample, n_wave)``.
    geometry : robust.rt.types.Geometry
        Per-sample angles; the nodes are **derived from the data**, never
        defaulted. That is deliberate: :func:`fit_o25`'s
        ``zeniths=(0.0, 30.0, 60.0)`` default silently fits 3 of PB24's 8
        in-window zeniths and interpolates the rest.
    train : array_like
        Boolean mask; a rival is fitted on the training split only.
    weighted : bool, optional
        Relatively-weighted least squares (default), matching the metric.
        ``False`` reproduces the paper's unweighted objective -- worth ~4x, so
        the fair one is the default (record §6.7).
    min_samples : int, optional
        Refuse a cell with fewer than this many points (counted after the
        ``rrs_max`` cut). Four coefficients from a handful of samples is noise
        wearing a benchmark's clothes.
    rrs_max : float, optional
        Keyword-only (M8 task 5). When given, drop every **point** (one sample
        at one band) whose reference ``Rrs`` exceeds it, before the fit. The cut
        is per point, not per spectrum: the paper aggregates the
        ``(omega_bw, omega_bp) -> Rrs`` points "irrespective of the wavelength"
        (Pitarch et al. 2025 §2.2) and fits "up to Rrs = 0.06 sr^-1". ``None``
        (the default) keeps every point, bit-identical to the function before
        the option existed.

    Returns
    -------
    O25Table

    Raises
    ------
    ValueError
        If any node cell is empty or under-populated.

    Notes
    -----
    **The paper's recipe** (Pitarch et al. 2025 §2.2, reproduced in M8 task 5
    by ``design/py/reproduce_o25.py``) is::

        fit_o25_table(iops, Rrs, geometry,
                      train=np.ones(n_sample, bool),   # every sample at every node
                      weighted=False,                   # unweighted LSQ in Rrs
                      rrs_max=O25_RRS_CEILING)          # points with Rrs > 0.06 out

    on the PB24 **OLCI** set (12 bands, all 5000 realisations, all 1300
    geometries), which gives each node its own fit on <= 60,000 points. An
    all-``True`` ``train`` is how "every node fitted on all samples at that node"
    is spelled: the mask stays required so that fitting on a test split is
    always a visible choice. The published O25 was calibrated that way, so it
    has seen every PB24 test set.
    """
    a = np.asarray(iops.a)
    bb_w = np.asarray(iops.bb_w)
    bb_p = np.asarray(iops.bb_p)
    denom = a + bb_w + bb_p
    w_bw, w_bp = bb_w / denom, bb_p / denom
    Rrs = np.asarray(Rrs)
    train = np.asarray(train)

    angles = [
        np.asarray(getattr(geometry, name), dtype=float)
        for name in ("theta_s", "theta_v", "dphi")
    ]
    nodes = [np.unique(angle[train]) for angle in angles]
    shape = tuple(node.size for node in nodes)
    index = [
        np.searchsorted(node, angle) for node, angle in zip(nodes, angles, strict=True)
    ]
    flat = (index[0] * shape[1] + index[1]) * shape[2] + index[2]

    G = np.full((*shape, 4), np.nan)
    thin = []
    for cell in np.unique(flat[train]):
        mask = train & (flat == cell)
        design = np.stack(
            [w_bw[mask], w_bw[mask] ** 2, w_bp[mask], w_bp[mask] ** 2], axis=-1
        ).reshape(-1, 4)
        target = Rrs[mask].reshape(-1)
        if rrs_max is not None:
            keep = target <= rrs_max
            design, target = design[keep], target[keep]
        if target.size < min_samples:
            thin.append((int(cell), int(target.size)))
            continue
        if weighted:
            beta, *_ = np.linalg.lstsq(
                design / target[:, None], np.ones_like(target), rcond=None
            )
        else:
            beta, *_ = np.linalg.lstsq(design, target, rcond=None)
        G[np.unravel_index(cell, shape)] = beta

    if thin:
        raise ValueError(
            f"fit_o25_table: {len(thin)} node cell(s) had fewer than {min_samples} "
            f"samples (smallest {min(n for _, n in thin)}); four coefficients from "
            "that many points is noise, not a benchmark"
        )
    missing = int(np.isnan(G[..., 0]).sum())
    if missing:
        raise ValueError(
            f"fit_o25_table: {missing} of {G[..., 0].size} node cells had no "
            "training samples; the table would interpolate across the hole"
        )
    return O25Table(
        theta_s=nodes[0],
        theta_v=nodes[1],
        dphi=nodes[2],
        G=G,
        provenance=(
            f"fitted on {int(train.sum())} samples, "
            f"{'weighted' if weighted else 'unweighted'}, "
            f"{shape[0]}x{shape[1]}x{shape[2]} nodes"
            + ("" if rrs_max is None else f", points with Rrs > {rrs_max} dropped")
        ),
    )


# ------------------------------------------------ O25 as published (M8 task 5) -

#: str: Environment variable naming the O25 checkout (github.com/jaipipor/O25).
O25_DIR_ENV = "O25_DIR"

#: The four published LUT files, in :class:`O25Table`'s coefficient order
#: ``(Gw0, Gw1, Gp0, Gp1)``. Note the file names put the order digit first
#: (``G0w`` is ``Gw0``), so this is *not* the alphabetical order.
O25_PUBLISHED_FILES = ("G0w.txt", "G1w.txt", "G0p.txt", "G1p.txt")

#: The published LUT's solar-zenith nodes (PB24's), 0-80 by 10 and
#: 87.75. O25's own code labels the last node 87.5 (``get_G_O25_4D.py``); the
#: PB24 files say 87.75, and the label only matters between 80 and the last node.
O25_PUBLISHED_THETA_S = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 87.75)

#: The published LUT's above-water view-zenith nodes (PB24's), 0-80 by 10 and 87.5.
O25_PUBLISHED_THETA_V = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 87.5)

#: The relative-azimuth nodes of :func:`o25_published_table`, **in PB24's
#: convention** (``Geometry.dphi`` as the PB24 loader fills it): 0-180 by 15.
O25_PUBLISHED_DPHI = tuple(float(v) for v in range(0, 181, 15))

_O25_N_BLOCK, _O25_N_ROW, _O25_N_COL = 13, 10, 10


def o25_checkout_dir(path=None) -> Path:
    """Where the O25 checkout is expected.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        An explicit directory; wins over everything else.

    Returns
    -------
    pathlib.Path
        ``path`` if given, else ``$O25_DIR`` (:data:`O25_DIR_ENV`) if set, else
        ``../O25`` beside the retrieve-or-bust checkout. Not checked for
        existence (see :func:`o25_published_table`).

    Notes
    -----
    The O25 repository is **GPL-3.0** and retrieve-or-bust is BSD-3, so its
    files are read at run time from a separate checkout and never copied in
    (``rt_fit_pb24.md`` Q17a).
    """
    if path is not None:
        return Path(path)
    env = os.environ.get(O25_DIR_ENV)
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2].parent / "O25"


def _checkout_commit(directory: Path) -> str:
    """The checkout's ``HEAD`` commit (read-only ``git rev-parse``), or ``""``."""
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def o25_published_table(path=None, *, azimuth: str = "pb24") -> O25Table:
    """The published O25 LUTs (Pitarch et al. 2025) as an :class:`O25Table`.

    Reads ``Data/G0w.txt``, ``G1w.txt``, ``G0p.txt`` and ``G1p.txt`` from the
    O25 checkout at run time (nothing from that GPL-3.0 repository is stored
    here) and returns them on PB24's nodes, so that ``Rrs_o25(...,
    coeffs=o25_published_table())`` is the published forward model.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        The checkout (the directory holding ``Data/``); default
        :func:`o25_checkout_dir`.
    azimuth : {"pb24", "o25"}, optional
        ``"pb24"`` (default) indexes the azimuth axis in PB24's convention, the
        one :class:`~robust.rt.types.Geometry` carries for PB24 samples.
        ``"o25"`` keeps the files' block order on the same node values, which is
        how O25's own code labels it, and is **wrong** against PB24's ``dphi``
        (kept for the M8 task 5 diagnosis and the positive control).

    Returns
    -------
    O25Table
        ``G`` of shape ``(10, 10, 13, 4)``: ``(theta_s, theta_v, dphi,
        (Gw0, Gw1, Gp0, Gp1))``, nodes :data:`O25_PUBLISHED_THETA_S`,
        :data:`O25_PUBLISHED_THETA_V`, :data:`O25_PUBLISHED_DPHI`. Provenance
        names the checkout and its commit.

    Raises
    ------
    FileNotFoundError
        If any of the four files is missing, naming the path looked in and how
        to point elsewhere.
    ValueError
        If a file is not 130 x 10, or ``azimuth`` is unknown.

    Notes
    -----
    **The file layout, verified in M8 task 5** (from ``o25/Aux_functions/
    get_G_O25_4D.py``, its MATLAB twin, and a refit on the OLCI set). Each file
    is 130 rows x 10 whitespace-separated columns: **13 blocks of 10 rows**, one
    block per relative azimuth in O25's convention, Δφ_O25 = 0, 15, ..., 180°;
    within a block, **row = solar zenith** (0-80 by 10, 87.75) and **column =
    above-water view zenith** (0-80 by 10, 87.5). So file row ``10 b + i``,
    column ``j`` is ``G(theta_s[i], theta_v[j], Δφ_O25 = 15 b)``.

    **The azimuth is mirrored relative to PB24.** PB24's ``phi`` is the
    azimuth of radiance *propagation*, zero towards the sun, so ``phi = 0`` is a
    sensor looking away from the sun (the backscattering hot spot). O25's
    Δφ = 0 is "looking at the sun" (Pitarch et al. 2025, Fig. 8 caption). Hence
    Δφ_O25 = 180° − φ_PB24, and with ``azimuth="pb24"`` block ``b`` sits at
    ``dphi = 180 − 15 b``. Measured, not assumed: refitting the paper's recipe on
    the OLCI set agrees with the files to < 0.07% at every node read this way,
    and disagrees by a median 11% (max 94%) read the other way
    (``design/ztt_pb24/o25_reproduction.md``). Mirroring is exact on this grid
    (it is symmetric about 90°), so no interpolation is involved.

    The published coefficients were calibrated on **all 5000** PB24
    realisations, so every PB24 split's test set is in their training data;
    every table that scores this model must say "calibrated on all 5000".
    """
    if azimuth not in ("pb24", "o25"):
        raise ValueError(
            f"o25_published_table: azimuth must be 'pb24' or 'o25'; got {azimuth!r}"
        )
    directory = o25_checkout_dir(path)
    data = directory / "Data"
    missing = [name for name in O25_PUBLISHED_FILES if not (data / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"o25_published_table: {', '.join(missing)} not found in {data}. "
            f"Clone https://github.com/jaipipor/O25 to {o25_checkout_dir()} "
            f"(../O25 beside retrieve-or-bust) or set ${O25_DIR_ENV} to the "
            "checkout."
        )

    blocks = []
    for name in O25_PUBLISHED_FILES:
        values = np.loadtxt(data / name, dtype=float)
        expected = (_O25_N_BLOCK * _O25_N_ROW, _O25_N_COL)
        if values.shape != expected:
            raise ValueError(
                f"o25_published_table: {data / name} is {values.shape}, expected "
                f"{expected} (13 azimuth blocks of 10 theta_s rows x 10 theta_v)"
            )
        # (block, row = theta_s, col = theta_v) -> (theta_s, theta_v, block)
        blocks.append(
            values.reshape(_O25_N_BLOCK, _O25_N_ROW, _O25_N_COL).transpose(1, 2, 0)
        )
    G = np.stack(blocks, axis=-1)
    if azimuth == "pb24":
        G = G[:, :, ::-1]
    G = np.ascontiguousarray(G)

    commit = _checkout_commit(directory)
    provenance = (
        f"O25 published LUT (Pitarch et al. 2025), {directory}"
        + (f" @ {commit}" if commit else " (commit unknown)")
        + "; calibrated on all 5000 PB24 realisations (OLCI set); "
        + (
            "azimuth in PB24's convention (dphi = 180 - O25's)"
            if azimuth == "pb24"
            else "azimuth as O25's code labels it (NOT PB24's dphi)"
        )
    )
    return O25Table(
        theta_s=np.asarray(O25_PUBLISHED_THETA_S),
        theta_v=np.asarray(O25_PUBLISHED_THETA_V),
        dphi=np.asarray(O25_PUBLISHED_DPHI),
        G=G,
        provenance=provenance,
    )


# ------------------------------------------------ M9: fitting objectives -----

#: The fitting objectives of M9 (``rt_fit_o25_nadir.md``, Tasks; Q20, Q22,
#: Q23, Q25). Each is a closed-form weighted least-squares fit with weight
#: ``w_i`` on point ``i`` (one realisation at one band):
#:
#: - ``"P0"``, ``"P1"``, ``"P2"``: ``w = 1/R^p``, every band. ``P2`` is
#:   relative least squares (the fair objective of M4-M8).
#: - ``"P0c"``, ``"P1c"``, ``"P2c"``: the same, points with ``R > 0.06``
#:   dropped. ``P0c`` is the paper's objective.
#: - ``"PACE"``: ``w = 1/sigma(lambda)^2``, ``sigma`` the typical PACE
#:   uncertainty (``robust.pace.noise.sigma_typical_at``); 400-699 nm only.
#: - ``"PACE5"``: ``w = 1/(sigma(lambda)^2 + (0.05 R)^2)``; 400-699 nm only.
#:
#: Q25 dropped the per-band objective of Q20 (d).
O25_OBJECTIVES = ("P0", "P1", "P2", "P0c", "P1c", "P2c", "PACE", "PACE5")

#: float: The fractional floor of ``"PACE5"``.
O25_PACE5_FRACTION = 0.05


def o25_albedos(a, bb_w, bb_p) -> tuple[np.ndarray, np.ndarray]:
    """``(w_bw, w_bp) = (bb_w, bb_p) / (a + bb_w + bb_p)``, NumPy float64."""
    a, bb_w, bb_p = (np.asarray(x, dtype=np.float64) for x in (a, bb_w, bb_p))
    denom = a + bb_w + bb_p
    return bb_w / denom, bb_p / denom


def o25_objective_weights(objective: str, R, sigma=None) -> np.ndarray:
    """The point weights of one of :data:`O25_OBJECTIVES`.

    Parameters
    ----------
    objective : str
    R : numpy.ndarray
        The target reflectance at each point, sr^-1.
    sigma : numpy.ndarray, optional
        The PACE uncertainty at each point (broadcast against ``R``), NaN
        where there is none; required by ``"PACE"`` and ``"PACE5"``.

    Returns
    -------
    numpy.ndarray
        ``w >= 0`` of ``R``'s shape; ``0`` marks a point the objective leaves
        out (above the cut, or outside the PACE bands).

    Raises
    ------
    ValueError
        On an unknown objective, a missing ``sigma``, or a non-positive
        ``R`` where a power weight needs it.
    """
    R = np.asarray(R, dtype=np.float64)
    if objective in ("PACE", "PACE5"):
        if sigma is None:
            raise ValueError(f"objective {objective!r} needs sigma")
        s2 = np.broadcast_to(np.asarray(sigma, dtype=np.float64), R.shape) ** 2
        if objective == "PACE5":
            s2 = s2 + (O25_PACE5_FRACTION * R) ** 2
        with np.errstate(invalid="ignore"):
            return np.where(np.isfinite(s2), 1.0 / s2, 0.0)
    if objective not in O25_OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r}; one of {O25_OBJECTIVES}")
    p = int(objective[1])
    if p and np.any(R <= 0):
        raise ValueError(f"objective {objective!r} needs R > 0")
    w = R ** (-float(p)) if p else np.ones_like(R)
    if objective.endswith("c"):
        w = np.where(R <= O25_RRS_CEILING, w, 0.0)
    return w


def fit_o25_weighted(w_bw, w_bp, R, weight) -> np.ndarray:
    """The four G's minimising ``sum w (R_hat - R)^2``, closed form.

    ``R_hat = Gw0 w_bw + Gw1 w_bw^2 + Gp0 w_bp + Gp1 w_bp^2`` is linear in
    the G's, so this is one ``lstsq`` on the rows scaled by ``sqrt(w)``.
    Points with ``w == 0`` are dropped first.

    Parameters
    ----------
    w_bw, w_bp, R, weight : numpy.ndarray
        Any common shape; one point per element.

    Returns
    -------
    numpy.ndarray
        ``(Gw0, Gw1, Gp0, Gp1)``, float64.

    Raises
    ------
    ValueError
        With fewer than four weighted points.
    """
    w_bw, w_bp, R, weight = (
        np.asarray(x, dtype=np.float64).reshape(-1) for x in (w_bw, w_bp, R, weight)
    )
    keep = weight > 0
    if keep.sum() < 4:
        raise ValueError("fit_o25_weighted: fewer than four weighted points")
    s = np.sqrt(weight[keep])
    wb, wp = w_bw[keep], w_bp[keep]
    design = np.stack([wb, wb**2, wp, wp**2], axis=-1) * s[:, None]
    beta, *_ = np.linalg.lstsq(design, R[keep] * s, rcond=None)
    return beta


def Rrs_o25_nodes(G, w_bw, w_bp) -> np.ndarray:
    """O25 at its own nodes, NumPy float64: ``G`` broadcast on the albedos.

    Parameters
    ----------
    G : array_like
        ``(..., 4)`` coefficients, broadcastable against the albedos once
        their trailing axis is added (e.g. ``(S, 1, 4)`` against
        ``(n, S, W)`` albedos).
    w_bw, w_bp : numpy.ndarray

    Returns
    -------
    numpy.ndarray
        ``(Gw0 + Gw1 w_bw) w_bw + (Gp0 + Gp1 w_bp) w_bp``, the form of
        :func:`Rrs_o25`.
    """
    G = np.asarray(G, dtype=np.float64)
    Gw0, Gw1, Gp0, Gp1 = (G[..., i] for i in range(4))
    return (Gw0 + Gw1 * w_bw) * w_bw + (Gp0 + Gp1 * w_bp) * w_bp


# ------------------------------------- "O25 (PB24_nadir)" (M9 task 5) --------
#: str: The model's name in every table.
O25_PB24_NADIR_NAME = "O25 (PB24_nadir)"

#: **The shipped coefficients of "O25 (PB24_nadir)"** (M9 task 5;
#: ``rt_fit_o25_nadir.md`` Q27-Q29). Rows ``Gw0, Gw1, Gp0, Gp1``; columns the
#: Legendre coefficients of ``P_0 … P_3`` in
#: ``t = (2µ − µ_lo − µ_hi)/(µ_hi − µ_lo)``, ``µ = cos θs_w``,
#: ``θs_w = asin(sin θs / n)`` (:data:`O25_PB24_NADIR_MU_RANGE`).
#:
#: Fitted by ``design/py/fit_o25_nadir.py`` (``--check`` recomputes them byte
#: for byte; ``design/o25_nadir/pb24_nadir_coefficients.json`` is the source
#: and a test checks these equal it): PB24 nadir (θv = 0), the realisation
#: split's 4,000 training realisations (:data:`O25_PB24_NADIR_TRAINING_DIGEST`),
#: all 451 bands 350-800 nm, the files' own bb_w; objective P2 (relative least
#: squares, ``w = 1/Rrs²``); fitted jointly to the window suns 0-70°
#: (1,804,000 points each) with the θs = 0 G's constrained to equal their
#: per-node fit exactly; closed form (per-sun 4 × 4 QR factors, then one
#: least-squares solve; no optimiser); 2026-12-07.
#:
#: These are **our** coefficients for the published form (Pitarch et al.
#: 2025, *Remote Sens. Environ.* **329**, 114920, Eqs. 3-4), not the
#: published LUTs; nothing from the GPL-3.0 checkout is in them (Q13).
O25_PB24_NADIR_LEGENDRE = (
    (
        0.05512492190327162,
        0.004878717941265053,
        -0.0012815247459850663,
        0.0006453289798041602,
    ),
    (
        0.023980713269042823,
        -0.00970944576116832,
        0.0007471998446765284,
        -0.0010408675098260022,
    ),
    (
        0.040802684434963064,
        -0.0003667898597007526,
        -0.0007856559789112469,
        0.00045177254886928815,
    ),
    (
        0.12659378565011406,
        -0.0048569017125049095,
        -0.005757217960957402,
        0.001381294228947734,
    ),
)

#: tuple: ``(µ_lo, µ_hi)``, ``cos θs_w`` at θs = 70° and 0°: the interval
#: ``t`` maps to ``[−1, 1]``.
O25_PB24_NADIR_MU_RANGE = (0.7129025141463304, 1.0)

#: float: The largest solar zenith (degrees) of the fit. Beyond it the cubic
#: is extrapolated (held out: 3.80% median at 80° and 4.89% at 87.75°, +0.92
#: and +1.68 pp against the node table; ``design/o25_nadir/acceptance_metrics.md``)
#: and a concrete ``theta_s`` warns.
O25_PB24_NADIR_THETA_S_MAX = 70.0

#: float: Above-water view zenith (degrees) beyond which a concrete
#: ``theta_v`` warns: the model is fitted at nadir only (as
#: :data:`robust.rt.ztt.NADIR_TOL_DEG`).
O25_PB24_NADIR_THETA_V_TOL = 0.5

#: The leak guard, part one. This is the number of realisation ids the
#: coefficients were fitted on; :data:`O25_PB24_NADIR_TRAINING_DIGEST` is
#: their digest. A test checks they are the realisation
#: split's training ids.
O25_PB24_NADIR_N_TRAINING = 4000
#: str: The digest (:func:`robust.rt.conventions.realisation_digest`) of the
#: realisation ids the coefficients were fitted on.
O25_PB24_NADIR_TRAINING_DIGEST = (
    "3dd4bcb017fcded0f23f7a899cf091b6fd64e74736f77261d1eec92ca541219c"
)

#: str: Provenance of :data:`O25_PB24_NADIR_LEGENDRE`, as one line.
O25_PB24_NADIR_PROVENANCE = (
    "PB24 hyp cache pb24_v1, nadir, 451 bands; realisation-split training "
    "side of design/ztt_pb24/splits.json (4000 realisations); window suns "
    "0-70; objective P2 (w = 1/Rrs^2); cubic Legendre in cos(theta_s_w), "
    "theta_s = 0 exact; design/py/fit_o25_nadir.py; 2026-12-07"
)


def _legendre_series(coeffs, t):
    """``Σ_k c_k P_k(t)`` by the three-term recurrence, jnp (smooth in ``t``)."""
    p_prev, p = jnp.ones_like(t), t
    total = coeffs[0] * p_prev
    if len(coeffs) > 1:
        total = total + coeffs[1] * p
    for k in range(1, len(coeffs) - 1):
        p_prev, p = p, ((2 * k + 1) * t * p - k * p_prev) / (k + 1)
        total = total + coeffs[k + 1] * p
    return total


def o25_pb24_nadir_coefficients(
    theta_s,
    coeffs=O25_PB24_NADIR_LEGENDRE,
    mu_range=O25_PB24_NADIR_MU_RANGE,
):
    """The four G's of "O25 (PB24_nadir)" at a solar zenith.

    Parameters
    ----------
    theta_s : Array
        Above-water solar zenith, degrees; any shape.
    coeffs : sequence, optional
        ``(4, degree + 1)`` Legendre coefficients (rows Gw0, Gw1, Gp0, Gp1).
    mu_range : tuple, optional
        ``(µ_lo, µ_hi)`` of the ``t`` mapping.

    Returns
    -------
    tuple of Array
        ``(Gw0, Gw1, Gp0, Gp1)``, each of ``theta_s``'s shape.

    Notes
    -----
    ``µ = cos θs_w = sqrt(1 − sin²θs / n²)``, so the G's are smooth (no table
    nodes, no kinks) and differentiable in ``θs`` everywhere in [0°, 90°],
    including θs = 0, where ``dµ/dθs = 0``.
    """
    theta = jnp.radians(jnp.asarray(theta_s))
    n = conventions.REFRACTIVE_INDEX
    mu = jnp.sqrt(1.0 - (jnp.sin(theta) / n) ** 2)
    lo, hi = mu_range
    t = (2.0 * mu - (lo + hi)) / (hi - lo)
    return tuple(_legendre_series(row, t) for row in coeffs)


def _warn_outside_nadir_domain(geometry) -> None:
    """:class:`~robust.rt.conventions.DomainWarning` when a *concrete*
    ``theta_v`` exceeds :data:`O25_PB24_NADIR_THETA_V_TOL` or a concrete
    ``theta_s`` exceeds :data:`O25_PB24_NADIR_THETA_S_MAX` (traced values
    cannot be inspected and pass silently)."""
    import jax

    theta_v = geometry.theta_v
    if not isinstance(theta_v, jax.core.Tracer):
        worst = float(np.max(np.abs(np.asarray(theta_v)))) if np.size(theta_v) else 0
        if worst > O25_PB24_NADIR_THETA_V_TOL:
            warnings.warn(
                f"{O25_PB24_NADIR_NAME} is fitted at nadir only; geometry.theta_v "
                f"reaches {worst:g}° (tolerance {O25_PB24_NADIR_THETA_V_TOL:g}°). "
                "Off-nadir it is uncalibrated: the view angle is ignored.",
                conventions.DomainWarning,
                stacklevel=3,
            )
    theta_s = geometry.theta_s
    if not isinstance(theta_s, jax.core.Tracer):
        worst = float(np.max(np.asarray(theta_s))) if np.size(theta_s) else 0
        if worst > O25_PB24_NADIR_THETA_S_MAX:
            warnings.warn(
                f"{O25_PB24_NADIR_NAME} is fitted for θs ≤ "
                f"{O25_PB24_NADIR_THETA_S_MAX:g}°; geometry.theta_s reaches "
                f"{worst:g}°. Beyond it the cubic in cos θs_w is extrapolated "
                "(+0.9 to +1.7 pp median error at 80-88° on PB24).",
                conventions.DomainWarning,
                stacklevel=3,
            )


def Rrs_o25_nadir(
    iops,
    phase_params=None,
    geometry=None,
    wave: Float[Array, " wave"] | None = None,
    *,
    coeffs=O25_PB24_NADIR_LEGENDRE,
) -> Float[Array, "*batch wave"]:
    """Above-water reflectance from "O25 (PB24_nadir)".

    ``Rrs = (Gw0 + Gw1 ω_w) ω_w + (Gp0 + Gp1 ω_p) ω_p``, with
    ``ω_w = bb_w/(a+bb)``, ``ω_p = bb_p/(a+bb)`` (Pitarch et al. 2025,
    Eqs. 3-4) and each G a cubic in ``cos θs_w``
    (:func:`o25_pb24_nadir_coefficients`, :data:`O25_PB24_NADIR_LEGENDRE`).

    The published form with two changes, both chosen in M9
    (``rt_fit_o25_nadir.md``): the coefficients are fitted at nadir by
    relative least squares on all 451 PB24 bands (not unweighted on OLCI's
    12), and they are smooth in θs (a cubic, not a table). Held out on PB24
    (nadir, suns 0-70°, all bands) it reads 1.165% median and 3.78% q90 in
    ``Rrs`` (the per-sun table it replaces: 1.163 / 3.77%), and 1.44% rRMS
    on L23 (``design/o25_nadir/acceptance_metrics.md``; M9 task 6).

    **Elastic only.** Fitted on Raman-free PB24 (``rt_fit_pb24.md`` Q43,
    ``rt_fit_o25_nadir.md`` Q14). For the inelastic terms use
    :func:`robust.rt.hybrid.forward` with ``mode="o25_nadir"`` and an
    ``inelastic`` configuration (step 8b), which composes them onto this
    function's output in ``Rrs``.

    Parameters
    ----------
    iops : robust.rt.types.IOPs
        ``a``, ``bb_w`` and ``bb_p``, ``(..., n_wave)``. The model was fitted
        with PB24's own ``bb_w``; evaluating it with
        :func:`robust.rt.conventions.bb_w` costs +0.01 pp in the median with
        ``mode="extrapolate"`` and +0.09 pp (q90 3.77 → 4.47%) with the
        default ``mode="clamp"``, whose table stops at 750 nm. Use
        ``mode="extrapolate"`` when bands beyond 750 nm are evaluated
        (``rt_fit_o25_nadir.md`` Q32).
    phase_params : optional
        **Accepted and ignored**: the form has no phase-function input
        (Q5 (a), Q17 (b)).
    geometry : robust.rt.types.Geometry
        ``theta_s`` (above-water, degrees) is used; ``theta_v`` and ``dphi``
        are ignored. A concrete ``theta_v`` above
        :data:`O25_PB24_NADIR_THETA_V_TOL` or ``theta_s`` above
        :data:`O25_PB24_NADIR_THETA_S_MAX` raises a
        :class:`~robust.rt.conventions.DomainWarning` (the value is still
        returned).
    wave : Array, optional
        **Accepted and ignored**: the G's are wavelength-independent (Q4 (a)).
    coeffs : sequence, optional
        Legendre coefficients, as :data:`O25_PB24_NADIR_LEGENDRE`.

    Returns
    -------
    Array
        ``Rrs``, sr^-1, shape ``(..., n_wave)``.

    Raises
    ------
    ValueError
        If ``geometry`` is ``None``: the coefficients depend on the sun.

    Notes
    -----
    Smooth and differentiable in ``a``, ``bb_w``, ``bb_p`` and ``theta_s``;
    ``jit``-safe (the domain check is skipped for traced angles).
    """
    if geometry is None:
        raise ValueError(
            f"{O25_PB24_NADIR_NAME} needs a geometry: its coefficients depend "
            "on the solar zenith."
        )
    _warn_outside_nadir_domain(geometry)
    denom = iops.a + iops.bb_w + iops.bb_p
    w_bw = iops.bb_w / denom
    w_bp = iops.bb_p / denom
    Gw0, Gw1, Gp0, Gp1 = (
        g[..., None] for g in o25_pb24_nadir_coefficients(geometry.theta_s, coeffs)
    )
    return (Gw0 + Gw1 * w_bw) * w_bw + (Gp0 + Gp1 * w_bp) * w_bp


def rrs_o25_nadir(
    iops,
    phase_params=None,
    geometry=None,
    wave: Float[Array, " wave"] | None = None,
    *,
    coeffs=O25_PB24_NADIR_LEGENDRE,
    transfer=None,
) -> Float[Array, "*batch wave"]:
    """Subsurface reflectance from "O25 (PB24_nadir)": :func:`Rrs_o25_nadir`
    through the surface transfer.

    Parameters
    ----------
    iops, phase_params, geometry, wave, coeffs
        As :func:`Rrs_o25_nadir`.
    transfer : robust.rt.conventions.TransferLike, optional
        ``None`` (the default) is the shipped downwelling Fresnel transfer,
        :func:`robust.rt.conventions.default_fresnel_transfer`
        (``downwelling=True``; :data:`~robust.rt.conventions.FRESNEL_TD_A0`,
        :data:`~robust.rt.conventions.FRESNEL_TD_B`), the one M8 and M9 score
        nadir ``rrs`` with. It uses ``geometry.diffuse_fraction`` when set
        and the direct beam alone when not.

    Returns
    -------
    Array
        ``rrs``, sr^-1, shape ``(..., n_wave)``.

    Notes
    -----
    The model is defined and fitted in ``Rrs`` (Q2); this conversion adds the
    transfer's own error (on PB24 at nadir the per-sun table goes from 1.16%
    in ``Rrs`` to 1.68% in ``rrs``).
    """
    Rrs = Rrs_o25_nadir(iops, phase_params, geometry, wave, coeffs=coeffs)
    return o25_nadir_Rrs_to_rrs(Rrs, geometry, transfer=transfer)


def o25_nadir_Rrs_to_rrs(Rrs, geometry, *, transfer=None):
    """The surface transfer "O25 (PB24_nadir)" uses to go from ``Rrs`` to ``rrs``.

    The single definition shared by :func:`rrs_o25_nadir` and by
    :func:`robust.rt.hybrid.rrs_forward` when it composes the inelastic terms
    onto this model in ``Rrs`` (``rt_fit_o25_nadir.md`` step 8b), so the
    elastic and inelastic paths cannot diverge.

    Parameters
    ----------
    Rrs : Array
        Above-water reflectance, sr^-1.
    geometry : robust.rt.types.Geometry
        Passed to the transfer; ``geometry.diffuse_fraction`` is used when set.
    transfer : robust.rt.conventions.TransferLike, optional
        ``None`` (the default) is
        :func:`robust.rt.conventions.default_fresnel_transfer` with
        ``downwelling=True``.

    Returns
    -------
    Array
        ``rrs``, sr^-1, the shape of ``Rrs``.
    """
    if transfer is None:
        transfer = conventions.default_fresnel_transfer(downwelling=True)
    return conventions.Rrs_to_rrs(Rrs, geometry=geometry, transfer=transfer)
