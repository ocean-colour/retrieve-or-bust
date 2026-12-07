"""Typical PACE OCI ``Rrs`` uncertainty, estimated from the PAB match-ups.

The PAB project (PACE x Argo BGC; ``Oceanography/python/PAB``) stores one
``.npz`` per fit under ``$PAB_DATA_DIR/v2/fit_chains``. Each holds, beside the
MCMC chain, the PACE spectrum the fit saw: ``wave`` (nm), ``Rrs`` (sr^-1) and
``varRrs`` (sr^-2), the latter being the square of the L2 AOP product's
per-pixel ``Rrs_unc``. This module reads those three arrays from every
match-up and reduces them to a noise model as a function of wavelength:

* the **absolute** error ``sigma(lambda) = sqrt(varRrs)``, in sr^-1;
* the **relative** error ``sigma / Rrs``, dimensionless;
* a two-term model per band, ``sigma^2 = sigma0^2 + (c * Rrs)^2``, which is
  the form a least-squares weight ``w = 1 / (sigma0^2 + (c Rrs)^2)`` needs
  (``claude_prompts/RT/rt_fit_o25_nadir.md``, Q20 (b)).

What the numbers are, and are not
---------------------------------
* They are the **uncertainty the L2 product reports**, not an independent
  validation against in-situ radiometry.
* They are for the pixels PAB matched to Argo floats: open-ocean, mostly clear
  water. Coastal and turbid pixels are not represented.
* PAB fits 400-700 nm, so the files carry nothing outside that window.
  :meth:`NoiseSummary.sigma_model` holds the edge values outside it and says
  so; that is an extrapolation.
* PAB substitutes ``(0.02 * Rrs)^2`` when a pixel has no usable ``Rrs_unc``
  and floors the variance at ``1e-12``. Spectra carrying the substitute are
  detected and dropped here (:func:`is_fallback_variance`).

Only NumPy is needed. Nothing here imports PAB.
"""

from __future__ import annotations

import csv
import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: str: Environment variable naming the PAB data root.
PAB_DATA_DIR_ENV = "PAB_DATA_DIR"

#: Sub-directory of the PAB data root that holds the fit chains.
FIT_CHAINS_SUBDIR = ("v2", "fit_chains")

#: str: What separates the match-up key from the fit's model/version suffix in
#: a chain file's name (``<wmo>_<cycle>_<granule>_<row>_<col>_ExpBPow_v2.0.npz``).
FIT_SUFFIX_SEPARATOR = "_ExpBPow_"

#: float: PAB's substitute relative uncertainty when ``Rrs_unc`` is missing
#: (``pab.fit.run.prepare_spectrum``).
PAB_FALLBACK_RELATIVE = 0.02

#: float: PAB's floor on the variance (same function), sr^-2.
PAB_VARIANCE_FLOOR = 1e-12

#: Quantiles reported for every per-band distribution.
QUANTILES = (0.16, 0.50, 0.84)


def fit_chains_dir(path=None) -> Path:
    """Locate the PAB ``fit_chains`` directory.

    Parameters
    ----------
    path : str or Path, optional
        The directory itself. ``None`` (the default) uses
        ``$PAB_DATA_DIR/v2/fit_chains``.

    Returns
    -------
    Path

    Raises
    ------
    FileNotFoundError
        If the directory does not exist, or ``path`` is ``None`` and
        ``$PAB_DATA_DIR`` is not set.
    """
    if path is None:
        root = os.environ.get(PAB_DATA_DIR_ENV)
        if not root:
            raise FileNotFoundError(
                f"${PAB_DATA_DIR_ENV} is not set and no directory was given"
            )
        path = Path(root).joinpath(*FIT_CHAINS_SUBDIR)
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"no PAB fit_chains directory at {path}")
    return path


def matchup_files(path=None) -> dict[str, Path]:
    """One chain file per PACE-Argo match-up.

    Several fits (model versions) of the same match-up share one PACE
    spectrum, so counting every file would count each pixel two or three
    times. Files are grouped by the part of the name before
    :data:`FIT_SUFFIX_SEPARATOR` and the first of each group, in sorted
    order, is kept.

    Parameters
    ----------
    path : str or Path, optional
        As :func:`fit_chains_dir`.

    Returns
    -------
    dict
        ``{matchup key: file}``, sorted by key.
    """
    directory = fit_chains_dir(path)
    chosen: dict[str, Path] = {}
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".npz"):
            continue
        key = name.split(FIT_SUFFIX_SEPARATOR)[0]
        chosen.setdefault(key, directory / name)
    return dict(sorted(chosen.items()))


def is_fallback_variance(Rrs, varRrs, rtol: float = 1e-9) -> np.ndarray:
    """Flag spectra whose variance is PAB's substitute, not the L2 product's.

    Parameters
    ----------
    Rrs, varRrs : array_like
        Shape ``(..., n_wave)``.
    rtol : float, optional
        Relative tolerance of the comparison.

    Returns
    -------
    numpy.ndarray
        Boolean, shape ``(...)``: ``True`` where every band's variance equals
        ``max((0.02 * Rrs)^2, 1e-12)``.
    """
    Rrs = np.asarray(Rrs, dtype=float)
    var = np.asarray(varRrs, dtype=float)
    substitute = np.maximum((PAB_FALLBACK_RELATIVE * Rrs) ** 2, PAB_VARIANCE_FLOOR)
    return np.all(np.isclose(var, substitute, rtol=rtol, atol=0.0), axis=-1)


@dataclass(frozen=True)
class MatchupSpectra:
    """The PACE spectra of the match-ups, on one wavelength grid.

    Attributes
    ----------
    wave : numpy.ndarray
        Wavelengths, nm, shape ``(n_wave,)``.
    Rrs : numpy.ndarray
        Shape ``(n_spectrum, n_wave)``, sr^-1.
    varRrs : numpy.ndarray
        Shape ``(n_spectrum, n_wave)``, sr^-2.
    keys : tuple of str
        The match-up key of each spectrum.
    n_files : int
        Match-ups found before any was dropped.
    n_other_grid : int
        Dropped because their wavelength grid is not the commonest one.
    n_fallback : int
        Dropped because their variance is PAB's substitute.
    n_nonfinite : int
        Dropped because ``Rrs`` or ``varRrs`` has a non-finite value.
    """

    wave: np.ndarray
    Rrs: np.ndarray
    varRrs: np.ndarray
    keys: tuple[str, ...]
    n_files: int = 0
    n_other_grid: int = 0
    n_fallback: int = 0
    n_nonfinite: int = 0

    @property
    def sigma(self) -> np.ndarray:
        """Absolute uncertainty ``sqrt(varRrs)``, sr^-1."""
        return np.sqrt(self.varRrs)


def _read_one(file: Path):
    """``(wave, Rrs, varRrs)`` of one chain file (the chain is not read)."""
    with np.load(file) as npz:
        return (
            np.asarray(npz["wave"], dtype=float),
            np.asarray(npz["Rrs"], dtype=float),
            np.asarray(npz["varRrs"], dtype=float),
        )


def load_matchup_spectra(
    path=None, *, max_files: int | None = None, n_threads: int = 8
) -> MatchupSpectra:
    """Read ``wave``, ``Rrs`` and ``varRrs`` of every match-up.

    Parameters
    ----------
    path : str or Path, optional
        As :func:`fit_chains_dir`.
    max_files : int, optional
        Read only the first ``max_files`` match-ups (sorted by key); for
        quick looks and tests.
    n_threads : int, optional
        Reader threads. The work is file I/O, so threads are enough; the
        result does not depend on the count.

    Returns
    -------
    MatchupSpectra
        Spectra on the commonest wavelength grid, with the substitute-variance
        and non-finite spectra dropped and counted.

    Raises
    ------
    FileNotFoundError
        If the directory is missing or holds no chain file.
    """
    files = matchup_files(path)
    if max_files is not None:
        files = dict(list(files.items())[:max_files])
    if not files:
        raise FileNotFoundError("no .npz chain files found")
    keys = list(files)
    with ThreadPoolExecutor(max_workers=max(1, n_threads)) as pool:
        rows = list(pool.map(_read_one, files.values()))

    grids: dict[bytes, int] = {}
    for wave, _, _ in rows:
        grids[wave.tobytes()] = grids.get(wave.tobytes(), 0) + 1
    # commonest grid; ties broken by the bytes so the choice is deterministic
    common = max(grids.items(), key=lambda kv: (kv[1], kv[0]))[0]
    on_grid = [i for i, (wave, _, _) in enumerate(rows) if wave.tobytes() == common]
    wave = rows[on_grid[0]][0]
    Rrs = np.stack([rows[i][1] for i in on_grid])
    var = np.stack([rows[i][2] for i in on_grid])
    keys = [keys[i] for i in on_grid]

    finite = np.all(np.isfinite(Rrs) & np.isfinite(var), axis=1)
    fallback = np.zeros(finite.shape, dtype=bool)
    fallback[finite] = is_fallback_variance(Rrs[finite], var[finite])
    keep = finite & ~fallback
    return MatchupSpectra(
        wave=wave,
        Rrs=Rrs[keep],
        varRrs=var[keep],
        keys=tuple(k for k, good in zip(keys, keep, strict=True) if good),
        n_files=len(rows),
        n_other_grid=len(rows) - len(on_grid),
        n_fallback=int(fallback.sum()),
        n_nonfinite=int((~finite).sum()),
    )


def fit_two_term(Rrs, varRrs, n_bins: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Fit ``sigma^2 = sigma0^2 + (c * Rrs)^2`` at every band.

    The model is linear in ``(sigma0^2, c^2)``. At each band the spectra are
    sorted by ``Rrs`` and cut into ``n_bins`` equal-count bins; the fit is a
    closed-form least-squares line through the bins' **median**
    ``(Rrs^2, varRrs)``, so it describes the typical pixel and not the mean
    of a long-tailed variance distribution. Both terms are constrained to be
    non-negative: when the unconstrained slope or intercept is negative, that
    term is set to zero and the other refitted alone.

    Parameters
    ----------
    Rrs, varRrs : array_like
        Shape ``(n_spectrum, n_wave)``.
    n_bins : int, optional
        Equal-count bins in ``Rrs`` per band (fewer if there are fewer than
        ``2 * n_bins`` spectra).

    Returns
    -------
    sigma0 : numpy.ndarray
        Noise floor, sr^-1, shape ``(n_wave,)``.
    c : numpy.ndarray
        Fractional term, dimensionless, shape ``(n_wave,)``.
    """
    Rrs = np.asarray(Rrs, dtype=float)
    var = np.asarray(varRrs, dtype=float)
    n_spectrum, n_wave = Rrs.shape
    n_bins = max(2, min(n_bins, n_spectrum // 2))
    sigma0 = np.zeros(n_wave)
    c = np.zeros(n_wave)
    for j in range(n_wave):
        order = np.argsort(Rrs[:, j], kind="stable")
        groups = np.array_split(order, n_bins)
        x = np.array([np.median(Rrs[g, j] ** 2) for g in groups])
        y = np.array([np.median(var[g, j]) for g in groups])
        scale = float(np.median(y))
        if not scale > 0:
            continue
        y = y / scale
        design = np.stack([np.ones_like(x), x], axis=1)
        (intercept, slope), *_ = np.linalg.lstsq(design, y, rcond=None)
        if slope < 0:
            intercept, slope = float(np.mean(y)), 0.0
        elif intercept < 0:
            intercept, slope = 0.0, float(np.sum(x * y) / np.sum(x * x))
        sigma0[j] = np.sqrt(intercept * scale)
        c[j] = np.sqrt(slope * scale)
    return sigma0, c


@dataclass(frozen=True)
class NoiseSummary:
    """Per-band PACE ``Rrs`` uncertainty over a set of spectra.

    Every array has shape ``(n_wave,)``. Quantile arrays are named by their
    percentile (``q16``, ``q50``, ``q84``).

    Attributes
    ----------
    wave : numpy.ndarray
        nm.
    n_spectrum : int
        Spectra summarised.
    Rrs_q16, Rrs_q50, Rrs_q84 : numpy.ndarray
        The reflectance itself, sr^-1 (context for the relative error).
    sigma_q16, sigma_q50, sigma_q84 : numpy.ndarray
        Absolute uncertainty, sr^-1.
    rel_q16, rel_q50, rel_q84 : numpy.ndarray
        ``sigma / Rrs`` over the spectra with ``Rrs > 0`` at that band.
    frac_nonpositive : numpy.ndarray
        Share of spectra with ``Rrs <= 0`` at that band (left out of the
        relative quantiles).
    sigma0, c : numpy.ndarray
        The two-term model of :func:`fit_two_term`.
    """

    wave: np.ndarray
    n_spectrum: int
    Rrs_q16: np.ndarray
    Rrs_q50: np.ndarray
    Rrs_q84: np.ndarray
    sigma_q16: np.ndarray
    sigma_q50: np.ndarray
    sigma_q84: np.ndarray
    rel_q16: np.ndarray
    rel_q50: np.ndarray
    rel_q84: np.ndarray
    frac_nonpositive: np.ndarray
    sigma0: np.ndarray
    c: np.ndarray

    COLUMNS = (
        "wave",
        "Rrs_q16",
        "Rrs_q50",
        "Rrs_q84",
        "sigma_q16",
        "sigma_q50",
        "sigma_q84",
        "rel_q16",
        "rel_q50",
        "rel_q84",
        "frac_nonpositive",
        "sigma0",
        "c",
    )

    def sigma_typical(self, wave) -> np.ndarray:
        """The median absolute uncertainty interpolated to ``wave``.

        Linear in wavelength; **held at the edge values outside the
        tabulated range**, which is an extrapolation.

        Parameters
        ----------
        wave : array_like
            nm.

        Returns
        -------
        numpy.ndarray
            sr^-1.
        """
        return np.interp(np.asarray(wave, dtype=float), self.wave, self.sigma_q50)

    def sigma_model(self, wave, Rrs) -> np.ndarray:
        """``sqrt(sigma0(lambda)^2 + (c(lambda) * Rrs)^2)``.

        Parameters
        ----------
        wave : array_like
            nm, shape ``(n,)``. ``sigma0`` and ``c`` are interpolated linearly
            and held at their edge values outside the tabulated range.
        Rrs : array_like
            sr^-1, shape ``(..., n)``.

        Returns
        -------
        numpy.ndarray
            sr^-1, shape of ``Rrs``.
        """
        wave = np.asarray(wave, dtype=float)
        sigma0 = np.interp(wave, self.wave, self.sigma0)
        c = np.interp(wave, self.wave, self.c)
        return np.sqrt(sigma0**2 + (c * np.asarray(Rrs, dtype=float)) ** 2)

    def to_csv(self) -> str:
        """The table as CSV text, one row per band, fixed formatting."""
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(self.COLUMNS)
        for j in range(self.wave.size):
            row = [f"{self.wave[j]:.1f}"]
            row += [f"{getattr(self, name)[j]:.6e}" for name in self.COLUMNS[1:]]
            writer.writerow(row)
        return out.getvalue()


def summarize_noise(spectra: MatchupSpectra) -> NoiseSummary:
    """Reduce the match-up spectra to a per-band noise summary.

    Parameters
    ----------
    spectra : MatchupSpectra

    Returns
    -------
    NoiseSummary
    """
    Rrs, sigma = spectra.Rrs, spectra.sigma
    q_R = np.quantile(Rrs, QUANTILES, axis=0)
    q_s = np.quantile(sigma, QUANTILES, axis=0)
    positive = Rrs > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(positive, sigma / Rrs, np.nan)
    q_r = np.nanquantile(rel, QUANTILES, axis=0)
    sigma0, c = fit_two_term(Rrs, spectra.varRrs)
    return NoiseSummary(
        wave=spectra.wave,
        n_spectrum=int(Rrs.shape[0]),
        Rrs_q16=q_R[0],
        Rrs_q50=q_R[1],
        Rrs_q84=q_R[2],
        sigma_q16=q_s[0],
        sigma_q50=q_s[1],
        sigma_q84=q_s[2],
        rel_q16=q_r[0],
        rel_q50=q_r[1],
        rel_q84=q_r[2],
        frac_nonpositive=1.0 - positive.mean(axis=0),
        sigma0=sigma0,
        c=c,
    )


#: The committed per-band table (``python -m robust.pace.noise --out ...``,
#: rt_fit_o25_nadir.md Plan prompt 2): the input of every PACE-weighted fit,
#: so no fit needs ``$PAB_DATA_DIR``.
PACE_NOISE_CSV = (
    Path(__file__).resolve().parents[2] / "design" / "o25_nadir" / "pace_rrs_noise.csv"
)


def read_sigma_typical(path=None) -> tuple[np.ndarray, np.ndarray]:
    """``(wave, sigma_q50)`` from a table written by :meth:`NoiseSummary.to_csv`.

    Parameters
    ----------
    path : str or Path, optional
        Default :data:`PACE_NOISE_CSV`.

    Returns
    -------
    tuple of numpy.ndarray
        Wavelengths (nm, ascending) and the median absolute uncertainty
        (sr^-1), float64.
    """
    path = Path(PACE_NOISE_CSV if path is None else path)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    wave = np.array([float(r["wave"]) for r in rows])
    sigma = np.array([float(r["sigma_q50"]) for r in rows])
    if np.any(np.diff(wave) <= 0):
        raise ValueError(f"{path}: wavelengths are not ascending")
    return wave, sigma


def sigma_typical_at(wave, path=None) -> np.ndarray:
    """The typical PACE uncertainty at ``wave``, **NaN outside the table**.

    Linear interpolation in wavelength, across any gap inside the table
    (588-613 nm in the committed one). Unlike
    :meth:`NoiseSummary.sigma_typical` nothing is held at the edges: outside
    the tabulated range (400-699 nm) there is no estimate
    (rt_fit_o25_nadir.md Q23 (b)).

    Parameters
    ----------
    wave : array_like
        nm.
    path : str or Path, optional
        Default :data:`PACE_NOISE_CSV`.

    Returns
    -------
    numpy.ndarray
        sr^-1, shape of ``wave``.
    """
    w_tab, s_tab = read_sigma_typical(path)
    wave = np.asarray(wave, dtype=float)
    out = np.interp(wave, w_tab, s_tab)
    return np.where((wave >= w_tab[0]) & (wave <= w_tab[-1]), out, np.nan)


def main(argv=None) -> int:
    """Write the per-band summary as CSV.

    ``python -m robust.pace.noise [--dir DIR] [--out FILE] [--max-files N]``
    """
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", default=None, help="the fit_chains directory")
    parser.add_argument("--out", default=None, help="CSV to write (default: stdout)")
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args(argv)

    spectra = load_matchup_spectra(args.dir, max_files=args.max_files)
    summary = summarize_noise(spectra)
    text = summary.to_csv()
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text, end="")
    print(
        f"# {spectra.n_files} match-ups; kept {summary.n_spectrum}; dropped "
        f"{spectra.n_other_grid} (other grid), {spectra.n_fallback} (substitute "
        f"variance), {spectra.n_nonfinite} (non-finite)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
