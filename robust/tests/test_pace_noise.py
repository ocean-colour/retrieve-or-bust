"""Tests of :mod:`robust.pace.noise` on synthetic chain files (no PAB data)."""

import numpy as np
import pytest

from robust.pace import noise as N

WAVE = np.linspace(400.0, 700.0, 7)
SIGMA0 = np.linspace(4e-4, 1e-4, 7)
C = 0.03


def _write(directory, key, version, Rrs, var, wave=WAVE):
    np.savez(
        directory / f"{key}{N.FIT_SUFFIX_SEPARATOR}{version}.npz",
        chains=np.zeros((2, 2, 2), dtype=np.float32),
        wave=wave,
        Rrs=Rrs,
        varRrs=var,
    )


@pytest.fixture
def chains(tmp_path):
    """300 match-ups following the two-term model exactly, each fitted twice;
    plus one with PAB's substitute variance, one on another grid, one NaN."""
    rng = np.random.default_rng(6)
    for i in range(300):
        Rrs = 10 ** rng.uniform(-4, -2, WAVE.size)
        var = SIGMA0**2 + (C * Rrs) ** 2
        for version in ("v2.0", "v2.1"):
            _write(tmp_path, f"{i:04d}_1_PACE_1_2", version, Rrs, var)
    Rrs = np.full(WAVE.size, 5e-3)
    _write(tmp_path, "9000_1_PACE_1_2", "v2.0", Rrs, (0.02 * Rrs) ** 2)
    _write(tmp_path, "9001_1_PACE_1_2", "v2.0", Rrs[:5], Rrs[:5] ** 2, WAVE[:5])
    bad = Rrs.copy()
    bad[2] = np.nan
    _write(tmp_path, "9002_1_PACE_1_2", "v2.0", bad, Rrs**2)
    return tmp_path


def test_one_file_per_matchup(chains):
    files = N.matchup_files(chains)
    assert len(files) == 303
    assert all(f.name.endswith("v2.0.npz") for f in files.values())


def test_load_drops_and_counts(chains):
    spectra = N.load_matchup_spectra(chains, n_threads=2)
    assert spectra.n_files == 303
    assert (spectra.n_other_grid, spectra.n_fallback, spectra.n_nonfinite) == (1, 1, 1)
    assert spectra.Rrs.shape == (300, WAVE.size)
    assert np.array_equal(spectra.wave, WAVE)
    assert len(spectra.keys) == 300


def test_thread_count_does_not_change_the_result(chains):
    a = N.load_matchup_spectra(chains, n_threads=1)
    b = N.load_matchup_spectra(chains, n_threads=5)
    assert np.array_equal(a.Rrs, b.Rrs) and np.array_equal(a.varRrs, b.varRrs)


def test_two_term_model_is_recovered(chains):
    summary = N.summarize_noise(N.load_matchup_spectra(chains))
    np.testing.assert_allclose(summary.sigma0, SIGMA0, rtol=1e-8)
    np.testing.assert_allclose(summary.c, C, rtol=1e-8)
    Rrs = np.full(WAVE.size, 2e-3)
    np.testing.assert_allclose(
        summary.sigma_model(WAVE, Rrs), np.sqrt(SIGMA0**2 + (C * Rrs) ** 2), rtol=1e-8
    )


def test_two_term_terms_are_never_negative():
    rng = np.random.default_rng(1)
    Rrs = 10 ** rng.uniform(-4, -2, (200, 3))
    var = np.stack(
        [
            np.full(200, 1e-8),  # no fractional term
            (0.05 * Rrs[:, 1]) ** 2,  # no floor
            1e-8 - 1e-5 * Rrs[:, 2] ** 2,  # variance falling with Rrs
        ],
        axis=1,
    )
    sigma0, c = N.fit_two_term(Rrs, var)
    assert np.all(sigma0 >= 0) and np.all(c >= 0)
    assert sigma0[0] == pytest.approx(1e-4) and c[0] == pytest.approx(0, abs=1e-6)
    assert c[1] == pytest.approx(0.05) and sigma0[1] == pytest.approx(0, abs=1e-9)
    assert c[2] == 0.0


def test_summary_quantiles_and_csv(chains):
    spectra = N.load_matchup_spectra(chains)
    summary = N.summarize_noise(spectra)
    np.testing.assert_allclose(summary.sigma_q50, np.median(spectra.sigma, axis=0))
    np.testing.assert_allclose(
        summary.rel_q50, np.median(spectra.sigma / spectra.Rrs, axis=0)
    )
    assert np.all(summary.frac_nonpositive == 0)
    lines = summary.to_csv().splitlines()
    assert lines[0].split(",") == list(N.NoiseSummary.COLUMNS)
    assert len(lines) == 1 + WAVE.size
    # edges are held outside the tabulated range
    assert summary.sigma_typical([350.0, 800.0]) == pytest.approx(
        summary.sigma_q50[[0, -1]]
    )


def test_nonpositive_rrs_is_left_out_of_the_relative_error():
    Rrs = np.array([[1e-3, -1e-4], [2e-3, 1e-4], [3e-3, 2e-4]])
    spectra = N.MatchupSpectra(
        wave=np.array([400.0, 700.0]),
        Rrs=Rrs,
        varRrs=np.full(Rrs.shape, 1e-8),
        keys=("a", "b", "c"),
    )
    summary = N.summarize_noise(spectra)
    assert summary.frac_nonpositive == pytest.approx([0.0, 1 / 3])
    assert summary.rel_q50[1] == pytest.approx(np.median([1.0, 0.5]))


def test_missing_directory(tmp_path, monkeypatch):
    monkeypatch.delenv(N.PAB_DATA_DIR_ENV, raising=False)
    with pytest.raises(FileNotFoundError):
        N.fit_chains_dir()
    with pytest.raises(FileNotFoundError):
        N.fit_chains_dir(tmp_path / "absent")
    with pytest.raises(FileNotFoundError):
        N.load_matchup_spectra(tmp_path)
