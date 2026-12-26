#!/usr/bin/env python
"""
"O25 (PB24_nadir)" with the inelastic terms, scored on L23 -- step 8b of
``claude_prompts/RT/rt_fit_o25_nadir.md`` (IQ5).

Everything is evaluated through the **package** ``robust.rt.hybrid.forward``
(``mode="o25_nadir"``, ``inelastic=Inelastic()``, the default trained δ_R/δ_F
heads), not a hand composition. Scored on the L23 inelastic batch, the
``make_splits`` scene_test split (held out by scene; the heads were trained on
scene_train), nadir, θs = 0/30/60°, float64, all 81 bands 350-750 nm,
against:

- X4 (elastic + Raman + chlorophyll fluorescence, φ_C = 0.02) -- the model
  with both terms;
- X2 (elastic + Raman) -- the model with Raman only;
- X1 (elastic) -- the model with ``inelastic=None``.

Beside it: ZTT's inelastic ``forward`` (``mode="ztt"``) and an oracle, O25 with
the *true* terms (``Rrs_o25 × X2/X1 + (X4 − X2)``), which isolates the error
the inelastic terms add.

The predictions are task 8's scratch measurement (a hand composition), written
into the report before the results.

Writes ``design/o25_nadir/inelastic_l23.{md,csv}``.

    python design/py/o25_nadir_inelastic_l23.py
    python design/py/o25_nadir_inelastic_l23.py --check
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

from robust.rt import hybrid  # noqa: E402
from robust.rt import o25 as O25  # noqa: E402
from robust.rt.data import l23 as L  # noqa: E402
from robust.rt.types import Inelastic  # noqa: E402

OUT = ROOT / "design" / "o25_nadir"
STEM = "inelastic_l23"

#: Band blocks (nm), lower edge inclusive, upper exclusive.
BLOCKS = (
    (350, 400),
    (400, 500),
    (500, 600),
    (600, 650),
    (650, 700),
    (700, 751),
)
ZENITHS = (0, 30, 60)

#: Task 8's scratch measurement (hand composition), % -- the predictions.
#: Keys: model label -> (median, rRMS, {sun: median}, (median, rRMS) 400-750).
PREDICTIONS = {
    "O25 + Raman + fl": (0.67, 2.62, {0: 0.47, 30: 0.51, 60: 1.42}, (0.58, 1.33)),
    "O25 + Raman": (0.69, 2.63, {0: 0.46, 30: 0.54, 60: 1.55}, None),
    "O25 elastic": (0.62, 1.44, {0: 0.43, 30: 0.50, 60: 1.48}, None),
    "ZTT + Raman + fl": (2.57, 4.69, {0: 1.72, 30: 3.18, 60: 2.83}, (2.43, 4.30)),
    "oracle": (0.60, 1.42, {0: 0.42, 30: 0.48, 60: 1.38}, None),
}


def _rel(pred, truth):
    return np.abs(np.asarray(pred) / np.asarray(truth) - 1.0)


def _stats(rel):
    """Median, q90 and rRMS of a relative-error array, in %."""
    r = np.asarray(rel).ravel()
    return (
        100.0 * float(np.median(r)),
        100.0 * float(np.quantile(r, 0.9)),
        100.0 * float(np.sqrt(np.mean(r**2))),
    )


def run():
    """Load L23, evaluate every model through the package, return rows."""
    b = L.load_inelastic_batch()
    sp = L.make_splits(b)
    test = np.asarray(sp.scene_test)
    batch = L.select_inelastic(b, test)
    iops, phase, geom, wave = batch.iops, batch.phase_params, batch.geometry, b.wave
    with warnings.catch_warnings():
        # θs ≤ 60° throughout; no DomainWarning is expected. Fail loudly if one is.
        warnings.simplefilter("error", hybrid.DomainWarning)
        fwd = lambda inel, mode="o25_nadir": hybrid.forward(  # noqa: E731
            iops, phase, geom, wave, mode, inelastic=inel
        )
        models = {
            "O25 + Raman + fl": (fwd(Inelastic()), batch.Rrs_x4, "X4"),
            "O25 + Raman": (fwd(Inelastic(fluorescence=False)), batch.Rrs_x2, "X2"),
            "O25 elastic": (fwd(None), batch.Rrs_x1, "X1"),
            "ZTT + Raman + fl": (fwd(Inelastic(), "ztt"), batch.Rrs_x4, "X4"),
        }
    elastic = np.asarray(O25.Rrs_o25_nadir(iops, None, geom, wave))
    models["oracle"] = (
        elastic * np.asarray(batch.truth_raman_factor)
        + np.asarray(batch.truth_fluorescence),
        batch.Rrs_x4,
        "X4",
    )
    w = np.asarray(wave)
    zen = np.asarray(batch.zenith)
    rows = []
    for name, (pred, truth, tlabel) in models.items():
        rel = _rel(pred, truth)
        rows.append((name, tlabel, "all", "350-750", *_stats(rel)))
        for z in ZENITHS:
            rows.append((name, tlabel, f"{z}", "350-750", *_stats(rel[zen == z])))
        for lo, hi in BLOCKS:
            sel = (w >= lo) & (w < hi)
            rows.append(
                (name, tlabel, "all", f"{lo}-{min(hi, 750)}", *_stats(rel[:, sel]))
            )
        rows.append((name, tlabel, "all", "400-750", *_stats(rel[:, w >= 400])))
    return rows, int(test.sum()), w.size


def _get(rows, name, sun="all", band="350-750"):
    for r in rows:
        if r[0] == name and r[2] == sun and r[3] == band:
            return r
    raise KeyError((name, sun, band))


def outputs(rows, n_sample, n_wave):
    """The CSV and markdown texts, as ``{filename: text}``."""
    csv = ["model,truth,sun,band_nm,median_pct,q90_pct,rrms_pct"]
    for name, t, sun, band, med, q90, rrms in rows:
        csv.append(f"{name},{t},{sun},{band},{med:.6f},{q90:.6f},{rrms:.6f}")

    md = [
        '# "O25 (PB24_nadir)" with the inelastic terms, on L23',
        "",
        "*Generated by `design/py/o25_nadir_inelastic_l23.py` "
        "(`rt_fit_o25_nadir.md` step 8b, IQ5). Do not edit.*",
        "",
        f"L23 inelastic batch, `make_splits` scene_test ({n_sample} samples = "
        f"scenes × θs 0/30/60°), nadir, {n_wave} bands 350–750 nm, float64. "
        'Every model goes through `robust.rt.hybrid.forward` (`mode="o25_nadir"` '
        'or `"ztt"`) with the default trained δ_R/δ_F heads. The oracle is '
        "O25 with the true terms, `Rrs_o25 × X2/X1 + (X4 − X2)`. Errors are "
        "|model/truth − 1|, in %.",
        "",
        "## Predictions (written before the run)",
        "",
        "Task 8's scratch measurement, which composed the terms by hand.",
        "",
        "| model | median | rRMS | 0° / 30° / 60° median | 400–750 nm median / rRMS |",
        "|---|---|---|---|---|",
    ]
    for name, (med, rrms, suns, vis) in PREDICTIONS.items():
        v = f"{vis[0]:.2f} / {vis[1]:.2f}" if vis else "–"
        s = " / ".join(f"{suns[z]:.2f}" for z in ZENITHS)
        md.append(f"| {name} | {med:.2f} | {rrms:.2f} | {s} | {v} |")

    md += [
        "",
        "## Results",
        "",
        "| model | truth | median | q90 | rRMS | 0° / 30° / 60° median "
        "| 400–750 nm median / rRMS | matches the prediction |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in PREDICTIONS:
        r = _get(rows, name)
        suns = [_get(rows, name, sun=str(z))[4] for z in ZENITHS]
        vis = _get(rows, name, band="400-750")
        pmed, prrms, psuns, pvis = PREDICTIONS[name]
        got = [round(r[4], 2), round(r[6], 2)] + [round(s, 2) for s in suns]
        want = [pmed, prrms] + [psuns[z] for z in ZENITHS]
        if pvis:
            got += [round(vis[4], 2), round(vis[6], 2)]
            want += list(pvis)
        ok = "yes" if got == want else "**no**"
        md.append(
            f"| {name} | {r[1]} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.2f} | "
            + " / ".join(f"{s:.2f}" for s in suns)
            + f" | {vis[4]:.2f} / {vis[6]:.2f} | {ok} |"
        )

    md += [
        "",
        "## By band (median / rRMS, %)",
        "",
        "| model | " + " | ".join(f"{lo}–{min(hi, 750)}" for lo, hi in BLOCKS) + " |",
        "|---|" + "---|" * len(BLOCKS),
    ]
    for name in PREDICTIONS:
        cells = []
        for lo, hi in BLOCKS:
            r = _get(rows, name, band=f"{lo}-{min(hi, 750)}")
            cells.append(f"{r[4]:.2f} / {r[6]:.2f}")
        md.append(f"| {name} | " + " | ".join(cells) + " |")

    md += [
        "",
        "## Reading",
        "",
        "- Below 400 nm the Raman excitation (≈ 313 nm for a 350 nm emission) "
        "leaves the IOP grid and is clamped (`RAMAN_WAVE_MIN_OFFICIAL`); that "
        "is the 350–400 nm column. It is shared with ZTT and documented on the "
        "mode, not warned (IQ4).",
        "- Beyond 750 nm the packaged Ed clamps and L23 has no inelastic truth; "
        "not scored here.",
        "- θs above 60° is outside the sky anchors and the heads' training "
        "range; `forward` warns there (IQ3 (a)). Not scored here.",
        "",
    ]
    return {f"{STEM}.csv": "\n".join(csv) + "\n", f"{STEM}.md": "\n".join(md)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    files = outputs(*run())
    if not args.quiet:
        print(files[f"{STEM}.md"])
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
