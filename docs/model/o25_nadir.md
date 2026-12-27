# O25 (PB24_nadir): the analytic nadir model

"O25 (PB24_nadir)" is the four-coefficient form of Pitarch et al. (2025),
fitted by us for nadir viewing on the PB24 HydroLight release. It is the most
accurate *analytic* elastic model in the package at nadir: **1.16 % median
error in $R_{rs}$** held out on PB24, where the ZTT backbone reads 4.91 %. It
needs no phase-function input and no weights file.

It is **opt-in**. `forward(..., mode="o25_nadir")` selects it; the default mode
and every number the rest of this site quotes are unchanged. It lives in
{mod}`robust.rt.o25`, beside the L23 refit of the same form that
{doc}`baselines` describes. The two share an equation and nothing else: the
refit on L23 is a yardstick with 12 numbers on three suns, and this is a
shipped model with 16 numbers that is smooth in the sun.

*Sources for this page: the docstrings of
{func}`~robust.rt.o25.Rrs_o25_nadir`, {func}`~robust.rt.o25.rrs_o25_nadir`,
{data}`~robust.rt.o25.O25_PB24_NADIR_LEGENDRE` and
{func}`~robust.rt.hybrid.rrs_forward`;
[`reports/report_rt_elastic_model.md`](../reports/report_rt_elastic_model.md)
§11; and the generated reports in
[`design/o25_nadir/`](gh:design/o25_nadir/), of which
[`acceptance_metrics.md`](gh:design/o25_nadir/acceptance_metrics.md) is the
gate and [`inelastic_l23.md`](gh:design/o25_nadir/inelastic_l23.md) the
inelastic score. Every code block's output was produced in this environment
when the page was written, on the committed 50-scene L23 fixture, in float32.*

## What it computes

$$
R_{rs} \;=\; \bigl(G_{w0} + G_{w1}\,\omega_w\bigr)\,\omega_w
\;+\; \bigl(G_{p0} + G_{p1}\,\omega_p\bigr)\,\omega_p,
\qquad
\omega_w = \frac{b_{bw}}{a + b_b},\quad
\omega_p = \frac{b_{bp}}{a + b_b}.
$$

This is the published form (Pitarch et al. 2025, *Remote Sens. Environ.*
**329**, 114920, Eqs. 3–4), written above the surface. It differs from O25 as
published in two ways:

1. **The objective.** The four $G$'s are fitted by relative least squares
   (weight $1/R_{rs}^2$) on all 451 PB24 bands, 350–800 nm. The paper minimises
   the unweighted error on 12 OLCI bands for $R_{rs} \le 0.06$ sr⁻¹.
2. **Smooth in the sun.** Each $G$ is a cubic in $\mu = \cos\theta_{s,w}$, the
   cosine of the refracted solar zenith
   ($\sin\theta_{s,w} = \sin\theta_s / 1.34$), in place of a table on ten suns:

   $$
   G(\theta_s) = \sum_{k=0}^{3} c_k\,P_k(t),
   \qquad
   t = \frac{2\mu - \mu_{lo} - \mu_{hi}}{\mu_{hi} - \mu_{lo}},
   $$

   with $P_k$ the Legendre polynomials and $(\mu_{lo}, \mu_{hi})$ the fitted
   range, 70° to 0° ({data}`~robust.rt.o25.O25_PB24_NADIR_MU_RANGE`).

That is 16 numbers, {data}`~robust.rt.o25.O25_PB24_NADIR_LEGENDRE`.
{func}`~robust.rt.o25.o25_pb24_nadir_coefficients` evaluates them at a sun:

```text
theta_s      Gw0        Gw1        Gp0        Gp1
   0      0.059367   0.013978   0.040102   0.117361
  30      0.057432   0.019516   0.040524   0.124321
  60      0.051966   0.030096   0.041066   0.129376
  70      0.048319   0.035478   0.039932   0.124312
```

The model has **no wavelength dependence of its own, no view-angle or azimuth
dependence, and no phase-function input**. `phase_params` and `wave` are
accepted for a uniform signature and ignored by the elastic model.

## How it was fitted

- **Data.** PB24 at nadir ($\theta_v = 0$), with the files' own $b_{bw}$. PB24
  here has no Raman scattering, so the fitted model is elastic.
- **Rows.** The 4,000 training realisations of the saved realisation split.
  The 1,000 held-out realisations score it. The number and a digest of the
  training ids ship with the coefficients
  ({data}`~robust.rt.o25.O25_PB24_NADIR_N_TRAINING`,
  {data}`~robust.rt.o25.O25_PB24_NADIR_TRAINING_DIGEST`), and a test checks
  them against the split.
- **Method.** Closed form: the model is linear in its 16 numbers, so the fit
  is one least-squares solve and no optimiser runs. The eight suns from 0° to
  70° are fitted jointly, with the $\theta_s = 0$ coefficients constrained to
  equal their own per-sun fit exactly. $\theta_s = 0$ is the geometry that
  satellite $R_{rs}$ is normalised to.
- **Ours, not the authors'.** The form is theirs. The coefficients and the
  objective are ours, and nothing from the published look-up tables is in
  them.

`design/py/fit_o25_nadir.py --check` recomputes the coefficients byte for byte.

## Running it

With `iops`, `phase_params`, `geometry` and `wave` built as in the
{doc}`../quickstart` (first fixture scene, $\theta_s = 0$):

```python
Rrs = rt.forward(iops, phase_params, geometry, wave, mode="o25_nadir")
```

```text
 nm    o25_nadir       hybrid          ztt
440   8.457202e-03   8.527968e-03   8.665116e-03
550   1.208894e-03   1.207069e-03   1.174192e-03
685   7.297211e-05   7.285256e-05   7.418761e-05
```

`forward` returns exactly {func}`~robust.rt.o25.Rrs_o25_nadir`, bit for bit,
and loads no emulator. The model is differentiable in $a$, $b_{bw}$, $b_{bp}$
and $\theta_s$, and it has no gradient kink at the old table nodes:

```python
jax.grad(
    lambda th: rt.forward(
        iops, phase_params, rt.Geometry.nadir(th), wave, mode="o25_nadir"
    )[18]
)(30.0)
```

```text
-5.595187e-06      # d Rrs(440) / d theta_s, sr^-1 per degree
```

### Which space it lives in

For every other mode, `forward` is
{func}`~robust.rt.conventions.rrs_to_Rrs` applied to `rrs_forward`. **For this
mode it is the other way round**: O25 is defined above the surface, so
`forward` returns the model's own $R_{rs}$ and
{func}`~robust.rt.hybrid.rrs_forward` converts that down to $r_{rs}$. The
conversion is {func}`~robust.rt.o25.o25_nadir_Rrs_to_rrs`: the shipped
downwelling Fresnel transfer ({doc}`surface`), not the nadir constants
$A = 0.52$, $B = 1.7$. It uses `geometry.diffuse_fraction` when that is set and
the direct beam alone when it is not. The 1.71 % in $r_{rs}$ below was measured
with PB24's own diffuse fraction supplied.

## How well it does

Held out on PB24 (1,000 realisations, nadir, suns 0–70°, all 451 bands),
median and 90th-percentile absolute relative error:

| model | $R_{rs}$ median / q90 % | $r_{rs}$ median / q90 % | $\theta_s = 0$ median % |
|---|---|---|---|
| **O25 (PB24_nadir)**, 16 numbers | **1.16 / 3.78** | **1.71 / 4.01** | 1.16 |
| the same form as a per-sun table, 40 numbers | 1.16 / 3.77 | 1.68 / 4.01 | 1.16 |
| O25 as published (in sample) | 3.09 / 11.68 | 3.92 / 13.02 | 2.24 |
| ZTT (PB24_nadir), the backbone of `mode="ztt"` | 4.91 / 23.06 | 4.36 / 21.23 | 4.42 |
| standard Gordon | 6.53 / 17.39 | – | 7.37 |

```{figure} /_static/fig_o25_nadir_per_sun.png
:alt: Median Rrs error per sun at nadir for the shipped model, the node table, O25 as published and ZTT.
:width: 85%

Median $R_{rs}$ error per sun, held out on PB24. Inside the fitted window the
cubic follows the 40-number table to 0.043 pp. At 80° and 87.75° it is
extrapolated and loses 0.92 and 1.68 pp to the table, which was fitted there.
```

- **The objective is what buys the accuracy.** The same per-sun table fitted
  the paper's way reads 3.11 % median; fitted by relative least squares it
  reads 1.16 %. The cubic in the sun costs nothing measurable.
- **Dark water against bright water.** The relative objective wins below
  $R_{rs} = 0.01$ sr⁻¹ (0.73–1.06 % in the four bins below 0.003 sr⁻¹, 55 % of
  the points) and loses above 0.03 sr⁻¹ (3.12 and 4.33 % in the two brightest
  bins, where the paper's objective reads 2.22 and 2.77 %).
- **On L23, which it never saw:** 1.44 % rRMS pooled, and 0.86 / 1.12 / 2.06 %
  at 0° / 30° / 60°. The same form fitted on L23 itself reads 0.71 % there,
  and the default hybrid 0.30 %.
- **No non-physical value** at any sun on the held-out rows. Beyond ZTT's
  domain ($b_b/a > 0.59$, 4.6 % of the points) it reads 3.40 and 4.48 % in the
  two bins.

The gate these numbers passed was written before the fit. It is in
[`acceptance_metrics.md`](gh:design/o25_nadir/acceptance_metrics.md), and the
full account, including the eight objectives compared and the forms that were
measured and not shipped, is §11 of the
{doc}`elastic report <../reports/report_rt_elastic_model>`.

## With the inelastic terms

The fitted model is elastic. `forward` composes the Raman and fluorescence
terms onto it, in $R_{rs}$, with no surface round trip:

$$
R_{rs} \;=\; R_{rs}^{\mathrm{O25}}\, f_R \;+\; \varphi_C\,K_{\mathrm{fl}}\,(1 + \delta_F)
\;\bigl[\,+\; s_C\,K_{\mathrm{cdom}}\bigr].
$$

These are the same terms, and the same trained $\delta_R$/$\delta_F$ heads, as
on the ZTT modes ({doc}`inelastic`, {doc}`fluorescence`, {doc}`corrections`).
None of them reads the elastic backbone, so the composition is legitimate.
`corrections=False` gives the analytic terms alone.

```python
Rrs_x4 = rt.forward(
    iops, phase_params, geometry, wave, mode="o25_nadir", inelastic=rt.Inelastic()
)
```

```text
 nm    elastic        + Raman + fl    ratio
440   8.457202e-03   9.164955e-03   1.0837
550   1.208894e-03   1.507650e-03   1.2471
685   7.297211e-05   1.226683e-04   1.6810
```

`inelastic=None`, or every process off, returns the elastic result untouched,
the same object.

Scored through `forward` on L23's held-out scenes (1,992 samples, 81 bands
350–750 nm, float64) against the truth with all processes on:

| model | median % | rRMS % | 0° / 30° / 60° median % | 400–750 nm median / rRMS % |
|---|---|---|---|---|
| **O25 (PB24_nadir) + Raman + fluorescence** | **0.67** | 2.62 | 0.47 / 0.51 / 1.42 | 0.58 / 1.33 |
| ZTT + Raman + fluorescence (`mode="ztt"`) | 2.57 | 4.69 | 1.72 / 3.18 / 2.83 | 2.43 / 4.30 |
| O25 (PB24_nadir) with the true inelastic terms | 0.60 | 1.42 | 0.42 / 0.48 / 1.38 | 0.56 / 1.33 |

The inelastic terms add almost no error of their own above 400 nm. The rRMS
rise from 1.42 to 2.62 % is all at 350–400 nm (3.36 % median there, against
0.93 % with the true terms): the Raman excitation for those bands lies below
350 nm, outside the IOP grid, and is clamped. ZTT has the same limit.

## Where it is valid

A concrete geometry outside the fitted domain raises a
{class}`~robust.rt.conventions.DomainWarning`. Traced values, under `jit` or
`grad`, pass silently.

| condition | what happens |
|---|---|
| $\theta_v > 0.5°$ | warning; the view angle is ignored |
| $\theta_s > 70°$ | warning; the cubic is extrapolated (3.80 % median at 80°, 4.89 % at 87.75°) |
| `inelastic` on and $\theta_s > 60°$ | warning; the packaged sky and the correction heads stop at 60° |
| 350–400 nm with Raman on | no warning; the excitation is clamped (3.36 % median on L23) |
| 750–800 nm with `inelastic` on | no warning; the packaged $E_d$ is clamped beyond 750 nm, and there is no truth to score it |

```text
>>> rt.forward(iops, phase_params, rt.Geometry.nadir(75.0), wave, mode="o25_nadir")
DomainWarning: O25 (PB24_nadir) is fitted for θs ≤ 70°; geometry.theta_s reaches 75°. Beyond it the cubic in cos θs_w is extrapolated (+0.9 to +1.7 pp median error at 80-88° on PB24).
```

What it may not claim:

- **Anything off-nadir.** ZTT is still the only backbone with a view-angle
  and an azimuth axis.
- **A phase-function, sky or wavelength dependence.** The form has none. Its
  error is largest at 350–400 nm (2.26 %), at low $B_p$, and in bright water.
- **Accuracy with any water model.** It was fitted with PB24's own $b_{bw}$.
  With {func}`~robust.rt.conventions.bb_w` beyond 750 nm, pass
  `mode="extrapolate"`: the default `mode="clamp"` costs 0.09 pp in the median
  and 0.70 pp in q90.
- **That it beats the hybrid on L23** (0.30 % rRMS against 1.44 %). The
  emulator has not been retrained against this model; that is the next
  milestone, and the default backbone is reconsidered only after it.
- **That it is the authors' model**, or that it is fitted to PACE's noise.

## Reproducing the numbers

```bash
python design/py/fit_o25_nadir.py --check            # the 16 coefficients
python design/py/accept_o25_nadir.py --check         # the gate and every table above
python design/py/o25_nadir_inelastic_l23.py --check  # the inelastic scores on L23
```

The first two need the PB24 cache under `$OS_COLOR`; the third needs the L23
inelastic files. The tests in `robust/tests/test_o25_pb24_nadir.py` and
`test_o25_nadir_inelastic.py` pin the shipped constants, the gradients and
the composition without either.

## API

| What | Where |
| --- | --- |
| The model | {func}`~robust.rt.o25.Rrs_o25_nadir`, {func}`~robust.rt.o25.rrs_o25_nadir` |
| Through the public entry point | {func}`~robust.rt.hybrid.forward` and {func}`~robust.rt.hybrid.rrs_forward` with `mode="o25_nadir"` |
| Its coefficients | {data}`~robust.rt.o25.O25_PB24_NADIR_LEGENDRE`, {data}`~robust.rt.o25.O25_PB24_NADIR_MU_RANGE`, {func}`~robust.rt.o25.o25_pb24_nadir_coefficients` |
| Its domain | {data}`~robust.rt.o25.O25_PB24_NADIR_THETA_S_MAX`, {data}`~robust.rt.o25.O25_PB24_NADIR_THETA_V_TOL`, {data}`~robust.rt.hybrid.INELASTIC_THETA_S_MAX` |
| Provenance and the leak guard | {data}`~robust.rt.o25.O25_PB24_NADIR_PROVENANCE`, {data}`~robust.rt.o25.O25_PB24_NADIR_N_TRAINING`, {data}`~robust.rt.o25.O25_PB24_NADIR_TRAINING_DIGEST` |
| The $R_{rs} \to r_{rs}$ transfer | {func}`~robust.rt.o25.o25_nadir_Rrs_to_rrs` |
| Fitting the form under another objective | {func}`~robust.rt.o25.fit_o25_weighted`, {func}`~robust.rt.o25.o25_objective_weights`, {data}`~robust.rt.o25.O25_OBJECTIVES` |

Full signatures are on the {doc}`../api` page under *o25*.
