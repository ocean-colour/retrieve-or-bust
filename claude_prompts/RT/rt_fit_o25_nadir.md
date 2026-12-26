# Optimising the O25 form for nadir viewing — milestone M9

This prompt doc guides the step after M8 (`rt_fit_pb24.md`): take the **O25
form** (Pitarch et al. 2025), the best elastic model we have scored on PB24,
and optimise it for **nadir viewing**, the geometry of BRDF-normalised
satellite R<sub>rs</sub> (PACE). M8 closed the ZTT arm with a nadir-only
default, "ZTT (PB24_nadir)", at 4.36% median in `rrs` (4.91% in `Rrs`). The
O25 form, refit per geometry node on the same training rows, already reads
**1.16%** at nadir with nothing optimised for it. This milestone asks how
good a nadir O25-form model can be made, what it needs as input, and whether
it should become the backbone.

The primary dataset is **PB24**. L23 is a cross-check, never fitted (unless
Q11 says otherwise).

## Context

- `claude_prompts/RT/rt_fit_pb24.md`: M8's decisions (Q1–Q45) and logs.
  The O25 work is in tasks 5 and 6 (logs of 2026-11-05 and 2026-11-14), the
  design discussion (iv) and Q26 (the "arm B" proposal, deferred to this
  doc), and tasks 9–9c (the nadir machinery and what failed).
- `reports/report_rt_elastic_model.md` §10 (M8 summary) and
  `reports/report_pb24_baseline.md` (every model on PB24).
- `design/rt_elastic_implementation.md` §7c (M8 as built; §7c.5 O25
  reproduced, §7c.6 the baseline, §7c.11–§7c.13 the nadir variant).
- `design/ztt_pb24/`: `baseline_report.md` and its CSVs (O25 rows),
  `o25_reproduction.md`, `o25_published_score.md`, `o25_refit_lut.npz`,
  `nadir_metrics.md`.
- The papers, in `context/RT/`: `pitarch2025.pdf` (the O25 model) and
  `pitarch2025a.pdf` (the PB24 dataset).
- The published O25 code and lookup tables: `$O25_DIR` (default `../O25`
  beside the repo; GPL-3.0, read at run time, never committed: M8 Q17 (a)).

## What we already know

*Every number is from a committed file; "held out" is the realisation
split's 1,000 held-out realisations, suns 0–70°, all 451 bands.*

**The form.** With ω<sub>w</sub> = bb<sub>w</sub>/(a + bb) and
ω<sub>p</sub> = bb<sub>p</sub>/(a + bb),

    Rrs = (Gw0 + Gw1 ω_w) ω_w + (Gp0 + Gp1 ω_p) ω_p,

four coefficients per geometry. The published model tabulates them on PB24's
10 × 10 × 13 (θs, θv, Δφ) nodes, fitted by **unweighted** least squares on
the **OLCI** bands of all 5,000 realisations, for R<sub>rs</sub> ≤ 0.06 sr⁻¹.
It is linear in the G's, so every fit here is a closed-form `lstsq`. Around
the forward form the paper has an inversion (a<sub>nw</sub>(560) from a band
ratio, a spectral slope γ, a QAA-style step) that M8 did not touch.

**In the code** (`robust/rt/baselines.py`): `Rrs_o25`, `rrs_o25`,
`o25_coefficients` (θs-only table, linear interpolation, kinks at the
nodes), `O25_L23_REFIT` (three suns, fitted on L23), `O25Table`,
`fit_o25_table` (per-node fitter; `weighted=True` is ours, `weighted=False,
rrs_max=0.06` the paper's), `o25_published_table` (reads the GPL files).
`design/py/reproduce_o25.py` reproduces the published LUTs to 0.07% (the
residual is the bb<sub>w</sub> = b<sub>w</sub>/2 convention) and found the
azimuth mirrored (Δφ<sub>O25</sub> = 180° − φ<sub>PB24</sub>; irrelevant at
nadir).

**At nadir on PB24** (θv = 0; held out; `baseline_breakdowns.csv`, the
θv<sub>air</sub> = 0 rows, and `nadir_metrics.md`):

| model | space | median % | q90 % | rRMS % |
|---|---|---|---|---|
| **O25 form, node refit, relatively weighted** | Rrs | **1.16** | 3.77 | 2.39 |
| the same → rrs (Fresnel + downwelling transfer) | rrs | 1.68 | 4.01 | 2.72 |
| O25 form, node refit, the paper's objective | Rrs | 3.11 | 11.4 | 6.40 |
| O25 as published (in sample) | Rrs | 3.09 | 11.7 | 6.55 |
| ZTT (PB24_nadir), the package default | rrs / Rrs | 4.36 / 4.91 | 21.2 / 23.1 | – |
| standard Gordon | rrs | 6.52 | 17.5 | 10.2 |

- The fitting objective is worth a factor of 2.7 at nadir (3.11 → 1.16%):
  the paper minimises absolute error in R<sub>rs</sub>, we score relative
  error.
- No O25-form model produces a non-physical value anywhere on PB24.
- The nadir node refit is 40 numbers (4 G's × 10 suns) and none of them
  knows the wavelength, the phase function or the sky.

**Where the node refit's error sits** (the whole 0–70° window, all views;
nadir-only breakdowns do not exist yet and are task 1):

- By band: 2.5 / 2.1 / 1.9% at 350–400 / 401–450 / 451–500 nm, 0.8–0.9% at
  501–600 nm, 1.2–1.6% at 601–800 nm. A wavelength-independent form leaves
  a spectral residual, largest in the blue where water backscatter and the
  diffuse sky are largest.
- By B<sub>p</sub> (five equal-count bins): 2.43 / 1.82 / 1.24 / 1.22 /
  1.11%. The lowest-B<sub>p</sub> bin is twice the highest: the form has no
  phase-function input.
- By sun: 1.23% at 0° rising to 2.26% at 70°.
- By water class: 0.93–5.87% (class 2 worst).

**On L23** (nadir, three suns): the O25 form refit *on L23* reads 0.69% rRMS
held out (`O25_L23_REFIT`). How a PB24-fitted nadir model reads on L23 is
not measured.

**Carried forward from M8.**

- *The "arm B" proposal* (design (iv), Q26): the phase function entering
  where single scattering puts it, e.g. a factor Pbb(ψ; B<sub>p</sub>) /
  Pbb(ψ; B<sub>ref</sub>) on the particle term and β̃<sub>w</sub>(ψ)/β̃<sub>w</sub>(π)
  on the water term, with G's parametric in geometry. Its predictions were
  written then and never tested: (B1) the lowest-B<sub>p</sub> bin falls
  from 2.43% to ≤ 1.6% and the window median from 1.51% to ≤ 1.3%; (B3) on
  L23 ≤ 0.7% rRMS. If (B1) fails, the phase function is not a
  multiplicative single-scattering effect.
- *The nadir machinery*: `design/py/fit_ztt_pb24_nadir.py` loads every
  nadir quantity of the 5,000 realisations from the `pb24_v1` cache in
  memory (14.4 M training rows; seconds), with the splits, the breakdowns
  (θs, bb/a, η<sub>bb</sub>, B<sub>p</sub>, water class, band), the
  `Rrs` ↔ `rrs` Fresnel transfer and the L23 score. The 13 azimuth nodes at
  nadir are bit-identical, so φ = 0 is used.
- *The satellite target* (M8 Q34): `l2gen`'s f/Q correction normalises to
  θs = 0, θv = 0, so θs = 0 is a first-class row; the fit still covers
  suns 0–70°. PB24 is elastic; inelastic corrections are applied
  separately (M8 Q43).
- *Lessons that cost time in M8*: a prediction is written before each fit
  and its outcome stated plainly; the objective matters as much as the form
  (a least-squares optimum over bb/a to 17 is not the median optimum);
  a table interpolated between nodes has gradient kinks at the nodes; a
  term calibrated on PB24 may not transfer to L23, so L23 is scored at
  every rung, not only at the end.

## Code

- Python in the `ocean14` conda environment, from the retrieve-or-bust repo
  root (`robust` is not pip-installed). Data: `$OS_COLOR/SD/v5` and the
  cache `$OS_COLOR/SD/derived/pb24_v1`.
- **JXP runs all git.**
- Working agreements as in M8: pytest-gated tasks; suites green **with and
  without** the data (a small committed fixture; missing data skips, never
  fails); `ruff check` and `ruff format --check` clean on `robust` and
  `design`; fits deterministic (linear least squares, no optimiser), on the
  training side of the saved splits (`design/ztt_pb24/splits.json`), scored
  held out, with a `--check` that reruns byte for byte; constants shipped
  with provenance and a leak guard (the training digest); the `forward`
  freeze (record §8.0) in force, so any pinned number that moves is a
  deliberate re-baseline called out at the top of the log.
- Nothing from the GPL-3.0 O25 checkout is committed.
- This work is nadir-only and in memory: no multi-worker runs are needed.
  If one becomes necessary, the M8 OOM policy applies (≤ 6 workers, own
  `systemd-run` scope, not from Cursor's terminal).
- After each task: a subsection in `design/rt_elastic_implementation.md`
  (**§7d (M9)**) and an entry here under **Logs**.

## Prompts

### Plan

1. Read this doc and the items in Context. Read my answers in Q&A/Init.
   Ask further questions in Q&A/Plan if you have any, each with a
   recommendation. 
   Use Fable. Log your work.
   
2. Let's include an additional weighting scheme based on the current estimated
Rrs noise model for PACE.  In the `$PAB_DATA_DIR/v2/fit_chains` folder, you will 
find a large set of .npz files which hold match-ups between PACE and Argo. 
This is part of the PAB project, found in `Oceanography/python/PAB`.
Each of those files contains Rrs and varRrs values from PACE for the matchup.
Generate a module in `robuts/pace/` to estimate the typical error in Rrs 
for PACE, both absolute and relative as a function of wavelength.
Then report back in the `Q&A/Plan` section.
Also I have answered your next round of questions in Q&A/Plan.  
Read those before you work.
Use Fable. Log your work.
   
3.  I have answered your next round of questions in Q&A/Plan.
Read those before you work.
Then revise the Tasks below to match. 
Use Fable.  Log your work.

### Tasks

*Revised 2026-12-05 (Claude Fable 5.2) from the answers to Q1–Q24; it
replaces the draft of 2026-11-26. Each task ends with a log entry, a
subsection of record §7d, and JXP reviewing before the next. Every
prediction is written into the generated report before its outcome. Models
(Q16): Opus 5.5 for tasks 1, 2, 3, 5 and 6; Fable for tasks 4 and 7.*

**What is being built** (Q1–Q5, Q17): one forward model,
"O25 (PB24_nadir)". It is the published four-coefficient form, fitted in
`Rrs` at θv = 0, wavelength-independent, with no phase-function input. It
differs from O25 as published in two ways only: the fitting objective, and
G's that are polynomials in cos θs<sub>w</sub> instead of a table. Anything
else (a λ-dependent G, B<sub>p</sub>, extra polynomial terms, the sky) is
measured as a ceiling and not shipped.

**The objectives** (Q20, Q22, Q23). Every one is a closed-form weighted
least-squares fit, w<sub>i</sub> on point i (one realisation at one band):

| label | weight w<sub>i</sub> | points fitted |
|---|---|---|
| P0, P1, P2 | 1/R<sub>i</sub><sup>p</sup>, p = 0, 1, 2 | all 451 bands |
| P0c, P1c, P2c | the same | R<sub>i</sub> ≤ 0.06 sr⁻¹ |
| BAND | 1/⟨R²⟩<sub>λ</sub>, the training mean of R² at the point's band | all 451 bands |
| PACE | 1/σ<sub>typ</sub>(λ)² | 400–699 nm only |
| PACE5 | 1/(σ<sub>typ</sub>(λ)² + (0.05 R<sub>i</sub>)²) | 400–699 nm only |

- P2 is our current objective and P0c is the paper's.
- σ<sub>typ</sub>(λ) is the `sigma_q50` column of
  `design/o25_nadir/pace_rrs_noise.csv` (`robust.pace.noise`), interpolated
  linearly to PB24's bands, the 588–613 nm gap included. It is the L2
  product's reported uncertainty (a standard deviation; the files store its
  square, Q24). The committed CSV is the input, so no fit needs
  `$PAB_DATA_DIR`.
- **A correction to Q20 (d), to confirm at review.** As I worded it,
  "relative weighting with equal total weight per band" is identical to P2:
  every band has the same number of points, and P2 already gives each point
  the same say. BAND is the version that differs from the others: absolute
  error within a band, with every band normalised to the same total, so
  that no spectral region dominates. Open as **Q25** (Q&A/Plan), to be
  answered before task 2.
- Not run: a restricted water range (Q20 (c)) and the least-absolute fit
  (Q20 (e)), which you did not select.

1. **Task 1 — Move the O25 code and promote the nadir code.** A refactor;
   no number changes.
   - (Q12, Q19 (b)) All O25 code moves from `robust/rt/baselines.py` to a
     new `robust/rt/o25.py`: `Rrs_o25`, `rrs_o25`, `o25_coefficients`,
     `O25_L23_REFIT`, `O25_RRS_CEILING`, `fit_o25`, `O25Table`,
     `fit_o25_table`, the published-LUT reader and its constants.
     `baselines` keeps Gordon and re-exports nothing; **every importer is
     updated** (`robust/rt/__init__.py`, `hybrid.py`, `validation.py`,
     `conventions.py` where it refers to them, the tests, and the
     `design/py` scripts). O25 tests move to `test_o25.py` beside
     `test_o25_published.py`.
   - (Q15 (b)) The nadir loader, the splits, the breakdown bins and the
     scoring (`Nadir`, `load_nadir`, `split_ids`, `stat`, `summary`, the
     `Rrs` ↔ `rrs` transfer helpers, the L23 check) move from
     `design/py/fit_ztt_pb24_nadir.py` into the package
     (`robust.rt.data.pb24` gains a nadir batch; `robust.rt.validation`
     gains the scoring), with tests. The M8 script imports them back.
   - **Gate:** the suite green with and without the data, and without the
     O25 checkout; `fit_ztt_pb24_nadir.py --check` and
     `reproduce_o25.py --check` byte-identical; no pinned number moves;
     `grep` finds no O25 name left in `baselines.py`; ruff clean.

2. **Task 2 — The nadir baseline under every objective.** A script
   `design/py/run_o25_nadir.py` writing `design/o25_nadir/` (CSVs, a
   generated markdown report, figures), `--check` byte-identical.
   - Models, all at θv = 0: the **node table** (four G's per sun, ten
     suns) fitted under each of the nine objectives above on the training
     realisations; O25 as published (the θv = 0 column of its LUT, in
     sample); ZTT (PB24_nadir); Gordon.
   - Scores, held out, suns 0–70° (80° and 87.75° reported apart), all 451
     bands for every model whatever it was fitted on: median, q90, rRMS of
     the relative error; absolute RMSE; and the error in noise units,
     |R̂ − R|/σ<sub>typ</sub>(λ), on 400–699 nm.
   - Breakdowns: per sun, `Rrs` bin, bb/a, η<sub>bb</sub>, B<sub>p</sub>,
     water class, band. Splits: realisation and B<sub>p</sub>-band.
   - `Rrs` is primary (Q2). `rrs` is reported through the Fresnel transfer,
     and one direct P2 fit to PB24's `rrs` is measured for the comparison
     with ZTT.
   - L23 (never fitted, Q11): every node table scored at 0°/30°/60°.
   - *Predictions, written into the report first:* P2 and P0c reproduce
     1.16 / 3.77 / 2.39% and 3.11 / 11.4 / 6.40%. PACE reads 2–3.5% in the
     window median; against P0c it is better beyond 600 nm (it up-weights
     the red) and worse below 450 nm. PACE5 reads between P2 and P1
     (1.2–1.9%). BAND reads between P1 and P0 (1.9–2.9%).
   - **Gate:** the committed nadir numbers reproduced (1.16 / 3.11 /
     3.09%) and the probe table of the Weighting scheme section reproduced
     to its printed digits; `--check`; tests skip without the data and run
     on the cache miniature.

3. **Task 3 — Ceilings and the θs polynomial, measured.** No model ships
   from this task and nothing is thresholded. Under P2, and under any other
   objective JXP names after task 2:
   - (Q17 (b)) What the four-coefficient form gives up, each as one
     closed-form fit beside the node table: a free refit per (sun, band)
     (a λ-dependent G); G's in B<sub>p</sub> bins and the residual against
     B<sub>p</sub> at fixed (ω<sub>w</sub>, ω<sub>p</sub>) (a
     phase-function input); cubic and cross terms
     ω<sub>w</sub>ω<sub>p</sub>; the residual against the diffuse fraction
     H.
   - (Q9) The cost of evaluating the fitted table with
     `conventions.bb_w` instead of the files' bb<sub>w</sub>.
   - (Q3, Q21) Each G as a polynomial in cos θs<sub>w</sub>, fitted jointly
     to the suns 0–70°, for degrees 1–5; and for each degree the θs = 0
     node weighted 1×, 2×, 4× and 8× the other suns, and constrained to
     equal its node value exactly. Per-sun medians against the node table
     for every combination; 80° and 87.75° as extrapolation.
   - *Prediction (Q3):* with equal weights a cubic is within 0.05 pp of the
     node table at every sun 0–70°.
   - **Gate:** every number in a committed CSV; `--check`.

4. **Task 4 — Design discussion.** No code. In Q&A/Design, from tasks 2–3,
   numbered questions with recommendations: which objective ships; the
   polynomial degree (rule: the lowest within 0.05 pp of the node table at
   every sun 0–70°); how heavily θs = 0 is weighted (Q21: more heavily; the
   amount is chosen here from the measured options); the gate's numbers
   restated for the chosen objective (below); whether any ceiling of task 3
   is large enough to reopen Q4 or Q5. JXP chooses.

5. **Task 5 — Fit and ship "O25 (PB24_nadir)".** `design/py/
   fit_o25_nadir.py` (`--check`) fits the chosen form on the training
   realisations and writes the coefficients as JSON with provenance and the
   training digest. `robust/rt/o25.py` gains the constants and the model:
   `Rrs` and `rrs` entry points, smooth and differentiable in a,
   bb<sub>w</sub>, bb<sub>p</sub> and θs; `phase_params` and `wave`
   accepted and ignored; a `DomainWarning` for θv ≠ 0 and θs > 70°;
   elastic only, stated in the docstring (Q14). Our own coefficients are
   committed with a citation of the form; nothing from the O25 checkout is
   (Q13).
   **Gate:** probes re-evaluated through the package without the data to
   1e-12; constants == the committed JSON; the leak digest; float64
   gradients against finite differences in every input, including at the
   ten node suns; nothing existing moves a bit.

6. **Task 6 — The acceptance gate.** The shipped model scored exactly as
   the node tables were in task 2 (same script, same breakdowns, both
   splits with the B<sub>p</sub>-band split refit on its own training
   side, `Rrs` and `rrs`, L23).
   - **The gate** (Q10 as relaxed by Q18), at nadir, suns 0–70°,
     realisation split held out, all 451 bands, in `Rrs`: the window median
     and the θs = 0 median each within 0.05 pp of the node table fitted
     with the same objective (≤ 1.21% for both if P2 ships); q90 ≤ 4% if P2
     ships, otherwise the figure set in task 4; no non-physical value; L23
     held-out rRMS at 0°/30°/60° below 2.90%. Pass or fail stated plainly;
     no tuning to pass.
   - Reported, never gated: `rrs`, 80° and 87.75°, the B<sub>p</sub>-band
     split, every breakdown, the error in PACE noise units.
   - If L23 reads above 2.90%, the log says why before anything else
     happens.
   - On a pass, the Q12 (b) decision (whether it becomes a backbone that
     `forward` can select) is put to JXP with the numbers. No default
     changes without that answer.

7. **Task 7 — Close M9.** A review pass over the diff; record §7d
   completed; `reports/report_rt_elastic_model.md` gains §11 "Update (M9)"
   with figures reused from `design/o25_nadir/`; a hand-off naming the
   emulator retrain on the surviving backbone, the PACE noise outside
   400–699 nm (Q23 (c)), and anything task 6 left open.

8. **Inelastic RT.** Before completing our work, I wish to be certain I can run the new `o25_nadir` model with the inelastic RT included.  Please examine the code and 
discuss with me.  Put your findings in `Q&A/Inelastic RT` and ask any questions that
you have.
Use Opus 5.6. Log your work.

8b. **Step 8b — Wire the inelastic terms into `mode="o25_nadir"`.**
   *Written 2026-12-25 (Claude Opus 5.5) from JXP's answers to IQ1–IQ6
   (Q&A/Inelastic RT). Read that section, its measured table, and the task 8
   log first.*

   **What changes.** Q14 is reversed for `forward` only (IQ1 (b)). The
   fitted model stays elastic: `Rrs_o25_nadir` and its docstring's "elastic
   only" about the fit are unchanged. `forward` gains the composition.

   - **`robust/rt/hybrid.py`.**
     - Remove `_check_o25_elastic` and its two calls.
     - Run the `a_ph` / `a_cdom` fail-fast checks and
       `_resolve_corrections` for `mode="o25_nadir"` exactly as for `"ztt"`.
       `corrections=None` loads the trained δ_R/δ_F heads, and
       `corrections=False` gives the analytic terms only (IQ2).
     - Add a `Rrs`-space twin of `_apply_inelastic`, e.g.
       `_apply_inelastic_Rrs(Rrs, iops, geometry, wave, inelastic, heads)`,
       that applies `Rrs × f_R + φ_C K_fl (1 + δ_F) [+ scale K_cdom]` with no
       transfer round trip.
     - Refactor `_apply_inelastic` to call the twin between its two
       conversions. Its existing behaviour, including returning the
       *same object* when `inelastic is None` or every process is off, must
       stay bit-identical: the existing inelastic pins must not move.
     - `forward(mode="o25_nadir", inelastic=...)` returns
       `_apply_inelastic_Rrs(o25.Rrs_o25_nadir(...), ...)`.
       `rrs_forward(mode="o25_nadir", inelastic=...)` composes in `Rrs` the
       same way, then converts with O25's own transfer: the same call
       `rrs_o25_nadir` makes (`conventions.default_fresnel_transfer(
       downwelling=True)`, using `geometry.diffuse_fraction` when it is set).
       Put that transfer in one helper so the elastic and inelastic paths
       cannot diverge.
     - With `inelastic=None` both entry points return exactly what they
       return today, the same object, bit for bit.
   - **Domain warning (IQ3 (a)).** When an inelastic process is on and a
     concrete `theta_s` > 60°, raise a
     `conventions.DomainWarning`. The message says that the packaged sky
     (`ed.ZENITH_ANCHORS`) clamps to 60° and that the δ_R/δ_F heads were
     trained at 0/30/60° only. Skip it for traced angles, as
     `o25._warn_outside_nadir_domain` does. The existing > 70° and θv
     warnings stay.
   - **Documentation only (IQ4).** No warning for 350–400 nm or 750–800 nm.
     Document both ranges on the mode in `rrs_forward`'s docstring:
     - below 400 nm the Raman excitation leaves the IOP grid and is clamped
       (`RAMAN_WAVE_MIN_OFFICIAL`); on L23 this gives 3.36% median at
       350–400 nm against 0.93% for the oracle;
     - beyond 750 nm the packaged Ed clamps;
     - both limits are shared with ZTT.

     Update the module docstring and `forward`'s Notes to match.
   - **Tests (IQ5)** in `robust/tests/test_o25_pb24_nadir.py`, or a new
     `test_o25_nadir_inelastic.py`. Use the committed L23 inelastic fixture
     (`robust/tests/files/l23_inelastic_fixture.npz`, via
     `l23.inelastic_npz_reader`, as `test_l23_inelastic_data.py` does), so
     the tests run without `$OS_COLOR`:
     1. `forward(mode="o25_nadir", inelastic=Inelastic(), corrections=heads)`
        equals the hand composition (`Rrs_o25_nadir × f_R + 0.02 × K_fl ×
        (1 + δ_F)`) to 1e-12 in float64. Repeat with `corrections=False`,
        and with `cdom_fl=CDOMFl(...)` on.
     2. `inelastic=None` returns the elastic result unchanged, bit for bit,
        for both `forward` and `rrs_forward`. `Inelastic(raman=False,
        fluorescence=False)` does the same.
     3. `rrs_forward(...)` equals O25's transfer applied to `forward(...)`.
     4. Float64 gradients against finite differences in `phi_C`, `a`,
        `bb_w`, `bb_p`, `a_ph` and `theta_s`.
     5. The θs > 60° `DomainWarning` fires with inelastic on and does not
        fire with `inelastic=None`. It is silent under `jit`.
     6. `ValueError` for `fluorescence=True` without `a_ph`, as for `"ztt"`.
     7. The test that pinned the old `ValueError` for
        `mode="o25_nadir", inelastic=...` (step 6b) is replaced, not
        deleted silently; say so in the log.
   - **The L23 number (IQ5).** A short script
     `design/py/o25_nadir_inelastic_l23.py` with `--check` writes
     `design/o25_nadir/inelastic_l23.md` (and a CSV). It scores through
     the **package** `forward` (not a hand composition) on the full L23
     inelastic batch, `make_splits` scene_test, float64, against X4, and
     reports:
     - the pooled median / rRMS;
     - the median at each sun (0/30/60°);
     - each band block (350–400, 400–500, 500–600, 600–650, 650–700,
       700–750 nm);
     - 400–750 nm alone;
     - the same rows for ZTT's inelastic `forward`, the oracle (O25 + the
       true X2/X1 and X4 − X2 terms), and O25 against X2.

     *Prediction, written into the report before the run* (task 8's scratch
     measurement, which composed by hand): 0.67% median and 2.62% rRMS
     pooled; 0.47 / 0.51 / 1.42% at 0 / 30 / 60°; 0.58 / 1.33% over
     400–750 nm; ZTT 2.57 / 4.69%; oracle 0.60 / 1.42%. Any difference
     larger than the last printed digit is explained in the log before
     anything else.
     The task 8 scratch script is
     `/private/tmp/claude-501/-Users-xavier-Oceanography-python-retrieve-or-bust/dd5bfe8f-310e-4ed9-9b18-a72ea36761ee/scratchpad/o25_inelastic_probe.py`.
     It may be gone; the script is rebuilt from the description above
     regardless.
   - **Docs and record (IQ6).**
     - `docs/model/forward.md` gets one line: `o25_nadir` accepts
       `inelastic`, composed in `Rrs`.
     - Record §7d.8 "Step 8b as built" in
       `design/rt_elastic_implementation.md`, and §8.0 if the frozen
       `forward` contract is described there.
     - Report §11's hand-off gets one sentence noting that inelastic is now
       available on this mode.
   - **Gate.**
     - The full suite is green with and without `$OS_COLOR`,
       `$PAB_DATA_DIR` and the O25 checkout.
     - Every existing pinned number is unchanged, including the inelastic
       `ztt`/`hybrid` hashes and the O25 elastic pins.
     - Every M9 `--check` is identical, and the new script's `--check` is
       byte-identical.
     - `ruff check` and `ruff format --check` are clean on `robust` and
       `design`.
     - No number is tuned to pass; a FAIL is stated plainly.
   - Log the work under Logs. JXP runs all git.
   Use Opus.

9. **Ready for PR**  I think we are ready for a PR.  You are now running on `profx`.
Please see whether the checks pass.  Also, make a pass through the `docs/` and update
these for the modifications to the O25 model.
Use Fable.  Log your work.

## Weighting scheme

*Written 2026-12-05 (Claude Fable 5.2) in answer to Q7. The equations are
from `fit_o25_table` and Pitarch et al. 2025 §2.2.1. Numbers marked
"probe" are from a scratch run of that day (nadir, 451 bands, fitted per sun
node on the 4,000 training realisations, scored on the 1,000 held out, suns
0–70°). The probe reproduces the committed 1.16 / 3.77 / 2.39% and
3.11 / 11.4 / 6.40%, but its other numbers are not committed; task 1
commits them.*

**The common frame.** At one geometry node the model is linear in
G = (Gw0, Gw1, Gp0, Gp1). With i running over points (one realisation at one
band), R<sub>i</sub> the true `Rrs` and

    R̂_i(G) = Gw0 ω_w,i + Gw1 ω_w,i² + Gp0 ω_p,i + Gp1 ω_p,i²,

both fits are weighted linear least squares over a point set S:

    G* = argmin_G  Σ_{i ∈ S}  w_i · ( R̂_i(G) − R_i )².

They differ in w<sub>i</sub> and in S.

**The paper's objective** (unweighted, with a brightness cut):

    w_i = 1  if R_i ≤ 0.06 sr⁻¹,  else 0
    J_paper(G) = Σ_{i: R_i ≤ 0.06} ( R̂_i − R_i )²

It minimises the **absolute** RMSE in sr⁻¹. It is the maximum-likelihood
fit if every point has the same absolute error σ.

**Our objective** (relative weighting, no cut):

    w_i = 1 / R_i²
    J_rel(G) = Σ_i ( R̂_i / R_i − 1 )²

It minimises the **relative** RMS error, which is the rRMS we score with. It
is the maximum-likelihood fit if every point has the same fractional error
(σ<sub>i</sub> ∝ R<sub>i</sub>). In code it is `lstsq(X / R, 1)`.

**Every difference between the two fits:**

| | the paper (O25 as published) | ours (the node refit) |
|---|---|---|
| weight w<sub>i</sub> | 1 | 1/R<sub>i</sub>² |
| brightness cut | points with R > 0.06 dropped (1.3% at OLCI, 1.5% at nadir on 451 bands) | none |
| bands | the first 12 OLCI bands, 400–753 nm | all 451, 350–800 nm |
| realisations | all 5,000 (so the published model has seen every test row) | the 4,000 training ones |
| points per node | ≤ 60,000 (58,573–59,925 after the cut) | 1,804,000 |
| bb<sub>w</sub> | b<sub>w</sub>/2 | the files' bb<sub>w</sub> (0.4992–0.4999 b<sub>w</sub>) |
| what it minimises | absolute RMSE | rRMS |

Neither minimises the median, which is the headline number we quote.

**Why the weight matters so much here.** PB24's nadir `Rrs` spans
2.9 × 10⁻⁶ to 0.19 sr⁻¹ (median 2.2 × 10⁻³; probe). If the model had the
same fractional error ε everywhere, point i would contribute ε² R<sub>i</sub>²
to J<sub>paper</sub> and ε² to J<sub>rel</sub>. So the unweighted fit
effectively weights each point's *relative* error by R<sub>i</sub>². On the
training rows with R ≤ 0.06 (probe):

- 3.0% of the points carry half of Σ R², and 18% carry 90% of it. The
  effective sample size is 8.8% of the points.
- Points with R > 0.01 are 18% of the points and carry 90% of Σ R². Points
  with R < 0.001 are 39% of the points and carry 0.04%.
- By band: 400–600 nm holds 44% of the points and 62% of Σ R²; 700–800 nm
  holds 22% of the points and 7%.

The paper's fit is therefore a fit to bright, mostly blue-green points, and
the dark red and NIR points are nearly free. Ours gives every point the same
say.

**What each buys, held out at nadir (probe):**

| objective | points | median % | q90 % | rRMS % | abs. RMSE, 10⁻³ sr⁻¹ | median at θs = 0 |
|---|---|---|---|---|---|---|
| relative, no cut (**ours**) | 451 bands | **1.16** | 3.77 | 2.39 | 1.06 | 1.16 |
| relative, R ≤ 0.06 | 451 bands | 1.13 | 3.72 | 2.40 | 1.11 | 1.16 |
| relative, no cut | 12 OLCI bands | 1.16 | 3.79 | 2.40 | 1.06 | 1.15 |
| w = 1/R (halfway) | 451 bands | 1.87 | 6.06 | 3.61 | 1.05 | 1.52 |
| unweighted, no cut | 451 bands | 2.89 | 6.95 | 4.20 | 0.99 | 4.27 |
| unweighted, R ≤ 0.06 (**the paper's**) | 451 bands | 3.11 | 11.4 | 6.40 | 1.27 | 2.37 |
| unweighted, R ≤ 0.06 | 12 OLCI bands | 3.06 | 11.5 | 6.47 | 1.26 | 2.21 |

*All rows are scored on every held-out point, including R > 0.06. The OLCI
rows use the nearest 1-nm band to each OLCI centre.*

- **The weight is the whole effect.** Changing 451 bands to 12 OLCI bands
  moves the median by at most 0.05 pp under either weight.
- **The cut hardly matters under relative weighting** (1.16 → 1.13%). Under
  the unweighted objective it changes the fit a lot, and in relative terms
  for the worse (median 2.89 → 3.11%, q90 6.95 → 11.4%).
- **The trade is dark water against bright water.** Median error by `Rrs`
  bin:

  | `Rrs` (sr⁻¹) | < 10⁻⁴ | 10⁻⁴–3×10⁻⁴ | 3×10⁻⁴–10⁻³ | 10⁻³–3×10⁻³ | 3×10⁻³–0.01 | 0.01–0.03 | 0.03–0.06 | > 0.06 |
  |---|---|---|---|---|---|---|---|---|
  | share of points | 17.6% | 10.8% | 11.0% | 15.0% | 26.7% | 14.2% | 3.2% | 1.5% |
  | ours | 1.06 | 0.83 | 0.84 | 0.73 | 1.36 | 2.44 | 3.12 | 4.33 |
  | the paper's | 4.06 | 5.01 | 6.52 | 5.06 | 1.56 | 2.14 | 2.22 | 2.77 |

  Ours wins below `Rrs` = 0.01 (81% of the points), by up to a factor of 8.
  The paper's wins above 0.01, by 0.3–1.6 pp. By bb/a the crossover is near
  0.1: ours reads 1.86 / 3.43 / 4.43% in the bins 0.1–0.59 / 0.59–2 / > 2,
  the paper's 1.57 / 2.07 / 6.64%.
- **By band**, ours is worst in the UV and blue (2.24% at 350–400 nm, 0.68%
  at 500–600 nm); the paper's is worst in the red and NIR (4.74% at
  600–700 nm, 5.86% at 700–800 nm).

**What this leaves to decide** (Q20 below). The two objectives are the ends
of a family w<sub>i</sub> = 1/R<sub>i</sub><sup>p</sup> (p = 0 the paper's,
p = 2 ours; p = 1 is in the table). Other criteria that fit the same closed
form are a weight from a sensor noise model,
w<sub>i</sub> = 1/(σ<sub>0</sub>² + (c R<sub>i</sub>)²), a restriction of S
to a water range, and equal total weight per band or per water class. A fit
to the median itself (least absolute relative error) is not closed form.

## Q&A

### Inelastic RT

*Task 8, Claude Opus 5.5, 2026-12-25. The prompt asked for Opus 5.6; this
session ran on Opus 5.5. Code read, one scratch measurement, no package
code changed. Answer inline under each **JXP:** line.*

**Short answer: not today, but it is a small change and the physics already
fits.** `forward(mode="o25_nadir", inelastic=...)` and the matching
`rrs_forward` call raise `ValueError` on purpose (`hybrid._check_o25_elastic`,
added in step 6b to enforce Q14). Nothing else stands in the way.
Composing the shipped inelastic terms onto O25 by hand already works, and on
L23 it reads **0.67% median** against the full inelastic truth, compared
with 2.57% for ZTT's existing inelastic path.

**What the code does today.**

- `hybrid._apply_inelastic` takes an elastic `rrs`, converts it to `Rrs`
  with the nadir Lee constants, and applies the composition law (inelastic
  design §2): `Rrs_total = Rrs_elastic × f_R + φ_C K_fl (1 + δ_F) [+ scale ×
  K_cdom]`. It then converts back to `rrs`, and `forward` converts up once
  more.
- None of the inelastic terms reads the elastic backbone:
  - `inelastic.raman_factor` is a self-normalising ratio, (R_E + R_Raman)/R_E,
    built from the IOPs and the packaged sky.
  - `fluorescence_kernel` and `cdom_fl.cdom_kernel` are additive and
    absolute.
  - The δ_R / δ_F heads take IOP, θs and λ features only; nothing from ZTT.
  - So swapping ZTT for O25 as the elastic term is legitimate. The δ_R head
    was trained against the truth ratio X2/X1 of L23, which does not depend
    on the model.
- O25 is defined in `Rrs`, so it composes in `Rrs` directly, with no transfer
  round trip. Routing `Rrs_o25_nadir` through `Rrs_to_rrs` →
  `_apply_inelastic` → `rrs_to_Rrs` gives the same answer to 9e-16
  (measured below), so either wiring is exact.
- Both models are nadir: L23, the truth the inelastic terms are validated
  on, is nadir-only, and so is O25 (PB24_nadir).

**Measured** (scratch script, not committed:
`/private/tmp/claude-501/-Users-xavier-Oceanography-python-retrieve-or-bust/dd5bfe8f-310e-4ed9-9b18-a72ea36761ee/scratchpad/o25_inelastic_probe.py`;
float64; L23 inelastic batch, `make_splits` scene_test, 1,992 samples,
81 bands 350–750 nm, θs = 0/30/60°; the shipped δ_R/δ_F heads were trained
on scene_train, so this is held out by scene but in the heads' own
distribution):

| model | truth | median % | rRMS % | 0° / 30° / 60° median % |
|---|---|---|---|---|
| O25 elastic | X1 (elastic) | 0.62 | 1.44 | 0.43 / 0.50 / 1.48 |
| ZTT elastic | X1 | 2.47 | 4.30 | 1.53 / 2.85 / 3.38 |
| O25 × f_R (heads) | X2 (+Raman) | 0.69 | 2.63 | 0.46 / 0.54 / 1.55 |
| **O25 + Raman + fl (heads)** | **X4 (+Raman +fl)** | **0.67** | **2.62** | 0.47 / 0.51 / 1.42 |
| O25 + Raman + fl (analytic only) | X4 | 1.38 | 4.19 | 3.50 / 1.11 / 1.12 |
| ZTT `forward(inelastic=Inelastic())` | X4 | 2.57 | 4.69 | 1.72 / 3.18 / 2.83 |
| O25 + the *true* inelastic terms | X4 | 0.60 | 1.42 | 0.42 / 0.48 / 1.38 |
| O25 elastic, inelastic ignored | X4 | 10.52 | 16.01 | 12.95 / 9.68 / 9.93 |

- The O25 elastic row reproduces task 6's L23 figure (1.44% rRMS).
- Leaving out the inelastic terms costs 10.5% median against X4, so for
  real water they are not optional.
- With the trained heads, O25 + inelastic (0.67%) is close to the oracle
  that uses the true inelastic terms (0.60%). The inelastic terms add almost
  no error of their own.
- **The rRMS rise (1.44 → 2.62%) is all in 350–400 nm.** By band block,
  median / rRMS %:

  | | 350–400 | 400–500 | 500–600 | 600–650 | 650–700 | 700–750 |
  |---|---|---|---|---|---|---|
  | O25 + inelastic (heads) vs X4 | 3.36 / 6.56 | 1.01 / 2.01 | 0.43 / 0.69 | 0.58 / 0.95 | 0.49 / 0.92 | 0.57 / 1.25 |
  | oracle vs X4 | 0.93 / 1.93 | 1.01 / 2.01 | 0.42 / 0.66 | 0.58 / 0.97 | 0.46 / 0.89 | 0.59 / 1.28 |

  f_R(heads) against the true f_R has a 6.86% rRMS at 350–400 nm and
  0.14–0.18% in every block above 400. Below 400 nm the Raman excitation
  wavelength (≈ 313 nm for a 350 nm emission) is outside the IOP grid, and
  `interp_spectrum` clamps it to the 350 nm values. This is the documented
  `RAMAN_WAVE_MIN_OFFICIAL = 400` caveat, not something O25 introduces; ZTT
  shows the same 350–400 nm error (3.80 / 6.89%).

**Domain gaps between the two models** (from the code; not measured):

1. **θs 60–70°.** O25 is fitted and gated to 70°. The packaged sky
   (`ed.ZENITH_ANCHORS` = 0/30/60) clamps Ed to the 60° spectrum above 60°,
   and the heads were trained only at 0/30/60°, so cos θs extrapolates. No
   inelastic truth exists above 60°.
2. **750–800 nm.** O25 covers PB24's 350–800 nm. Ed is packaged to 750 nm
   and clamps beyond it, and L23 offers no inelastic truth past 750 nm.
   Raman there is driven by excitation near 590–630 nm, which is in range,
   but Ed(λ) in the ratio's denominator is clamped.
3. **Below 400 nm.** As measured above: the Raman excitation leaves the
   grid. For a PACE spectrum (OCI starts near 340 nm), the inputs would need
   to extend to ≈ 300 nm, or the error accepted.
4. **The sky.** Ed is L23/HydroLight's. `Geometry.Ed` is the seam for a
   PACE solar spectrum (design DQ5); unchanged by this.
5. **`rrs`.** For this mode `rrs_forward` uses O25's downwelling Fresnel
   transfer, not the Lee constants `_apply_inelastic` assumes internally.
   Composing in `Rrs` first and converting afterwards keeps that
   inconsistency out. The fluorescence kernel's own internal `rrs_to_Rrs`
   (Lee, A = 0.52, B = 1.7) is part of its calibration and is left alone.

**Questions.**

**IQ1. Reverse Q14 for `forward`?** Q14 said "stay elastic". The fitted
model *is* elastic, and that stays true. The question is whether `forward`
should compose the inelastic terms onto it. Options: (a) keep the
`ValueError` and compose by hand; (b) wire it: `forward(mode="o25_nadir",
inelastic=Inelastic(...))` returns `Rrs_o25_nadir × f_R + φ_C K_fl (1 + δ_F)
[+ scale K_cdom]`, composed in `Rrs`, and `rrs_forward` converts that with
O25's own transfer. `inelastic=None` keeps returning the existing object
untouched, so nothing pinned moves. Recommendation: **(b)**. It is about 20
lines in `hybrid.py` (a `Rrs`-space twin of `_apply_inelastic`), and the
`a_ph` / `a_cdom` / `corrections` handling is reused as it is.

**JXP:** Yes, wire it (b)

**IQ2. Corrections default.** For `mode="ztt"`, `corrections=None` loads the
trained δ_R/δ_F heads. Recommendation: **the same for O25**, since the heads
halve the error at 0° (analytic only: 3.50% median; heads: 0.47%), and
`corrections=False` stays available for analytic-only use.

**JXP:** Yes, use that Recommendation

**IQ3. θs 60–70°.** Options: (a) a `DomainWarning` when inelastic is on and
θs > 60° (the clamped sky and extrapolated heads); (b) refuse; (c) say
nothing beyond the docstring. Recommendation: **(a)**, matching how O25 already
warns above 70°.

**JXP:** Yes, use (a)

**IQ4. 350–400 nm and 750–800 nm.** These are the inelastic terms'
limits, shared with ZTT and not specific to O25. Recommendation: **document
them on the mode and leave the physics alone in this milestone**. The
fix for 350–400 nm, IOP inputs extended to ≈ 300 nm, belongs with the PACE
UV work named in the hand-off (Q23 (c)). Should either range warn instead?

**JXP:**  Use your Recommendation

**IQ5. The gate for the change.** Recommendation: a test on the committed
L23 inelastic fixture with these pins:

- `forward(mode="o25_nadir", inelastic=Inelastic(), corrections=heads)`
  equals the hand composition to 1e-12.
- `inelastic=None` returns the elastic result unchanged (bit-identical).
- Gradients against finite differences in `phi_C` and the IOPs.
- The 0.67% median (scene_test, against X4), reproduced by a short
  `design/py` script with `--check`. The run would also print 400–750 nm
  alone (measured: 0.58% median, 1.33% rRMS; ZTT 2.43 / 4.30%), so that the
  UV clamp does not hide in the pooled number.

**JXP:** Yes, add those tests

**IQ6. Who implements, and where it is recorded.** Recommendation: Opus,
as a step 8b under this doc, with the record entry as §7d.8 and a line in
`docs/model/forward.md`. M9 stays closed apart from this addition.

**JXP:** Agreed.  Please add that step 8b prompt and I will execute it

### Init

*Questions from Claude (Fable 5.2), 2026-11-26, written with the doc. Answer
inline under each **JXP:** line.*

**Q1. What is "the O25 model" here: the forward form only, or the paper's
inversion too?** The forward form maps IOPs to R<sub>rs</sub> through four
G's. The paper's a<sub>nw</sub>(560), γ and QAA-style step invert it, and
are what a BRDF correction uses. Our use is a differentiable forward model
inside our own retrieval. Recommendation: **the forward form only**; the
paper's inversion pieces are out of scope and are not ported.

**JXP:** We are concentrating on the forward form only.

**Q2. Which space is fitted: `Rrs` or `rrs`?** O25 is native in `Rrs`, the
satellite quantity, and fitting there avoids the surface transfer's own
error (1.5% at nadir with the shipped constants; the node refit goes from
1.16% in `Rrs` to 1.68% once pushed through it). ZTT and Gordon are native
in `rrs`. Recommendation: **fit in `Rrs`**, as the primary and gated
number; report `rrs` through the transfer beside it; and measure once what
a direct fit to PB24's `rrs` reads, so the comparison with ZTT does not
rest on the transfer.

**JXP:** Fit in `Rrs`.

**Q3. The sun: nodes or a smooth function?** The published model is a table
on ten sun zeniths with interpolation, which has gradient kinks at the
nodes (measured in `o25_coefficients`: `jax.grad` and a central difference
disagree by 69% at a node). Options: (a) the node table, linear
interpolation; (b) each G as a low-order polynomial in cos θs<sub>w</sub>,
fitted to all suns jointly (still linear least squares), with the node
table kept as the ceiling. Recommendation: **(b)**, fitted over suns 0–70°
with 80° and 87.75° reported as extrapolation, and θs = 0 a first-class
row (the PACE geometry, M8 Q34). *Prediction:* a cubic in cos θs<sub>w</sub>
per G is within 0.05 pp of the node table.

**JXP:**  Go with (b)

**Q4. Wavelength and the sky.** The four G's do not depend on λ, yet the
node refit's error is 2–2.5% below 500 nm and under 1% at 501–600 nm. Two
physical reasons a λ dependence exists: PB24's diffuse fraction H(θs, λ)
(the sky) and the water phase function's larger share in the blue. Options:
(a) keep the G's wavelength-independent, as published; (b) let the model
take the diffuse fraction H as an input (physical, and the seam
`Geometry.diffuse_fraction` already exists); (c) a per-band spectral factor
like ZTT's FL_AVE(λ) (451 numbers, calibrated to PB24's sky and IOP
models). Recommendation: task 2 measures the ceiling first; then **(b)** if
it captures most of it, since H is a quantity the application knows; (c)
only if you accept a model tied to PB24's spectral assumptions.

**JXP:** (a) keep the G's wavelength-independent.

**Q5. How far may the form move from the published one?** A ladder, each
rung one closed-form fit, all scored:
- (a) the published four G's, refit for nadir with our objective (exists:
  1.16%);
- (b) more terms in (ω<sub>w</sub>, ω<sub>p</sub>): cubic, and the cross
  term ω<sub>w</sub>ω<sub>p</sub>;
- (c) the phase function made explicit ("arm B"): factors
  Pbb(ψ; B<sub>p</sub>)/Pbb(ψ; B<sub>ref</sub>) and β̃<sub>w</sub>(ψ)/β̃<sub>w</sub>(π)
  on the particle and water terms, ψ = 180° − θs<sub>w</sub> at nadir;
- (d) G's that depend on B<sub>p</sub> directly (a calibration, not physics).

Recommendation: **(a) → (b) → (c)**, shipping the lowest rung within 0.1 pp
of the best in held-out median *and* on L23; (d) reported only. Is there a
rung you want excluded, or a hard requirement to stay with the published
four-coefficient form (as you kept TT's form in M8)?

**JXP:** (a)

**Q6. Will the retrieval know B<sub>p</sub>?** Rung (c) needs the particle
backscattering ratio (or the two-component FF pair) as an input. From
satellite R<sub>rs</sub> alone it is not observed. If it must be assumed or
retrieved with a prior, a model that needs it may be worth less than its
PB24 score says. Recommendation: build the model so that the phase-function
input is **optional** (without it, B<sub>p</sub> = B<sub>ref</sub> and the
factor is 1), and score both ways, including with a deliberately wrong
B<sub>p</sub>, so the cost of not knowing it is a number. How do you intend
to treat B<sub>p</sub> in the PACE retrieval?

**JXP:**  Agreed, make it optional.  We will use BING and parameterize
the particle backscattering bbp.  Does that provide B<sub>p</sub>?

**Claude (2026-12-05):** No. BING's models (`bbNWPow` and the others) give
bb<sub>p</sub>(λ). B<sub>p</sub> = bb<sub>p</sub>/b<sub>p</sub> also needs
the total particle scattering b<sub>p</sub>, which BING does not carry and
which `Rrs` constrains only weakly (through the phase-function shape, a 1–2%
effect). To use B<sub>p</sub> the retrieval would need one more parameter
with a prior, or an empirical relation to another retrieved quantity. The
four-coefficient form you chose in Q5 needs only a, bb<sub>w</sub> and
bb<sub>p</sub>, so BING supplies every input it has. See Q17.

**Q7. The objective and the domain.** Ours is relative least squares on
every row; the paper's is unweighted for R<sub>rs</sub> ≤ 0.06. M8 showed
the choice is worth 2.7× at nadir, and that a least-squares optimum over
PB24's whole bb/a range (to 17) can sacrifice the bulk. Recommendation:
relative weighting as the default; report the paper's objective beside it;
report the median and q90 per bb/a bin at every rung; and state a domain
for the shipped model only if a bin fails (as "ZTT (PB24_nadir)" has
bb/a ≤ 0.59). Do you want the fit restricted to a water range relevant to
PACE's open-ocean and coastal pixels, or all of PB24?

**JXP:**  I wish to consider this further, and likely optimize on several
different criteria.  Begin by summarizing the differences between our current
objective and the paper's objective.  Include equations and put the text
in the new Weighting scheme section.

**Q8. Bands.** PB24's hyperspectral set is 451 bands, 350–800 nm; the paper
fitted OLCI's 12. PACE OCI is hyperspectral from the UV to the NIR.
Recommendation: fit and score on **all 451 bands**, report the OLCI subset
once for comparison with the paper, and treat anything outside 350–800 nm
as outside the model.

**JXP:** Agreed, use all 451 bands.

**Q9. Water backscatter.** The published calibration uses
bb<sub>w</sub> = b<sub>w</sub>/2; PB24's files carry bb<sub>w</sub> =
0.4992–0.4999 b<sub>w</sub> (a 0.07% effect on Gw0). Our package has its
own `conventions.bb_w` (M8 task 6 compared it with the files'), and the
application will use whichever pure-water model the retrieval adopts.
Recommendation: fit with the **files' own bb<sub>w</sub>**, and report the
error introduced by evaluating the fitted model with `conventions.bb_w`,
so the user knows the cost of a mismatched water model.

**JXP:** Agreed, fit with the files' own bb<sub>w</sub>.

**Q10. The acceptance gate, written before any fit.** Proposed, at nadir,
suns 0–70°, realisation split held out, all 451 bands, in `Rrs`:
- median below **1.16%** (the node refit of the published form, i.e. the
  optimised model must at least match a 40-number table while being smooth
  in θs) and below 1.0% at θs = 0;
- q90 below 4%;
- no non-physical value;
- L23 held-out rRMS at 0°/30°/60° **below 2.90%** (the best analytic
  backbone there; the O25 form fitted on L23 itself reads 0.69%, which a
  PB24-fitted model is not expected to reach).

Reported, never gated: `rrs`, suns 80° and 87.75°, the B<sub>p</sub>-band
split, every breakdown. Is this the right bar, and is beating
"ZTT (PB24_nadir)" (4.91% in `Rrs`) by this margin enough for it to replace
ZTT as the backbone, or is that a separate decision (Q12)?

**JXP:** That proposed gate is fine.  We may choose to relax it

**Q11. L23: cross-check only, or part of the fit?** M8 kept L23 strictly
held out (Q44), and learned that PB24-calibrated terms can fail there.
For O25 the L23-fitted G's differ from PB24's (different sky, IOP models,
and R<sub>rs</sub> ↔ rrs handling). Recommendation: **cross-check only**,
scored at every rung; if the PB24-fitted model reads worse than 2.90% on
L23, the log says which term is responsible before anything ships.

**JXP:**  Keep it as a cross-check only.

**Q12. Where it lives, and what it becomes.** (a) Location: the O25 code is
in `robust/rt/baselines.py` because it has been a rival. An optimised model
that we ship and may build on deserves its own module, e.g.
`robust/rt/o25.py`, with `baselines` keeping the published and refit
tables. (b) Role: on a pass, should it become a backbone that `forward`
can select (and the emulator can be retrained against), or stay a
stand-alone forward model beside ZTT? Recommendation: (a) a new module,
with the name "O25 (PB24_nadir)" in every table; (b) decided after task 5
with the numbers, no default changed before that.

**JXP:**  Agreed, move the O25 code to a new module named `robust/rt/o25.py`.

**Q13. Licence.** The published LUTs are GPL-3.0 and are read at run time
only (M8 Q17 (a)). Coefficients we fit ourselves on the public PB24 data,
with our own code, are ours to commit; the *form* is from the paper.
Recommendation: commit our fitted constants with provenance and a citation;
keep the no-vendoring rule for anything read from the O25 checkout. Confirm
you are comfortable with that.

**JXP:** This is fine

**Q14. Elastic only?** PB24 here is Raman-free. M8 Q43: inelastic
corrections are applied separately in the satellite application.
Recommendation: the same here, stated in the model's docstring and the
report.

**JXP:** Agreed, stay elastic

**Q15. Shared nadir code.** Task 1 needs the nadir loader, the breakdowns
and the scoring that `design/py/fit_ztt_pb24_nadir.py` holds privately.
Options: (a) import them from that script (as M8's scripts imported from
`run_pb24_baseline.py`); (b) promote the loader and the scoring into the
package (`robust.rt.data.pb24` gains a nadir batch; a small
`robust.rt.validation` addition), with tests, and have both scripts use
them. Recommendation: **(b)**, as the first step of task 1, with the M8
script's `--check` required to stay byte-identical after the move.

**JXP:** Use (b)

**Q16. Who runs the tasks, and the milestone name.** You mentioned Opus 5.5
for the tasks. I have named this M9 and the record section §7d; the
outputs go to `design/o25_nadir/`. Recommendation: Opus 5.5 for tasks 1, 2,
4 and 5 (measured, gated work), Fable for task 3 (the design discussion)
and for the report in task 6. Change any of these names if you prefer.

**JXP:** That looks reasonable.

### Plan

*Questions from Claude (Fable 5.2), 2026-12-05, after reading the Q&A/Init
answers. Answer inline under each **JXP:** line. The Tasks are not yet
revised (now Plan prompt 3).*

**Q17. What do Q4 (a) and Q5 (a) leave of the ladder, and of Q6?** I read
the two answers together as: the shipped model is the published
four-coefficient form, wavelength-independent, with no phase-function input,
and the only changes from O25 are the objective (Q7) and G's that are smooth
in θs (Q3). Then rungs (b)–(d) and the sky input are never shipped, and the
optional B<sub>p</sub> input you agreed to in Q6 has nothing to attach to.
Options: (a) drop them entirely, so tasks 2 and 5 shrink to the θs
polynomial and the objectives; (b) keep them as **measured ceilings only**
in task 2 (each is one closed-form fit on data already in memory), so the
report states what the four-coefficient form gives up, and build no
B<sub>p</sub> input in M9. Recommendation: **(b)**. `phase_params` stays
accepted and ignored, as in `Rrs_o25` today.

**JXP:** Agreed, use (b)

**Q18. The Q10 gate cannot be met by the form chosen.** The gate asks for a
median below 1.16% and below 1.0% at θs = 0. The 1.16% is the per-node refit
of this same four-coefficient form, and a polynomial in θs is a constrained
version of that table, so on the training rows it can only equal it or be
worse. At θs = 0 the node refit reads 1.16% (probe), so 1.0% is also out of
reach without a term Q4 or Q5 excluded. You said the gate may be relaxed.
Recommendation: the smooth model must read **within 0.05 pp of the node
table** in the window median (≤ 1.21%) and at θs = 0 (≤ 1.21%), q90 ≤ 4%, no
non-physical value, and L23 below 2.90% as before. If Q20 changes the
objective, the two medians are restated against the node table fitted with
that objective.

**JXP:** Go with your Recommendation.

**Q19. How much moves to `robust/rt/o25.py`?** Your Q12 answer reads as all
of the O25 code, not only the new model. That is `Rrs_o25`, `rrs_o25`,
`o25_coefficients`, `O25_L23_REFIT`, `fit_o25`, `O25Table`, `fit_o25_table`
and the published-LUT reader; 18 other files in `robust` and `design`
mention O25 today, most through `baselines`.
Options: (a) move all of it and have `baselines` re-export the names, so
every existing import and pinned number is untouched; (b) move all of it and
update every importer; (c) leave the existing code in `baselines` and put
only the new model in `o25.py`. Recommendation: **(a)**, as the first step
of task 1, gated on the full suite and the M8 `--check`s staying
byte-identical.

**JXP:** Go with (b)

**Q20. Which criteria do you want fitted?** The Weighting scheme section
has the two objectives and what each costs. For "several different
criteria", I propose every fit below be run in task 1 on the node table and
reported with the same breakdowns (median, q90, rRMS, absolute RMSE; by
`Rrs` bin, bb/a bin, band and sun), and one be chosen in the design task
before anything ships:
- (a) w = 1/R<sup>p</sup> for p = 0, 1, 2, each with and without the 0.06
  cut;
- (b) a sensor-noise weight, w = 1/(σ<sub>0</sub>² + (c R)²). This needs a
  noise floor σ<sub>0</sub>(λ) and a fractional term c from you (PACE OCI);
- (c) relative weighting on a restricted water range (for example
  bb/a ≤ 0.59, the ZTT nadir domain, or an `Rrs` ceiling);
- (d) relative weighting with equal total weight per band, so the 451 bands
  cannot be dominated by one spectral region;
- (e) least absolute relative error, which targets the median directly. It
  needs iteratively reweighted least squares, a deterministic fixed number
  of rounds but not a single `lstsq`, so it bends the "no optimiser"
  agreement.

Recommendation: **(a), (c) and (d)** as closed-form fits; (e) once as a
ceiling on the median, not shipped; (b) only if you have a noise model you
trust. Which do you want, and are there criteria I have not listed?

**JXP:**  We are going to do (a), (b) and (d).  We will examine PACE data
to establish the model for (b)

**Q21. The θs polynomial: variable, degree and weighting across suns.**
Proposed: each G a polynomial in cos θs<sub>w</sub> (the refracted sun, as
ZTT uses), fitted jointly to the eight suns 0–70° with each sun weighted
equally; degree chosen by rule as the lowest for which every sun 0–70° is
within 0.05 pp of its node value (Q3's prediction says cubic, 16 numbers).
θs = 0 gets no special constraint; the per-sun table shows what it costs
there. 80° and 87.75° are scored as extrapolation, with a `DomainWarning`
above 70°. Recommendation: as proposed. If you would rather weight θs = 0
more heavily because it is the `l2gen` normalisation geometry, say so here.

**JXP:** Yes, do weight θs = 0 more heavily.

#### The PACE noise model (Plan prompt 2; Claude Fable 5.2, 2026-12-05)

*Built: `robust/pace/noise.py` and `robust/tests/test_pace_noise.py`. The
per-band table is `design/o25_nadir/pace_rrs_noise.csv` (136 rows), written
by `python -m robust.pace.noise --out ...`.*

**The sample.** `$PAB_DATA_DIR/v2/fit_chains` holds 31,993 files for
**15,971 distinct PACE–Argo match-ups** (each pixel was fitted two or three
times; the spectrum is the same, so one file per match-up is read). All are
V3.2 L2 OC_AOP pixels on one 136-band grid, 400–699 nm, with a gap between
588 and 613 nm. `varRrs` is the square of the product's own `Rrs_unc`. None
carries PAB's 2% substitute variance, none is non-finite, and none was
dropped.

**Typical error by wavelength** (median over the match-ups, with the
16–84% range):

| λ (nm) | median `Rrs` (sr⁻¹) | absolute σ (10⁻⁴ sr⁻¹) | relative σ/`Rrs` |
|---|---|---|---|
| 400 | 9.7 × 10⁻³ | 6.9 (6.0–8.7) | 7.1% (4.5–15%) |
| 413 | 8.9 × 10⁻³ | 5.7 (5.0–7.2) | 6.4% (4.1–14%) |
| 442 | 7.3 × 10⁻³ | 4.0 (3.5–5.0) | 5.5% (3.7–11%) |
| 490 | 5.6 × 10⁻³ | 2.3 (2.0–2.8) | 4.1% (3.3–6.6%) |
| 510 | 3.4 × 10⁻³ | 1.8 (1.6–2.2) | 5.2% (4.2–7.5%) |
| 555 | 1.7 × 10⁻³ | 1.1 (1.0–1.4) | 6.5% (5.1–9.2%) |
| 583 | 9.2 × 10⁻⁴ | 1.0 (0.9–1.3) | 11% (8–16%) |
| 620 | 3.5 × 10⁻⁴ | 1.0 (0.9–1.3) | 29% (20–48%) |
| 665 | 2.6 × 10⁻⁴ | 1.0 (0.8–1.3) | 39% (28–58%) |
| 681 | 2.6 × 10⁻⁴ | 1.0 (0.8–1.3) | 39% (27–55%) |
| 699 | 1.9 × 10⁻⁴ | 0.75 (0.59–0.99) | 40% (27–74%) |

- **The absolute error is a function of wavelength and little else.** It
  falls from 6.9 × 10⁻⁴ at 400 nm to 1.0 × 10⁻⁴ by 580 nm (roughly λ⁻⁵) and
  is flat at 1.0 × 10⁻⁴ from 580 to 690 nm. At a given band, 68% of the
  pixels lie between 15% below and 27% above the median.
- **It barely depends on `Rrs`.** The log–log slope of σ against `Rrs` is
  −0.04 at 400 nm, +0.07 at 550 nm and +0.26 at 681 nm. A two-term model
  σ² = σ<sub>0</sub>² + (c `Rrs`)², fitted per band, finds c ≤ 0.005 below
  530 nm and c rising from 0.01 to 0.17 above it, and predicts a pixel's σ no better
  than the median σ(λ) alone does (both within −21% / +17% for 68% of
  pixel-bands).
- **The relative error is 4–7% from 400 to 555 nm and 30–40% beyond
  620 nm**, because these are clear-water pixels with almost no red signal.
  The relative numbers describe this sample's water, not the sensor.
- **Limits.** These are the uncertainties the L2 product reports, not a
  validation against in-situ radiometry. The match-ups are open ocean:
  `Rrs` never exceeds 0.038 sr⁻¹ (99.9% of values are below 0.020), while
  PB24 reaches 0.19. Nothing is known below 400 nm or above 699 nm.

**What it means for the fit.** A PACE weight w = 1/σ(λ)² is the paper's
unweighted objective with a band factor: a point at 400 nm gets 1/45 of the
weight of a point at 650 nm, and within a band bright water still dominates
dark water by R². It is far from our relative weighting. For scale, the
node refit's model error (1.16% median) is below the reported PACE error at
every band.

**Q22. Which form should the PACE weight take?** Options:
- (a) w = 1/σ<sub>typ</sub>(λ)², the median absolute error per band, no
  `Rrs` dependence. This is what the data support.
- (b) the fitted two-term model per band. It is in the module, but it is no
  better than (a) on the match-ups and its c is only constrained for
  `Rrs` < 0.02.
- (c) w = 1/(σ<sub>typ</sub>(λ)² + (f·`Rrs`)²), with f a fractional floor
  that you choose. It behaves as (a) in clear water and as relative
  weighting in bright water, where the match-ups say nothing and (a) would
  let a few turbid points take over the fit.

Recommendation: run **(a) and (c) with f = 0.05** (the blue-green relative
error of the match-ups), and report both beside the Q20 (a) and (d) fits.

**JXP:** Yes, let us use (a) and (c)

**Q23. What weight do the bands outside 400–699 nm get?** PB24 covers
350–800 nm; the match-ups cover 400–699 nm with a gap at 588–613 nm.
Options: (a) hold the edge values (6.9 × 10⁻⁴ below 400 nm, 0.75 × 10⁻⁴
above 699 nm); (b) fit the PACE-weighted objective on 400–699 nm only and
score it on all 451 bands like every other fit; (c) you supply UV and NIR
uncertainties from PACE files directly. The gap is filled by linear
interpolation in every case. Recommendation: **(b)**, so no number is
invented; (c) later if the PACE-weighted fit turns out to be the one we
ship.

**JXP:** Go with (b)

**Q24. Is the product's own `Rrs_unc` the noise model you mean?** It is the
only uncertainty in these files, and it is for open-ocean pixels at the
match-up geometry. Recommendation: accept it as "the current estimated
noise model for PACE", stated as such wherever the weight is used.

**JXP:**  Yes, but to be clear those are the uncertainties in the PACE data
not variances.

**Q25. What does Q20 (d), "equal total weight per band", mean?** *(Claude
Opus 5.5, 2026-12-07, after task 1.)*

Read literally, (d) is P2 again. P2 weights each point (one realisation at
one band) by 1/R², so every point has the same say. Every band has the same
number of points, so every band already carries the same total weight.

In its place the Tasks define **BAND**, w = 1/⟨R²⟩<sub>λ</sub> (the training
mean of R² at the point's band). Within a band it is the paper's
absolute-error fit, so bright water dominates dark water. Across bands each
band's total is scaled to the same size, so the bright blue bands (62% of
the paper's weight at 400–600 nm) cannot swamp the dark red and NIR. It sits
between the paper's objective and ours, and it is the only "per band"
reading that gives a fit different from P2.

Options:
- (a) **BAND as defined**: absolute error within each band, every band
  normalised to the same total (spectral balance).
- (b) **Equal total weight per water class**: relative error, with each of
  PB24's 12 classes given the same total weight. It differs from P2 because
  the classes hold different numbers of realisations, and the node refit's
  error ranges from 0.93% to 5.87% across classes (balance across water
  types).
- (c) **Drop (d)**: run only P0–P2 (with and without the cut), PACE and
  PACE5.
- (d) **Something else**: say what is balanced, and whether the error within
  each group is absolute or relative.

Recommendation: **(a) and (b)**. Each is one closed-form fit (seconds), so
task 2 can report both and task 4 can choose from the numbers. If you have a
firm intent, pick the one that matches it.

**JXP:**  Use (c), ie. drop (d)

**Q26. Which objectives should task 3 measure under?** *(Claude Opus 5.5,
2026-12-07, after task 2.)* Task 3 runs under P2 "and under any other
objective JXP names after task 2". The held-out numbers (`Rrs`, median /
q90 %; `design/o25_nadir/baseline_metrics.md`):

| | P2 | P2c | PACE5 | P1 | P0c (paper) | PACE |
|---|---|---|---|---|---|---|
| window | 1.16 / 3.77 | **1.13 / 3.72** | 1.66 / 5.49 | 1.87 / 6.06 | 3.11 / 11.38 | 4.55 / 8.77 |
| θs = 0 | 1.16 | 1.16 | 1.31 | 1.52 | 2.37 | 5.98 |
| `Rrs` > 0.03 (bright 4.6%) | 3.12–4.33 | 3.48–4.83 | 2.52–3.08 | 2.38–2.91 | 2.22–2.77 | 2.63–3.74 |
| L23 held out | 1.45 | **1.41** | 2.44 | 2.77 | 4.87 | 4.29 |

- **PACE fails its prediction** (4.55%, predicted 2–3.5%). It has the
  lowest RMS in PACE noise units, which is what it minimises, but within a
  band it is an absolute fit, so PB24's brightest water (up to 0.19 sr⁻¹,
  five times the brightest PACE match-up) decides it.
- **P2c is P2 with its bright points removed.** It is 0.03 pp better
  overall and on L23, and 0.4–0.5 pp worse above `Rrs` = 0.03.
- **PACE5 is the bright-water compromise.** It is 0.5 pp worse in the
  median than P2 and about 1 pp better above 0.03 sr⁻¹.

Options: (a) P2 only; (b) P2 and P2c; (c) P2, P2c and PACE5; (d) another
set. Recommendation: **(c)**. Each extra objective only repeats task 3's
fits (seconds each), and PACE5 keeps one noise-model objective in the
running for task 4. Drop PACE and the P0/P1 family from here on.

**JXP:** (c)

### Design

*Questions from Claude (Fable 5.2), 2026-12-07, from tasks 2–3. No code and
no run: every number is from `design/o25_nadir/baseline_metrics.md`,
`ceilings_report.md` or the CSVs beside them. Held out, nadir, suns 0–70°,
all 451 bands, `Rrs`, unless stated. Answer inline under each **JXP:**
line.*

**The numbers the choices rest on** (the node tables; median % unless
stated):

| | P2 | P2c | PACE5 |
|---|---|---|---|
| window median / q90 | 1.16 / 3.77 | 1.13 / 3.72 | 1.66 / 5.49 |
| θs = 0 | 1.16 | 1.16 | 1.31 |
| `Rrs` < 0.003 sr⁻¹ (four bins, 55% of points) | 0.73–1.06 | 0.72–1.01 | 1.68–1.87 |
| `Rrs` 0.003–0.01 / 0.01–0.03 | 1.36 / 2.44 | 1.34 / 2.40 | 1.12 / 2.37 |
| `Rrs` 0.03–0.06 / > 0.06 (3.2% / 1.4% of points) | 3.12 / 4.33 | 3.48 / 4.83 | 2.52 / 3.08 |
| 550–600 / 650–700 / 750–800 nm | 0.65 / 1.04 / 1.24 | 0.63 / 1.00 / 1.18 | 1.32 / 1.92 / 2.25 |
| PACE noise units: median / share ≤ 1 σ | 0.111 / 80.8% | 0.108 / 81.2% | 0.164 / 83.2% |
| L23 rRMS: held out; 0° / 30° / 60° | 1.45; 0.86 / 1.12 / 2.07 | 1.41; 0.87 / 1.11 / 1.99 | 2.44; 0.82 / 1.37 / 3.90 |
| cubic in θs, largest \|Δ\| over 0–70° (pp), θs = 0 weighted 1× / 2× / 4× / 8× / exact | 0.037 / 0.040 / 0.041 / 0.042 / 0.043 | 0.037 / 0.039 / 0.041 / 0.042 / 0.043 | 0.045 / 0.048 / 0.050 / 0.051 / 0.053 |

**Q27. Which objective ships?**
- (a) **P2** (w = 1/R², every point). The objective we score with, and the
  one the gate is already written for (Q18). Best or within 0.03 pp of best
  in the window, at θs = 0 and below `Rrs` = 0.003. Its weak side is bright
  water: 3.12% and 4.33% in the two bins above 0.03 sr⁻¹.
- (b) **P2c** (P2 fitted on R ≤ 0.06 only). 0.03 pp better in the window
  median and 0.04 pp on L23; the same at θs = 0. It has never seen the
  brightest 1.5% of points and is 0.36 and 0.50 pp worse than P2 in the two
  bright bins. It adds a threshold that must be stated as a domain.
- (c) **PACE5** (PACE noise with a 5% floor, fitted on 400–699 nm). Better
  than P2 above `Rrs` = 0.003 sr⁻¹: by 0.24 pp at 0.003–0.01, 0.07 pp at
  0.01–0.03, and 0.60 and 1.25 pp in the two bright bins. Worse everywhere
  else: +0.50 pp in the window median, +1.72 pp in q90, +0.15 pp at θs = 0,
  nearly twice P2's error beyond 550 nm, and 2.44% against 1.45% on L23 (3.90% at
  60°, above the 2.90% bar at that sun).

Two facts bear on (c). The PACE match-ups never exceed 0.038 sr⁻¹ (99.9% of
values are below 0.020), so the bins where PACE5 gains most are water the
open-ocean product rarely shows. And in PACE noise units all three are far
inside the noise (median 0.11–0.16 σ), so PACE5's noise-based weight buys
no visible margin there (share within 1 σ 83.2% against 80.8%).

Recommendation: **(a) P2**. P2c's gain is 0.03 pp and is paid for in the
water it was not fitted on. PACE5 gives up 0.5 pp of median, the red, and
1 pp of L23 for bright water.

**JXP:**  Agreed, let's ship (a) P2

**Q28. The polynomial degree.** The rule (task 4): the lowest degree within
0.05 pp of the node table at every sun 0–70°. Largest |Δ| with equal sun
weights, P2 / P2c / PACE5:

| degree | numbers | P2 | P2c | PACE5 | P2 at 80° / 87.75° (extrapolated) |
|---|---|---|---|---|---|
| 2 | 12 | 0.287 | 0.316 | 0.243 | +2.17 / +0.88 |
| 3 | 16 | 0.037 | 0.037 | 0.045 | +0.96 / +1.62 |
| 4 | 20 | 0.034 | 0.036 | 0.055 | +0.78 / +1.75 |
| 5 | 24 | 0.017 | 0.020 | 0.031 | +0.64 / +2.90 |

- The rule gives **degree 3** under every objective. Degree 2 reads
  0.24–0.32 pp, about five times the rule or more.
- Degree 4 is no better than 3 at the worst sun (30°). Degree 5 halves the
  Δ, with eight more numbers and a worse 87.75°.
- One interaction, only if PACE5 ships: with θs = 0 weighted more heavily
  (Q29), PACE5's cubic reads 0.048 (2×), 0.050 (4×; 0.0498), 0.051 (8×) and
  0.053 (exact). So 8× and the exact constraint miss the rule by
  0.001–0.003 pp, degree 4 misses at every weight (0.055–0.061), and the
  rule would then ask for degree 5. Under P2 and P2c the cubic stays at or
  below 0.043 at every weight.

Options: (a) degree 3; (b) degree 5. Recommendation: **(a)**, the rule's
answer. If PACE5 is chosen in Q27, still (a), with θs = 0 weighted 4× so
that the rule holds as written.

**JXP:** (a)

**Q29. How heavily is θs = 0 weighted?** Q21 says more heavily. Task 3
measured four amounts. For the P2 cubic (P2c is the same within 0.002 pp):

| θs = 0 weight | Δ at θs = 0 (pp) | largest \|Δ\| 0–70° (pp, at 30°) | window median % | q90 % |
|---|---|---|---|---|
| node table | – | – | 1.163 | 3.77 |
| 1× | +0.019 | 0.037 | 1.169 | 3.77 |
| 2× | +0.012 | 0.040 | 1.167 | 3.78 |
| 4× | +0.007 | 0.041 | 1.166 | 3.78 |
| 8× | +0.004 | 0.042 | 1.166 | 3.78 |
| exact | 0.000 | 0.043 | 1.165 | 3.78 |

- Nothing here is large. The whole range of the choice is 0.019 pp at
  θs = 0 against 0.006 pp at 30°.
- "Exact" constrains each polynomial to equal the θs = 0 node G. The model
  at the `l2gen` normalisation geometry is then the per-node fit itself,
  the best this form can do there. The 16 coefficients carry 4 constraints.
- Exact leaves no weight to justify, and it gives task 5 a hard test: the
  four G's at θs = 0 equal the node fit to rounding.

Options: (a) 2×; (b) 4×; (c) 8×; (d) exact. Recommendation: **(d)**.

**JXP:** (d)

**Q30. The task-6 gate, restated.** For the recommendations above (P2,
cubic, θs = 0 exact), at nadir, suns 0–70°, realisation split held out, all
451 bands, in `Rrs`:
- window median **≤ 1.21%** (node table 1.163; task 3's cubic reads 1.165);
- θs = 0 median **≤ 1.21%** (node table 1.163). With the exact constraint
  the model equals the node table there, so this line tests the
  implementation and not the fit;
- q90 **≤ 4%** (node table 3.77; the cubic 3.78);
- no non-physical value;
- L23 rRMS **below 2.90%**. The task text, "held-out rRMS at 0°/30°/60°",
  can be read as the pooled number or as each sun. The P2 node table reads
  1.45% pooled and 0.86 / 1.12 / 2.07% per sun, so it passes either way.

If Q27 is answered otherwise, the same construction (node table + 0.05 pp)
gives: P2c ≤ 1.18% in the window and ≤ 1.21% at θs = 0, q90 ≤ 4%; PACE5
≤ 1.71% and ≤ 1.36%, q90 ≤ 5.8% (its node table reads 5.49; the same
headroom as 4% over 3.77). PACE5's node table reads 3.90% on L23 at 60°, so
it passes the pooled reading (2.44%) and fails the per-sun one before any
polynomial is fitted.

Options: (a) the numbers above, with L23 required below 2.90% pooled **and**
at each of the three suns; (b) the numbers above, L23 pooled only.
Recommendation: **(a)**.

**JXP:** (a)

**Q31. Does any ceiling reopen Q4 or Q5?** You chose (a) for both. What
task 3 measured against the P2 node table (1.16 / 3.77, 40 numbers):

| | numbers | median | Δ (pp) | q90 | θs = 0 | touches |
|---|---|---|---|---|---|---|
| + ω<sub>w</sub>³, ω<sub>p</sub>³ | 60 | 0.87 | −0.29 | 3.17 | 0.99 | Q5 (b) |
| + ω<sub>w</sub>ω<sub>p</sub> | 50 | 1.09 | −0.07 | 3.27 | 1.19 | Q5 (b) |
| + both | 70 | 0.82 | −0.35 | 2.86 | 1.01 | Q5 (b) |
| G's per B<sub>p</sub> bin | 240 | 1.04 | −0.12 | 3.52 | 1.06 | Q5 (d) |
| G's linear in H | 80 | 0.92 | −0.25 | 3.58 | 0.84 | Q4 |
| free G per (sun, band) | 18,040 | 0.86 | −0.30 | 3.29 | 0.75 | Q4 |

- **Q4 (wavelength).** A free G at every band buys 0.30 pp with 18,040
  numbers. The cubic terms buy the same with 20, and stay
  wavelength-independent. Under PACE5 the per-band G gains nothing (+0.03).
  "Linear in H" is not a sky input: PB24's H depends on (θs, λ) only, so it
  is a spectral factor tied to PB24's one sky. Nothing here argues for a
  λ-dependent G.
- **Q5 (d), B<sub>p</sub>.** The signal is real (the two lowest bins fall
  from 1.26 and 2.22% to 0.61 and 0.54%) but it sits in 1.4% of the points,
  the median moves 0.12 pp, and BING does not supply B<sub>p</sub> (Q6).
- **Q5 (b), the cubic terms.** This is the one ceiling worth a second
  look: a quarter of the median error (−0.29 pp; −0.27 under P2c, −0.30
  under PACE5) and 0.6 pp of q90 for two more G's per sun, with the same
  inputs and still one closed-form fit. Most of the gain is beyond 600 nm
  (0.92 → 0.61% at 600–650 nm).
- **What is not known about the cubic terms.** They were scored on PB24's
  realisation split only. There is no L23 score, no `Rrs`-bin breakdown and
  no θs-polynomial version. M8's lesson was that a term calibrated on PB24
  can fail on L23.

Options:
- (a) Both stay closed. The four-coefficient form ships as planned. The
  ceilings go into the report, and the cubic terms are named in task 7's
  hand-off as the first thing to try next.
- (b) Reopen Q5 for the cubic terms only. Before task 5, a short task 3b
  measures the six-coefficient form as a cubic in θs (24 numbers), on L23
  and by `Rrs` bin, and you then choose between the two forms with those
  numbers.
- (c) Reopen Q4.

Recommendation: **(a)**. The model at 1.16% already sits at 0.11 σ of the
PACE uncertainty in the median, so 0.29 pp changes nothing a retrieval will
see; and "the published form with two changes" is a clearer thing to ship
and cite. If the aim were the best nadir model whatever its form, (b) is
the option to take, and it costs one short task. (c) is not supported by
the numbers.

**JXP:** Agreed, let's ship (a)

**Q32. The water model the shipped model is documented with.** The model
takes bb<sub>w</sub> as an input and is fitted with the files' own (Q9).
Evaluated with `conventions.bb_w` instead (P2): +0.01 pp with
`mode="extrapolate"`, and +0.09 pp in the median and +0.70 pp in q90 (3.77
→ 4.47, above the 4% gate figure) with the default `mode="clamp"`. The
clamp holds the table's last value past 750 nm, where it is up to 31% high
by 800 nm. Options:
- (a) Change no default. The model's docstring states both costs and says
  to use `mode="extrapolate"` whenever bands beyond 750 nm are evaluated.
  The gate is scored with the files' bb<sub>w</sub>, as the node tables
  were.
- (b) Change the default of `conventions.bb_w` to `"extrapolate"`. Every
  existing caller beyond 750 nm moves, which is a re-baseline under the
  `forward` freeze.

Recommendation: **(a)**.

**JXP:** (a)

*Not asked, taken as decided.*
- *Above 70° the polynomial is evaluated as fitted (extrapolated), with a
  `DomainWarning` (Q21, task 5). The P2 cubic reads +0.96 pp at 80° and
  +1.62 pp at 87.75° against the node table's 2.88% and 3.21%. Reported in
  task 6, never gated.*
- *The one probe cell that missed in task 2 (P2c's absolute RMSE, 1.1045 ×
  10⁻³, printed 1.11 in the Weighting scheme table and 1.10 by the script)
  stays recorded as a miss. The table above it in this doc is not edited.*

**Q33. Q12 (b): does "O25 (PB24_nadir)" become a backbone `forward` can
select?** *(Claude Opus 5.5, 2026-12-07, after task 6; the gate passed.)*
Held out on PB24 (nadir, suns 0–70°, all 451 bands;
`design/o25_nadir/acceptance_metrics.md`) against the current backbone:

| | O25 (PB24_nadir) | ZTT (PB24_nadir), `forward`'s backbone |
|---|---|---|
| `Rrs` median / q90 | **1.16 / 3.78** | 4.91 / 23.06 |
| `rrs` median / q90 | **1.71 / 4.01** | 4.36 / 21.23 |
| θs = 0 (`Rrs`) | 1.16 | 4.42 |
| 80° / 87.75° (`Rrs`, extrapolated) | 3.80 / 4.89 | 5.81 / 11.18 |
| bb/a > 0.59 (4.6% of points) | 3.40 / 4.48 | 79.6 / 1622 (outside its domain) |
| L23 held out (`Rrs` rRMS) | **1.44** (0.86 / 1.12 / 2.06) | 2.90 (L23 variant, `rrs`) |
| numbers | 16 + the transfer | the 8a terms + TT's Ψ, f_L, floor |
| geometry | nadir only (θv warns) | every geometry (the nadir variant warns off-nadir) |
| inputs | a, bb_w, bb_p, θs | also B_p / the FF pair, H, λ |

- **What the numbers say.** At nadir it is better than ZTT everywhere
  measured: 3–4× in the median, 5× in q90, on L23, and in the bright water
  outside ZTT's domain. It needs no phase-function input, which BING does
  not supply (Q6).
- **What it cannot do.** It has no view-angle or azimuth dependence, and
  no phase-function, sky or wavelength input. ZTT remains the only
  backbone for off-nadir geometry and for studies of those inputs.
- **`forward` today** has three modes (`"ztt"`, `"emulator"`,
  `"hybrid"`), all on `rrs_ZTT`; the shipped emulator was trained against
  ZTT's `"tt2017"` variant. Its signature and `MODES` are frozen
  (record §8.0). Adding a value to `MODES` is permitted, but only as a
  deliberate edit of the pin; changing what an existing mode does is
  forbidden.

Options:
- (a) **Stand-alone.** Callers use `robust.rt.o25.Rrs_o25_nadir` /
  `rrs_o25_nadir` directly; `forward` does not change.
- (b) **Selectable, opt-in.** A new analytic mode, e.g.
  `forward(..., mode="o25_nadir")` (and `rrs_forward`), returning
  `Rrs_o25_nadir` / `rrs_o25_nadir`. No emulator. Every existing mode,
  default and pinned number unchanged. One edit of the frozen `MODES`
  pin.
- (c) **(b), and the hybrid's backbone next.** As (b) now. Task 7's
  hand-off makes the emulator retrain against O25 (PB24_nadir) the next
  milestone's first item. Only after that retrain is measured is the
  default reconsidered.

Recommendation: **(c)**. Build (b) as a short step before task 7 closes
M9; it needs no new fit. Keep ZTT as the default until a retrained hybrid
is measured: a backbone change moves every number `forward` gives.

**JXP:** Go with (c).  

## Logs

### 2026-12-05 — Plan prompt 1: Q&A/Init read, the weighting summary, Q17–Q21 (Claude Fable 5.2)

- **No package code, nothing committed changed but this doc.** One scratch
  run (below). No pinned number moved.
- Read: this doc and JXP's answers Q1–Q16; `rt_fit_pb24.md` (the task 5 and
  task 6 logs, design (iv) and Q26); `robust/rt/baselines.py` (the O25
  half, `fit_o25` and `fit_o25_table` in full); `design/py/
  fit_ztt_pb24_nadir.py` (the loader, the splits, `stat`);
  `design/ztt_pb24/nadir_metrics.md`, `baseline_report.md` (the O25 rows),
  `o25_published_score.md`; Pitarch et al. 2025 §2.2 and §2.2.1; BING's
  `bing/models/bbnw.py`. Not reread: `pitarch2025a.pdf`, the two reports,
  record §7c.
- **Written.**
  - **Weighting scheme** (Q7): the two objectives with equations, every
    difference between the two fits, where the weight sits, and what each
    buys by `Rrs` bin, bb/a and band.
  - A reply under **Q6**: BING's bb<sub>p</sub> does not provide
    B<sub>p</sub> (b<sub>p</sub> is missing).
  - **Q&A/Plan, Q17–Q21**, each with a recommendation.
- **The scratch probe** (in memory, 18 s, one process; a session scratch
  file, not in the repo): the O25 form fitted per sun node at nadir on the
  4,000 training realisations under seven objectives, scored held out.
  - It reproduces the committed numbers: relative 1.16 / 3.77 / 2.39%, the
    paper's objective 3.11 / 11.4 / 6.40% (median / q90 / rRMS).
  - New, not committed: the bands and the cut do not explain the gap, the
    weight does; under the paper's objective 3.0% of the points carry half
    of the weight; ours wins below `Rrs` = 0.01 (81% of the points) and the
    paper's wins above it.
- **Found while reading.** The Q10 gate (median below 1.16%, below 1.0% at
  θs = 0) cannot be met by the form Q4 (a) and Q5 (a) select: 1.16% is that
  form's own per-node optimum, and it reads 1.16% at θs = 0 too. Raised as
  Q18.
- **Assumed, say if wrong.** Q2's "fit in `Rrs`" keeps the rest of my
  recommendation: `rrs` reported through the transfer, and one direct fit to
  PB24's `rrs` measured for the comparison with ZTT.
- **Not done.** The Tasks are not revised; that is Plan prompt 2 and waits
  for Q17–Q21. No §7d subsection was added to the record for this
  no-code step.
- **Open:** Q17–Q21.
- No git command that changes state was run.

### 2026-11-26 — The doc created (Claude Fable 5.2; `rt_fit_pb24.md` task 10)

- **No code, no runs.** Read: `rt_fit_pb24.md` (task 10; tasks 5, 6, 9–9c
  and their logs; design (iv) and Q26; Q34, Q43–Q45),
  `robust/rt/baselines.py` (the O25 half), `design/ztt_pb24/
  baseline_report.md` and `baseline_breakdowns.csv` (the O25 rows, the
  θv<sub>air</sub> = 0 rows in particular), `nadir_metrics.md`.
- **Written:** this doc: the context, "What we already know" (the form,
  the code, the nadir numbers, where the error sits, what M8 carries
  forward), the working agreements, a Plan prompt, six draft tasks, and
  Q&A/Init with **Q1–Q16**, each with a recommendation.
- **The headline that motivates it:** at nadir, held out, the O25 form
  refit per node reads 1.16% median in `Rrs` (3.09% as published, 3.11%
  with the paper's objective), against 4.91% for ZTT (PB24_nadir) and
  6.52% (in `rrs`) for Gordon.
- **Not verified here:** nadir-only breakdowns of the O25 refit (by band,
  B<sub>p</sub>, bb/a) do not exist; the ones quoted are for the whole
  0–70° window and are labelled so. They are task 1. The baseline's nadir
  rows count each of the 13 identical azimuth nodes, which does not change
  a median.
- **Open:** Q1–Q16.

### 2026-12-05 — Plan prompt 2: the PACE noise module, Q22–Q24 (Claude Fable 5.2)

- **No pinned number moved; nothing under `robust/rt` touched.**
- Read: JXP's answers to Q17–Q21; the PAB chain files' layout
  (`wave`, `Rrs`, `varRrs`, the chain, `Chl`); `pab/fit/run.py`
  (`prepare_spectrum`: `varRrs` = `Rrs_unc`², a 2% substitute when the
  uncertainty is missing, a 10⁻¹² floor).
- **Built.**
  - `robust/pace/noise.py` (NumPy only, no PAB import):
    `fit_chains_dir`, `matchup_files` (one file per match-up),
    `is_fallback_variance`, `MatchupSpectra`, `load_matchup_spectra`
    (threaded read of three arrays per file; the chain is not read),
    `fit_two_term` (closed form through binned medians, both terms
    non-negative), `NoiseSummary` (`sigma_typical`, `sigma_model`,
    `to_csv`), `summarize_noise`, and a CLI.
  - `robust/tests/test_pace_noise.py`: 8 tests on synthetic chain files, so
    they run without `$PAB_DATA_DIR`.
  - `design/o25_nadir/pace_rrs_noise.csv` (136 bands × 13 columns).
- **Measured** (15,971 match-ups, none dropped): absolute σ 6.9 × 10⁻⁴ sr⁻¹
  at 400 nm falling to 1.0 × 10⁻⁴ by 580 nm, flat to 690 nm; relative σ
  4–7% at 400–555 nm and 30–40% beyond 620 nm; σ nearly independent of
  `Rrs`. The table and the limits are in Q&A/Plan.
- **A choice made on the way.** The first `fit_two_term` was a plain
  least-squares line of `varRrs` against `Rrs`², and it over-predicted the
  typical pixel's σ by 19% (the variance distribution is long-tailed). It
  now fits the medians of 20 equal-count `Rrs` bins and is unbiased in the
  median (ratio 1.005).
- **Gates run.** `pytest robust/tests/test_pace_noise.py`: 8 passed.
  `ruff check` and `ruff format --check` on `robust/pace` and the test:
  clean. The CLI run twice gives the same CSV (same MD5). The full suite
  was **not** rerun; nothing it covers changed.
- **Wall time.** 9 s to read the match-ups with a warm page cache and 8
  threads; the first, cold, single-thread read took 260 s.
- **Not done.** The Tasks are not revised (now Plan prompt 3). No §7d
  subsection was added to the record.
- **Open:** Q22–Q24.
- No git command that changes state was run.

### 2026-12-05 — Plan prompt 3: the Tasks revised (Claude Fable 5.2)

- **No code, no runs.** Only this doc changed.
- Read: JXP's answers to Q22–Q24, and Q1–Q21 again.
- **Written:** the Tasks section, replacing the draft of 2026-11-26. Seven
  tasks instead of six.
- **What changed from the draft, and why.**
  - A new task 1, a pure refactor: all O25 code to `robust/rt/o25.py` with
    every importer updated and no re-export (Q19 (b)), and the nadir loader
    and scoring promoted into the package (Q15 (b)).
  - Task 2 (was 1) fits the node table under nine named objectives instead
    of two: P0/P1/P2 with and without the 0.06 cut (Q20 (a)), PACE and
    PACE5 on 400–699 nm (Q20 (b), Q22 (a) and (c), Q23 (b)), and BAND
    (Q20 (d)). It adds the `Rrs`-bin breakdown, the absolute RMSE and the
    error in PACE noise units.
  - Task 3 (was 2) keeps the ceilings as measurements only (Q17 (b)) and
    gains the θs polynomial study, with five degrees and five treatments of
    the θs = 0 node (Q21).
  - Task 4 (was 3) no longer chooses among forms. It chooses the
    objective, the degree and the θs = 0 weight, and restates the gate.
  - The ladder task is gone (Q5 (a)). Task 6 is the gate alone, as relaxed
    by Q18.
  - Opus 5.5 for tasks 1, 2, 3, 5, 6; Fable for 4 and 7 (Q16, mapped to the
    new numbers).
- **Three readings of mine to check at review.**
  - **Q20 (d).** "Relative weighting with equal total weight per band", as
    I worded it, is identical to P2, because every band has the same number
    of points. I defined BAND as w = 1/⟨R²⟩<sub>λ</sub> instead, which is
    the per-band-balanced fit that differs from the others. Flagged at the
    top of the Tasks.
  - **Q21.** "Weight θs = 0 more heavily" gives no amount. Task 3 measures
    2×, 4×, 8× and an exact constraint, and task 4 puts the choice to JXP.
  - **Q24.** I read "uncertainties, not variances" as: the PACE product's
    `Rrs_unc` is a standard deviation. The module already treats it so
    (σ = √`varRrs`; PAB stores `Rrs_unc`²). If the comment meant that
    `varRrs` in the files is itself σ, the table of Plan prompt 2 is wrong
    and must be redone; the 4–7% blue relative error argues against that.
- **Predictions written into task 2 and task 3** before any run.
- **Open:** the BAND definition; otherwise the Tasks are ready for task 1.
- No git command that changes state was run.

### 2026-12-07 — Task 1: the O25 module, and the nadir code in the package (Claude Opus 5.5)

- **A refactor. No pinned number moved; nothing re-baselined.** Record
  §7d.1 written (and §7d opened); module index (§9) updated.
- **O25 → `robust/rt/o25.py`** (Q12, Q19 (b)): every O25 name, verbatim;
  `baselines` keeps Gordon only, no re-export. Importers updated in five
  test files, `conftest.py`, seven `design/py` scripts, `rt/__init__.py`,
  `docs/api.rst` and `docs/model/{baselines,overview}.md`. 30 O25 tests
  moved from `test_baselines.py` to a new `test_o25.py` (19 + 30 = the 49
  that were there).
- **The nadir code → the package** (Q15 (b)):
  `robust.rt.data.pb24.{NadirBatch, load_nadir, nadir_azimuth_spread,
  split_realisations}`; `robust.rt.validation.{error_stats, bin_labels,
  bin_index, nadir_summary, l23_zenith_scores, NADIR_*_EDGES}`;
  `robust.rt.conventions.{fit_nadir_transfers, apply_nadir_transfer,
  nadir_transfers}`. `fit_ztt_pb24_nadir.py` imports them back; its
  `Nadir` subclasses `NadirBatch` with ZTT's pieces.
- **Choices to check at review.**
  - The nadir transfer helpers went to `conventions` (beside the Fresnel
    fit they wrap), not `validation` as the task text suggests.
  - `NadirBatch` holds dataset quantities only. ZTT's Equation (12) pieces,
    ψ, KLu/a and Gordon stay in the M8 script, so the O25 work does not
    carry them.
  - `nadir_summary`'s bb/a domain is now optional. The M8 script passes
    ZTT's 0.5946 limit; O25 need not.
  - Two strings that `reproduce_o25.py` writes into its committed
    `o25_reproduction.md` still name `baselines.o25_published_table`. They
    were left so its `--check` stays byte-identical. Updating them means
    regenerating that report.
- **Tests:** a new `test_pb24_nadir.py` (14 functions, 15 cases, all on the
  cache miniature or synthetic data). It covers the loader against the raw
  tables and against `load_batch` at θv = 0, `take`, the container order,
  the splits, the scoring against hand-computed answers, and the nadir
  transfer (a refit recovers known constants; it equals the shipped
  `FresnelTransfer` at nadir to 1e-12).
- **Gate: passed.**
  - Clean tree (a `git archive` snapshot), before any change:
    `fit_ztt_pb24_nadir.py --check` identical, `reproduce_o25.py --check`
    byte-identical, suite 931 passed / 5 skipped.
  - After the change: both `--check`s are again identical (nadir 95 s,
    O25 7.6 min). Suite with the data: 946 passed / 5 skipped. Suite
    without `$OS_COLOR` or `$PAB_DATA_DIR` and with `$O25_DIR` pointing
    nowhere: 862 passed / 89 skipped / 0 failed.
  - `ruff check` and `ruff format --check` are clean on `robust` and
    `design`.
  - `grep` finds no O25 identifier in `baselines.py`.
- **Next:** task 2 (the nadir baseline under the nine objectives), after
  JXP's review. The meaning of Q20 (d) is open as Q25 (added
  2026-12-07 in Q&A/Plan, after the task).
- No git command that changes state was run.

### 2026-12-07 — Task 2: the nadir baseline under every objective (Claude Opus 5.5)

- **Read first:** JXP's answer to Q25: (c), drop (d). Eight objectives
  were run (P0, P1, P2, P0c, P1c, P2c, PACE, PACE5); BAND was not.
- **No pinned number moved.** The package only gained code: no existing
  function changed and nothing was re-baselined. Record §7d.2 written; the
  module index updated.
- **Built.**
  - `design/py/run_o25_nadir.py` (`--check`; 71 s, one process), writing
    `design/o25_nadir/baseline_{node_tables.json, metrics.json,
    metrics.md, per_band.csv, breakdowns.csv, fig_objectives.png,
    fig_rrs_bins.png, fig_per_band.png}`.
  - Package: `robust.rt.o25` (`O25_OBJECTIVES`, `o25_albedos`,
    `o25_objective_weights`, `fit_o25_weighted`, `Rrs_o25_nodes`),
    `robust.pace.noise` (`PACE_NOISE_CSV`, `read_sigma_typical`,
    `sigma_typical_at`, NaN outside 400–699 nm) and
    `robust.rt.conventions.invert_nadir_transfer`.
  - Tests: `robust/tests/test_o25_nadir.py`.
- **Results** (held out, nadir, suns 0–70°, all 451 bands, `Rrs`, median /
  q90 %):

  | P0 | P1 | P2 | P0c | P1c | P2c | PACE | PACE5 |
  |---|---|---|---|---|---|---|---|
  | 2.89 / 6.95 | 1.87 / 6.06 | 1.16 / 3.77 | 3.11 / 11.38 | 2.08 / 6.63 | **1.13 / 3.72** | 4.55 / 8.77 | 1.66 / 5.49 |

  - References: published 3.09 / 11.68 (in sample), ZTT 4.91 / 23.06,
    Gordon 6.53 / 17.39. In `rrs`, ZTT reads 4.36% and Gordon 6.52%, as
    in M8.
  - P2 in `rrs`: 1.68% through the transfer, 1.37% fitted to `rrs`
    directly.
  - B_p-band split: P2 0.96%, P2c 0.91%.
  - L23 (held out, `Rrs`): P2 1.45%, P2c 1.41%, PACE5 2.44%, published
    5.22%; every P2-family table is below the 2.90% bar.
  - No node table produces a non-physical value.
  - In PACE noise units every P2-family table reads a median of 0.11 σ,
    with 81% of points within 1 σ.
- **Predictions, stated plainly.**
  - P2 and P0c reproduce: **as predicted**.
  - PACE reads 4.55%: **outside the predicted 2–3.5%**, and worse than
    P0c in both the red and the blue (**not as predicted**).
  - PACE5 reads 1.66%, between P2 and P1: **as predicted**.
  - The PACE fit is right: it has the lowest RMS in noise units (7.28,
    against 8.23 for P2), which is what it minimises. The objective is
    wrong for PB24. Within a band it is absolute, and PB24 reaches
    0.19 sr⁻¹.
- **Gate: committed numbers pass; probe one digit short.**
  - Committed numbers: P2 and P0c reproduce to every digit; the published
    table to its printed digits (q90 off by 3 × 10⁻⁴ pp).
  - Probe table: every cell but one reproduces. P2c's absolute RMSE is
    1.1045 × 10⁻³ and prints 1.10, against the doc's 1.11. That cell is
    recorded in `probe_misses`, not adjusted, so the strict gate reads
    FAIL on it alone.
  - The probe's `Rrs`-bin *shares* turned out to be of the training window
    rows (its medians are held out). They reproduce exactly there, and the
    script now compares against those.
  - `--check` identical, figures included.
  - Suite: 964 passed / 5 skipped with the data; 880 passed / 89 skipped
    without `$OS_COLOR`, `$PAB_DATA_DIR` or the O25 checkout.
  - The M8 `--check`s (`fit_ztt_pb24_nadir`, `reproduce_o25`) are still
    identical. ruff check and format are clean.
- **Notes.**
  - ZTT's rRMS (17,529%) and absolute RMSE are set by a few values far
    outside its bb/a domain. The report says so; its median and q90 are
    M8's.
  - `node` was not available, so the dataviz palette validator was not
    run. The figures use the house Okabe–Ito palette with a distinct line
    style per series.
- **Open: Q26** (which objectives task 3 measures under). Recommendation:
  P2, P2c and PACE5.
- No git command that changes state was run.

### 2026-12-07 — Task 3: ceilings and the θs polynomial, measured (Claude Opus 5.5)

- **Read first:** JXP's answer to Q26: (c), objectives P2, P2c and PACE5.
- **No pinned number moved; no package code changed.** Record §7d.3
  written; the module index updated.
- **Built.**
  - `design/py/ceilings_o25_nadir.py` (`--check`; 89 s, one process),
    writing `design/o25_nadir/ceilings_{scores,residuals,bbw}.csv`,
    `poly_{scores,coefficients,node_tables}.csv`, `ceilings_report.md` and
    `poly_fig_delta.png`.
  - Three tests in `test_o25_nadir.py`: the joint fit from per-sun QR
    factors equals the stacked fit to every point; a cubic is recovered
    exactly and the exact θs = 0 constraint holds; the script runs end to
    end on the miniature with `--check`.
- **Prediction (Q3), stated plainly.** The equal-weight cubic is within
  0.05 pp of the node table at every sun 0–70°: **as predicted** for all
  three objectives (largest |Δ| 0.037 / 0.037 / 0.045 pp for P2 / P2c /
  PACE5). Degree 2 misses by 0.24–0.32 pp. The worst sun for degrees 3–4
  is 30°.
- **What the four-coefficient form gives up** (P2, node table 1.16%):
  - cubic terms −0.29 pp; cross term −0.07; both −0.35 (0.82%, q90 3.77 →
    2.86);
  - a free G per (sun, band) −0.30 (18,040 numbers);
  - G's linear in H −0.25;
  - per-B_p tables −0.12.
  - P2c is the same to within 0.04 pp. Under PACE5 the cubic gains
    −0.30 pp and the per-band G nothing.
- **Found: PB24's H is a function of (θs, λ) alone.** Its spread across
  realisations is exactly 0. So "G's linear in H" is a smooth spectral
  factor, not a sky input, and the H residual cannot be separated from
  band and sun. The adjusted H row of my first version was identically
  zero for that reason and was removed. The report says why.
- **B_p at fixed albedos.** The node table's signed residual falls
  monotonically with B_p (+1.5% in the lowest bin, −0.35% at 0.02–0.03).
  80% of points sit in the 0.01–0.02 bin, where it is zero. This is a real
  phase-function signal, but in a small share of the water.
- **The water model (Q9).** `conventions.bb_w` costs +0.01 pp with
  `mode="extrapolate"` and +0.09 pp (q90 +0.7) with the default
  `"clamp"`, because its table stops at 750 nm. The median ratio to the
  files' bb_w is 1.0035.
- **θs = 0 weighting.** 2×, 4×, 8× and exact all take the θs = 0 Δ from
  +0.02 to 0 pp (P2 cubic). The worst window Δ rises only to 0.043 pp, and
  the window median stays at 1.165–1.169%. Every polynomial extrapolates
  poorly: the P2 cubic reads +0.96 pp at 80° and +1.62 pp at 87.75°.
- **Gate: passed.**
  - Every number is in a committed CSV, and `--check` is identical, figure
    included.
  - `run_o25_nadir.py --check` is still identical.
  - Suite: 967 passed / 5 skipped with the data; 883 passed / 89 skipped
    without it or the O25 checkout. ruff is clean.
- **Next:** task 4 (Fable), the design discussion. Points worth raising
  there: the polynomial degree (the cubic meets the rule); the θs = 0
  weight (little cost); the `mode="extrapolate"` water model; and whether
  the −0.29 pp from cubic terms reopens Q5.
- No git command that changes state was run.


### 2026-12-07 — Task 4: the design discussion (Claude Fable 5.2)

- **No code, no run, no new number.** Only this doc and record §7d changed.
  No pinned number moved.
- Read: this doc in full (the Tasks, the Weighting scheme, Q1–Q26, the logs
  of tasks 1–3); `design/o25_nadir/baseline_metrics.md` and
  `ceilings_report.md`; `poly_scores.csv` and `ceilings_scores.csv` for
  digits the reports do not print; record §7d.1–§7d.3; the signature of
  `conventions.bb_w`. Not reread: the papers, `rt_fit_pb24.md`.
- **Written:** Q&A/Design, **Q27–Q32**, with a table of the numbers the
  choices rest on; record §7d.4.
- **The questions and my recommendations.**
  - Q27, the objective: **P2**. P2c gains 0.03 pp and loses 0.36–0.50 pp
    above `Rrs` = 0.03; PACE5 gives up 0.50 pp of median and 1 pp of L23
    for bright water.
  - Q28, the degree: **cubic** (16 numbers), the rule's answer under every
    objective.
  - Q29, the θs = 0 weight: **the exact constraint**. It costs 0.006 pp at
    30° and makes the model equal the node fit at θs = 0.
  - Q30, the gate for P2: window and θs = 0 medians ≤ 1.21%, q90 ≤ 4%, no
    non-physical value, **L23 below 2.90% pooled and at each sun**. Figures
    for P2c and PACE5 are given in case Q27 goes otherwise.
  - Q31, reopening Q4 or Q5: **no**. The cubic terms (−0.29 pp for 20
    numbers) are the only ceiling worth a second look, and they go to the
    task 7 hand-off. Option (b) is a short task 3b if JXP wants them now.
  - Q32, the water model: **no default changed**; the docstring states the
    cost of `conventions.bb_w` and says to use `mode="extrapolate"` beyond
    750 nm.
- **Found while reading.**
  - If PACE5 ships with θs = 0 weighted 8× or exactly, its cubic misses
    the 0.05 pp rule (0.051, 0.053), degree 4 misses at every weight, and
    the rule asks for degree 5. P2 and P2c have no such interaction.
  - The gate's L23 line can be read as pooled or per sun. It matters only
    for PACE5, whose node table reads 3.90% at 60°. Put to JXP in Q30.
  - The ceilings of task 3 were scored on PB24 only. None has an L23 score
    or an `Rrs`-bin breakdown, so the cubic terms' −0.29 pp is not yet
    evidence that they transfer.
  - Two summary phrases in Q26 are looser than the table: P2c is 0.36 and
    0.50 pp worse than P2 above 0.03 sr⁻¹ ("0.4–0.5"), and PACE5 is 0.60
    and 1.25 pp better there ("about 1 pp"). Q27 quotes the bin values.
- **Not asked.** How the model behaves above 70° (extrapolated with a
  `DomainWarning`: Q21 and task 5 already say so). The P2c probe cell of
  task 2 (a recorded miss; nothing to decide).
- **Open:** Q27–Q32. Task 5 waits for them.
- No git command that changes state was run.

### 2026-12-07 — Task 5: "O25 (PB24_nadir)" fitted and shipped (Claude Opus 5.5)

- **Read first:** JXP's answers to Q27–Q32. Every recommendation was
  taken: P2 ships; a cubic in cos θs_w; θs = 0 exact; the task-6 gate with
  L23 below 2.90% pooled **and** at each of 0°/30°/60°; the
  four-coefficient form (Q4 and Q5 stay closed; the cubic terms go to task
  7's hand-off); no water-model default changed.
- **No pinned number moved.** The package only gained names; nothing
  existing changed. Record §7d.5 written; the module index and `api.rst`
  updated.
- **Built.**
  - `design/py/fit_o25_nadir.py` (`--check`; 5 s, one process), writing
    `design/o25_nadir/pb24_nadir_{coefficients.json, probes.json, fit.md}`.
    It is task 3's fit at the chosen settings (P2, 1,804,000 training
    points per window sun, all 451 bands, the files' bb_w).
  - `robust/rt/o25.py`: `O25_PB24_NADIR_LEGENDRE` (16 numbers),
    `O25_PB24_NADIR_MU_RANGE`, `_THETA_S_MAX` (70°), `_THETA_V_TOL`
    (0.5°), the leak guard (`_N_TRAINING`, `_TRAINING_DIGEST`),
    `_PROVENANCE`; `o25_pb24_nadir_coefficients`, `Rrs_o25_nadir`,
    `rrs_o25_nadir`.
    - Smooth in θs: µ = sqrt(1 − sin²θs/n²) and a Legendre recurrence in
      jnp.
    - `phase_params` and `wave` are accepted and ignored.
    - `rrs` uses the shipped downwelling Fresnel transfer by default (the
      one task 2's `rrs` scores use).
    - A concrete θv > 0.5° or θs > 70° raises a `DomainWarning`.
    - The docstring states: elastic only, our coefficients for the
      published form, and the bb_w cost of each `conventions.bb_w` mode.
    - Not wired into `forward`: Q12 (b) waits for task 6.
  - Tests: `robust/tests/test_o25_pb24_nadir.py` (25 cases).
- **Predictions, stated plainly.**
  - The coefficients equal task 3's (P2, 3, exact) row to its printed
    digits: **as predicted** (1.9e-13 relative).
  - The θs = 0 G's equal the node fit: **as predicted** (2.8e-17).
- **Gate: passed.**
  - The 30 probes (three per node sun, 80° and 87.75° included)
    re-evaluate through the package without the data to 1e-12 in G,
    `Rrs` and `rrs`. Measured: 6e-16.
  - The constants equal the committed JSON exactly. The digest is the
    realisation split's training side and nothing else.
  - float64 `jax.grad` in a, bb_w, bb_p and θs agrees with central
    differences (rtol 1e-6) at the ten node suns and at 5°, 35° and 65°.
    θs = 0 is a stationary point, and the slopes do not jump at the nodes.
  - Nothing existing moved a bit:
    - `fit_o25_nadir`, `run_o25_nadir`, `ceilings_o25_nadir` and
      `fit_ztt_pb24_nadir` `--check` identical;
    - `reproduce_o25 --check` byte-identical;
    - suite 992 passed / 5 skipped with the data, 908 passed / 89 skipped without
      `$OS_COLOR`, `$PAB_DATA_DIR` or the O25 checkout;
    - ruff check and format clean.
- **Two test tolerances were set by measurement, not by the model.**
  - The no-kink test compares one-sided slopes ±1e-7° apart (atol 1e-10).
    At ±1e-4° the curvature alone exceeded rtol 1e-5.
  - My first transfer test broadcast the suns wrongly; the model was
    right.
- **Next:** task 6 (Opus), the acceptance gate: the shipped model scored as
  task 2 scored the node tables.
- No git command that changes state was run.

### 2026-12-07 — Task 6: the acceptance gate, passed (Claude Opus 5.5)

- **Read first:** no new answers since task 5.
- **No pinned number moved; no package code changed.** Task 2's committed
  files are untouched: the new script imports `run_o25_nadir.py`'s
  scoring, breakdown and L23 functions instead of editing that script.
  Record §7d.6 written; the module index updated.
- **Built.**
  - `design/py/accept_o25_nadir.py` (`--check`; 25 s, one process),
    writing `design/o25_nadir/acceptance_{metrics.json, metrics.md,
    breakdowns.csv, per_band.csv, fig_per_sun.png}`.
  - The shipped model is evaluated **through the package**
    (`Rrs_o25_nadir`, `rrs_o25_nadir`) in float64.
  - Beside it: the P2 node table (refit, reproducing task 2's committed
    window and per-sun scores exactly), O25 as published, ZTT
    (PB24_nadir).
  - Three tests in `test_o25_pb24_nadir.py`: the script end to end on the
    miniature with `--check`; the float64 guard; the committed gate.
- **The gate (Q30 (a)): PASS on every clause.** Held out, nadir, suns
  0–70°, all 451 bands, `Rrs`:
  - window median 1.165% (node table 1.163; bar 1.21% and node + 0.05);
  - θs = 0 median 1.163% (node table 1.163);
  - q90 3.78% (bar 4%);
  - no non-physical value at any sun;
  - L23 rRMS 1.44% pooled; 0.86 / 1.12 / 2.06% at 0° / 30° / 60°
    (bar 2.90% each).
- **Reported, not gated.**
  - `rrs` 1.71 / 4.01% (node table 1.68 / 4.01; ZTT 4.36 / 21.23).
  - 80° and 87.75°: 3.80 and 4.89% (node table 2.88 and 3.21; ZTT 5.81
    and 11.18).
  - B_p-band split: 0.97% (node table 0.96%).
  - Every `Rrs` breakdown is within 0.061 pp of the node table's.
  - PACE noise units: median 0.113 σ, 80.8% within 1 σ.
- **Predictions, stated plainly: all held.**
  - Window 1.165 / q90 3.78, θs = 0 1.163: **as predicted**.
  - L23 within 0.05 pp of the node table (1.44 vs 1.45; 2.06 vs 2.07 at
    60°): **as predicted**.
  - `rrs` within 0.05 pp (+0.03): **as predicted**.
  - Extrapolation +0.92 / +1.68 pp at 80° / 87.75° (predicted about
    +0.96 / +1.62): **as predicted**.
  - B_p-band split +0.01 pp: **as predicted**.
- **Found while testing: the script must run in float64.** Under pytest,
  JAX had started in float32. The package model then moved `rrs` by 3e-7,
  enough to break `--check`. The committed run was float64 throughout (the
  script sets `JAX_ENABLE_X64` before JAX loads). `run()` now refuses
  float32, and a test checks it does.
- **Gate checks.**
  - `--check` identical for `accept_o25_nadir`, `fit_o25_nadir`,
    `run_o25_nadir`, `ceilings_o25_nadir` and `fit_ztt_pb24_nadir`;
    `reproduce_o25` byte-identical.
  - Suite: 995 passed / 5 skipped with the data; 911 passed / 89 skipped
    without `$OS_COLOR`, `$PAB_DATA_DIR` or the O25 checkout.
  - ruff check and format clean.
- **Open: Q33** (Q12 (b), in Q&A/Design), put to JXP with the numbers:
  whether `forward` can select it. Recommendation (c): an opt-in analytic
  mode now (no default changed), and the emulator retrain against it as
  the next milestone's first item. No default changed.
- No git command that changes state was run.

### 2026-12-08 — Step 6b: `forward(mode="o25_nadir")`, Q33 (c) (Claude Opus 5.5)

- **Read first:** JXP's answer to Q33: (c). The model becomes selectable
  in `forward` now; ZTT stays the default; the emulator retrain against
  O25 (PB24_nadir) is named as the next milestone's first item in task 7's
  hand-off.
- **Built.**
  - `robust.rt.hybrid.MODES` gained `"o25_nadir"`. This is a deliberate
    edit of a frozen enumeration (record §8.0); the two pins in
    `test_env.py` were edited with it.
  - `rrs_forward(mode="o25_nadir")` is `o25.rrs_o25_nadir`, and
    `forward(mode="o25_nadir")` is `o25.Rrs_o25_nadir`, each bit for bit.
    For this mode, `forward` returns the model's own `Rrs` rather than
    `rrs_to_Rrs` of its `rrs`: O25 is defined above the surface, and a
    round trip through the nadir constants would add a transfer error.
    `forward` still returns `Rrs` and `rrs_forward` still returns `rrs`.
  - The emulator arguments are ignored, as for `"ztt"`. `inelastic` must
    be `None`, since the model is elastic only (Q14).
  - Three tests in `test_o25_pb24_nadir.py`.
  - `docs/model/forward.md` and `overview.md` list the mode.
  - Record §7d.6 (step 6b), §8.0 and the module index updated.
- **No existing mode, default or pinned number changed.**
- **Gate.** Suite 998 passed / 5 skipped with the data, 914 passed / 89
  skipped without `$OS_COLOR`, `$PAB_DATA_DIR` or the O25 checkout. ruff
  check and format clean.
- No git command that changes state was run.

### 2026-12-08 — Task 7: M9 closed (Claude Fable 5.2)

- **No package code changed, no script was run, no number recomputed.** No
  pinned number moved. Every number written is from `design/o25_nadir/` or
  the logs above.
- **Read first:** this doc in full (JXP's answers to Q1–Q33, every log);
  record §7d, §8.0 and the module index; the four generated reports and five
  figures in `design/o25_nadir/`; report §9–§11; `make_report_figures.py`
  and `docs/figures/make_docs_figures.py`; the diff since `dac7fd3` and the
  uncommitted step 6b. Two sub-agents read the four `design/py` scripts and
  the two test files; I read the package side.
- **Written.**
  - `reports/report_rt_elastic_model.md`, now version 1.3: a new §11
    "Update (M9)" with a Hand-off subsection, one paragraph in the
    executive summary, the M9 lines in §8, and the document map renumbered
    to §12 with `rt_fit_o25_nadir.md`, `design/o25_nadir/` and record §7d.
  - Record §7d marked complete; §7d.7 added.
  - Three figures reused as byte-for-byte copies, the way M8 did it:
    `reports/fig_o25_nadir_{objectives,rrs_bins,per_sun}.png`, from
    `baseline_fig_objectives.png`, `baseline_fig_rrs_bins.png` and
    `acceptance_fig_per_sun.png`.
  - **Two scripts edited so the docs build finds them.**
    `reports/make_report_figures.py` gained `O25_NADIR_FIGURES` and
    `copy_o25_nadir_figures`. `DOCS_FIGURES` in
    `docs/figures/make_docs_figures.py` gained the three names (fourteen
    now). An image linked straight into `design/` would have been rewritten
    to a GitHub page URL and shown broken.
  - **For JXP's `git add`:** the three new PNGs under `reports/` are
    untracked. The docs build raises if a listed figure is missing.
  - Prose fixes in `docs/model/forward.md` (two sentences) and
    `docs/model/overview.md` (a heading and a sentence) that still said
    "three modes".
- **Review: no error found in a fit or in a gated number.** Findings,
  ranked. None was fixed in code.
  1. **Licence, for JXP to decide.** `run_o25_nadir.py:480` writes the
     θv = 0 column of the published LUT (40 numbers, from the GPL-3.0
     checkout) into the committed `baseline_node_tables.json`
     (`published_theta_v_0`, line 1385), and its θs = 0 row into
     `baseline_metrics.md` (line 316). This is against Q13 and M8 Q17 (a).
     The provenance string holds a local absolute path. `--check` is
     byte-identical only with the checkout.
  2. `o25.py:999` and the warning at `:1100` quote +0.96 / +1.62 pp at
     80° / 87.75°. Those are the equal-weight cubic's. The shipped
     θs = 0-exact cubic reads +0.92 / +1.68. The "Not asked" note under Q32 quotes the
     same equal-weight numbers for the shipped model; left as written.
  3. `Rrs_o25_nadir`'s docstring (`o25.py:1124`) still says "task 6 scores
     this model".
  4. The noise-unit columns of the `rrs` rows in `acceptance_metrics.md`
     divide a sub-surface error by PACE's above-water σ
     (`run_o25_nadir.py:283`). The `Rrs` rows are right. Not gated.
  5. `accept_o25_nadir.py:304`: "the node table reproduces task 2" is
     recorded and not a gate clause; the run's digest is not compared with
     the shipped one.
  6. Thin tests: the exact constraint is checked only for being satisfied,
     at degrees 1 and 2 (`test_o25_nadir.py:319`); the polynomial tests use
     an all-true window (`:296`, `:316`); "equals task 3"
     (`fit_o25_nadir.py:192`) compares the code with itself; the test at
     `:232` compares no committed number.
  7. `rrs_o25_nadir` uses the direct beam alone when
     `geometry.diffuse_fraction` is unset (`o25.py:1222`); the 1.71% quoted
     in `hybrid.py` was measured with PB24's H.
  8. `hybrid.py`'s module docstring: "all three options" (`:5`); and
     `mode="ztt"` described as "ZTT (L23 µ∞)" (`:21`), stale since M8.
  9. `run_o25_nadir.py`: a fixed sentence about which cells agree (`:797`);
     the committed-number gate compares the median only (`:565`); both
     scripts exit 0 on a gate FAIL.
  10. Dead code in `ceilings_o25_nadir.py` (`:88`, `:434`, `:467`, `:474`;
      a stale docstring at `:239`); an unreachable leak check
      (`pb24.py:2418`); `error_stats` returns fewer keys when empty
      (`validation.py:1162`).
  - Older than M9, not fixed: `docs/reports/index.md` describes the elastic
    report as version 1.0 with 3 figures; `docs/conf.py:248` says "eight
    figures".
- **The hand-off** (report §11).
  1. **The emulator retrain against O25 (PB24_nadir)**, the next
     milestone's first item (Q33 (c)). The shipped emulator was trained on
     L23 against ZTT's "tt2017" variant, in `rrs`. O25 is native in `Rrs`
     and nadir-only, so the design must first decide the space and the
     geometry. The default is reconsidered only after that is measured.
  2. **PACE noise outside 400–699 nm** (Q23 (c)): UV and NIR uncertainties
     from PACE files, if a noise-weighted fit is wanted over the full range.
  3. **The cubic ω terms** (Q31): −0.29 pp on PB24, with no L23 score, no
     `Rrs`-bin breakdown and no θs-polynomial version. First thing to try if
     the form is reopened.
  4. **Left open by tasks 6 and 6b:** the transfer behind `rrs_o25_nadir`
     (finding 7); θs > 70° (extrapolated, 3.80 / 4.89% against the node
     table's 2.88 / 3.21%); the water model beyond 750 nm
     (`mode="extrapolate"`, Q32); the P2c probe digit (1.10 against a
     printed 1.11, task 2's strict gate FAIL, not adjusted); finding 1.
- **Not run:** the suite and every `design/py` script (the main session is
  running the suite). `ruff check` on the two edited scripts shows one
  finding, older than this task and outside the `robust`/`design` scope
  (`reports/make_report_figures.py:231`, B007).
- No git command that changes state was run.

### 2026-12-08 — After task 7: four review findings fixed (Claude Opus 5.5)

- **Read first:** task 7's review (the entry above). I checked finding 1
  against the files: it was right. I wrote that code in task 2, and
  task 2's log wrongly said nothing from the checkout was committed.
- **Finding 1, the licence breach, fixed.**
  - `run_o25_nadir.py` no longer writes the published G's.
    `baseline_node_tables.json`'s `published_theta_v_0` keeps only the
    checkout's commit hash and the azimuth spread; the local path is gone
    too.
  - `baseline_metrics.md` no longer prints the published θs = 0 row.
  - Task 2's files were regenerated, and only those lines changed (3
    insertions, 65 deletions in two files). No score, CSV or figure moved,
    and `run_o25_nadir --check` is identical.
  - **For JXP:** the 40 values remain in the git history of
    `baseline_node_tables.json` (commit `3530cea`). Whether that needs
    rewriting is your call; I ran no git command.
- **Findings 2, 3 and 8 fixed (docstrings).**
  - `o25.py` quotes the shipped cubic's extrapolation (+0.92 / +1.68 pp;
    3.80 / 4.89%, from `acceptance_metrics.md`) and task 6's scores.
  - `hybrid.py`'s module docstring names the fourth mode and the current
    `"ztt"` default.
  - The "Not asked" note under Q32 still quotes the equal-weight +0.96 /
    +1.62; it is left as written there, as Fable did.
- **Left open, as the hand-off says:** findings 4–7, 9 and 10.
- Report §11 ("Review at the close", hand-off item 4) and record §7d.7
  updated to say finding 1 is fixed.
- **Gate.**
  - After the fixes: the six O25, hybrid and env test files pass (144
    tests).
  - Every `--check` (`accept`, `fit`, `run`, `ceilings` O25 nadir and
    `fit_ztt_pb24_nadir`) is identical.
  - ruff is clean.
  - The full suite was last run before these fixes: 998 / 5 and 914 / 89
    (step 6b).
- No git command that changes state was run.

### 2026-12-25 — Task 8: inelastic RT with `o25_nadir`, examined (Claude Opus 5.5)

- **The prompt asked for Opus 5.6; this session ran on Opus 5.5.**
- **No package code, test or committed file changed; no pinned number
  moved.** Only this doc was edited (Q&A/Inelastic RT, this entry).
- **Read:** this doc (tasks, Q14, step 6b and the task 7 logs);
  `robust/rt/hybrid.py` (`rrs_forward`, `forward`, `_check_o25_elastic`,
  `_apply_inelastic`); `inelastic.py` (`raman_factor`,
  `fluorescence_kernel`); `inelastic_corr.py` (head features and
  composition); `ed.py`; `o25.py` (`Rrs_o25_nadir`, `rrs_o25_nadir`);
  `data/l23.py` (`L23InelasticBatch`).
- **Finding:** `mode="o25_nadir"` rejects any `inelastic` by design (Q14).
  No inelastic term or head reads the elastic backbone, so composing them
  onto O25 in `Rrs` is legitimate. By hand it equals the
  `_apply_inelastic` round trip to 9e-16.
- **Measured** (scratch script, float64, L23 scene_test, against X4 =
  elastic + Raman + fluorescence):
  - O25 + inelastic with the trained heads: **0.67% median**, 2.62% rRMS.
  - ZTT's inelastic `forward`: 2.57 / 4.69%.
  - Oracle (O25 + the true inelastic terms): 0.60 / 1.42%.
  - The rRMS excess is all at 350–400 nm, where Raman excitation is
    clamped (`RAMAN_WAVE_MIN_OFFICIAL`). Over 400–750 nm: 0.58 / 1.33%.
  - The O25 elastic row reproduces task 6's L23 rRMS (1.44%).
- **Domain gaps listed:** θs 60–70° (sky anchors and heads stop at 60°);
  750–800 nm (Ed packaged to 750 nm); < 400 nm (Raman excitation off the
  grid); the L23 sky.
- **Questions IQ1–IQ6** in Q&A/Inelastic RT. Recommendation: wire the
  composition into `forward` in `Rrs` space (IQ1 (b)), with a gate test
  (IQ5).
- No git command that changes state was run.

### 2026-12-25 — Task 8 follow-up: IQ1–IQ6 answered, step 8b prompt written (Claude Opus 5.5)

- **Read first:** JXP's answers to IQ1–IQ6, which accept every
  recommendation:
  - IQ1 (b): wire the composition into `forward`;
  - IQ2: the trained heads by default;
  - IQ3 (a): a `DomainWarning` above 60°;
  - IQ4: document the 350–400 / 750–800 nm limits, no warning;
  - IQ5: the tests and the L23 pin;
  - IQ6: a step 8b prompt that JXP runs, recorded as §7d.8.
- **Written:** prompt 8b under Prompts/Tasks. It specifies:
  - the `hybrid.py` change (a `Rrs`-space twin of `_apply_inelastic`;
    `rrs_forward` through O25's own transfer; `inelastic=None`
    bit-identical);
  - the warning, the documentation and seven tests;
  - a `design/py` script with `--check`, whose prediction is task 8's
    scratch numbers;
  - the docs and record entries, and the gate.
- **No code, test or committed number changed.** Only this doc was edited.
- No git command that changes state was run.

### 2026-12-25 — Step 8b: the inelastic terms on `mode="o25_nadir"` (Claude Opus 5.5)

- **No pinned number moved; nothing is re-baselined.** With `inelastic=None`
  (or every process off), `forward` / `rrs_forward(mode="o25_nadir")` take
  step 6b's code path unchanged. `_apply_inelastic` (ztt/hybrid) does the
  same arithmetic in the same order, now through a shared helper.
- **Read first:** JXP's answers to IQ1–IQ6, all of which accept the
  recommendations; prompt 8b; the task 8 log.
- **Built** (record §7d.8):
  - `robust/rt/hybrid.py`:
    - `_check_o25_elastic` removed. The input guards moved to
      `_check_inelastic_inputs`, which every mode shares.
    - The composition law moved to `_apply_inelastic_Rrs`, in `Rrs`, and
      `_apply_inelastic` calls it.
    - `_o25_nadir_Rrs` composes the terms onto `Rrs_o25_nadir`.
      `rrs_forward` sends the result through O25's own transfer.
    - `corrections=None` loads the trained heads (IQ2).
    - `INELASTIC_THETA_S_MAX = 60` (exported) and a `DomainWarning` for a
      concrete θs > 60° when a process is on; traced angles stay silent
      (IQ3 (a)).
    - The 350–400 and 750–800 nm limits are documented in `rrs_forward`'s
      mode entry, with no warning (IQ4). The module docstring and
      `forward`'s Notes are updated.
  - `robust/rt/o25.py`: `o25_nadir_Rrs_to_rrs` (exported) is the single
    `Rrs` → `rrs` transfer, used by `rrs_o25_nadir` and by `hybrid`. Its
    docstrings now point to `forward` for the inelastic terms.
  - `robust/tests/test_o25_nadir_inelastic.py` (new) has 18 tests on the
    committed L23 inelastic fixture, so they run without `$OS_COLOR`. They
    cover the seven IQ5 items; see record §7d.8.
  - **Replaced, not deleted:** step 6b's
    `test_forward_mode_o25_nadir_needs_no_emulator_and_is_elastic_only`
    (`test_o25_pb24_nadir.py`) pinned the old `ValueError`. It is now
    `test_forward_mode_o25_nadir_needs_no_emulator`, and it checks that a
    Raman-only call works and never touches the emulator.
  - `design/py/o25_nadir_inelastic_l23.py` (`--check`) writes
    `design/o25_nadir/inelastic_l23.{md,csv}`. It scores through the
    package `forward` on L23 scene_test (1,992 samples).
  - Docs: one sentence in `docs/model/forward.md`; record §7d.8, a §8.0
    note and the module index; report §11 hand-off item 5.
- **Results: every prediction met to the printed digit.**
  - O25 + Raman + fl against X4: **0.67% median, 2.62% rRMS**;
    0.47 / 0.51 / 1.42% at 0 / 30 / 60°; 0.58 / 1.33% over 400–750 nm.
  - ZTT's inelastic path: 2.57 / 4.69%.
  - Oracle (O25 + the true terms): 0.60 / 1.42%.
  - O25 + Raman against X2: 0.69 / 2.63%.
  - O25 elastic against X1: 0.62 / 1.44%.
- **Gate.**
  - **Passed:**
    - the 18 new tests, plus every hybrid, inelastic, O25 and env test file
      (49 in the two O25 files);
    - the new script's `--check` is identical;
    - `ruff check` is clean on `robust` and `design`;
    - `ruff format --check` is clean on every file I touched.
  - **`ruff format --check` is not clean overall:** it flags
    `design/rt_elastic_model.md` and `design/rt_inelastic_model.md`, which
    I did not touch. They are flagged at HEAD too, presumably because this
    machine's ruff also formats markdown.
  - **Could not run here:** every other M9 `--check` (`accept`, `fit`,
    `run`, `ceilings` O25 nadir, `fit_ztt_pb24_nadir`). The PB24 cache
    `$OS_COLOR/SD/derived/pb24_v1` does not exist on this machine.
    `reproduce_o25 --check` needs the O25 checkout, which is absent
    (`../O25`). The only one of their code paths I changed is
    `rrs_o25_nadir`, now routed through the new helper with the same
    operations. The committed-probe tests pin it to 1e-12 without the
    data, and they pass. **JXP: please run those six `--check`s on the
    machine with the cache.**
  - **Full suite: not green on this machine, and not because of this
    step.**
    - With the data: 978 passed, 26 skipped, 10 failed, 7 errors.
    - Without `$OS_COLOR` / `$PAB_DATA_DIR`: 918 passed, 89 skipped,
      7 failed, 7 errors.
    - The same tests fail on an export of HEAD
      (`git archive HEAD`, run in the scratchpad): 10 failed and 7 errors,
      by the same names. They are:
      - the Fresnel-fit determinism and report tests (`test_conventions`,
        `test_pb24`);
      - `test_pb24_cache` pack/build/verify;
      - the pre-task-4 ZTT nadir reference;
      - two alternating-solve tolerances (4.5e-8 against 1e-9, and 2.6e-7
        against 1e-7);
      - the `test_pb24_baseline` fixture ("o25_unw@realisation: 6 node(s)
        under 40 points").
    - The step 6b counts (998 / 5 and 914 / 89) were measured elsewhere.
      This Mac has numpy 2.4.6, scipy 1.18.0 and jax 0.11.0, and no PB24
      cache.
    - **For JXP:** worth a look on the reference machine; out of scope
      here.
  - **The inelastic speed gate** (`test_gate_6_speed_within_twice_elastic`,
    ≤ 2.0× elastic) is flaky here, close to its threshold.
    - HEAD's code measured 2.26 / 2.21× medians in two runs, failing, and
      passed once.
    - The new code read 2.17× and 2.01× (both failing) and passed four
      times.
    - It passed in the listed full-suite runs. The first run with the data
      (log truncated) had one failure more than the rerun (11 against 10),
      not identified, plausibly this gate. The step did not change the
      operations it times.
- **One blocked command, my error:** a cleanup line included
  `rm -rf ../head`, a path outside the scratchpad. The auto-mode check
  denied it, nothing was deleted, and the comparison was rerun in a new
  scratchpad directory.
- No git command that changes state was run. **For JXP's `git add`:**
  `robust/tests/test_o25_nadir_inelastic.py`,
  `design/py/o25_nadir_inelastic_l23.py` and
  `design/o25_nadir/inelastic_l23.{md,csv}` are untracked.

### 2026-12-25 — Task 9: the checks, and the docs for the O25 model (Claude Fable 5.2)

- **No model code, test, tolerance or pinned number changed.** The edits
  are docstrings, the docs site, `docs/conf.py`, the CI workflow, record
  §7d.9 and this entry. Run on `profx`.
- **The checks did not pass as pushed.** CI on `fit-pb24` (commit
  `90efa0f`) was red on two of its three jobs, and had been for the whole
  branch. The `gh` token here is invalid, so I could not read the job logs;
  I rebuilt both jobs' environments from the workflow's install lines and
  reproduced the failures.
  - **sphinx (`-W`): 54 warnings, now 0.** All from M7–M9 docstrings in
    `o25.py`, `ztt.py`, `data/pb24.py`, `validation.py` and
    `conventions.py`:
    - a colon on the first line of a `#:` comment, which napoleon reads as
      "type: description";
    - `|error|` and `|dev|`, read as substitutions;
    - roles pointing at modules that are not on the API page, or at ocpy.
    The docstrings were reworded at source.
    `O25_PB24_NADIR_TRAINING_DIGEST` gained its own doc comment. Two
    families were added to `nitpick_ignore_regex`: NumPy choice sets
    (`{"l23", "tt2017"}`) and shape strings that start with an ellipsis.
  - **pytest, 88 of the failures: ocpy.** `robust.rt.data.pb24` imports
    `ocpy.hydrolight.pb24`, which is only on ocpy's `pb24` branch
    (`origin/pb24`, pushed, not merged). CI installs ocpy's main. The
    workflow now installs `ocpy@pb24`.
  - **pytest, 4 more: jax 0.12.** CI installs the newest jax. Under
    0.12.2 four reference tests fail on this machine (differences of 6e-7
    to 2e-5 relative, in float32); under 0.11.1, the `ocean14` version,
    they pass. The workflow now installs `jax<0.12`. The four are
    `test_kernel_jit_and_vmap`,
    `test_inelastic_default_regression_close_everywhere`,
    `test_nadir_matches_the_pre_task4_reference` and
    `test_tt2017_variant_is_bit_for_bit_the_pre_m7_model`.
  - **ruff: was green, still is** (0.16.0 on `robust/`, as CI runs it).
- **The checks now, on `profx`.**
  - CI's test job, rebuilt (Python 3.14, `jax<0.12` → 0.11.1, numpy 2.5.5,
    `ocpy@pb24`, `CI=true`, no data): **921 passed, 98 skipped**.
  - CI's docs job, rebuilt (`docs/requirements.txt`, Python 3.14):
    `sphinx -W --keep-going` exits 0 with no warning.
  - `ocean14`, with the data: **1016 passed, 5 skipped** (run after the
    last edit). Without `$OS_COLOR`, `$PAB_DATA_DIR` or the O25 checkout:
    932 passed, 89 skipped (run before the docstring edits).
  - Every M9 `--check` is identical: `accept`, `fit`, `run` and `ceilings`
    O25 nadir, `fit_ztt_pb24_nadir`, `o25_nadir_inelastic_l23`, and
    `reproduce_o25` (byte-identical). These are the six that step 8b could
    not run on the Mac.
  - `ruff check` and `ruff format --check` are clean on `robust` and
    `design` with this machine's ruff (0.15.21).
  - **Not run:** CI's Python 3.12 leg, and the real GitHub run. The fixes
    are verified only in the rebuilt environments.
- **The docs pass.**
  - **New chapter `docs/model/o25_nadir.md`**, in the model toctree: the
    form and the cubic in the sun; how it was fitted; a worked example on
    the L23 fixture (outputs produced here); which space it lives in; the
    PB24 and L23 scores with the per-sun figure; the inelastic composition
    of step 8b and its L23 scores; the domain warnings; what it may not
    claim; the reproduce commands; an API table.
  - **Updated to point at it:**
    - `model/forward.md`: the mode entry, and the `forward` =
      `rrs_to_Rrs(rrs_forward)` exception;
    - `model/overview.md`: the modes paragraph, a table row and the
      toctree;
    - `model/baselines.md`: a note separating the L23 refit from the
      shipped model;
    - `using/limitations.md`: a new section;
    - `using/validation.md`: the separate gate;
    - `index.md` and `references.md`: one paragraph and one line.
  - **Stale facts fixed:**
    - `reports/index.md`: the elastic report is version 1.3, 882 lines,
      12 sections and 10 figures, with its three updates named;
    - "seven" and "eight figures" → fourteen (`reports/index.md`,
      `conf.py`);
    - `api.rst`: the PB24 blurb said "No accuracy claim on this site
      rests on PB24", and cited the wrong authors.
- **For JXP.**
  - **`.github/workflows/ci.yml` is edited** (the two install lines above,
    with comments). Both are choices you may prefer to make differently:
    merge ocpy's `pb24` into its main and drop the `@pb24`; or re-baseline
    the four references on jax 0.12 and drop the bound.
  - **`git add docs/model/o25_nadir.md`** (untracked).
  - `docs/reports/report_rt_elastic_model.md` shows as modified. It is a
    generated copy that `.gitignore` lists but git tracks, so every docs
    build dirties it. Either commit the regenerated copy or untrack both
    generated reports.
  - Open, not from M9 (record §7d.9): `using/limitations.md` quotes the
    elastic report's §5 with stale line numbers and lacks one M7
    parenthetical; the chapters do not describe M7's and M8's changes to
    `mode="ztt"`; five modules are missing from the API page.
- No git command that changes state was run.
