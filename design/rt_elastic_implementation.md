# Elastic RT Implementation Record

**Version:** 0.34
**Date:** 2026-10-31
**Authors:** JXP and Claude

**Status:** living document — updated as each milestone is implemented.
**Companions:** implements [`rt_elastic_model.md`](rt_elastic_model.md) (design,
*what/why*) following
[`rt_elastic_model_coding_plan.md`](rt_elastic_model_coding_plan.md) (plan,
*how/when*). This document records *what was actually built*: the modules, their
public API, the implementation decisions taken, the tests, and the numerical
results per milestone.
**Versioning convention** (same as the design docs): minor bump for substantive
changes (0.1 → 0.2), extra decimal for small edits (0.1.1); update the Date on
every bump.

> The chronological narrative lives in the "Logs" sections of the per-milestone
> prompts, `claude_prompts/RT/rt_elastic_coding_prompt_*.md`. This document is
> the structured, current-state reference for `robust/rt/` as implemented.

---

## 1. Status at a glance

| M | Goal | Status | Package surface |
|---|------|--------|-----------------|
| **M0** | Environment & scaffold | ✅ done | `robust.rt` (stubs), `robust/tests/` |
| **M1** | Data & conventions | ✅ done | `robust.rt.{conventions,types}`, `robust.rt.data.l23` |
| **M2** | ZTT analytic backbone (JAX) | ✅ done | `robust.rt.ztt`, `robust.rt.baselines` |
| **M3** | Residual emulator + hybrid | ✅ done | `robust.rt.{emulator,hybrid}` |
| **M4** | Validation (*prototype done*) | ✅ done — **the Week-1 prototype is complete** | `robust.rt.validation`, `robust.rt.baselines`, `design/py/run_validation.py` |
| **M5** | Beyond week 1 (PB24: phase function + BRDF) | 🟡 **complete** — tasks 0–16 done; task 11 **failed its gate** and no PB24 weights ship (§7.14, `design/m5_report.md`) | `robust.rt.conventions` (grids), `robust.rt.data.pb24` |
| **M7** | ZTT refit to L23 — "ZTT (L23 µ∞)" | ✅ **complete** — acceptance gate passed (held-out 2.91/2.56/3.18% vs 4.26/4.67/8.11%); `rrs_ZTT` defaults to "ZTT (L23 µ∞)"; hybrid pinned to TT2017 (§7b) | `robust.rt.ztt` (variants), `robust.rt.data.l23` (profiles) |

Legend: ✅ done · 🟡 in progress · ⬜ not started.

**Branch.** All milestone work lands on `rt-elastic-prototype`; each milestone is
a reviewable commit for JXP (Claude runs no state-changing git — see
`CLAUDE.md`).

**CI.** `.github/workflows/ci.yml` runs `pytest` on Python 3.12 and 3.14 plus
`ruff check` and `ruff format --check`, on every branch and pull request — §10 for
the design and the one packaging bug it surfaced.

**Acceptance philosophy.** Accuracy gates are *relative* ("beats standard
Gordon on the held-out splits"), never blind absolute targets; absolute rRMS and
latency are **reported** here, not thresholded. The gradient-correctness check
(`jax.grad` vs central finite differences) is a hard gate from M2 onward.

**Verification (current).** `pytest -q` → **418 passed** (`ocean14`); with
`$OS_COLOR` unset, **373 passed + 45 skipped** — which is what CI sees. The loader is
exercised without the dataset against a committed 50-scene fixture.
`ruff check robust/` and `ruff format --check robust/` → clean. The suite is green both with and without the L23
reference data on disk (missing data skips, never fails). All five notebooks in
`notebooks/RT/` execute end to end with no errors.

---

## 2. M0 — Environment & scaffold

**Goal.** A green, importable base: JAX (CPU) in `ocean14`, the `robust/rt/`
stub package, and `robust/tests/` in BING layout. Nothing scientific.

**Gate.** `pytest -q` collects and passes; `robust/tests/test_env.py` asserts
`import jax` works on CPU and `from robust import rt` succeeds.

### 2.1 Task status

| # | Task | Status |
|---|------|--------|
| 1 | Implementation record (`design/rt_elastic_implementation.md`) | ✅ done |
| 2 | Dependencies: `jax`, `flax`, `optax`, `jaxtyping` (CPU) in `requirements.txt` + `ocean14` | ✅ done |
| 3 | Scaffold `robust/rt/` + `robust/tests/`; pass the `pytest` gate | ✅ done |

### 2.2 Modules added

The full layout from the coding plan, as documented stubs:

```
robust/rt/
  __init__.py         eager-imports every submodule; re-exports forward()
  conventions.py      docstring-only (M1): A/B, wavelength grid, bb_w, asserts
  types.py            docstring-only (M1): IOPs/PhaseParams/Geometry pytrees
  data/__init__.py    re-exports l23
  data/l23.py         docstring-only (M1): L23 elastic batch loader + splits
  ztt.py              Rrs_ZTT(iops, phase_params, geometry, wave) -> raises (M2)
  emulator.py         docstring-only (M3): Flax MLP + Optax training
  hybrid.py           MODES; forward(iops, phase_params, geometry, wave, mode)
                      -> raises (M3)
  validation.py       docstring-only (M4): rRMS / speed / gradient protocol
robust/tests/
  __init__.py, conftest.py, files/.gitkeep, test_env.py
```

**What "stub" means here.** Two of the modules carry their **final public
signatures** already — `hybrid.forward` (design §3) and `ztt.Rrs_ZTT` (coding
plan M2) — and raise `NotImplementedError` naming the milestone that fills them
in. The rest are docstring-only, each stating its role and its milestone. So the
scaffold pins the interface without faking any physics: a caller gets a loud
error, never a plausible-looking array. `MODES = ('ztt', 'emulator', 'hybrid')`
is declared in `hybrid.py` because the three-way comparison is a design
commitment (§4.5), not an implementation detail.

**Import cost.** `from robust import rt` currently pulls **no** heavy
dependency — not even `jax` — because the stubs have no module-level imports;
it measures ~0.00 s. Per the sibling-project convention, `emulator.py` will
import `flax`/`optax` *inside* its functions so the analytic-only path never pays
for the ML stack. This changes once M2 puts `import jax.numpy` at `ztt.py`'s
module scope, which is fine and expected — noted so the change is not mistaken
for a regression.

**Not added: a `pytest.ini`.** Bare `pytest -q` from the repo root already
collects exactly `robust/tests/` (there is no other `test_*.py` in the tree), so
config would be ceremony. Worth revisiting only if collection ever picks up
something it should not.

### 2.3 Environment

`ocean14` as of 2026-07-31, after the M0 task-2 install:

| Package | Version | Note |
|---|---|---|
| Python | 3.14.6 | conda env `ocean14` (miniforge) |
| jax | **0.11.0** | new — CPU backend |
| jaxlib | **0.11.0** | new — pulled by `jax` (CPU wheel) |
| flax | **0.12.8** | new — MLP (M3) |
| optax | **0.2.8** | new — training (M3) |
| jaxtyping | **0.3.11** | new — public-signature annotations |
| numpy | 2.4.6 | unchanged |
| scipy | 1.18.0 | unchanged |
| xarray | 2026.4.0 | unchanged |
| pytest | 9.1.1 | unchanged |
| `bing` | 0.0.dev0 | unchanged |
| `ocpy` | installed (no `__version__`) | unchanged |

Transitive additions (all new, nothing upgraded or removed): `absl-py`,
`aiofiles`, `etils`, `humanize`, `markdown-it-py`, `mdurl`, `ml_dtypes`,
`msgpack`, `opt_einsum`, `orbax-checkpoint`, `prometheus-client`, `protobuf`,
`rich`, `simplejson`, `tensorstore`, `treescope`, `uvloop`, `wadler-lindig`.

**Dependency declaration.** `requirements.txt` gains a CPU-JAX block (`jax`,
`flax`, `optax`, `jaxtyping`) and is the **sole** declaration — `setup.py`'s
`install_requires` deliberately does *not* list them (JXP's call, Q1 in the
prompt's Q&A), so `pip install -e .` for non-RT work never has to pull `jaxlib`.
A comment in `setup.py` records that, so the asymmetry does not get "helpfully"
undone. Install the RT stack with `pip install -r requirements.txt`.

`jaxlib` is deliberately *not* listed separately — `jax` requires the matching
version, so a second entry would only invite version skew. Unpinned, like every
other entry in the file; exact versions live in the table above. A GPU build
would be `jax[cuda12]`; on macOS arm64 the plain wheel is CPU-only (Metal would
be a separate `jax-metal` plugin), so "CPU-only" needs no extra machinery here.

**Verification (task-2 gate).** In `ocean14`:

- `import jax; jax.numpy.ones(3)` → `[1. 1. 1.]` on `CpuDevice(id=0)`;
  `jax.default_backend() == "cpu"`, `jax.devices() == [CpuDevice(id=0)]`.
- `jax.config.update("jax_enable_x64", True)` yields float64 arrays — the
  precision the M2 finite-difference gradient gate needs is available.
- `jax.grad` smoke: `d/dx Σx² = 6.0` at `x = 3`.
- Regression check on the pre-existing env: `numpy`, `scipy`, `xarray`,
  `pandas`, `matplotlib`, `scikit-learn`, `emcee`, `bing`, `ocpy` (incl.
  `ocpy.hydrolight.loisel23`, the M1 loader) all still import.

**Risk retired.** The coding plan flagged that a JAX install might perturb
`ocean14` (fallback: a dedicated `rt-jax` env). A `pip install --dry-run` first
confirmed the install was purely additive — `numpy>=2.1` and `scipy>=1.15` were
already satisfied and nothing was scheduled for uninstall — and the
post-install import check above confirms it. **We stay in `ocean14`**; no
separate env is needed.

`robust` itself is already packaged (`setup.py` uses `find_packages()`), so
`robust.rt` and `robust.rt.data` become importable as soon as the `__init__.py`
stubs exist.

### 2.4 Tests

`robust/tests/` follows the BING layout (`test_*.py`, `conftest.py`, `files/`).

**`conftest.py`** holds the two things every later module needs:

- `l23_available()` + the `needs_l23` skip marker. The L23 files (~17 MB each)
  live outside the repo, resolved from `$OS_COLOR`, so from M1 on the data
  dependency is declared once and **absence becomes a skip, not a failure** —
  `pytest -q` stays meaningful on a machine without the dataset. Ported from
  BING's `conftest.py`, which solves the same problem for the same files;
  narrowed here to the three *elastic* files (`Hydrolight100/130/160.nc`).
- The `jax_x64` fixture: enables float64 for one test and **restores the previous
  setting afterwards**, so a float64 test cannot silently change the dtype regime
  the rest of the suite runs under. (`jax.experimental.enable_x64`, the context
  manager older JAX docs suggest, was removed by JAX 0.11 — hence the explicit
  set/restore.)

**`test_env.py`** — 12 tests, deliberately more than the gate's letter, split
three ways:

- *JAX (6)*: `jax.numpy.ones(3)` returns the right values on `CpuDevice`;
  `default_backend() == "cpu"` **and every device is CPU** (CQ5 is CPU-only, so an
  accelerator sneaking in should fail here); float64 reachable via the fixture;
  the fixture restores float32 afterwards; `jax.grad` correct; `jax.jit`
  compiles and computes; `flax`/`optax` import.
- *`robust.rt` (4)*: `from robust import rt` works; every module of the planned
  layout is present and re-exported (incl. `rt.data.l23`) and `rt.forward` is
  callable; the two signature-carrying stubs raise `NotImplementedError`; `MODES`
  is declared.
- *Reference data (2)*: `l23_available()` returns a bool without raising
  whatever the environment (it gates every M1+ data test, so it must never be
  the thing that breaks); `ocpy.hydrolight.loisel23` imports.

The float64, `jit`, and grad tests exceed what M0 strictly needs. They are here
because M2's finite-difference gradient gate and the design's `jit`/`vmap`
requirement depend on them, and a broken XLA install should surface now rather
than three milestones later.

### 2.5 Results — M0 gate ✅

```
$ pytest -q          # repo root, ocean14
............                                                          [100%]
12 passed in 1.20s

$ ruff check robust/
All checks passed!
```

The gate's two required assertions both hold: `import jax` works on CPU, and
`from robust import rt` succeeds.

**Also checked, because a green suite on one machine proves less than it looks
like.** Re-ran with `OS_COLOR` pointed at a nonexistent path: `l23_available()`
returns `False` rather than raising, and all 12 tests still pass. That is the
property M1's data tests will lean on, verified rather than assumed.

**Lint.** `robust/` is clean under `ruff check` with two documented `noqa`s, both
deliberate: `RUF022` on `__all__` (grouped by role and ordered as the pipeline
runs, not alphabetically) and `BLE001` on the `except Exception` in
`l23_available` (any failure there genuinely means "no data" — same call BING's
conftest makes). Note there is **no ruff config in this repo**, so the rule set
above is whatever the installed ruff defaults to; see the open question in
`claude_prompts/RT/rt_elastic_coding_prompt_1.md` §Q&A (Q2) about pinning a
`ruff.toml` and whether to adopt `ruff format` (which would rewrite quote style
package-wide).

### 2.6 Notebook

`notebooks/RT/rt_elastic_coding_1.ipynb` — the M0 explainer (27 cells, executed,
ships with outputs and two figures). Structure: where M0 sits in M0–M5 → the
environment → **why JAX** (a live `jax.grad` on the standard Gordon relation,
which is *not* the model, since M0 implements no physics) → **why float64**
(figure 1) → the scaffold (module tree, pinned signatures, the stubs raising) →
the gate (`pytest` run inline) → a preview of the L23 reference data (figure 2) →
what M1 does next.

Two things in it are worth more than their word count:

- **Figure 1 measures the finite-difference/dtype problem instead of asserting
  it.** Relative error of a central FD derivative against `jax.grad`, swept over
  33 step sizes in float32 and float64. At a 1e-6 tolerance, **float32 meets it
  at 0 of 33 step sizes; float64 at 21 of 33** (best error 1.2e-5 vs 8.5e-12).
  So the M2 gate in float32 would have to be loosened to ~1e-4 *or* tuned to one
  lucky `h` — it would test the step size, not the gradient. That is the
  quantitative case for the `jax_x64` fixture.
- **A trap the notebook documents because M2 will meet it.** The first draft of
  that cell passed *Python floats* to the model function. Python floats are
  float64 and the body is plain arithmetic, so both curves were silently computed
  in float64 and the "float32" one came out ~1e-7 — a wrong answer that looks
  like a good one. The dtype has to be pinned on the arrays. When M2 writes the
  real FD gate, a float64 perturbation around a float32 model will silently test
  something other than what was meant.

**Note on running it.** `robust` is *not* pip-installed in `ocean14`, so the
notebook puts the repo root on `sys.path` by walking up to the directory
containing `robust/__init__.py`; that also means `pytest` must be run **from the
repo root**. This note originally guessed the cause was Q1 (the JAX stack living
only in `requirements.txt`) — **that was wrong**. The real cause, found while
setting up CI (§10), was a bug in `setup.py`: `provides = ['retrieve-or-bust']`
is illegal distutils metadata because of the hyphen, so `pip install -e .` failed
outright. Fixed; the package is installable again, and the `sys.path` bootstrap
now merely makes the notebook work whether or not anyone has installed it.

Figure conventions, so later milestones' figures match: recessive grid and
frame, text in ink colours rather than series colours, legend plus direct labels
so identity is never carried by colour alone, a single hue light→dark for
sequential magnitude (`a`(440) in figure 2), and the two-series categorical pair
`#0072B2` / `#D55E00` — checked, not eyeballed, at OKLab ΔE 31 for normal vision
and 29–45 under simulated deuteranopia / protanopia / tritanopia (target ≥ 8).

---

## 3. M1 — Data & conventions

**Goal.** The shared conventions and the data layer every later milestone
consumes: `Rrs↔rrs`, the IOP/phase/geometry pytrees, and a one-call L23 loader
with `B_p` and the seeded splits.

### 3.1 Task status

| # | Task | Status |
|---|------|--------|
| 1 | `conventions.py` — A/B, `Rrs↔rrs`, wavelength grid, `bb_w(λ)`, validators | ✅ done |
| 2 | `types.py` — `IOPs` / `PhaseParams` / `Geometry` pytrees | ✅ done |
| 3 | `data/l23.py` — L23 batches, `B_p`, seeded splits | ✅ done |
| 4 | `notebooks/RT/rt_elastic_coding_2.ipynb` — the M1 explainer | ✅ done |

### 3.2 Modules added

**`robust/rt/conventions.py`** — the first implemented module in `robust/rt/`.

- `A_RRS = 0.52`, `B_RRS = 1.7` (Lee et al. 2002), plus `Rrs_to_rrs` /
  `rrs_to_Rrs` — pure, `jit`-able, differentiable, exact inverses of each other.
- `RRS_POLE = 1/B_RRS ≈ 0.588`, the `rrs` value where `rrs_to_Rrs` diverges and
  past which it returns *negative* Rrs. Named because it is the signature of a
  unit error, and `check_rrs` looks for it.
- The canonical grid: `WAVE_MIN/MAX/STEP`, `N_WAVE = 81`, the NumPy constant
  `WAVE`, and `canonical_wave(dtype=None)` returning a JAX array. `WAVE` is
  deliberately **NumPy, not `jnp`** — a device array built at import would fix
  its dtype before a caller can enable float64. The values are exact multiples
  of 5, so float32 holds them without error either way.
- `BB_W_L23` (81 values) and `bb_w(wave)`, which interpolates it.
- Boundary validators `check_wave`, `check_iop`, `check_rrs`.

**Key decision — `bb_w` is L23's own water, embedded as a table.**
`bb_w = bb − bbnw` taken from the L23 elastic file. For a model trained against
L23 this is not an approximation of the water model, it *is* the water model, and
any other choice would push a bias straight into `bb_p = bb − bb_w`. Two
supporting findings:

- **It is scene-independent**, verified before relying on it: the difference is
  constant to 1.6e-7 relative (float32 storage noise) across all 3320 scenes,
  all three solar zeniths, and both X=1 and X=4 (X=1 vs X=4 are bit-identical).
  So there is no scene to choose. `bing`'s `bbNWModel.init_bbw` and
  `ocpy.water.scattering.bbw_from_l23` compute the same quantity but each picks
  an arbitrary index (0 and 170 — the latter commented "Random choie") *without*
  checking that it does not matter. It does not, but now that is a test.
- **The physical alternative is a dead end today.** Both of those functions carry
  a TODO pointing at Zhang, Hu & He (2009) for a proper T/S-dependent
  calculation. `ocpy.water.scattering.betasw_ZHH2009` exists but raises
  `ValueError("THIS IS NOT SUCCESFULLY CONVERTED YET")` on the first line — an
  unfinished MATLAB port. Recorded so nobody re-discovers it; it matters at M5,
  when new HydroLight runs may not share L23's water column.

Embedding the 81 values (rather than reading the netCDF) keeps `conventions.py`
importable with no data — which is what lets CI run it — and a `needs_l23` test
re-derives the table from the file so it cannot drift.

**Validators raise `ValueError`, not `assert`.** `python -O` strips `assert`, and
a convention check that silently disappears is worse than none. They are
documented as *boundary* checks: they read concrete values, so they cannot run
inside `jit`, and are meant for where data enters the package — the loader, a
constructor — leaving `forward` clean.

**Note on import cost.** `conventions.py` imports `jax.numpy` at module scope, so
`from robust import rt` now pulls JAX (M0 recorded that it pulled nothing). This
is the expected transition, one milestone earlier than predicted.

**`robust/rt/types.py`** — the three arguments of `forward`, as registered JAX
pytrees with light `jaxtyping` annotations (`Spectrum = Float[Array, "*batch
wave"]`, `Scalar = Float[Array, "*batch"]`).

- `IOPs(a, bb_w, bb_p)` with derived `bb`, `u = bb/(a+bb)`, and `n_wave`
  properties (properties, so they are *not* pytree leaves); a `from_total_bb`
  constructor; and `validate()`.
- `PhaseParams(B_p)` with `validate()`.
- `Geometry(theta_s, theta_v, dphi, wind=None)`, **degrees**, with a `nadir()`
  constructor for the L23 case and `validate()`.
- All three re-exported from `robust.rt`, per the coding plan's "`__init__.py`
  exports `forward()`, public types".

**Key decision — `jax.tree_util.register_dataclass`, not
`flax.struct.dataclass`.** Both work; the argument is dependency direction. These
types sit on the analytic path — the M2 ZTT backbone needs them and needs nothing
from Flax — so having the core data model import a neural-network library to
describe a container would be backwards. JAX's own mechanism is more primitive and
stable, and stdlib `dataclasses` gives `dataclasses.replace` and a sane `repr` for
free. Flax arrives at M3 inside `emulator.py`, where it earns its place. Import
cost was explicitly *not* the argument: measured, `flax` adds only ~0.08 s once
`jax` is loaded, so the convention recorded at M0 ("keep flax out of the analytic
path") rests on structure, not on a speed claim that would not have survived
scrutiny.

Verified behaviour of the choice: field inference works with no explicit
`data_fields`; `grad` of a scalar of an `IOPs` returns an **`IOPs`** with
per-field derivatives (the shape the future inversion wants, and the reason these
are containers at all); `vmap`, `tree_map`, `jit`, and `dataclasses.replace` all
traverse them.

**Key decision — `bb_w` is broadcast to the batch shape** in `from_total_bb`.
Storing it as a bare `(81,)` spectrum would be more honest about the physics
(water is the same everywhere) but would force every caller to spell out
`in_axes=IOPs(a=0, bb_w=None, bb_p=0)` to use `vmap`. Broadcasting costs ~1 MB for
a full L23 batch and makes plain `vmap(f, in_axes=0)` work; a test asserts that
payoff.

**Key decision — validation is explicit, never `__post_init__`.** Under `jit` or
`vmap` the fields are tracers with no concrete value, so a constructor-time check
would either crash or pass vacuously. Each type therefore has `validate()`, called
where data enters. A test asserts `validate()` raises
`jax.errors.TracerArrayConversionError` under `jit` — pinning the contract, so a
future "improvement" that moves it into `__post_init__` fails loudly.

**`PhaseParams` is the API's extension point.** Week 1 carries only `B_p`; at M5
the ZTT backward-VSF descriptors join as *additional optional fields defaulting to
`None`*, which changes neither `forward`'s signature nor any call site. Two
consequences, both tested: an unset optional field contributes no leaves, but the
*treedef* does change once it is set, so `jit` recompiles once per variant —
correct and cheap, but visible in a profile.

`PhaseParams.validate()` checks only the definitional bound `B_p ∈ (0, 1]`, not
the ~[0.004, 0.03] expected of real particles. That tighter range is the loader's
business (task 3): a synthetic `B_p` sweep at M2/M3 must be able to probe outside
it without fighting a type-level invariant.

**`robust/rt/data/l23.py`** — the one-call L23 loader and the seeded splits.

- `load_batch(zeniths=ZENITHS, *, x=ELASTIC_X, scenes=None, validate=True)` →
  `L23Batch`, holding `IOPs`, `PhaseParams`, `Geometry`, the reference `Rrs`, the
  wavelength grid, and per-sample `scene` labels.
- `make_splits(batch, *, seed=SPLIT_SEED, ...)` → `Splits`: four boolean masks
  (`scene_train/test`, `zenith_train/test`) plus the held-out scene indices.
- `select(batch, mask)` → a subset batch, for M3/M4 to train and score on.
- Constants: `ELASTIC_X = 1`, `ZENITHS = (0, 30, 60)`, `N_SCENES = 3320`,
  `B_P_EXPECTED = (0.004, 0.03)`, `SPLIT_SEED = 23`, `TEST_FRACTION = 0.2`,
  `HELD_OUT_ZENITH = 60`.

**Key decision — one flat sample axis.** The batch stacks `n_zenith × n_scene =
9960` samples along a single leading axis, so every leaf shares the batch shape
and `jax.vmap(f, in_axes=0)` works with no per-field `in_axes`. `scene` and
`geometry.theta_s` label each sample, which is what makes both the per-zenith
metrics and the splits expressible as boolean masks.

**Key decision — the split is by *scene*, not by sample.** Each water body appears
three times (once per zenith). Splitting per sample would put the same IOPs in
both train and test at different sun angles, and every held-out number after that
would be optimistic. `make_splits` draws scenes and then expands to a sample mask;
a test asserts the train and test scene sets are disjoint. This is the property the
whole M4 acceptance gate rests on, so it is tested on a **synthetic** batch too and
therefore runs in CI, without the dataset.

**Key decision — `L23Batch` is deliberately *not* a registered pytree.** It is an
analysis container, and `scene` is host-side integer metadata that has no business
being traced or differentiated. The model inputs it holds are pytrees; the box
around them is not. A test pins that.

**Key decision — `bb_w`/`bb_p` come from the file, not from `conventions`.** The
loader uses `bb_w = bb − bbnw` and `bb_p = bbnw`, so a batch is exactly what L23
says with no convention drift. A test asserts the loader's `bb_w` agrees with the
embedded `BB_W_L23` table, closing the loop between the two modules — at `rtol =
1e-5`, and the reason is instructive: L23 stores float32, and the two paths differ
only in *where* the subtraction happens (the table was extracted with float32
arithmetic; the loader upcasts to float64 first). In the red tail, where `bb_w ≈
3e-4`, that shows as up to **3.4e-6 relative** disagreement on ~0.1% of elements.
Both are inside the reference data's own precision, so the tolerance follows
float32 rather than pretending to a precision the netCDF does not carry.

**`B_p` is reported, never clipped.** `load_batch` *warns* if `B_p` leaves
`B_P_EXPECTED`; it does not raise and does not clamp, because silently squashing it
would hide a change in the reference data.

### 3.2.1 Measured properties of the L23 elastic release

Answering the question prompt 2 raised — is the `B_p` range assert safe outside
440 nm? — and a few things found alongside. Each has a test.

| Property | Measurement |
|---|---|
| `B_p` range, all bands & zeniths | **[0.01026, 0.01800]** over 268,920 values |
| Inside design's ~[0.004, 0.03]? | **100%** — no UV or far-red failure |
| `bnw` minimum | 6.1e-3, so `B_p = bbnw/bnw` never divides by ~0 |
| `B_p` vs λ | **varies** within a scene (0.0134 at 350 nm → 0.0125 at 750 nm), so it is carried as a spectrum |
| IOPs across the three zenith files | **bit-identical** — the same 3320 water bodies, illuminated three ways |
| `Rrs(30°)/Rrs(0°)` | median **0.990** |
| `Rrs(60°)/Rrs(0°)` | median **0.949** |

Two consequences worth carrying forward.

**The range assert is safe at every wavelength**, so it needs no
wavelength-dependent escape hatch — the concern prompt 2 flagged does not
materialise. Tested per band, not just globally, since a narrow band-specific
excursion would otherwise hide inside the global min/max.

**L23 covers a narrow slice of phase-function space.** `B_p` spans a factor ~1.75
(0.0103–0.0180) where the design's nominal band spans ~7. So "explicit
phase-function dependence" is only weakly exercised before M5's HydroLight runs
vary it properly — an honest limit on what the week-1 prototype can demonstrate,
recorded now rather than discovered at M5. The `Rrs`-vs-zenith numbers are the
flip side: a ~5% effect at 60° *is* real signal, and standard Gordon has no
solar-zenith dependence at all, which is precisely what the M3/M4 comparison
exploits.

### 3.3 Tests

**`robust/tests/test_conventions.py`** — 27 tests.

- *Round trip*: `Rrs→rrs→Rrs` at **float32 to 1e-6** and at **float64 to
  1e-12**, plus the reverse direction. Measured errors are 2.0e-7 and 2.6e-16,
  so the float32 gate has ~5× of headroom — asserted in both regimes precisely
  so nobody later tightens the float32 one into a test of the dtype.
- *Agreement with BING*: `A_RRS`/`B_RRS` equal `bing.rt.A_Rrs`/`B_Rrs`, under
  `importorskip` since CI installs a lean set. Fixing the constants only buys
  anything if the package sharing `rrs` agrees, so it is asserted, not commented.
- *Differentiability*: both conversions and `bb_w` survive `jit` and `grad`, with
  the sign of each derivative checked (`bb_w` falls toward the red).
- *The pole*: `rrs_to_Rrs` diverges just below `RRS_POLE` and goes negative past
  it.
- *Grid*: shape/ends/spacing, `canonical_wave()` follows `jax_enable_x64`, and a
  `needs_l23` golden check that `WAVE` **is** L23's `Lambda`, not a lookalike.
- *`bb_w`*: positive, monotone, fitted slope λ^-4.2 within a sanity band of
  Morel's -4.32; exact on the grid; interpolates at midpoints and *clamps*
  outside 350–750 nm rather than extrapolating; two `needs_l23` golden checks
  (matches `bb − bbnw`; is scene-independent).
- *Validators*: each rejects its failure mode (wrong length, shifted grid, wrong
  spacing; negative/NaN/inf IOPs; negative, non-finite, and beyond-the-pole
  `rrs`) and accepts valid input. The shifted-grid test also asserts the error
  message reports the offset, since a validator that says only "bad grid" costs
  more time than it saves.

**`robust/tests/test_types.py`** — 32 tests. Because the point of these types is
that they are pytrees, most of the suite is JAX behaviour rather than attribute
access.

- *Pytree mechanics*: leaf counts (3 for `IOPs` — the properties are not leaves),
  frozen-ness, `dataclasses.replace`, `tree_map`, `jit`, `vmap`, and all three
  containers through one traced call in `forward`'s argument order.
- *`grad` returns the container*: `jax.grad` of a scalar of an `IOPs` is an
  `IOPs`, with `∂/∂a < 0` and `∂/∂bb_p > 0` — sensitivities stay labelled instead
  of arriving as an anonymous flat vector.
- *`from_total_bb`*: splits water off correctly, broadcasts so `vmap(in_axes=0)`
  needs no custom `in_axes`, and — the documented failure mode — produces a
  negative `bb_p` when handed *non-water* `bb`, which `validate()` then catches.
- *Extensibility*: a local M5-shaped `PhaseParams` variant with an extra optional
  field is pushed through `jit` and `grad`, so the design's extension promise is
  exercised rather than merely written down.
- *Validators*: shape mismatch, non-finite, wrong grid length; `B_p` outside
  `(0, 1]`; out-of-range angles per field; negative wind. Plus one test that pins
  a **blind spot** rather than a guarantee: 30° expressed in radians is 0.52,
  which sits inside `[0, 90]`, so the range check *cannot* detect that mix-up. It
  is recorded so nobody relies on protection that is not there.

**`robust/tests/test_l23.py`** — 36 tests, split deliberately in two.

*Logic tests run everywhere* (20), on a synthetic batch built in the test module
with no netCDF access: container shapes and `validate` failure modes; the
scene-split fraction, complementarity, determinism-per-seed, and **no-leakage**
property; the zenith hold-out; `select` correctness and its mask errors; the `B_p`
warning firing without clipping. Putting the split logic on a synthetic batch is
the point — the splits *are* the M4 gate, so they must be covered on machines
(CI included) that have no dataset.

*Data tests carry `needs_l23`* (16) and pin the measurements above: shapes and
grid; `a, bb ≥ 0` and `Rrs > 0`; `B_p` inside the design band **per wavelength**;
the observed `B_p` extremes; `B_p` varying with λ; the loader's `bb_w` against the
`conventions` table; IOPs identical across zeniths; `Rrs` falling with zenith at
the measured ratios; `scenes=` subsetting; and the splits sized on the real 3320.

Two independent golden checks, because they fail for different reasons. One
**re-reads the netCDF** and compares row by row, so a transposed axis, an
off-by-one in the scene labels, or a mis-ordered zenith concatenation shows up.
The other **pins the absolute numbers** (`Rrs(440, scene 0, 0°) = 8.5333e-03`,
etc.), which the first would not catch if the underlying release changed.

### 3.4 Notebook

`notebooks/RT/rt_elastic_coding_2.ipynb` — 23 cells, executed, three figures.
Organised around the four M1 *decisions* rather than the call signatures, and
deliberately not repeating M0's JAX material: why the fitting space is `rrs`; why
`bb_w` stays apart from `bb_p`; what `B_p` looks like in the reference data; and
what the two held-out splits protect against.

Two things the notebook produced that the code alone did not say:

- **The water/particle split matters more than expected.** For the median L23
  scene, pure water contributes **~72% of total backscatter at 400 nm**, ~50% at
  550 nm, and still **~29% at 750 nm** (across scenes, 37–87% at 400 nm). So
  `bb_w` is not a small correction to be absorbed into `bb` — over much of the
  spectrum it is the *larger* term, which is the quantitative case for keeping the
  split explicit.
- **The `rrs` fitting space is not cosmetic.** The true conversion sits **6% below
  a linear rescaling at `Rrs` = 0.02 and 14% below at 0.05**, so a relative error
  in `Rrs` space is not the same relative error in `rrs` space — which is why the
  design's protocol specifies rRMS in `rrs`.

Figures: (1) the `Rrs↔rrs` departure from linearity, and the pole on a log axis
showing it sits more than a decade beyond the ocean range; (2) `B_p` percentiles
per wavelength against the design band — the visual answer to "does the range hold
outside 440 nm?" *and* to "how much of the band does L23 actually cover?";
(3) the two splits, with the random hold-out drawn as interleaved spectra and the
zenith hold-out drawn as `Rrs(θ)/Rrs(0°)`, where the 1.0 line is exactly what
standard Gordon assumes.

### 3.5 Results

`pytest -q` → **117 passed** (12 M0 + 27 conventions + 32 types + 46 L23). With
`$OS_COLOR` unset: **100 passed, 17 skipped** — every skip is a full-release
`needs_l23` test; the loader, splits, and `select` all still run in CI against the
committed fixture. `ruff check robust/` and `ruff format --check robust/` clean.

## 4. M2 — ZTT analytic backbone (JAX)

**Goal.** A differentiable `Rrs_ZTT` with the backward VSF explicit, plus the
analytical benchmark it has to beat.

### 4.1 Task status

| # | Task | Status |
|---|------|--------|
| 1 | `baselines.py` — standard Gordon in JAX + shared `rrms`; reproduce the published ladder | ✅ done |
| 2 | `ztt.py` — transcribe the ZTT forward relation | ✅ done (µ∞ via TT2017; see below) |
| 3 | `test_ztt.py` — paper reference case, gradient gate, rRMS report | ✅ done |
| 4 | `notebooks/RT/rt_elastic_coding_3.ipynb` — the M2 explainer | ✅ done |

### 4.2 Modules added

**`robust/rt/baselines.py`** — the comparison models, standard Gordon first.
`G1_GORDON = 0.0949`, `G2_GORDON = 0.0794` (fixed, not fitted), `rrs_gordon` and
`Rrs_gordon`.

**Key decision — Gordon is not a fallback, it is a deliverable.** The coding plan
lists a Gordon-in-JAX backbone as the *de-risking* option if ZTT proves ambiguous.
But M3's gate is "hybrid beats standard Gordon" and M4 scores against
Gordon/PR05/O25, so it is required either way; building it first costs nothing and
makes the de-risk branch free. Placed in its own module (rather than inside `ztt.py`
or `validation.py`) so PR05 and O25 can join it at M4 — the coding plan's layout has
no home for comparison models, so this is an addition to it.

**Gordon takes `forward`'s signature and ignores two arguments.** `phase_params`
and `geometry` are accepted and discarded. That is not a shortcut but the model's
defining limitation, and keeping the signatures interchangeable lets M4 score every
model in one loop. Two tests assert the blindness rather than leaving it as a
docstring claim, including one showing that Gordon returns *bit-identical*
predictions at 0°/30°/60° while the reference `Rrs` does not.

**`robust/rt/validation.rrms` landed early.** The whole point of the metric is that
one definition is shared — the number in the M2 log, the M4 table, and the synthesis
figures must be the same quantity or the comparisons are meaningless. So
`rrms(truth, pred, axis=None)` = `100·sqrt(mean(((pred−truth)/truth)²))` lives in
`validation.py` from M2 rather than being written twice. It is pure JAX and
differentiable, so it can double as M3's training loss.

**`robust/rt/ztt.py`** — the Twardowski & Tonizzo (2018) model transcribed into
JAX, every function naming the equation it implements.

| Term | Equation | Status |
|---|---|---|
| scattering angle ψ, Snell refraction | §2 after (2), §2.1 | ✅ |
| `Ψ_KLu(ψ) = 1 + F(ψ)` | (4), (6) + Table A2 `fA` | ✅ |
| `β(ψ)/bb` | (10) | ✅ |
| `βw(ψ)/bbw` | §2.3, deferred to Zhang 2009 | ✅ derived analytically |
| `b̃b` | (11) | ✅ |
| `µd = M⁺_d × M*_d` | (13)–(17) + Table A2 `e`, `m*_d` | ✅ (µw is the **in-water** cosine — see §4.4) |
| `f_L(ψ, λ)` | (31) + Table A3 (91 values) | ✅ |
| `Pbb,ST(ψ)` | §4.2, from S&T (2009) | ✅ (their Table 2, `a3` typo corrected) |
| **`µ∞`** | **(8)** | 🟡 structure only; TT2017 stands in |
| assembly | (12) | ✅ |
| Raman | (18) | n/a — elastic scope |

**Equation (8)'s coefficients are missing from the paper — resolved via the
authors' own antecedent.** Equation (8) says "Coefficients m are provided in
Appendix A, Table A2"; Table A2 as printed covers Equations (3), (4), (16), (17)
and runs from `m*_d,8` straight into Table A3. A full-text search of all 30 pages
finds `m1`/`m16` only inside Equation (8) itself, and the MATLAB code cited at
ioccg.org is not there.

The stand-in is **Twardowski & Tonizzo (2017)**, *Optics Express* **25**(15),
18122 — reference [40], the study the 2018 text says Equation (8) "extended ... to
include near zero bb/a and increased resolution in η_bb". Its **Table 1** gives
`µ∞ = p0 + p1 log10(bb/a) + p2 log10²(bb/a)` at six discrete `η_bb`; the three
coefficients are interpolated in `log10 η_bb` to recover the 2-D surface, which
keeps it differentiable. Transcribed as `mu_infinity_tt2017` and used by `rrs_ZTT`
whenever Equation (8) coefficients are absent.

Table 2's alternative quartics were rejected: they reach `µ∞ = 1.35` at
`bb/a = 1e-4`, which is unphysical (µ∞ ≤ 1), and carry no `η_bb` dependence.
Table 1 stays in (0.63, 0.98] across L23. Note L23 reaches `bb/a ≈ 0.31` against
the fit's 1e-1 upper bound, so the brightest scenes extrapolate.

`mu_infinity` still implements Equation (8)'s exact structure and **requires** the
sixteen coefficients, so passing `mu_inf_coeffs=` restores the published 2018 model
the moment they arrive (JXP has emailed the authors). **Report present results as
"ZTT with the TT2017 µ∞", never as the 2018 model.**

**Two independent checks that the transcription is right.**

- **The paper's own worked example reproduces exactly.** §2.1 states "for θs' = 60°,
  θs will be 40.3° and ψ will be 139.7° for nadir viewing". The code gives
  **40.26°** and **139.74°**. That exercises Snell refraction, the scattering-angle
  formula, *and* the nadir convention (θv = 180° in the paper, 0° here) — the exact
  chain where a reversed convention would produce a plausible but wrong BRDF.
- **The water phase function matches its independent citation.** The paper defers
  `βw(ψ)` to Zhang et al. (2009), whose only available implementation
  (`ocpy.water.scattering.betasw_ZHH2009`) raises "THIS IS NOT SUCCESFULLY
  CONVERTED YET". Its shape is not in doubt, so it is derived here from
  `βw ∝ 1 + f cos²ψ`, `f = (1−δ)/(1+δ)`, normalized over the backward hemisphere:
  `βw(ψ)/bbw = (1 + f cos²ψ) / (2π(1 + f/3))`. At ψ = 180° that gives **0.2342
  sr⁻¹** against the **0.23 sr⁻¹** quoted in the synthesis (§3.5, citing Zhang 2009
  and this paper); the analytic normalization also matches numerical integration
  exactly. Only the shape is needed — Equation (10) multiplies by `bbw`, so the
  unknown `βw(90°)` cancels.

Other sanity values, all inside the paper's stated ranges: `f_L(180°, 440 nm)` =
1.057 (paper: natural range 1–1.12, Zaneveld's constant 1.05), `Ψ_KLu` = 1.024 at
ψ = 180° rising to 1.315 at 134°, `H(30°)` = 0.31 (Morel & Prieur assumed 0.4).

**`Pbb(ψ)` was an input, and is now supplied.** Sullivan & Twardowski (2009),
*Appl. Opt.* **48**(35), 6811, tabulate the measured average particulate backward
phase function (their Table 1, 90-170°) and fit it with a fourth-order polynomial
(Table 2). Both are transcribed as `P_bb_sullivan`, which `rrs_ZTT` now uses by
default — the paper's own best-performing choice (§4.2: "errors increase by only
~0.3%").

**Their published `a3` is a typo.** Table 2 prints `8.007E−02`; at ψ = 140° that
term alone would contribute ~1570 against a tabulated value of 0.137. Refitting
Table 1 independently here gives `a3 ≈ 7.79e-4` while reproducing the other four
published coefficients closely (5.65e-9 vs 5.885e-9; −3.41e-6 vs −3.526e-6;
−7.98e-2 vs −8.150e-2; 3.215 vs 3.266), so the intended value is **8.007E−04**.
With that correction the published fit matches Table 1 to 0.003 absolute,
consistent with its claimed "<0.5%". Table 1 stops at 170°, so nadir viewing
(ψ = 180°) extrapolates to 0.153 sr⁻¹ — an independent refit gives 0.156, so it is
well constrained.

**The remaining planning note.** The paper is explicit (§2.9) that four
parameters "must be provided": `bbp`, `apg`, `Pbb(ψ)`, `b̃bp`. Three already come
from M1's types (`IOPs`, and `B_p` *is* `b̃bp`); `Pbb(ψ)` is the fourth and is passed
by the caller. Its best-performing form is the constant `Pbb,ST(ψ)` of Sullivan &
Twardowski (2009) — tabulated in *their* paper, not this one. Worth noting for
planning: **adding `Pbb` to `PhaseParams` is exactly what the design's M5 "promote
phase_params to the ZTT backward-VSF parameterization" means**, so M5's scope is now
concrete.

### 4.3 Tests and gates (task 3)

`robust/tests/test_ztt.py` — 28 passing tests plus one strict `xfail`.

**(i) Paper reference cases.** The strongest is §2.1's worked example: "for
θs' = 60°, θs will be 40.3° and ψ will be 139.7° for nadir viewing" → the code
gives **40.26°** and **139.74°**. One assertion covers Snell refraction, the
scattering-angle formula, and the nadir convention together. Also pinned: the water
phase function against its independently quoted **0.23 sr⁻¹** (and its normalization
against numerical integration), `f_L` inside the paper's stated natural range
1–1.12, Table A3's 91 values, `Ψ_KLu` rising from 1.024 at ψ=180° to 1.32 at 134°,
`µd` inside the paper's quoted 0.79–0.94 band, and TT2017's µ∞ reproducing its own
six tabulated rows exactly.

**(ii) The gradient gate — passes.** `jax.grad` against central finite differences
for **`a`, `bb_p`, `B_p`, and `theta_s`**, under `jax_x64` with dtypes pinned on the
arrays, agreeing to `rel=1e-6`. Step sizes are scaled per variable (`a` is O(0.1),
`bb_p` O(1e-3)) since one global `h` cannot suit all four. `jax.grad` over the
container also returns a labelled `IOPs` with the right signs. This is the hard gate
from M2 onward and it is green.

**(iii) Accuracy is reported, not gated** — see §4.4.

### 4.4 Results — ZTT beats Gordon at every zenith, after one real bug

Standalone rRMS in `rrs` space (%), **ZTT with the TT2017 µ∞ and the Sullivan &
Twardowski (2009) `Pbb,ST(ψ)`**, against standard Gordon on the full 3320-scene
L23 set (bold = better):

| λ [nm] | ZTT 0° | Gordon 0° | ZTT 30° | Gordon 30° | ZTT 60° | Gordon 60° |
|---|---|---|---|---|---|---|
| 400 | 5.03 | **2.49** | 4.53 | **2.10** | 7.10 | **4.81** |
| 450 | 5.27 | **2.91** | 4.11 | **2.42** | 6.69 | **4.41** |
| 500 | **3.32** | 3.67 | 3.73 | **3.06** | 8.97 | **4.58** |
| 550 | **3.90** | 4.88 | 7.13 | **4.46** | 11.71 | **6.65** |
| 600 | **3.62** | 6.45 | **4.50** | 6.69 | **7.91** | 10.02 |
| 650 | **3.99** | 7.65 | **3.99** | 8.16 | **7.00** | 11.78 |
| 700 | **4.27** | 9.04 | **3.50** | 9.71 | **6.27** | 13.47 |

**Overall, ZTT wins at all three zeniths**: 4.30 vs 6.02 (0°), 4.70 vs 6.20 (30°),
8.09 vs 9.01 (60°). The pattern is the interesting part — Gordon is better in the
blue and degrades steadily toward the red (2.49% → 9.04% at nadir) while ZTT stays
flat at 3–5%, crossing over near 500–550 nm. An analytic model with an explicit VSF
holds up where a `u`-only polynomial cannot.

**The bug, and how it was found.** The first run of this table had ZTT at 21–25%
rRMS at 60° and predicting `rrs` *increasing* with solar zenith, where L23 has it
falling. The cause was a transcription error in `Md_plus`: the paper's `µw` is the
cosine of the **in-water** solar zenith — Equation (13) writes `µw = cos(θs)`,
unprimed, and §2 fixes unprimed angles as in-water — while `H` and `P3` in the same
expression take the *primed* above-water angle. Using the above-water cosine
throughout inverted the zenith trend and cost ~13 percentage points of rRMS at 60°.

**What is worth recording is how the wrong answer nearly survived.** Before finding
it, a diagnostic had already convinced me the cause was the missing `Pbb(ψ)`:
fitting one constant `P_bb` per zenith gave 0.148 / 0.134 / 0.092 at
ψ = 180° / 158° / 140° — monotonically falling away from backscatter, which is the
correct physical shape, with two of the three inside the literature's 0.12–0.16
sr⁻¹. It looked like confirmation. It was the fit absorbing the µd error into the
one free parameter available.

What actually settled it was an **independently quoted number**: §2.7 states µd runs
0.79–0.94 for sun angles 8°–62°. The above-water cosine gives 0.573 at 62°, far
outside; the in-water cosine gives 0.792 and 0.936, reproducing both endpoints. A
quoted constant discriminated where a physically plausible fit did not — the lesson
being that a free parameter fitted against the same data cannot diagnose a bug in
that fit. Both are now tests.

**Still imperfect, and pinned as such.** ZTT over-predicts the zenith effect: the
60°/0° ratio is **0.855** against L23's **0.949** — right sign, roughly three times
too strong in its departure from unity. A test pins the current value so it cannot
drift silently, and this is precisely the kind of structured residual M3's emulator
exists to absorb.

**Outstanding.** Equation (8)'s `m1..m16` (JXP has emailed the authors); until they
arrive, results are *ZTT with the TT2017 µ∞*, and `mu_inf_coeffs=` restores the
published 2018 model in one line.

### 4.5 Notebook

`notebooks/RT/rt_elastic_coding_3.ipynb` — 20 cells, executed, three figures.
Organised around the physics rather than the API: why an explicit VSF buys anything
over a `u`-only model; what was transcribed and what the papers failed to supply;
the bug and how it was caught; ZTT against Gordon; the gradient gate.

- **Figure 1** puts the water and particle backward phase functions on one axis.
  They cross: at 180° water returns **0.234** sr⁻¹ of its `bb` toward the sensor
  against particles' **0.153** — a factor 1.5 — which is the physical cause of the
  non-univocality notebook 2 showed empirically. The shaded band marks the only
  slice L23 reaches (ψ = 140–180°).
- **Figure 2** is the rRMS ladder per zenith, ZTT vs Gordon, three panels. It shows
  the crossover and the shape: Gordon better in the blue, degrading toward the red;
  ZTT flat at 3–5%.
- **Figure 3** is the gradient gate as a step-size sweep for all four inputs, with
  the gate line and the two steps quoted in the text.

Two things the notebook surfaced that the code had not:

- **No single finite-difference step clears the gate for all four inputs.** At
  `h = 1e-6` the three IOP-like variables sit at 1e-10 or better while `theta_s`
  misses at 1.3e-6; at `h = 1e-3` `theta_s` is superb at 3e-10 while the others fail
  by 4e-5 to 7e-3. `theta_s` is O(30) and the others O(1e-3)–O(0.1), so the same
  absolute step is a wildly different relative perturbation. This is why the test
  suite parameterises the step per variable.
- **A step larger than the variable can leave the physical domain.** For `bb_p`
  (O(3e-3)), steps ≳ 3e-3 drive it negative and the model returns NaN. A first pass
  at the figure let `argmin` select one of those NaNs as the "best" step, quoting
  5e-3; the sweep now masks non-finite results and reports how many steps were
  invalid. Worth remembering for M4's gradient protocol: an invalid step is not an
  accurate one.

### 4.6 Results — the Gordon benchmark

**The JAX implementation reproduces the synthesis figure script exactly.** Standard
Gordon rRMS per wavelength at Y = 0, versus `context/RT/fig_rrms_ladder.csv`:

| λ [nm] | 400 | 450 | 500 | 550 | 600 | 650 | 700 |
|---|---|---|---|---|---|---|---|
| published [%] | 2.4948 | 2.9092 | 3.6714 | 4.8786 | 6.4499 | 7.6535 | 9.0418 |
| this code [%] | 2.4948 | 2.9092 | 3.6714 | 4.8786 | 6.4499 | 7.6535 | 9.0418 |

Agreement is to better than 1e-5 percentage points at all seven wavelengths — an
independent NumPy implementation and this JAX one agree, so the metric, the
`Rrs→rrs` conversion, `u`, and the coefficients are all consistent.

**Per-zenith, and this is where the expectation was wrong.** The prompt predicted
Gordon's error would simply grow with solar zenith. It does not:

| λ [nm] | 0° | 30° | 60° |
|---|---|---|---|
| 400 | 2.49 | **2.10** | 4.81 |
| 550 | 4.88 | 4.46 | 6.65 |
| 700 | 9.04 | 9.71 | 13.47 |

60° is much the worst everywhere (roughly 1.5–2× the nadir error), but **30° is
*better* than nadir in the blue** — the fixed Gordon coefficients happen to suit
~30° better than 0° below ~550 nm. So the honest statement is "60° is the clear
loser", not "error grows with zenith".

That has a consequence for how M4's result should be read: the geometry hold-out is
*exactly* the angle where Gordon is weakest, so a hybrid win there is partly a win
against a baseline evaluated outside its best geometry. Worth stating plainly rather
than banking as a clean victory.

### 4.7 Tests — task 1 (baselines)

`robust/tests/test_baselines.py` — 19 tests. `rrms` known-answers (a uniform 10%
overprediction scores 10%), its relative-not-absolute property (equal relative
errors on 2e-2 and 2e-5 score identically — the reason the design specifies a
relative metric), axis reduction for the per-λ ladder, and `jit`/`grad` safety.
Gordon: the algebra spelled out independently, coefficient values, `Rrs`/`rrs`
consistency, batching, `jit`/`grad` with derivative signs, the `forward`-signature
call, and the geometry/phase-function blindness. Against data: three
fixture-backed tests that run in CI (including pinned per-zenith rRMS on the
50-scene subset), and three `needs_l23` tests — the ladder reproduction, the
60°-is-worst asymmetry at 400/550/700 nm, and the per-λ ladder shape. One test also
guards the reference CSV itself, since a silently missing or malformed reference
would make the gate vacuous.

## 5. M3 — Residual emulator + hybrid

**Goal.** The learned half: a small Flax MLP trained (Optax) on the residual
`rrs_L23 − rrs_ZTT` over the M1 train split only, and the public `forward()`
assembling `Rrs_ZTT + ΔRrs` behind the `mode` flag — the first trained,
end-to-end differentiable forward model.

### 5.1 Task status

| # | Task | Status |
|---|------|--------|
| 1 | `emulator.py` — Flax MLP residual emulator + Optax training | ✅ done |
| 2 | `hybrid.py` — `forward()`; gates in `test_hybrid.py` | ✅ done |
| 3 | `notebooks/RT/rt_elastic_coding_4.ipynb` — the M3 explainer | ✅ done |
| 4 | PR-review pass (PR #11) | ✅ done |
| 5 | Hand-off edit to `rt_elastic_coding_prompt_5.md` (M4) | ✅ done — that doc's §M4 is the hand-off |

**Branch for JXP** — all on `rt-elastic-prototype`, since committed:
`robust/rt/emulator.py` and `robust/rt/hybrid.py` (both were stubs),
`robust/tests/test_emulator.py`, `robust/tests/test_hybrid.py`,
`design/py/train_emulator.py`, `robust/rt/files/emulator_l23.npz`,
`notebooks/RT/rt_elastic_coding_4.ipynb`, plus modifications to `setup.py` and
`robust/tests/test_env.py`.

### 5.2 Modules added

**`robust/rt/emulator.py`** — the residual emulator. Public surface: `FEATURES`
(seven, in order: `log10_u`, `eta_bb`, `B_p`, `wave_nm`, `cos_theta_s`,
`cos_theta_v`, `cos_dphi`), `EmulatorConfig` (`hidden=(16,16)`, `delta_max=0.5`,
`penalty=0.02`, `learning_rate=3e-3`, `steps=3000`, `seed=23`, `eval_every=100`),
`LINEAR_CONFIG` (`hidden=()` — the baseline), `Emulator` (a registered pytree:
`params`/`mean`/`std` are leaves, `config` is static, plus `domain` — §5.5),
`History`, `features()`, `fit()`, `fit_l23()`, `save()`/`load()`,
`DEFAULT_WEIGHTS`, `load_default()`.

Four decisions shape the module; each is a measurement or a proof, not a taste
(the full arguments live in the module docstring):

1. **The correction is relative.** The net emits a dimensionless `δ(λ)` and
   `Δrrs = δ · rrs_ZTT` — still additive as the design specifies, but the target
   is O(1) rather than spanning four decades (`rrs` runs 2.5e-2 in the blue to
   6e-6 in the red). Measured `|δ|` rms **6.44%**, against the residual's own
   measured **5.52%** sd: the emulator corrects the residual, it does not add a
   large correction that partly cancels.
2. **The feature set is provably complete, not a guess.** `rrs_ZTT` is
   *scale-invariant* — scaling `(a, bb_w, bb_p)` by k=10 moves it **8.8e-15**
   relative, and a test pins that — so the backbone sees its inputs only through
   ratios, and `(u, η_bb)` invert back to `(a : bb_w : bb_p)` exactly. Absolute
   magnitudes are therefore deliberately absent.
3. **λ and `cos θ_s` are first-class** — they carry the two structures M2
   measured in the residual (the zenith offset and the 550 nm hump).
   Standardisation statistics come from the **train split only** and live inside
   the `Emulator`, because a train/inference mismatch is silent.
4. **Bounded by construction.** `δ = delta_max·tanh(·)`; a soft size penalty in
   the same percent units as the loss; and a **zero-initialised output layer**,
   so an untrained hybrid *is* the backbone and every reported gain is a gain.
   `tanh` rather than `relu` because M3's gate is a finite-difference check and
   a relu kink breaks central differences.

One structural choice on top: the emulator is **pointwise in λ** — one shared
network per wavelength, mirroring the backbone's own locality — so it is defined
on any wavelength grid, not just the canonical 81 bands.

**`robust/rt/hybrid.py`** — the public interface: `forward()` (returns `Rrs`),
`rrs_forward()` (returns `rrs`, the scored quantity), `MODES`, and
`DomainWarning` (§5.5). What `mode="emulator"` does and does not mean is an M4
interface question — §5.7.

**`design/py/train_emulator.py`** — the real training run (~60 s), kept outside
the test suite for the same reason PAB's MCMC is; `--dry-run` and `--out` flags.

**`robust/rt/files/emulator_l23.npz`** — **6.5 kB of trained weights,
committed**, so `forward()` is a trained model out of the box and CI exercises
the real thing. `setup.py` gained `package_data` for `robust/rt/files/*.npz` and
`robust/tests/files/*.npz`, without which an installed copy would import fine
and then fail at the first `forward(mode='hybrid')`.

### 5.3 Tests and gates (task 2)

`robust/tests/test_emulator.py` — 29 tests. `robust/tests/test_hybrid.py` — 22
tests. `test_env.py`'s `test_unimplemented_stubs_raise` was replaced by
`test_no_stubs_remain` — `forward` was the last stub on its list, exactly as
`ztt.Rrs_ZTT` had been removed from it at M2.

**The M3 gate, strengthened.** The coding plan's gate ("hybrid beats standard
Gordon on the train split at all three solar zeniths") was already satisfied by
ZTT alone, so an emulator outputting exactly zero would have passed it. It was
strengthened to **beat `mode="ztt"`** at all three zeniths, with the reduction
reported as a number. That is Q5 in prompt 4 and is still **unanswered by JXP**;
the stronger test is what is implemented. Measured by the gate — a deterministic
400-step toy fit on the committed 50-scene fixture, train split, so it runs in
CI — rRMS in `rrs` space:

| zenith | ZTT | hybrid | Gordon |
|---|---|---|---|
| 0° | 4.154% | **0.527%** | 5.268% |
| 30° | 3.899% | **0.525%** | 5.533% |
| 60° | 7.409% | **0.542%** | 8.623% |

**Other gates in `test_hybrid.py`:**

- `mode="ztt"` reproduces `ztt.rrs_ZTT` **bitwise**, so the flag cannot silently
  change the physics.
- **Additivity is exact in `rrs` space and violated by 1.28e-4 sr⁻¹ in `Rrs`
  space** — the air-water interface is non-linear, which is why scoring happens
  in `rrs`.
- **The gradient gate passes through the full hybrid.** `jax.grad` vs central
  finite differences through the emulator, under float64 with per-variable steps
  (the M2 lesson): `a` 2.7e-9, `bb_p` 6.8e-11, `B_p` 1.7e-9, `theta_s` 5.4e-10
  (steps 1e-6, 1e-9, 1e-8, 1e-3; tolerance 1e-6).

### 5.4 Results — the hybrid on the full L23 batch

rRMS (%) in `rrs` space, full 9960-sample batch, scene split:

| model | train | held-out scenes | held-out scenes @60° |
|---|---|---|---|
| Gordon | 7.21 | 7.21 | 9.01 |
| ZTT backbone | 5.95 | 5.93 | 8.11 |
| hybrid, linear (8 params) | 2.57 | 2.54 | 2.48 |
| **hybrid, MLP(16,16) (417 params)** | **0.30** | **0.30** | **0.32** |

Held-out equals train to two decimals — 417 parameters against ~645k training
rows (7968 samples × 81 λ). MLP(32,32) reached only 0.27%, confirming the
design's "start small". **The linear baseline is the honest yardstick**: 2.57%
means the MLP's nonlinearity earns its place by ~8×, not the ~20× over the
backbone that a baseline-free presentation would suggest.

**Throughput** (jitted, CPU, 9960×81): the hybrid costs **≈ 4.8× the backbone** —
measured 17.1 ms against 3.5 ms (47 vs 228 M sample·λ/s) in notebook 4's run, and
14–15 ms against ~3 ms in others; wall-clock wanders ~20% between runs on this machine,
so the *ratio* is the reproducible number. Gordon is 0.3 ms. The learned half is
therefore the majority of the cost — it evaluates a 417-parameter network at each of
806,760 sample·λ points — but the hybrid does not collapse the analytic model's speed
advantage over calling an RT solver.

### 5.5 The open problem — geometry extrapolation is not reproducible

**This is M4's main risk.** The emulator interpolates superbly, but trained on
0°/30° only and asked for the unseen 60°, MLP(16,16) scores ~0.24% in sample
and, over the seeds {23, 1, 7, 101, 2024}: **4.7 / 8.4 / 7.8 / 5.4 / 12.2%** —
a 7.6× spread whose median, 7.75%, barely improves on ZTT's 8.09% there, and
whose worse half is beaten by Gordon's 9.01%. The cause: `cos θ_s` spans
[0.866, 1.0] in that training set while 60° needs 0.5, so every `tanh` unit is
outside its fitted range and the initialisation decides the answer. The
**linear** model gives up a lot in sample (2.40%) but is stable at **6.16%**,
beating both references — its inability to bend is what saves it.

**JXP's decision (Q6, answered): report and defer.** Extrapolating to 60° is a
stretch goal; trusted outputs at that angle can be used if we get them; and the
emulator will not be used at larger angles without warning the user. That
decision is implemented, not just noted: `Emulator.domain` carries the
per-feature train min/max with the weights, and `hybrid.DomainWarning` is raised
whenever a mode that uses the emulator is evaluated outside the trained range.
The check is a boundary check (concrete values), so it is skipped under
`jit`/`grad` — deliberately, and documented.

**A wrong inference caught before it shipped** — the record keeps M2's analogous
lesson, so here is M3's. A linear skip path (`δ_raw = W·x + MLP(x)`) appeared to
fix the extrapolation problem — 11.57% without it, 5.40% with — and was nearly
adopted on that comparison. But the two runs also differed in Flax parameter
*names*, which changes PRNG folding and hence the initialisation, so
architecture and seed had moved together. A seed sweep with the architecture
fixed showed the skip is no better (median 9.20% vs 7.75%, worst case 25%), and
it was removed rather than shipped as a knob justified by a fluke.

### 5.6 Two bugs found and fixed

1. **Training NaN-ed on the first chunk.** Two deliberate choices collided: the
   output layer is zero-initialised so `δ ≡ 0`, and the size penalty is an RMS
   whose derivative `δ/(N·√mean δ²)` is 0/0 exactly there. Fixed with
   `_RMS_EPS = 1e-24` inside the square root — it puts a 1e-12-percent floor
   under the term, unmeasurable, and makes the gradient at δ=0 a clean zero. A
   regression test asserts `jax.grad` of the objective is finite at init.
2. **The domain check's traced-input guard was partial.** It inspected only
   `iops.a` and `geometry.theta_s`, so `jax.grad` w.r.t. `bb_p` or `B_p` alone —
   which is precisely what an inversion differentiates — left those two
   concrete, the guard reported "not traced", and `out_of_domain`'s `np.asarray`
   died with `TracerArrayConversionError` on the default code path. Now every
   leaf is inspected via `jax.tree_util.tree_leaves`. Verified by reverting the
   fix: the new parametrised regression test fails on exactly `bb_p` and `B_p`
   and passes with it.

### 5.6b The PR review (task 4) — PR #11

`gh` is not authenticated here; the public REST API serves the review comments.
**PR #11** (`rt-elastic-prototype` → `RT`, the M3 diff at commit `6dcaf63`) drew two
Bugbot findings, both in `design/py/train_emulator.py`, both real and both fixed. The
history: #10 (M2) was reviewed at `4d6c628` and found no new issues — though that is
not M2's final commit, so M2's last few commits remain unreviewed — and #9's single
finding (a `bb_p` zenith comparison that skipped 30°) had already been fixed during
M1, its replacement docstring citing PR #9.

1. **High — the weights were written before the round-trip check.** A failed integrity
   check reported an error with the previously shipped `emulator_l23.npz` already
   overwritten: the one file that `load_default()` and `forward(mode="hybrid")` depend
   on, destroyed by the very check meant to protect it. The save path is now
   `write_weights()`: the candidate goes to a temporary file *beside* the destination,
   is loaded back and required to reproduce the correction, and only then moves into
   place with an atomic `os.replace`. A `finally` removes the candidate on every exit,
   so a failed check leaves nothing behind either.
2. **Medium — the shipped emulator was whatever the training loop left in scope.**
   Reordering or trimming the two-fit loop would have persisted the 8-parameter
   **linear** baseline as the default weights, and nothing would have crashed: `load`
   restores the stored `config`, so `forward(mode="hybrid")` would have quietly used a
   model worth 2.57% instead of 0.30%. The script now collects results into a dict and
   selects the shipped one **by name** (`SHIPPED`), and refuses to write if its
   architecture is not the package default.

**Both fixes were demonstrated against what was reported**, not merely asserted. With
`load` monkeypatched to return a different model, `write_weights` returns status 1, the
destination is byte-identical to before, and no temporary file survives; with `load`
intact the same call writes and returns 0. Handed the linear baseline, the script's
guard refuses it, and the new test
`test_packaged_weights_are_the_default_architecture` fails on a linear file while
passing on the real one (417 parameters, `hidden=(16,16)`).

**The class fix, not just the instance.** Finding 1's class is *validating an artifact
only after it has replaced a known-good one*, and the repo had one other instance:
`l23.write_fixture` wrote straight onto `robust/tests/files/l23_small.npz` — the
committed fixture the entire suite runs on without `$OS_COLOR` — with no check that
the result loads. It now snapshots to a temporary file, loads it back through
`npz_reader` and `load_batch` (the real consumers) and validates the batch, then
replaces atomically. `test_write_fixture_reproduces_the_committed_snapshot` pins that
regenerating gives the committed bytes back exactly, so fixture and loader cannot
silently drift; the guard itself was demonstrated by forcing the verification to fail
and confirming the destination survived. Finding 2's class — *shipping whatever a loop
left behind* — is guarded durably by the architecture test, which holds on the file
however the file came to be, including a hand-copied one.

A side benefit of re-running the training script end to end: the regenerated weights
are **bit-identical** to the committed ones, which is independent confirmation of the
determinism claim in §5.2 (full-batch, unshuffled, one seed).

### 5.7 An interface question left open for M4

`mode="emulator"` returns the learned **correction term** `Δrrs`, not a
standalone learned model, because the emulator is parameterised as a relative
correction to the backbone. The design's "learned-only" comparison therefore
needs a differently trained network — one predicting `rrs` outright across four
decades — which belongs beside PR05 and O25 in M4's protocol rather than as a
flag on `forward`.

### 5.8 Notebook

`notebooks/RT/rt_elastic_coding_4.ipynb` — the M3 explainer, **executed** with
outputs (30 cells, 6 figures, ~5 min on the full batch; degrades to the committed
fixture without `$OS_COLOR`). House style and the CVD-validated categorical set from
notebooks 1–3, with the five seed replicates in one de-emphasised grey rather than five
hues — they are replicates, not five things to tell apart — and every series directly
labelled, since `#56B4E9` is below 3:1 contrast on white.

Eight sections. **§1 specifies the model itself**, stage by stage — the unfitted ZTT
backbone, the seven-feature map evaluated per wavelength, the train-split
standardisation, the 7→16→16→1 `tanh` MLP with its zero-initialised output, the
`δ = 0.5·tanh` bound, and the assembly `rrs = rrs_ZTT(1 + δ)` followed by the non-linear
interface — with the loss written out and the parameter inventory *counted from the
packaged weights* rather than asserted (417, and the three arrays that travel untrained:
`mean`, `std`, `domain`). It carries two figures: a dataflow schematic separating the
physics path from the learned half, and a term-by-term decomposition of one representative
60° water body showing the correction landing on the backbone's residual and cancelling
it. §1 also demonstrates `load_default()` and the `rrs`-space additivity of the three
modes (exactly 0 in `rrs`, 6.6e-4 sr⁻¹ in `Rrs`).

Then: why the correction is relative; the features as the backbone's complete state (the
scale-invariance check runs live, at 6.7e-16); the linear baseline *before* the MLP; fit
versus generalisation; **where it fails** — the five-seed extrapolation fan at an unseen
zenith, which is the notebook's real contribution; the gradient gate and throughput; and
what M3 leaves open.

**The notebook is also where four wrong numbers were caught**, because it recomputes
everything it claims rather than quoting this record:

- the hybrid/ZTT throughput ratio (§5.4) had been the *emulator*/ZTT ratio, 3.3×,
  misapplied to the total; measured end to end it is ~5×;
- the scale-invariance demonstration was silently running in float32 (2e-7, float32
  epsilon) because `jax_enable_x64` was set *after* the arrays were built — the dtype
  has to be pinned on the arrays, which is a gotcha this project had already recorded;
- the "four decades of dynamic range" argument had been measuring the *mean* spectrum
  (factor 419); the per-sample range is 4300;
- the domain check warned on in-range data, which exposed the flaw fixed in §5.2's
  `DOMAIN_TOL`.

A review pass over the executed notebook caught four more overstatements, all now
corrected in it: the finite differences are ~2e-7 rather than ~1e-9 for `B_p` and
`theta_s`; the title quoted the linear model's train number in a held-out sentence; the
`DOMAIN_TOL` headroom is 27× below and 48× above, not symmetric; and the per-λ figure
claimed the MLP hybrid sits "a decade" below the linear model with a "spectrally
uniform" improvement — in fact the gap narrows to ~3× where the linear model dips, and
the **blue retains the largest residual** (0.33–0.40% against 0.19% in the red). The
defensible claim, which is the one that matters, is that no wavelength region is
abandoned.

## 6. M4 — Validation

**Goal.** The design §6 protocol and the acceptance gate that declares the Week-1
prototype done: every model scored on identical data, per λ / per solar zenith / per
`B_p` bin, on both held-out splits, plus throughput and the gradient gate.

### 6.1 Task status

| # | Task | Status |
|---|------|--------|
| 1 | O25 comparison model in `baselines.py` | ✅ done |
| 2 | `validation.py` protocol + `design/py/run_validation.py` | ✅ done |
| 3 | Acceptance gate in `test_validation.py`; artefacts committed | ✅ done |
| 4 | `notebooks/RT/rt_elastic_coding_5.ipynb` — the M4 explainer | ✅ done |
| 5 | PR-review pass (self-review; §6.9) | ✅ done |
| 6 | Prototype hand-off + edit to `rt_elastic_coding_prompt_6.md` | ✅ done |

### 6.2 The headline, and why it is not the one M3 implied

Full L23 batch, rRMS % in `rrs` space (`design/validation/metrics.md`):

| model | train | held-out scenes | held-out @60° |
|---|---|---|---|
| standard Gordon | 7.21 | 7.21 | 9.01 |
| ZTT backbone | 5.95 | 5.93 | 8.11 |
| **O25 form, refit on L23** (12 par) | **0.70** | **0.69** | **0.71** |
| hybrid, linear (8 par) | 2.57 | 2.54 | 2.48 |
| **hybrid, MLP** (417 par) | **0.30** | **0.30** | **0.32** |

**The hybrid's margin over the state of the art is 2.3×, not 24×.** Against Gordon it
is 24×; against O25 — twelve fitted numbers, four coefficients at each of three solar
zeniths — it is 2.3×, and O25's train and held-out figures are identical, so there is
nothing to write off as overfitting. Per solar zenith on held-out scenes the backbone
degrades (4.26 / 4.67 / 8.11) while O25 and the hybrid do not (0.68/0.69/0.71 and
0.30/0.30/0.32).

Per `B_p` bin nothing varies much (0.27–0.33 for the hybrid). The bins span a factor
1.72, against the design's ~7× nominal band, so **this cut cannot speak to
phase-function generalisation** — it says only that accuracy is flat across the narrow
slice L23 covers.

### 6.3 The acceptance gate as built

The coding plan's wording is *"hybrid beats standard Gordon on **both** held-out
splits, and passes the gradient-correctness gate"*. Two of JXP's decisions reshape it:

- **Gate on beating O25 on the scene split** (Q9). Gordon is the weakest thing in the
  table; a milestone gated on it would pass while losing to the actual benchmark. The
  Gordon and ZTT comparisons are kept as the plan's floor.
- **Report the zenith half, do not gate it** (Q6/Q7). The hybrid's unseen-60° error is
  seed-dependent: **4.74 / 8.37 / 7.75 / 5.40 / 12.24%** across five seeds against
  Gordon's 9.01%.

**An interaction worth recording, because it defeats the fix that was chosen for it.**
Q7 selected the out-of-domain *fallback* (option 3) partly because it would make the
zenith gate deterministic — the emulator, trained on 0°/30°, would degrade to the
backbone at 60°. But JXP's accompanying clarification set the sanctioned envelope at
**0–60°** ("it should be fine to do anything up to that angle"), so the fallback
deliberately does **not** fire at 60°: measured, it triggers on 0 of 9960 samples. The
fallback is still the right thing beyond 60°; it simply cannot rescue this half of the
gate, which is why the gate stops at the scene split. A test pins that inertness so the
reasoning cannot quietly rot.

**On the unseen 60°, the refit O25 wins outright: 4.63%, deterministic** — better than
the hybrid's best seed (4.74%), its median (7.75%), ZTT (8.09%) and Gordon (9.01%).

### 6.4 Modules and artefacts

- **`robust/rt/baselines.py`** gained O25: `Rrs_o25` (the primitive — O25 is defined in
  `Rrs`, the reverse of Gordon), `rrs_o25`, `o25_coefficients`, `fit_o25`,
  `O25_L23_REFIT`, `O25_RRS_CEILING`. The fit is a closed-form weighted `lstsq`, so it
  is deterministic by construction. **PR05 is deliberately absent** — its coefficients
  are a 4-D LUT the paper does not print and the repo does not hold, and L23 is
  nadir-only, so a refit could not populate the sensor-geometry axes (prompt 5, Q8).
- **`robust/rt/validation.py`** gained `rrms_per_wavelength`, `group_rrms`,
  `bp_bin_labels`, `throughput`, `gradient_report`, `score_models`, `markdown_table`,
  `FD_STEPS`, `GRADIENT_TOL`.
- **`robust/rt/hybrid.py`** gained `on_out_of_domain ∈ {"warn", "ztt"}` and
  `robust/rt/emulator.py` gained `SUPPORTED_THETA_S`, `out_of_domain_mask`, and a
  `theta_s_limits` argument — §6.5.
- **`design/py/run_validation.py`** regenerates everything into `design/validation/`:
  `metrics.md`, `metrics.csv`, `rrms_per_wavelength.csv`, and two figures
  (`rrms_per_wavelength.png`, `unseen_zenith.png`).
- **Tests**: `test_baselines.py` +22 (O25), new `test_validation.py` 20 (the protocol,
  the policy, the gate, and the review regressions). Suite **279 passed**;
  **256 passed + 23 skipped** without
  `$OS_COLOR`, which is what CI sees.

### 6.5 The supported envelope, and a policy that survives `jit`

`SUPPORTED_THETA_S = (0.0, 60.0)` is a **project decision**, not a property of a fit:
JXP's Q7 clarification was that anything up to 60° is fine and only beyond it warrants a
warning. The domain check therefore judges `cos_theta_s` against that envelope while the
other six features keep using the trained range, where "outside what I learned" does
mean unreliable. `out_of_domain(..., theta_s_limits=None)` still asks the other question
— whether *this fit* is extrapolating — which is what the research runs want.

The fallback is built on `out_of_domain_mask`, which is **traceable**, rather than on the
host-side warning check, which is not. A policy hung off the warning would lapse silently
under `jit` — the hot path — and a model that changes its answer when compiled is worse
than one with no policy. A test compares jitted against eager for the same function
(5e-7 apart, XLA fusing `rrs_ztt + 0.0` in float32) against what a lapsed policy looks
like (2e-1).

### 6.6 Speed and gradients

Jitted, 9960×81, CPU: Gordon 0.25 ms (0.08× ZTT), O25 0.55 ms (0.18×), ZTT 2.96 ms
(1.00×), hybrid 17.8 ms (**6.0×**). Repeated runs put the hybrid between **4.5× and
6.0×**, so neither column is reproducible to better than ~35% and the *ordering* is what
to rely on. (The table's reference row reads exactly 1.00 by construction, after a first
version that timed ZTT twice and reported it as 0.72× itself.)

Gradient gate, float64, per-variable steps, tolerance 1e-6 — every model, every variable
at or below **5e-9**.

Two properties of the report that are easy to get wrong, both now pinned:

1. **A model that ignores a variable is not "infinitely wrong".** O25 has no
   phase-function input, so `d/dB_p` is exactly zero on both sides; a ratio turned that
   into `inf`, converting a *documented blind spot* into a gate failure.
2. **O25 is not differentiable at its own table nodes.** Its coefficient lookup is
   piecewise linear in `θs`, so autodiff takes one one-sided slope while a central
   difference averages both — measured **69%** disagreement at 30°. L23's three angles
   *are* the nodes, so the protocol evaluates gradients at **45°**, where all four
   variables agree to ≤3e-9.

### 6.7 The fitting objective, and fairness to a rival

O25's coefficients are fitted with the **same relatively weighted objective everything
is scored with**, not the paper's unweighted least squares. It is worth 4×: weighted
reaches 0.70% rRMS, unweighted 2.5–2.7%, because an unweighted objective in `Rrs`
optimises the bright blue and abandons the dark red. Reproducing the paper's choice
would have made our own hybrid look four times better than a fair comparison allows, so
the fair fit is the default and the paper's sits behind `weighted=False`.

The consequence to state whenever these numbers are quoted: **O25's 0.69% is its best
case** — its coefficients were fitted on our training split with our metric as the
objective, and it is labelled *"O25 form, refit on L23"* rather than presented as the
published model. `fit_o25` requires an explicit `train=` mask for the same reason.

### 6.8 Notebook

`notebooks/RT/rt_elastic_coding_5.ipynb` — the M4 explainer, **executed** with outputs
(24 cells, 3 figures, ~8 min on the full batch; degrades to the committed fixture
without `$OS_COLOR`). Its subject is the *protocol and its verdict*, not another
accuracy claim: **§1 defines the two models being compared**, §2 the benchmark change
and what it does to the headline, §3 whether the comparison was fair, §4 the required
breakdowns, §5 the unseen zenith, §6 speed and gradients, §7 **what the prototype may
and may not say** — written as two explicit lists.

§1 exists because the notebook spent its length comparing against O25 without ever
saying what O25 *is*. It separates the model (the bivariate quadratic, every symbol
defined, and why the water/particle split is the whole idea rather than a detail), its
provenance and standing (Pitarch et al. 2025 from L11's form, calibrated on PB24, in
NASA HyperCP and EUMETSAT ThoMaS, operational in OLCI Collection 4 — hence *the*
benchmark), and what our version is not (coefficients refit on L23's train split, no
θv/Δφ axis, so its numbers are its best case). It then restates the hybrid — unfitted
backbone plus a bounded 417-parameter correction — and lays the two side by side in a
table: **12 fitted numbers with no phase-function input against 417 on top of unfitted
physics that has one**. A code cell makes both concrete on one water body, including how
little O25's coefficients move with zenith (`Gw0` 0.0587 → 0.0525 across 60°) and that
the hybrid's δ is only a few percent.

Three figures, each earning its place: the per-λ ladder for all five models (which
shows at a glance that the gap that matters is to O25, not to Gordon); **O25 fitted
both ways**, showing the unweighted objective doing better in the blue and far worse
in the red, i.e. the 3.8× that the paper's own choice would have handed us; and the
unseen-60° comparison as a dot-and-range plot in which only the MLP has a range.

The notebook also demonstrates the two gradient traps live, side by side: O25's
`theta_s` derivative disagrees by **7e-1** *on* a table node (30°) and by **2e-10**
between nodes (45°), and its `B_p` derivative reads exactly 0 because the model
genuinely ignores the phase function.

### 6.10 Definition of done — the prototype, and what it may claim

The coding plan's acceptance is *"hybrid beats standard Gordon on **both** held-out
splits, and passes the gradient-correctness gate"*. **By the gate as amended (§6.3), the
prototype passes** and the Week-1 milestone is complete. The amendments, both JXP's and
both recorded rather than quietly applied: gate on beating **O25** on the scene split
(Gordon is the weakest model in the table and ZTT alone already beats it), and **report**
the zenith split rather than gating it (the outcome is seed-dependent).

The reviewer-facing summary is [`prototype_summary.md`](prototype_summary.md), which
states the six things the prototype may **not** claim alongside the one it may. In short:
0.30% rRMS on held-out scenes, uniform across the spectrum and the three solar zeniths,
differentiable to ≤5e-9, at ~5× the backbone's cost — but a **2.3×** margin over the
modern benchmark rather than the 24× over a 1988 model, with geometry extrapolation
unresolved, phase-function generalisation untested, and O25's own number being its best
case on our training data.

Every number in that summary is checked programmatically against
`design/validation/metrics.csv` and against live `pytest` runs, not transcribed.

### 6.9 The review pass (task 5)

Two rounds. **PR #11** was merged on 2026-08-05 with its findings fixed during M3's
task 4 (§5.6b), leaving every commit after `6dcaf63` — all of M4 — unreviewed, so the
first round was a self-review of that diff, run adversarially against the model code,
the tests, the scripts and the artefacts. **PR #12** then opened on the finished M4 work
and Bugbot reviewed it; its single finding is §6.9's last entry, and it is about one of
the fixes the self-review had just made. Findings, all confirmed by reproduction before being fixed,
and each now pinned by a regression test proven to fail when the fix is reverted:

1. **High — a slightly off-nadir view passed the domain check while the emulator's
   output was meaningless.** `cos_theta_v` is constant in L23, so its trained span is
   zero, and the check scaled the excursion by the feature's own *value*: a sensor
   zenith of 5° looked like a 0.4% excursion, inside `DOMAIN_TOL`. But the
   standardisation divides the same excursion by `_STD_FLOOR`, so the network saw
   **−3.8e5**, every `tanh` saturated, and the correction collapsed from a spectrum
   spanning [−0.10, +0.27] to a **flat +0.046 at all 81 wavelengths** — with no
   warning and no fallback. The window was 0° < θ_v ≤ 8.1°. Both now divide by
   `_STD_FLOOR`, so the check measures the excursion in the units the network actually
   sees. Half a degree off nadir is now flagged; exact nadir (all of L23) stays clean.
2. **Medium — the two domain predicates disagreed on NaN.** `out_of_domain` (host) and
   `out_of_domain_mask` (traceable) implement one predicate twice, and `excess > tol`
   is False for NaN: the mask — the one the fallback policy acts on — answered "in
   domain" while the host answered "out". A single NaN in `a` is what an inversion
   overshoot produces, so that was the path that mattered. The mask now negates the
   in-range test, which sends NaN to `True`, and the host reports non-finite input as
   `excess = inf` rather than printing "nan% of the trained span".
3. **Medium — both committed CSVs were silently malformed.** `run_validation.py`
   joined fields with commas by hand, and the model names contain commas ("O25 form,
   refit on L23", "hybrid, MLP"). `metrics.csv` carried four fields under a
   three-field header, and `rrms_per_wavelength.csv`'s header expanded seven model
   names into ten columns — so a consumer would have mis-labelled every column with
   nothing raising. Found by trying to *consume* the artefact to cross-check §6.2's
   table. Now written through :mod:`csv`; two tests assert the committed files parse
   to their promised columns and that the two agree on the model list.
4. **Low — `gradient_report` silently replaced the caller's geometry with nadir**,
   discarding `theta_v`/`dphi`. Harmless on nadir-only L23 and exactly the thing that
   would certify a gradient at the wrong geometry once M5 goes off-nadir. A spy model
   pins it.
5. **Low — `gradient_report`'s `steps` dict.** A missing key raised `KeyError` from
   inside a closure; an extra key was worse, reporting **0.0** — "perfect agreement" —
   for a variable that is never perturbed. It now validates the key set.
   `throughput(repeats=0)` divided by zero and now raises.

A second reviewer, on the tests and scripts, found five more:

6. **High — a committed artefact was stale.** The `standard Gordon` column of
   `rrms_per_wavelength.csv` aggregated to **9.57%** where `metrics.csv` said
   **7.21%**, and the figure drawn from it overstated Gordon's blue-end error by ~2×.
   It was already corrected by this session's regeneration, but nothing would have
   *noticed*: so the check that found it is now a test —
   `test_the_per_wavelength_ladder_aggregates_to_the_scalar_table` RMS-es each per-λ
   column and requires the pooled scalar back. It needs no trust in the model code at
   all, being pure consistency between two files from one run.
7. **High (tests) — the gate's margin was seed luck, and its docstring overstated it.**
   With a 400-step toy fit the hybrid scored 0.454–0.575% across five seeds against
   O25's 0.578% — the worst seed passing by **0.6%** — while the docstring claimed
   "~0.53% against O25's ~0.9%". The fit is now 800 steps (0.376–0.419%, a 27%
   margin) and the assertion demands `hybrid < 0.9 × O25`, so a 3% shrink of the
   learned correction now fails where it used to pass.
8. **Medium (tests) — a test named for slicing passed when slicing was removed.**
   `test_score_models_slices_one_evaluation_per_model`'s fixture models had *uniform*
   relative error, so every subset scored identically and a `score_models` that
   ignored `masks` entirely passed. Its models now differ between the halves.
9. **Medium (tests) — the "0.0 is agreement" rule could hide an unexercised
   variable.** Finding 5's own fix — reporting 0.0 where a model genuinely ignores a
   variable — would equally have hidden a perturbation that was never applied: with
   the `B_p` offset dropped, every gradient test passed, including for ZTT, which does
   depend on it. The gate now also asserts each report entry is **non-zero** for the
   hybrid, which depends on all four.
10. **Medium (test infra) — the gate fixture's dtype depended on test order.** `jax_x64`
    is function-scoped while `gate_fit` is module-scoped, so whichever test asked first
    decided whether the emulator trained in float32 or float64 (0.5468% vs 0.5628%,
    half the old margin). The gradient test now trains its own short fit.
11. **Low — script guards.** `--quick` silently overwrote the committed artefacts with
    300-step numbers (now refused unless `--out` is explicit); a missing `$OS_COLOR`
    produced a raw h5py traceback pointing at a repo-relative path that never existed
    (now a clean message); the PNGs bypassed the temp-file-then-replace rule the
    docstring claimed for all outputs (now included, and the docstring notes that the
    *set* of five files is still not written transactionally); and
    `train_emulator.py`'s architecture guard fired only after ~2 minutes of fitting and
    was skipped by `--dry-run` — it now checks the config up front.

Also documented rather than changed: `bp_bin_labels`' "equal count" holds only for
mostly-distinct values (heavy ties can empty a bin; L23 gives exactly 2490 per bin),
and `Rrs_o25` with a column-shaped `theta_s` returns a cross product instead of
raising — outside the documented `Scalar` contract, but worth knowing.

**One reported finding was wrong, and checking mattered.** The review held that nothing
protects the emulator against train/test contamination, since a contaminated fit still
passes a score-comparison gate. True of the gate — but mutating `fit` to train on the
held-out scenes fails **six** tests, four of them the `test_emulator.py` checks that pin
the standardisation statistics and the domain to the *train* rows. The protection lives
upstream of the gate, which is the right place for it.

**PR #12 — Bugbot, on a fix the self-review had just made.** Finding 11 above moved
`train_emulator.py`'s architecture guard from *after* training (where it inspected the
trained emulator) to *before* it (where it inspects the module constant
`SHIPPED_CONFIG`), to fail in milliseconds and to cover `--dry-run`. Bugbot pointed out
what that traded away: the guard now validates a **proxy** for the artefact rather than
the artefact. A training loop that passed some other config while the constant still
read `EmulatorConfig()` would write weights whose architecture does not match
`load_default()`. Correct, and a regression I introduced while fixing something else.

Both properties are now kept: `check_architecture()` runs early on `SHIPPED_CONFIG` for
fast failure and `--dry-run` coverage, **and** inside `write_weights()` on the emulator
actually being serialised. Demonstrated: with the constant untouched and the loop
handing over a linear emulator, the early check passes and `write_weights` refuses,
leaving the destination byte-identical and no temporary file behind, while a
correct-architecture emulator still writes. The durable half remains
`test_packaged_weights_are_the_default_architecture`, which checks the committed file
however it was produced.

**The class, stated once**: a guard belongs next to the artefact it guards, and must
inspect the artefact rather than a stand-in for it. The repo's other guards were checked
against that rule and hold — `write_fixture` loads its snapshot back through the real
reader, `emulator.load` compares the file's own recorded feature list, the packaged-
weights test reads the committed file, and `run_validation.py`'s `--quick` refusal
inspects the actual arguments.

**A cross-check worth keeping.** §6.2's table is now verified against `metrics.csv`
programmatically rather than by eye, which is how finding 3 surfaced at all.

## 7. M5 — Beyond week 1

**Goal.** Close the two axes the Week-1 prototype could not speak to — the **particle
phase function** and the **full BRDF** — on the reference data that turned out to carry
both. M4's summary lists six things the prototype may not claim (§6.10); M5 exists to
convert items 4 and 5 from *untested* into *measured*.

**Status: in progress.** Tasks 0–2 (answers, answers, sequencing) and the two prerequisites
— **3** (a second wavelength grid, §7.6) and **4** (the PB24 loader, §7.7) — plus **5**
(the three splits, §7.8), **6** (the validation toolkit, §7.9), **7** (the surface
transfer, §7.10), **8** (O25's geometry table, §7.11) and **9** (the PB24 benchmark,
§7.12), **10** (the per-model envelope, §7.13) and **11** (the PB24 retrain, §7.14 — which
**failed its gate**) **12** (the cross-dataset check, §7.15) **13** (ZTT's internals, §7.16) **14** (the backward-VSF axis, §7.17), **15** (the API freeze, §8.0) and **16** (the
notebook, review and hand-off) are done. The one-page account for a reader is
[`m5_report.md`](m5_report.md). The task specifications remain in
[`rt_elastic_coding_prompt_6.md`](../claude_prompts/RT/rt_elastic_coding_prompt_6.md) §M5
and summarised in §7.5 below.

### 7.1 Task status

| # | Task | Gate | Status |
|---|------|------|--------|
| 0 | Fold in Q10/Q11; confirm the reference data | — | ✅ done |
| 1 | Fold in Q12/Q13/Q14 | — | ✅ done |
| 2 | Sequence the milestone; fill this section | — | ✅ done |
| 3 | `conventions` accepts a second wavelength grid | L23 path unchanged; a PB24-grid `IOPs` validates; `bb_w(753)` cannot clamp silently | ✅ done |
| 4 | `robust/rt/data/pb24.py` — the loader | golden values vs raw netCDF; fixture regenerates bit-identically; angle window asserts its count; zero-`rrs` gate on the **shell** load | ✅ done |
| 5 | `pb24.make_splits` — realisation / `B_p` band / geometry | disjoint, deterministic, **every test set non-empty**; the `B_p` split reports its chlorophyll confound | ✅ done |
| 6 | Extend `validation.py` — `gradient_report` axes, `rrms` masking, group↔header alignment | one regression test per limit, each demonstrated to fail first | ✅ done |
| 7 | Geometry-aware surface transfer in `conventions` | default path bit-identical to M4; fitted path ≥5× better at θv = 60°; gradient-checked | ✅ done |
| 8 | O25 gains a geometry-indexed coefficient table | 3-D refit beats θs-only off-nadir or is dropped; L23 path reproduces `O25_L23_REFIT` exactly; a missing zenith **raises** | ✅ done |
| 9 | PB24 benchmark — Gordon, ZTT, O25 refit | aggregation consistency **and header↔group alignment**; refit on train mask only; CSVs round-trip | ✅ done |
| 10 | Per-model sanctioned envelope | the L23 model stays 0–60° after the change, pinned by test; a view-angle envelope exists | ✅ done |
| 11 | Retrain the emulator with `theta_v`/`dphi` live | Q15's gate: beat O25 on the realisation *and* `B_p` splits | ❌ **FAILED — structural; no weights shipped (§7.14)** |
| 12 | Cross-dataset check — PB24 model on L23 | overlap computed not assumed; out-of-domain fraction reported; promotion rule encoded as a **conditional** | ✅ done — **does not transfer** |
| 13 | ZTT `mu_d` vs HydroLight; the µ∞ question | `mu_d` pinned; **µ∞ cannot be refit from PB24** — Q17 option 3 closed (§7.16) | ✅ done |
| 14 | Promote `PhaseParams` to the ZTT backward-VSF form | existing tests pass **untouched**; `None` path bit-identical; new fields provably perturbed | ✅ done |
| 15 | Freeze the `forward` API | signature-pinning test | ✅ done — §8.0 |
| 16 | Notebook 6, PR review, hand-off + the M5 report | the M0–M4 rhythm | ✅ done |

### 7.2 The reference data — PB24, as measured

`$OS_COLOR/SD/v5`, 10 001 files, 28 GB, inspected and independently audited 2026-08-08.
5000 realisations in two spectral resolutions — `SD_OLCI_no_R_NNNN.nc` (12 OLCI bands,
400–753 nm, 1.3 GB total) and `SD_hyp_no_R_NNNN.nc` (451 bands, 350–800 nm at 1 nm, 27 GB)
— each on `theta_s`(10) × `phi`(13) × `theta`(10) = **1300 geometries**, θs to 87.75° and
θv to 87.5°. Files carry IOP *components* (`aph ag aNAP`, `bph bNAP`, `bbph bbNAP`, plus
water), both **`rrs` and `Rrs`**, and `Q`, `mu_d`, `mu_u`, `mu_tot`, seven K's and `R`. A
`.mat` sidecar gives 12 optical water classes per realisation (unbalanced: 84–1042).
Provenance: Jaime Pitarch, CNR-ISMAR, 2024-02/03.

Four measured properties that shape the milestone:

1. **The particle phase function varies.** `bbph/bph` is flat in λ within a file
   (max/min ≤ 1.0008) but takes a unique value per realisation across **0.0010–0.0358
   (~30×)**; `bbNAP/bNAP` spans 0.0100–0.0200. Bulk `B_p` spans **6.2×** across
   realisations against L23's 1.7×, and is *not* spectrally flat (median 3% within a file,
   up to 17%) because the phyto/NAP mix shifts with λ. One family throughout
   (Fournier-Forand), so this exercises the design §4.2 parameterization, not
   generalisation across VSF families.
2. **The IOP space is richer than its three labels.** `C`, `N`, `Y` do not determine the
   IOPs: `S_g`, `S_NAP`, `aNAP*(440)` (230×), `aph*(440)` (4.2×) and `bph(440)/C` (~370×)
   vary independently; only `Y` is exact (`= ag(440)` to 0.1%). Normalised `aph` shapes
   come from a finite library and are reused verbatim across files, so a held-out-
   realisation split does not fully separate shapes.
3. **The Lee-2002 surface transfer is nadir-only.** See §7.3.
4. **Tails and a defect.** `C` to 938 mg m⁻³, `Y` to 74.5 m⁻¹, max `rrs` 0.397; and `rrs`
   is **exactly 0** at θv = 87.5°, θs ∈ {70, 80}, λ ≥ 721 nm (float32 underflow; `Rrs` is
   non-zero there). `rrms` divides by truth, so this must be filtered or guarded. The Q14
   training window excludes those geometries, so the guard is needed only on the
   extrapolation set.

### 7.3 What the data changed about the plan

**A correctness bug the prototype could not have seen.** `conventions.Rrs_to_rrs` /
`rrs_to_Rrs` hard-code Lee (2002) `A_RRS = 0.52`, `B_RRS = 1.7`. Against PB24 that holds
at nadir (1.8% median) and fails progressively off-nadir — median |deviation| by view
angle, over all θs, φ and λ:

| θv | 0° | 10° | 20° | 30° | 40° | 50° | 60° | 70° | 80° | 87.5° |
|---|---|---|---|---|---|---|---|---|---|---|
| median | 1.8% | 1.9% | 2.6% | 6.2% | 13.0% | 24.7% | **45.7%** | 83.6% | 162% | 275% |

`Rrs/rrs` runs from 0.530 at nadir to 0.160 at θv = 87.5°; the median over all 1300
geometries is 15–24% and the worst case 23×. Measured twice, by two independent
implementations.

**Who this actually affects — a correction.** The first draft of the M5 sequence claimed
the map was "on the path of every model in the package". It is not, and the code says so:
`rrs_gordon` (`baselines.py:57`) and `rrs_ZTT` are the primitives and never touch it —
`Rrs_gordon` (`baselines.py:126`) and `Rrs_ZTT` (`ztt.py:939`) are above-water *wrappers*
— and task 11 reads PB24's tabulated `rrs`, so the emulator's targets bypass it too (the
`emulator.py:978` conversion exists because **L23** ships `Rrs` only). In the `rrs` scoring
path exactly one model is contaminated: **`rrs_o25`** (`baselines.py:302`), because O25
alone is defined in `Rrs`, and `fit_o25` fits there while everything is scored in `rrs`.
That still orders task 7 before task 9 — O25 is the benchmark, so its score must be clean
before anything is measured against it — but on one model's account, not five. Anything
reported in `Rrs` at an off-nadir angle is affected regardless of model.

**The phase-function axis stopped being blocked.** M4 recorded it as untestable without
commissioned runs (§6.2's `B_p` paragraph). Property 1 above makes a **held-out-`B_p`
split** constructible from data on disk, which is the single largest change to the
milestone's scope — and it demotes "commission HydroLight runs" from the critical path to
a stretch item that answers only the across-families question.

### 7.4 Decisions taken (Q10–Q15)

| Q | Decision | Consequence in the code |
|---|---|---|
| **Q10** | PB24 is the reference data (downloaded by JXP) | no external fetch; task 4 reads `$OS_COLOR/SD/v5` |
| **Q11** | Retrain with the view angles as **live features** | `cos_theta_v`/`cos_dphi` are already in `FEATURES` and constant in L23 — which is exactly why the domain check flags every off-nadir view; PB24 makes them live and the envelope widens from data, with no API change |
| **Q12** | OLCI files; a documented geometry-subsampling knob | explicit argument, never a hidden sample, and it reports what it dropped; the reader stays factored for the hyperspectral set |
| **Q13** | Keep both datasets; L23 becomes an independent held-out **dataset** | ships `files/emulator_pb24.npz` beside the L23 weights; `load_default()` unchanged, so every M4 number stays reproducible; promotion rule written before the numbers exist (task 12) |
| **Q14** | Train 0–70°; hold out 80–87.75° | `SUPPORTED_THETA_S` → `(0, 70)` plus a view-angle counterpart; the fallback will fire on real data for the first time (at M4 it triggered on 0 of 9960 samples, §6.3) |
| **Q15** | **Option 2** — gate on realisation *and* `B_p` splits | task 11 beats O25-refit-on-PB24 on both; the geometry split is **reported**, on the same reasoning that took M4's zenith split out of its gate. Task 8 is what makes this meaningful — beating a θs-only O25 off-nadir would measure our fitter |
| **Q17** | *open* — the hybrid's form cannot survive PB24 | ZTT returns non-physical `rrs` on 22.3% of PB24 (§7.12); a bounded *relative* correction cannot repair a sign-flipped backbone. Recommendation: restrict the envelope in `bb/a` now, refit µ∞ at task 13 |
| **Q16** | **Option 1** — train on a subsample | all 5000 realisations, subsampled geometries; row count and subsample factor stated in the artefact; `fit()` keeps "reproducible from the seed alone", which the bit-identical-weights gate depends on. Two factors trained and compared, so the choice is evidenced |

### 7.5 The sequence, and what is blocked

**3 → 4 → 5** are prerequisites (make the machinery dataset-agnostic, then load, then
split); **6** unblocks 7, 11 and 14 at once; **7 → 8 → 9** builds an honest benchmark
before any model is trained; **10 → 11 → 12** is the model work; **13 and 14** need only
the loader; **15 is last**, because 7, 10, 11 and 14 can each still move the signature it
freezes; 16 is the milestone rhythm. Ordering is by what each step *unlocks*.

Not scheduled, stated plainly:

- **Generalisation across VSF families** — blocked on commissioned HydroLight runs with a
  non-Fournier-Forand family, which nobody has ordered. **The one headline gap M5 will not
  close**; §6.10's item 4 will narrow rather than disappear.
- **The hyperspectral λ-interpolation check** — unblocked, deferred by Q12.
- **PR05** — implementable for the first time (PB24 spans its 4-D `(θs, θv, Δφ, γb)` LUT),
  but it earns its place only if O25 stops being the benchmark.
- **Task 11's gate** — provisional pending Q15; its **training-set size** pending Q16. The
  work is not blocked; the pass/fail line and the sample size are.

### 7.6 Task 3 as built — a second wavelength grid

`robust/rt/conventions.py` gained a grid concept; `robust/rt/types.py` follows it.

- **`WaveGrid`** (`name`, `wave`, `description`, with `n_wave`/`span`) and **`GRIDS`**:
  `"canonical"` (alias `"l23"`) → L23's 81 bands, `"olci"` → PB24's 12. **`wave_grid()`**
  resolves `None` / name / object, raising `KeyError` on an unknown name — a typo must not
  fall back to the canonical grid. **`grid_wave()`** is `canonical_wave()`'s grid-aware
  counterpart.
- **`check_wave(..., grid=None)`** checks *per grid* rather than loosening. OLCI bands
  against L23 still raise; so does a 12-band grid that is not quite OLCI's. The L23 grid is
  named `"canonical"` so the M0–M4 messages, and the tests matching on them, are unchanged
  — that regression was caught by an existing test, which is what it was for.
- **`IOPs.validate(..., grid=None)`** compares the trailing axis with *that grid's* band
  count instead of `conventions.N_WAVE` — the line that made the check L23-only.
- **`bb_w(..., mode=)`** — `"clamp"` (default, unchanged), `"extrapolate"`, `"raise"` —
  plus **`check_bb_w_range`** and **`BB_W_RANGE`**. On L23's grid the question could not
  arise, since the table's support *is* the grid; PB24's 753 nm band sits 3 nm past it,
  where the clamp reads **1.6% high**, growing to **23% at 800 nm**.
- **`BB_W_TAIL_EXPONENT = -4.140855`**, fitted here from `BB_W_L23` over 650–750 nm; it
  reproduces that tail to 2.2e-4 relative and a test re-derives it. Deliberately not the
  whole-range fit (−4.215) or Morel's molecular value (−4.32): the constant is used only to
  continue the red tail past 750 nm, so it is fitted to the red tail.
- `IOPs.from_total_bb` gained `bb_w_mode=` (default `"clamp"`, so identical numbers) and a
  note that a dataset tabulating its own `bb_w` — PB24 does — should use those values
  instead.

**Tests: +16** (`test_conventions.py`, `test_types.py`), suite **295 passed**, ruff clean.
Two were wrong on the first run and both were worth the correction: an off-grid band count
I asserted as 9 when it is 6, and a continuity check whose 1e-4 tolerance mistook the
function's own slope (0.11% over 0.2 nm at −4.14) for a discontinuity — it now checks the
value *and* the log-slope across the seam.

### 7.7 Task 4 as built — the PB24 loader

`robust/rt/data/pb24.py`, following `l23.py`'s *shape* but not its field list.

- **`PB24Batch`** carries `rrs` **and** `Rrs` — the reason being §7.3: `L23Batch`
  holds `Rrs` alone and derives `rrs` through the nadir Lee map, which is wrong
  off-nadir by a median 33.6% at θv = 60°. PB24 tabulates `rrs`, so scoring never
  touches that map. Also `Q`, `mu_d`/`mu_u`/`mu_tot` by default, the seven K's on
  request (`extras=`), `realisation`, optional `water_class`, and a `LoadReport`.
- **`RAW_FIELDS` is complete rather than minimal** (31 fields). The fixture is
  gated bit-identically, so a field added later invalidates every cache in
  existence; storing the lot once is cheaper than a second migration.
- **Angle selection** is `angles="window"` (Q14's 0–70° envelope, the default),
  `"shell"` (its complement, the extrapolation set) or `"all"`. Window = 832 of
  1300 geometries; shell = 468.
- **Subsampling is explicit and reported.** `geometry_stride` never defaults to
  anything but 1, and `LoadReport` records what each stage dropped.
- **`bb_w` is the file's own `bbw`**, never `conventions.bb_w` — that table is
  L23's water column. It also means the 753 nm band needs no extrapolation, so
  task 3's `mode=` is not on this path.
- **Fixture:** `robust/tests/files/pb24_small.npz`, 471 kB, realisations
  (1, 993, 2500) with all 1300 geometries each. 993 is there because it carries
  the only defect in the OLCI set.

**Two findings from building it.**

1. **The stride aliases.** Flattening `(theta_s, theta, phi)` in C order puts the
   13 azimuths innermost, so `geometry_stride=13` keeps exactly one azimuth and
   returns a batch with no BRDF variation at all — while looking entirely normal.
   `LoadReport.coverage` now records kept-vs-available distinct values per angle
   axis, `aliased_axes` names any casualties, and the loader warns. This matters
   directly for Q16: the sanctioned subsample must be checked for coverage, not
   just for size.
2. **The zero-`rrs` values are narrower than feared.** In the OLCI band set they
   occur only at 753 nm with θs = 80°, θv = 87.5° — two values in realisation 993
   across the sampled files, none at all inside the Q14 window. Dropping whole
   spectra therefore costs 22 good bands to exclude 2 bad values, which the report
   states so the trade is visible when task 6 gives `rrms` a mask.

**Measured scale**, which Q16's answer needs: 20 realisations × 832 geometries =
16 640 samples load in 0.6 s and 8 MB, so the full window is **~2 min and ~2 GB**
resident before training touches it.

**Tests: +28** (`test_pb24.py`), suite **323 passed**, ruff clean. One of them was
a tautology on first writing (`assert x == approx(0) or True`) — the same
"test that cannot fail" defect M4's review found four of; it now asserts that
`mu_d` takes exactly 8 distinct values in the window, one per solar zenith, which
a broadcast bug would collapse to 1 and a mis-indexed gather would inflate.

### 7.8 Task 5 as built — the three splits

`pb24.make_splits` returns a :class:`Splits` of ``{kind: (train, test)}`` masks plus a
:class:`SplitReport` each. `PB24Batch` gained `labels` (`C`, `N`, `Y` per sample); those
were already in `RAW_FIELDS`, so **the committed fixture did not change** and its
bit-identical gate still holds.

| kind | holds out | answers |
|---|---|---|
| `realisation` | random 20% of realisations, whole | M4's scene split, transplanted |
| `bp_band` | interior quantile band 0.4–0.6 of per-realisation mean `B_p` | **phase-function interpolation** — why M5 exists |
| `geometry` | the 80/87.75° shell | successor to M4's unseen-60°, the half the prototype lost |

**Why an interior band.** Holding out the top or the bottom of `B_p` would test
extrapolation, which is already the geometry split's job; conflating them would leave a
bad number unattributable. Train is therefore both tails, and `detail` carries the band
edges, the train tails and `n_train_inside_band` (0 by construction) so the separation is
inspectable rather than asserted.

**The confound, and its yardstick.** The gate required the `B_p` split to report the
confound it induces. It does — `test/train` ratio of median `C`, `N`, `Y`, `a`, `bb_p`,
`B_p` — but building it surfaced that **the ratios are uninterpretable against 1.0**:
PB24's label distributions are heavy-tailed, so a *random* hold-out of the same size moves
median chlorophyll across **[0.53, 1.90]** over 12 seeds at 600 realisations. Hence
`confound_reference`, which measures that band on the batch in hand. Only `B_p_mean` is
tight under randomness ([0.98, 1.08]), so it is the single entry where a departure is
immediately meaningful.

Two limits of the metric, stated because they are easy to misread:

- For `bp_band` the `B_p_mean` ratio reads ~1.0, since an interior band and its two tails
  share a median. The intended separation lives in `detail`, not in a ratio of medians.
- For `geometry` every confound entry is exactly 1.0 — correct, and a useful control: that
  split divides angles, not water bodies, so it moves no IOP statistic at all.

**A correction to §7.2 and to the M5 hand-off.** Both recorded that `B_p` correlates with
chlorophyll at **−0.65**. That figure is task 0's and it is for the *phytoplankton
component ratio* `bbph/bph`. For the **bulk `B_p`** the split actually uses, measured over
600 realisations, it is **−0.49** — a real confound, weaker than advertised. A test pins
it. Relatedly, `B_p`'s per-realisation span is **12.4×** over 600 realisations
(0.0025–0.0315), against the 6.2× measured from ~50 files at task 0.

**Tests: +13**, suite **336 passed**, ruff clean. One was a tautology on first writing
(`assert splits.seed == 8`, which cannot fail); it now sweeps ten seeds and requires the
draw to land on more than one realisation — the honest version of "the seed reaches the
draw", given that with three fixture realisations two seeds can agree by chance.

### 7.9 Task 6 as built — the validation toolkit

Three limits, each a reasonable single-dataset choice, each blocking an M5 gate. The
common thread: **all three were invisible on L23 and all three are load-bearing on PB24.**

**1. `gradient_report` now perturbs any field.** Variables are resolved against the
dataclasses themselves (`_containers`) and every container is rebuilt with
`dataclasses.replace`, so a field this module has never heard of survives the round trip
and is provably perturbed. `FD_STEPS` is unchanged as the default, `FD_STEPS_EXTRA` adds
`theta_v`, `dphi`, `bb_w`, and `default_steps()` **raises rather than inventing** a step
for an unknown quantity — a guessed step turns a gradient gate into a statement about step
size.

The old guard demanded *exactly* M2's four variables. That contract is **deliberately
changed**, and its test rewritten rather than patched: subsets and extra *known* variables
are now legal, because the implementation can honour them. What still raises is a name the
inputs cannot offer, including `wind` — a real field that is `None` here and would
otherwise have become `None + 1e-3`. The failure the old guard existed to prevent (an
extra key reporting 0.0, "perfect agreement", for a variable never perturbed) is now
structural rather than enforced.

**2. `rrms(..., where=)`, masked twice.** `truth` is replaced by 1.0 where the mask is
False *before* the division, not merely zeroed after. Masking afterwards leaves `0/0` in
the graph: `jnp.where` hides the NaN in the forward pass while reverse-mode differentiation
propagates it through the discarded branch — so the loss would look healthy and the
gradient would be NaN. Since `rrms` doubles as M3's training loss, that distinction is the
whole point, and a test asserts the asymmetry (masked gradient finite, unmasked not). A
wholly-masked group returns `nan`, so an empty selection announces itself.

**3. `group_rrms(..., expected=)`.** Iterating `np.unique(labels)` can only produce
non-empty groups, so this function was *incapable* of returning a short dict — which is
precisely why zipping its `.values()` against hard-coded headers was safe for L23's three
fixed zeniths. PB24 has eight solar zeniths and eight view angles, any of which a split or
a subsample may omit, and a missing group would shift every column to its left without
raising. Missing labels now return `nan`, and `design/py/run_validation.py` derives its
headers from the labels and indexes by name.

**Demonstrated, not asserted.** Reverting `gradient_report`'s closure to its pre-task-6
form fails both new regression tests; restoring it passes them. And the refactored
`run_validation.py` reproduces **every deterministic row** of the committed `metrics.md`
bit-for-bit (Gordon, ZTT and O25 on the per-zenith and per-`B_p` tables), so the change is
behaviour-preserving on L23 while being correct on PB24.

**Tests: +8**, suite **346 passed**, ruff clean.

### 7.10 Task 7 as built — the geometry-aware surface transfer

`conventions` gained `SurfaceTransfer`: `A` and `B` of the Lee form tabulated on PB24's
10 × 10 × 13 `(theta_s, theta_v, dphi)` grid and interpolated trilinearly.
`Rrs_to_rrs` / `rrs_to_Rrs` take keyword-only `geometry=` and `transfer=`; **omitting both
is the M0–M4 path and is bit-identical**, pinned by a test, and every M0–M4 call site was
verified still to pass neither. The table ships as `robust/rt/files/surface_pb24.npz`
(19 kB), regenerated by `design/py/fit_surface.py`.

**Held-out performance** — fitted on 320 realisations, scored on 80 it never saw:

| θv | 0° | 30° | 50° | 60° | 70° | 87.5° | window |
|---|---|---|---|---|---|---|---|
| nadir constants | 1.84% | 4.32% | 17.81% | **33.15%** | 65.63% | 238.88% | 6.81% |
| fitted table | 1.56% | 2.04% | 3.34% | **4.57%** | 6.43% | 14.57% | 2.05% |
| gain | 1.2× | 2.1× | 5.3× | **7.2×** | 10.2× | 16.4× | 3.3× |

**Four things the data decided, none of them guessable from the design.**

1. **All three angles earn their place.** The task said "`A(θv)` at minimum, testing
   whether θs and Δφ terms earn their place". They do: at θv = 60° the per-geometry `A`
   still spans 0.28–0.46 across solar zenith and azimuth, and a θv-only table leaves a
   median 3.4% error against the full one, up to 70%. Azimuth is irrelevant at nadir (by
   symmetry) and worth 27% at θv = 60°.
2. **`Q` does not.** Lee's `B = 1.7` is really `r̄·Q` with `Q` assumed ~3.5; PB24 tabulates
   the real `Q`, which spans 0.9–6.0 in the window. Refitting as `1 − r̄·Q·rrs` scores a
   median **1.71%** against **1.74%** for simply fitting `B` per geometry — no gain. That
   is fortunate as well as tidy: `forward` has no `Q` to offer at prediction time, so a
   `Q`-dependent transfer would have been unusable where it is needed.
3. **A table beats a smooth function, and the gate decided it.** A 10-term smooth fit in
   the angle cosines reaches 4.4× at θv = 60° — below the ≥5× the gate requires — while the
   table gives 7.2×. The cost is that a piecewise-linear table has kinks at its nodes, so
   the gradient check runs *between* them (M4 gotcha 4), which the gate anticipated.
4. **The residual does not go to zero.** Fitting both coefficients at every one of the 1300
   geometries still leaves a median 1.8% in the window. The Lee *form* is the floor, not
   the coefficients — worth stating, because the obvious next move (more coefficients)
   will not help.

**Structural confirmations from the same probe**, both worth keeping:

- `rrs × Q = R` to **0.00%** at every geometry in the files checked, so PB24's `rrs` is
  genuinely direction-dependent and is paired with `Rrs` in the *same* direction. The
  alternative reading — that `rrs` is tabulated at the Snell-refracted angle — was tested
  and refuted: pairing `Rrs(θv)` with `rrs` interpolated to the refracted angle flattens
  the ratio only partly (0.53 → 0.49 at 60°, still 0.30 at 87.5°), so refraction explains
  some of the fall-off and the Fresnel transmittance the rest.
- The fit is one `lstsq` per grid cell, so it has no seed, no learning rate and no stopping
  rule, and `fit_surface_transfer` **raises** if any cell has no samples rather than
  leaving a hole for the interpolator to cross in silence.

**Tests: +12**, suite **358 passed**, ruff clean.

> **Correction note (2026-11-04, M8 task 4; `rt_fit_pb24.md` Q9c).** The pairing
> this section fitted and refuted is backwards. PB24 tabulates `rrs` (and `Q`) at
> the **in-water** angle and `Rrs` at the above-water one, so `Rrs(θ)` pairs with
> `rrs` at the Snell angle `asin(sin θ / 1.34)`, not at the same nominal `θ`. The
> `rrs × Q = R` check cannot decide the question (`Q` is tabulated per in-water
> direction too, so the identity holds in any direction), and the refuted
> "refracted pairing" probe interpolated in the wrong direction. Measured
> correctly (M8 task 3, all 5000 realisations), `Rrs(θ)/rrs(θ_w)` normalised at
> nadir follows the flat-surface Fresnel `T(θ)/T(0)` to within 0.1–3.3% (median)
> out to 70°. Consequences: (i) "A falls from 0.53 to 0.34" and the **"7.2×
> better"** gain at θv = 60° are mostly surface physics (Fresnel transmittance)
> seen through the mismatch — correctly paired, Lee's nadir constants err 6.8%
> at θv = 60°, not 33%, and the shipped table errs 16%, worse than no table;
> (ii) the "all three angles earn their place" and "a table beats a smooth
> function" findings were measured on the mismatch and are not evidence about
> the surface; (iii) `surface_pb24.npz` stays loadable (and is still what
> `rrs_to_Rrs(..., geometry=...)` defaults to) but is documented as superseded;
> M8 task 4's `conventions.FresnelTransfer` is the physical two-number
> replacement (§7c.4).

### 7.11 Task 8 as built — O25 over the full geometry

`O25Table` holds the four coefficients on the whole `(theta_s, theta_v, dphi)` grid;
`Rrs_o25` dispatches on the type, so `O25_L23_REFIT` and the 1-D path are untouched.
`fit_o25_table` is the 3-D counterpart of `fit_o25` — still one `lstsq` per cell, still no
seed or stopping rule — and refuses a cell with fewer than 40 samples. The trilinear
machinery is `conventions.interp_geometry`, shared with §7.10's `SurfaceTransfer`: one
implementation, tested once.

**`fit_o25`'s `zeniths` default is gone.** It was `(0.0, 30.0, 60.0)` — right for L23,
silently wrong anywhere else, and on PB24 it would have fitted 3 of the 8 in-window
zeniths and interpolated across the other 5 without a word. It now derives the list from
the training data, and naming a subset that omits an angle the data contains **raises**.
The old test pinned the old default and was rewritten; a companion test pins that holding
a zenith out of the mask yields a table with fewer rows, so the clamp at evaluation time
is visible rather than accidental.

**Held-out result** (120 realisations, fitted on 96, scored on 24), rRMS in `rrs` through
the §7.10 transfer:

| θv | 0° | 20° | 40° | 60° | 70° | all |
|---|---|---|---|---|---|---|
| θs-only refit | 4.69% | 5.76% | 9.51% | 15.44% | 18.95% | 11.03% |
| 3-D refit | 2.58% | 3.15% | 6.01% | 9.30% | 10.97% | **6.59%** |
| gain | 1.82× | 1.83× | 1.58× | 1.66× | 1.73× | **1.67×** |

Three consequences.

1. **The extra axes earn their place**, and the gain is roughly *uniform* in view angle
   rather than concentrated off-nadir. The reason is that the zenith-only fit's error comes
   from pooling all 104 view geometries into four numbers per solar zenith, which damages
   nadir as much as 70°.
2. **This is the measurement that justifies the task order.** Scored through the *nadir*
   transfer instead, the same comparison reads 20.02% vs 18.89% — a **1.06×** gain. Built
   in the other order, task 8 would have concluded the extra axes did not matter, because
   the interface error swamps both models. A test pins the contrast.
3. **The benchmark M5 is gated against is far weaker than M4's.** O25 refit on PB24 scores
   **6.59%** where its L23 refit scored **0.69%**. PB24 spans 12× in `B_p` and O25 has no
   phase-function input at all, so this is M5's own axis appearing in the rival's score. It
   must always be quoted as O25's number *on this data*; setting 6.59% beside 0.69% would
   be comparing two datasets, not two models.

**On the direction of the bias, restated.** §7.2 recorded that PB24 favours O25 because it
is O25's calibration set. That holds for the *published* O25. For the O25 we can fit, the
zenith-only table was a handicap we imposed, and this task removes it — so any margin the
hybrid shows at task 11 is now earned rather than manufactured.

**Tests: +10**, suite **368 passed**, ruff clean.

### 7.12 Task 9 as built — the analytic models on PB24

`design/py/run_pb24_validation.py` writes `design/validation_pb24/` (metrics.md, three
CSVs, three figures). 200 realisations x 1300 geometries; O25 refit on **each split's own
training mask**, with task 8's full-geometry table and scored through task 7's transfer.

| model | realisation (held out) | `B_p` band (held out) | geometry (held out) | non-physical % |
|---|---|---|---|---|
| standard Gordon | 20.41 | 20.81 | 45.46 | 0.00 |
| ZTT backbone | *not a usable number — see below* | | | **22.32** |
| **O25, refit on PB24** | **6.53** | **6.02** | **22.46** | 0.00 |

The realisation and `B_p` splits are restricted to Q14's window; the geometry split carries
the shell. Unrestricted on an `angles="all"` batch they would mix in-window and shell
samples on both sides, so one number would have answered two questions and neither cleanly.

**PB24 is much harder than L23 for every model.** Gordon goes 7.21% → 20.41%, O25's refit
0.69% → 6.53%. The benchmark M5's gate is measured against is therefore ~10x weaker than
M4's, which is not a weaker benchmark — it is a harder dataset, and setting the two numbers
side by side would be comparing datasets and calling it models.

**ZTT is outside its validity domain, and this is the milestone's most consequential
finding so far.**

> **Corrected at task 11.** This section originally attributed the failure to
> `mu_infinity_tt2017` being evaluated beyond the `bb/a` range it was fitted on. That
> mechanism is real but it is **not the main cause**: of the non-physical predictions,
> only **1%** have `µ∞ ≤ 0`, while **68%** have **`psi_KLu(ψ) < 0`**. ZTT's `psi_KLu`
> parameterization goes negative for scattering angles **75.5°–108.7°** — near 90° — which
> flips the `(a/bb)(1 − cos θv · ψ_KLu / µ∞)` term and hence the whole denominator. L23
> fixes the view at nadir, so ψ never left the backscatter region and this could not fire;
> PB24's full BRDF sweeps ψ down to 75°. The failure is therefore **geometric, not
> IOP-driven**, which the stratification confirms: 3% of predictions are >100% wrong at
> nadir against **41% at θv = 60°**, and 5% at Δφ = 0° against **34% at Δφ = 180°**, while
> restricting `bb/a` to L23's range barely helps at all. §7.13 below is written on the
> corrected mechanism.

For the record, the `bb/a` excursion is real even though it is not the main cause: L23
spans `bb/a` up to **0.59**, PB24 reaches **3.54**, and 7.4% of its values lie beyond
anything L23 probed, where the fitted µ∞ polynomial reaches −0.027. Measured
consequences of the failure as a whole:

- **22.3% of ZTT's predicted `rrs` are ≤ 0** — non-physical, not merely wrong.
- Its **rRMS is not a stable statistic**: 7061–18972% over 50/100/200/400 realisations,
  determined by a handful of sign flips. Its stable statistics are the **median relative
  error (~11%**, against 5.9% on L23) and the **non-physical share (14–22%)**.
- Hence the table's **non-physical %** column. A model returning negative reflectance is
  out of domain rather than inaccurate, and an rRMS cannot express the difference — the
  same few samples that dominate the RMS also conceal how many there are.

**What it does to task 11.** The hybrid is `rrs_ZTT · (1 + δ)` with `|δ| ≤ 0.5`. No bounded
*relative* correction can turn a negative backbone into a positive reflectance, so on ~a
fifth of PB24 the hybrid's functional form has nothing to correct toward. Raised as
**Q17**, with four options and a recommendation (restrict the envelope in `bb/a` now, refit
µ∞ from PB24's tabulated `mu_u`/`mu_tot` at task 13).

**Gates.** Six artefact tests: the CSVs parse with the columns they promise (model names
contain commas), O25 is labelled a refit in every artefact, the view-angle headers are
derived from the same labels as the values (task 6's alignment fix), the wavelength CSV
covers the OLCI grid, the non-physical column reports ZTT and not the others, and the
markdown and CSV of one run are checked against each other row by row — the stale-figure
lesson, enforced.

**Tests: +6**, suite **374 passed**, ruff clean.

> **Correction note (2026-11-04, M8 task 4; `rt_fit_pb24.md` Q9).** Every PB24
> number in this section is on M5's pairing of `Rrs(θ)` with `rrs` at the same
> nominal `θ` (see the note closing §7.10): the ZTT rows read the in-water
> angle as the view zenith, and **O25's 6.53 / 6.02 / 22.46%** were scored in
> `rrs` *through the mismatched §7.10 table*, so they charge O25 with a
> transfer error that is not O25's. ψ is also on the unrefracted angle: with
> `theta_v` refracted (M8 task 4) the window's minimum ψ is 90.9°, not ~44–65°,
> 25% of it lies below 134° (not 42%) and 4.8% below Ψ_KLu's sign flip (not
> 16%). These numbers are redone on correctly paired data, against the
> published O25 as well as the refit, in M8 task 6; quote those, not these.

### 7.13 Task 10 as built — the envelope belongs to the model

`SUPPORTED_THETA_S` was a single module constant consulted by **every** emulator's domain
check. Correct with one model; unsafe with two, because widening it for a PB24-trained net
would have widened the shipped L23 net's envelope with it — and a 65° query against a model
trained to 60° would have become "in domain", which is precisely the seed-dependent regime
M4 measured and warned about (§5.5).

So the envelope is now an **`Envelope`** — `theta_s`, `theta_v`, `dphi`, each a range or
`None` meaning "judge by the trained range" — carried as a **static field of `Emulator`**
and written into the weights file. `_effective_domain` generalises from the solar zenith to
all three angles; `fit()` takes `envelope=`; `SUPPORTED_THETA_S` survives as the default's
value, so `test_validation.py`'s pin keeps its intent.

Four details worth recording:

1. **Three call states have to stay distinguishable**, which is why a sentinel exists:
   unset means *this model's* envelope, `None` keeps its M4 meaning of "the trained range",
   and a `(lo, hi)` tuple keeps its M4 meaning of "the solar zenith specifically". Without
   the sentinel, "not passed" and "passed `None`" would be the same call and one of the two
   established meanings would have been lost silently.
2. **`cos` is not monotonic over azimuth.** Bounding `cos_dphi` by its endpoints would
   narrow an envelope that spans 0° or 180°, where the interior attains ±1. `_cos_bounds`
   walks the interior extrema; narrowing a domain check silently is the one direction of
   error it must not make.
3. **Old weight files keep their meaning.** The committed L23 `.npz` predates the envelope
   key, so `load` gives it the default — which is what it was evaluated under. Pinned by a
   test that asserts the key is *absent* from the shipped file.
4. **`None` is encoded as NaN** in the `.npz`, because npz has no null and any sentinel
   angle would be indistinguishable from a real one.

**A defect this task introduced, caught by its own gate.** `out_of_domain_mask`'s default
was left at the old constant while `out_of_domain`'s moved to the sentinel, so the traceable
predicate and the reported one disagreed — the exact PR #12 divergence, reintroduced. The
test written for that defect class failed on the first run and named the disagreement.

**Tests: +10**, suite **384 passed**, ruff clean.

### 7.14 Task 11 as built — the retrain, and why its gate fails

**No weights were shipped.** `design/py/train_emulator_pb24.py` refuses to write when the
gate fails, because a committed `.npz` is a claim that the model is usable and `load()`
carries no hint of provenance.

**The result** (300 realisations, 3 seeds, held out, scored on the **full** test set;
`fit_pb24` + per-axis geometry stride):

| stride | δ_max | split | hybrid | **oracle** | O25 | gate |
|---|---|---|---|---|---|---|
| (1,2,2) | 0.5 | realisation | 5484.65% | **5324.10%** | 5.43% | FAIL |
| (1,2,2) | 0.5 | `B_p` band | 4052.36% | **3954.03%** | 5.37% | FAIL |
| (1,2,2) | 1.0 | realisation | 892.21% | **34.89%** | 5.43% | FAIL |
| (1,2,2) | 1.0 | `B_p` band | 694.05% | **35.14%** | 5.37% | FAIL |
| (1,3,4) | 0.5 | realisation | 7872.24% | **7785.27%** | 5.43% | FAIL |

**The oracle column is the whole finding.** It is `rrs_ZTT · (1 + clip(truth/rrs_ZTT − 1,
−δ, δ))` — the correction chosen *with the truth in hand*. No emulator can beat it. At the
shipped `δ_max = 0.5` the trained hybrid is within **3%** of it, so the network is not the
limitation: **the functional form is**. And doubling the bound is not a fix either — the
oracle only reaches 34.89%, still 6× worse than O25, because a negative backbone requires
`1 + δ < 0` and **no bounded relative correction of any size can repair it**.

That closes off Q17 options 1 and 2 as sufficient answers. Either the backbone is fixed
(option 3 — refit µ∞ *and* `psi_KLu`, task 13) or the correction stops being multiplicative
(option 4). JXP kept option 4 live; this is the measurement that makes it necessary rather
than possible.

**Q16, answered by measurement rather than assumption.** Two geometry strides were trained
and compared: the denser (1,2,2) scores 5484% against (1,3,4)'s 7872%, so density helps
even in this regime. A **per-axis** stride had to be added to the loader first: a flat
stride over the flattened geometry list does not preserve the grid's product structure, so
`fit_o25_table` found 713 of 832 cells empty and refused — the gate's own rival could not be
fitted on the batch the hybrid was trained on.

**Three defects an adversarial audit found in the first version, all fixed and pinned:**

1. **A leak.** The emulator was fit once on the realisation split and scored on the `B_p`
   split as well — of which **75% of held-out realisations sit in that training set**. The
   `bp_band` number would have been training error compared against an honestly refit
   rival. `fit_pb24` takes `kind` for exactly this reason and is now called with it.
2. **A comparison that flattered us.** Both models were scored only where the backbone is
   physical. That excludes the samples only *our* form cannot represent, and since the
   cause is geometric it narrows the geometry range with them. Measured: **O25 scores
   9.46% on precisely the samples the restriction would drop**, so the exclusion was
   self-flattery. Everything is now scored on the full test set; the restricted view
   survives as a labelled diagnostic.
3. **A handicap on the rival.** O25 was fitted in `Rrs` and converted to `rrs`, paying the
   surface transfer's residual that the emulator never pays. Fitted directly in `rrs` it
   scores **5.43%** against **5.74%**. Both are reported.

A fourth, noted and not yet acted on: `make_splits(seed=23)` permutes whatever realisation
set it is given, so **"seed 23" does not name one partition** — the shipped surface transfer
was fitted on a 400-realisation split whose train side overlaps this gate's 800-realisation
test side. It sits only in O25's path, so it favours the rival and a FAIL is conservative,
but the hazard is repo-wide and belongs in task 16's report.

**Tests: +14**, suite **392 passed**, ruff clean.

### 7.15 Task 12 as built — the cross-dataset check

`design/py/cross_dataset.py`: train on PB24, score on L23 without refitting. Task 11's
failure sharpened the question. On PB24 the backbone is non-physical on ~20% of samples; on
L23 it is healthy (5.93%). So L23 discriminates between an emulator that learned the
residual physics and one that learned something local to its training set.

**Result** — 150 realisations, 3000 steps, seed 23, L23's held-out scenes, rRMS in `rrs`:

| model | all 81 bands | overlap (71 bands) | 350–395 nm |
|---|---|---|---|
| ZTT backbone | 5.93% | 5.99% | 5.54% |
| hybrid, **PB24**-trained | **27.01%** | 28.56% | 10.99% |
| hybrid, L23-trained (shipped) | 0.30% | 0.28% | 0.43% |

**It does not transfer.** The PB24-trained correction makes L23 four to five times worse
than applying no correction at all. Under Q13's promotion rule — fixed before any number
existed — `load_default()` therefore stays with the L23 model, and the test encodes that
as a conditional evaluated from both sides rather than as a pin on today's answer.

**A claim corrected before it was written down.** The obvious reading is "it learned to
compensate for a broken backbone". That asserts a structure, so it was measured: the
correlation between the PB24 model's correction and what L23's backbone actually needs is
**−0.028**, against **+0.999** for the L23-trained model on the same data. There is no
relationship — it applies a median **+21.6%** where the backbone needs **+2.4%**. The
supportable claim is the weaker one: **nothing transferable was learned**, and the
compensation story remains a hypothesis rather than a finding.

**Nor is it plain feature extrapolation.** Only `wave_nm` leaves the trained range (12.3%
of values, L23's ten bands below 400 nm); every IOP and geometry feature sits inside PB24's
domain, and restricting to the 71 overlapping bands leaves the number essentially unchanged
(28.56%). So "it was asked outside its box" does not explain it either.

**Both caveats travel with the number**: the model flags **100%** of L23 as out of domain
(the `wave_nm` breach is enough on its own, since `out_of_domain_mask` fires when any
feature at any wavelength breaches), and the grids share only 71 of 81 bands, with the rest
reported separately.

**Tests: +4** — the band overlap is computed and asserted non-empty; the transfer failure is
pinned together with the out-of-domain flag, so the number can never be quoted as if the
model were being used properly; and the promotion rule is a conditional that computes both
sides.

### 7.16 Task 13 as built — ZTT's internals, and the caveat that cannot be closed

Three questions were asked of PB24's tabulated AOPs. The answers explain the milestone's
central failure and close one of Q17's options.

**1. `mu_d` is ~4× worse than advertised, worst where the sun is low, and goes negative.**
Against PB24's tabulated `mu_d`, over all 5000 realisations: median **4.17%**, and the
paper's <1% claim (§2.7) is violated at *every* tabulated zenith, even at its best. Per
solar zenith: 1.6% at 40°, 5.4% at 50°, 9.2% at 60°, **14.1% at 70–80°**. (The 2.2% at
87.75° is a sign crossing of the error, not recovered skill.)

More seriously, **ZTT's `mu_d` reaches −1.020** — an average cosine of the downwelling
field cannot be negative — with 550 values ≤ 0 across the release. Every value below 0.3
occurs at **`bb/a` > 1.36**, far outside `Md_star`'s fitted range of 1e-4…1e-1; **36% of
PB24's (realisation, band) pairs exceed 0.1**, and the release reaches `bb/a` = 20.1.
Restricted to `bb/a` ≤ 0.1 the minimum is a physical 0.666. So this is the same story as
`F(ψ)` on a second axis: a fitted expression evaluated far outside its range. Pinned by a
test.

**2. The backbone's collapse is the published model's own stated validity domain.** This
supersedes §7.12's first attribution (`bb/a`) and completes task 11's correction:

- `F_psi` is a quartic in the in-water scattering angle whose docstring already records the
  paper's fitted range — **ψ ≳ 134°**, ">95% of the angles a polar orbiter sees".
- `Ψ_KLu = 1 + F(ψ)` **crosses zero at ψ = 110.4°** and is negative for everything below,
  which flips the sign of the `(a/bb)(1 − cos θv · Ψ_KLu / µ∞)` term and hence of the whole
  denominator.
- In PB24's **sanctioned Q14 window, 42% of geometries have ψ < 134°** (outside the fitted
  range) and **16% have ψ < 110.4°** (actually sign-flipped); the full grid reaches
  **ψ = 44.3°**, where `Ψ_KLu` is **−60.6**. The two percentages answer different
  questions and both matter: the first is how much of the window is extrapolation, the
  second is how much of it is structurally broken.
- **L23's minimum ψ is above 134°.** Nadir viewing pins the scattering angle near
  backscatter, so the Week-1 prototype could not have discovered this at any level of care.

So ZTT is not mis-transcribed here and not mis-used by accident: it is being evaluated
tens of degrees outside the range its authors fitted, on nearly half of the geometry M5
sanctioned.

**3. Q17's option 3 is closed — µ∞ cannot be *properly* refit from PB24.** µ∞ is the
*asymptotic* mean cosine, `µ∞ = a/K∞`, and `K∞` is by definition independent of the
incident field. PB24 tabulates `Kd`, `Ku`, `Ko`, `Kod`, `Kou`, `Knet`, `KLu` — and **every
one varies by a median ~1.4× across solar zenith** (39–47% of its mean over 0–80°), so none
is `K∞`. These are *surface* K's; the release contains no asymptotic quantity.

The proxies rank as that predicts: **`a/Kd` is the only defensible one** — 100% inside
(0, 1], because `Kd ≥ a` structurally, median 0.721, and closest to TT2017 (median
difference 13.7%) — while `a/Ko` leaves (0,1] on 14% of samples and `a/Kou` on 34%. But
`a/Kd` is a *downwelling surface* attenuation standing in for an asymptotic quantity, and
it carries the corresponding bias (0.721 against TT2017's 0.797). Adopting it would replace
a published parameterization with a proxy of our own whose error we could not characterise
— which is the thing §7.16's own gate was written to avoid. **So the standing Equation-(8)
caveat cannot be closed with PB24**, and a test pins the reason, written so it fails if any
K turns out to be θs-independent after all.

**A cross-check worth keeping**, because it separates "the model disagrees" from "the data
disagrees": Gershun's law, `a/Knet = mu_tot`, holds in PB24 to a median ratio of **0.9999**
(5–95%: 0.9964–1.0012). The tabulated K's, `a`, and the average cosines are mutually
consistent, so every disagreement above is ZTT's, not PB24's.

**Two out-of-domain axes, compounding.** The denominator term
`(a/bb)(1 − cos θv · Ψ_KLu / µ∞)` can change sign through *either* factor: the geometry (ψ
below 110.4°) or the IOPs (`bb/a` > 0.1 breaks both `Md_star` and the TT2017 µ∞, each of
which goes negative on this data). A third, milder extrapolation: `eta_bb` spans 3.9e-6 to
0.994 while TT2017's lowest knot is 0.0098, so the interpolation clamps below it.

**The consequence for the milestone.** Q17's answer made option 3 "task 13's output". It is
unavailable — and even if it were available it would address the wrong term, since task 11
measured µ∞ at 1% of the non-physical predictions against `psi_KLu`'s 68%. Refitting `F(ψ)`
is no better placed: it is *defined* as `K_Lu/K∞ − 1`, so it needs `K∞` as well. **Neither
of ZTT's two failing internals can be repaired from PB24.** What remains is Q17 option 4
(a correction form that does not multiply the backbone), a different backbone, or reference
data that tabulates an asymptotic K.

**Tests: +5**, suite **400 passed**, ruff clean.

### 7.17 Task 14 as built — the backward-VSF axis

`PhaseParams` gained two optional fields, and `robust/rt/ztt.py` gained
`P_bb_from_phase(phase_params, psi)` which `rrs_ZTT` calls when no explicit `P_bb` is
supplied:

```
Pbb(psi) = beta_tilde_pi * S_ST(psi)/S_ST(180) * (psi/180)**(-backward_slope)
```

- **`beta_tilde_pi`** — the `β̃(π)` design §4.2 names: `Pbb(180°) = βp(180°)/bb_p`, sr⁻¹.
  It *rescales* the shape, so passing Sullivan's own 0.153 reproduces the fixed shape.
- **`backward_slope`** — the second parameter: a dimensionless tilt across the backward
  hemisphere, pivoting at 180° so the two are independent. Zero leaves Sullivan's angular
  dependence untouched.
- Either field `None` takes its neutral value, so a `PhaseParams(B_p=...)` gives exactly
  `P_bb_sullivan(psi)`.

**The gate, clause by clause.** All 400 pre-existing tests passed **untouched** and **no
call site changed** — the M1 design decision (§3.2) to make the phase function a container
rather than a bare array, vindicated at the moment it was meant to be. `None` is
bit-identical, asserted with `assert_array_equal` rather than a tolerance because that is
an exact claim. And the fields are gradient-checked through task 6's extended
`gradient_report`, which is precisely why task 6 came first: the pre-M5 closure rebuilt
`PhaseParams(B_p=...)` and would have discarded these fields silently, certifying the model
at the wrong phase function while reporting a flawless 0.0.

**A silent-broadcast bug, found while writing the tests.** `rrs_ZTT` hands ψ in as
`(n_sample, 1)` so it spreads across wavelength; a per-sample parameter arrives as
`(n_sample,)`; and `(n, 1) * (n,)` broadcasts to **`(n, n)`** rather than raising. It fails
loudly only when `n_sample != n_wave`, so a test written with a square batch would have
passed while the model computed something else entirely. `P_bb_from_phase` now aligns
trailing axes explicitly, and a test exercises both a square and a non-square batch.

**Not calibrated, and the docstrings say so.** No dataset here constrains these fields:
PB24 prescribes its phase functions and does not tabulate `βp(ψ)` (§7.2). The power law is
the simplest smooth, differentiable, pivot-neutral one-parameter tilt — a choice, not a
measurement. The fields are an axis to sweep and an interface for the inversion to build
against; any result that varies them must report the values used and that they are inputs.

**Tests: +7**, suite **407 passed**, ruff clean.

### 7.18 What an adversarial review of the sequence found

The first draft of §7.5 was reviewed against the source by an independent agent instructed
to find what it got wrong. It found enough to justify a second draft, and the findings are
kept here because they are all of the same kind: **the M0–M4 machinery quietly assumes L23
is the only dataset**, and the plan had assumed it was general.

1. **The cross-dataset check could not have passed.** L23 spans 350–750 nm; PB24 OLCI
   spans 400–753. `wave_nm` is a live feature, the domain is the training min/max, and
   `out_of_domain_mask` flags a sample if **any** feature at **any** λ breaches
   (`emulator.py:704`). 350 nm sits 14% of the span below the boundary against
   `DOMAIN_TOL = 0.01`, so **every L23 sample** would be flagged and — under the default
   `on_out_of_domain="ztt"` — the "cross-dataset number" would have been the bare backbone
   scored on 100% of L23. Now task 12: score the overlap, report the flagged fraction,
   treat 350–395 nm as the extrapolation it is.
2. **The O25 benchmark would have been a straw man.** `fit_o25` groups by solar zenith
   only (`baselines.py:374`) and `o25_coefficients` interpolates a 1-D table in θs
   (`baselines.py:202`) — there is no view-angle axis. On PB24 that averages 104 view
   geometries into four coefficients per zenith, and the default
   `zeniths=(0.0, 30.0, 60.0)` (`baselines.py:313`) **succeeds silently** while using 3 of
   the 8 in-window zeniths. This also **reverses** §7.2's framing: the *published* O25 is
   favoured by its own calibration set, but the O25 we can currently fit is handicapped
   off-nadir, so "beat O25 on PB24" could have been won on the fitter's limitations. Now
   task 8, before the benchmark.
3. **Three gates could not be expressed.** `gradient_report` raises unless the perturbed
   set is exactly `{a, bb_p, B_p, theta_s}` (`validation.py:317`) — a guard added at M4 for
   good reason — so no gradient gate on `theta_v`, `dphi` or new `PhaseParams` fields was
   possible; and `scalar()` rebuilds `PhaseParams(B_p=...)` (`validation.py:337`), silently
   dropping any other field, which would certify a task-14 model at the wrong phase
   function with no symptom. Now task 6, upstream of 7, 11 and 14.
4. **The envelope is one package-wide constant.** `SUPPORTED_THETA_S` (`emulator.py:201`)
   is the default for *every* emulator's domain check, with no view-angle counterpart.
   Widening it for the PB24 model would have widened the shipped L23 model's envelope too.
   Now task 10, and it must land before the API freeze.
5. **The loader's field list was too small.** `L23Batch` carries `Rrs` alone
   (`l23.py:139`); tasks 7, 9 and 13 need `rrs`, `Q` and the µ's. Because the cache is
   gated bit-identically, adding fields later invalidates the fixture — so the field list
   is a task-4 decision, not an afterthought.
6. **Task 13's promise exceeded the code.** `ztt.py` has `mu_d`, `mu_infinity` and
   `mu_infinity_tt2017` — no `mu_u`, `mu_tot` or `Q` — and PB24's `mu_u`/`mu_tot` are
   near-surface AOPs while µ∞ is asymptotic. Only `mu_d` is directly comparable; §7.2's
   consequence 3 ("the Eq-(8) substitution becomes directly measurable") is **narrowed**
   to that, plus an honest statement about µ∞.
7. **Two gates would have passed vacuously.** The zero-`rrs` filter removes nothing inside
   the Q14 window, so asserting its count there proves nothing; and the geometry split's
   test set is empty on a default load, so "contains only θ ≥ 80°" is true of the empty
   set. Both moved onto the shell load, with non-emptiness asserted.
8. **A stated dependency was wrong**, and one doc claim was: task 7's gate needs the
   held-out split from task 5, not just the loader; and `out_of_domain` /
   `out_of_domain_mask` are `Emulator` **methods**, not module exports, contrary to the
   API list in the M5 hand-off (verified: `hasattr(emulator, "out_of_domain")` is `False`).

The scale problem the review raised — `fit()` is full-batch and PB24 is 83× L23 — became
**Q16**.

---

## 7b. M7 — ZTT refit to L23

*Status: ✅ complete 2026-10-31 (tasks 1–7, §7b.5–11); the acceptance gate
passed (§7b.10). Decisions Q1–Q12 and their
reasoning are in [`claude_prompts/RT/rt_fit_ztt.md`](../claude_prompts/RT/rt_fit_ztt.md);
design [`rt_elastic_model.md`](rt_elastic_model.md) §4.6; tasks in the coding plan's
M7.*

### 7b.1 Why now, and why L23

§7.16 closed the µ∞ question **for PB24**: it has only surface K's, so it holds
no asymptotic quantity. L23's `_profile.nc` files, which no loader has read until
now, do. They tabulate `Ed_z, Eu_z, Eo_z, Eod_z, Eou_z, Lu_z, KEd_z, KEu_z,
KLu_z, md_z, mu_z` at 61 depths (−1, 0, 0.1 … 1 m, then 1 m steps to 50 m), about
727 MB per file.

### 7b.2 Measured before any build (scratch scripts, 2026-10-30)

| check | result |
|---|---|
| Gershun at 50 m, `(Ed−Eu)/Eo` vs `a/KEd` | median ratio 0.9999 |
| `md_z(0⁻)` vs `Ed/Eod` at 0⁻ | identical (it *is* µd) |
| KEd, KEu, KLu within 1% of each other at 50 m | 63% / 82% / 56% of (scene, λ) at 0° / 30° / 60° |
| median \|µ(50 m, 60°)/µ(50 m, 0°) − 1\| | **9.8%**, so 50 m is often **not** asymptotic: µ∞ needs a depth→∞ extrapolation shared across zeniths |
| TT2017 µ∞ / L23 µ(50 m, 0°) | median 1.000; 16–84%: 0.975–1.035 |
| naive Eq. (8) LSQ on "converged" 0° points | MAPE 0.57%, max 92% (the non-asymptotic tail) |
| ZTT µd / L23 µd(0⁻), median | 0.981 / 0.999 / **1.087** at 0° / 30° / 60° |
| L23 µd(60°)/µd(0°) across scenes | 0.787–0.820 (Eq. 14's factorization holds to ±2%) |
| `bbph/bph`, `bbd/bd` | 0.0100 and 0.0180, constant to 1e-6: two FF components (Loisel et al. 2023 §2) |
| L23 domain | bb/a 1.1e-4–0.59; η_bb 0.017–0.97 |

### 7b.3 Decisions (Q1–Q12)

- **µ∞ default is physical** (from profiles); the closure fit ships as
  `mu_inf_model="l23_closure"` (Q1).
- **The hybrid pins to its training backbone**: each learned artefact records
  its variant, and existing files default to `tt2017`. Retraining comes later
  (Q2a).
- **Clamp** log(bb/a) and log η_bb to the fitted box (Q3).
- **Refit both µ∞ and M*_d** (Q4), with M*_d **jointly with** a two-coefficient
  atmospheric correction c(θs′) on TT's M⁺_d (Q10b).
- **L23's own FF phase function** in the L23 variant, falling back silently to
  Sullivan when `PhaseParams` lacks the FF fields (Q5, Q9). The FF (n, µ)
  convention is assumed to be HydroLight's (Mobley et al. 2002), since L23 does
  not state it (Q8).
- **Ψ_KLu is a diagnostic only** (Q11). **PB24** gets a µd/Ψ_KLu re-check if
  the new download lands at `$OS_COLOR/SD/v5`; µ∞ from PB24 only if it has
  profiles (Q12).
- **Names:** "ZTT (L23 µ∞)", "ZTT (TT2017 µ∞)"; "ZTT 2018" reserved (Q7).

### 7b.4 Interaction with the `forward` freeze (§8.0)

Appending `PhaseParams.ff_B` / `ff_weight` (default `None`) and keyword-only
arguments to `rrs_ZTT` is **permitted**. Changing what `forward(mode="ztt")`
returns, by moving the backbone default, counts as *changing what an existing
default does*. So it is done deliberately: the pinned `mode="ztt"` values are
re-baselined in the same change, and the hybrid's pinned values must not move.

### 7b.5 Task 1 as built — the profile product, and why it cannot supply µ∞ alone

**Built.** In `robust/rt/data/l23.py` (new section "depth profiles (M7)"):

- `load_mu_profiles(zenith, ...)` returns µ(z) = (Ed − Eu)/Eo at every depth.
  This is item (a). Irradiances below `PROFILE_E_MIN = 1e-30` come back as NaN.
- `build_profile_product(...)` returns an `L23ProfileProduct` with, per
  (scene, λ): `z_deep` (the deepest depth usable at *every* zenith), `mu_deep`
  (per zenith), `spread` across zeniths, `flag`, `mu_inf` (finite only where
  asymptotic), `mu_d0` = `md_z(0⁻)`, and `KLu0` = `KLu_z(0⁻)` (per zenith).
- `save_profile_product` / `load_profile_product` write and read the cache
  atomically, with a JSON provenance header and no timestamp, so a rebuild is
  bit-identical. A stale `PROFILE_PRODUCT_VERSION` is refused.
- `default_profile_product_path()` is
  `$OS_COLOR/Loisel2023/derived/l23_profile_product_v1.npz` (12.8 MB, next to
  the data, not committed).
- The profile reader seam is `(x, zenith, fields, depths) -> dict`. It reads
  only the named fields and depths (`isel` before `.data`). The full build
  takes 7 s.
- `write_profile_fixture` / `profile_npz_reader` serve a committed fixture,
  `robust/tests/files/l23_profile_fixture.npz` (556 kB: 16 scenes spread over
  the release × 8 depths × 3 zeniths, raw fields). The writer checks the
  fixture holds both real flags before replacing anything.
- `design/py/build_l23_profile_product.py` builds the cache and writes
  `design/ztt_l23/profile_product.md` and `fig_profile_coverage.png`.
- `design/py/explore_mu_inf_eigen.py` is **exploratory**, not pipeline: the
  asymptotic-eigenvalue µ∞ behind Q13.

**Measured.**

- **Zero irradiances at depth.** At 50 m, 1.2% of `Eo_z` values are exactly 0
  (350–370 and 730–750 nm), and positive values reach float32 denormals
  (1e-45). Hence `z_deep` is the deepest *usable* depth, not a fixed 50 m. It
  is 50 m for ≥ 84% of points and never shallower than 18 m, so no point is
  `unusable` in the full release; tests inject that flag synthetically.
- **Gershun holds:** median |(Ed−Eu)/Eo ÷ a/KEd − 1| < 1e-3 at 50 m at every
  zenith (gate).
- **The profiles reach µ∞ on only 2.4% of (scene, λ).** That is the share
  where the three zeniths agree to < 1% at depth. The median spread is 9.3%
  and the 99th percentile 20%. Reaching agreement takes about ≥ 20
  *scattering* lengths, and the asymptotic points are all particle-dominated:
  η_bb 0.03–0.58 (median 0.10) against the release's median 0.49, and
  bb/a 0.002–0.086. Clear blue water, at about 1.5 optical depths by 50 m,
  never gets there (`fig_profile_coverage.png`).
- **No extrapolation is trustworthy.** µ(z) approaches its limit
  non-monotonically: 0° falls from above while 60° falls and then rises, so a
  single exponential can't describe it, and a multi-mode fit has more freedom
  than 50 m constrains. The plan's `extrapolated` flag is therefore
  `not_asymptotic`, and `mu_inf` is NaN there rather than guessed.
- **µd(0⁻)** medians are 0.950 / 0.888 / 0.752 at 0° / 30° / 60°. These are the
  task 3 targets; the ZTT comparison is in §7b.2.

**What replaces the profiles as the µ∞ source (Q13, open).** µ∞ is an IOP. It
is the smallest-attenuation eigenmode of the azimuthally averaged RTE, so it can
be computed exactly from L23's own inputs: pure water plus the two FF
components (Mobley-2002 convention, Q8). This is a double-Gauss discrete
ordinate eigenproblem with a δ-truncated forward peak, at ~0.3–0.8 ms per
point. On the profile-asymptotic points it reads **1.41% high** (16–84%:
1.08–1.70%). That figure is numerically converged: it doesn't change with
quadrature order, truncation angle, or the water depolarization. Of five FF
conventions tried, Mobley-2002 gives the smallest offset; fixed slope 4.0 or
fixed *n* give +2.0% to +3.5%. Against this eigen µ∞, TT2017 sits at a median
ratio of 1.007, but **1.116 at the 84th percentile and 1.29 at the 99th**. So
TT2017 is worse than the round-1 comparison suggested, because that comparison
used the non-asymptotic µ(50 m).

**Tests:** `robust/tests/test_l23_profiles.py`, 14 tests (10 run without the
data on the fixture and synthetic profiles; 4 gates behind
`needs_l23_profiles`). `needs_l23_profiles` and `L23_PROFILE_FIXTURE` were
added to `conftest.py`.

### 7b.6 Task 2 as built — Fournier–Forand and L23's phase function

**Q13–Q15 answered (2026-10-30).** µ∞ comes from the asymptotic RTE eigenproblem
on L23's IOPs, with the +1.4% offset against HydroLight carried as a stated
systematic (option a). The eigensolver lands at the start of task 3 as a NumPy
fitting utility built on this task's FF (Q14). The cache folder is accepted
(Q15).

**Built.**

- **`robust/rt/phase.py`** (new, pure JAX):
  - `ff_phase(ψ, n, µ)` and `ff_backscatter_ratio(n, µ)`, the Mobley et al.
    (2002) closed forms;
  - `mobley_n(µ)`, the HydroLight convention n = 1.01 + 0.1542(µ − 3);
  - `ff_mu_for_B(B)`: a 4097-point monotone table in log B, then two Newton
    steps. It returns the **exact implicit derivative**: the iterations run on
    constants and a final step carries the gradient. Differentiating through
    the unrolled Newton steps was measured 1.2e-5 off;
  - `ff_phase_for_B` and `P_bb_ff(ψ, ff_B, ff_weight)` =
    Σ w p̃(ψ; B) / Σ w B, component axis last.
- **`PhaseParams.ff_B`, `ff_weight`** are appended and default to `None`.
  `validate()` checks them: both or neither, B in (0, 1), weights ≥ 0 with a
  positive sum, shapes that broadcast. The freeze's field-order pin
  (`test_env.FROZEN_CONTAINERS`) was re-baselined deliberately.
- **`ztt.P_bb_from_phase(..., use_ff=False)`.** FF is used only when the caller
  opts in *and* `ff_B` is set; otherwise it is Sullivan, silently (Q9). Asking
  for FF together with the M5 tilt/rescale fields raises.
  **Why opt-in rather than automatic** (a deviation from the prompt's
  wording): the loader now fills `ff_B` on every netCDF batch, and if
  `rrs_ZTT` honoured it unasked, every full-L23 hybrid number would move
  before task 4 pins the hybrid to its backbone (Q2a). Task 4's
  `variant="l23"` will pass `use_ff=True`.
- **`l23.load_batch`** fills `ff_B` = (0.010, 0.018) and `ff_weight` =
  (bph, bd)/(bph + bd) as `(sample, wave, 2)` whenever the reader supplies the
  new `OPTIONAL_RAW_FIELDS = ("bph", "bd")`. The netCDF reader does. The
  hash-pinned `l23_small.npz` fixture doesn't and is untouched, so its batches
  carry `None` and every pinned forward value is unchanged. `L23_FF_B` holds
  the component order.
- `robust.rt.phase` is exported from `robust.rt`.

**Measured.**

| quantity | value |
|---|---|
| (n, µ) for B = 0.010 / 0.018 | (1.08251, 3.47025) / (1.09944, 3.58001) |
| ∫ p̃ dΩ (quadrature, ψ = π s⁶) | 1 to < 1e-6, B = 0.001–0.035 |
| backward half by quadrature vs closed-form B | agree to 1e-8 |
| B → µ → B, float64 / float32 | ≤ 1e-11 / ≤ 2e-5 relative |
| **FF Pbb(180°)**, B = 0.010 / 0.018 | **0.1506 / 0.1559** sr⁻¹, bracketing Sullivan's **0.1529** |
| L23 Σ w B vs bulk B_p (full release) | agree to 1e-3 (float32 storage of bbnw) |
| L23 scenes with bph = 0 | exist; weight (0, 1) handled |

So for nadir viewing, L23's own phase function differs from Sullivan's by only
about 2% at backscatter. Task 6's ladder will show what that is worth in rrs.

**Tests:** `robust/tests/test_phase.py`, 28 tests: normalization, backward
fraction, round trip, pinned (n, µ) and Pbb(180°), mixture algebra and
broadcasting, bit-for-bit Sullivan fallback, inertness of the new fields in
today's `rrs_ZTT`, jit, float64 grad vs FD for dµ/dB and for ∂Pbb/∂(w, B_ph,
B_d, ψ), validation, and the loader including `select`.

### 7b.7 Task 3 as built — the fits

**Built.**

- **`robust/rt/asymptotic.py`** (NumPy, fitting-only). µ∞ = a/K∞ from the
  azimuthally averaged asymptotic RTE eigenproblem: double-Gauss streams, a
  δ-truncated forward peak, energy-renormalized kernels, and L23's three
  scatterers precomputed once (water with Zhang δ = 0.039; FF B = 0.010 and
  0.018). About 0.8 ms per point; the full release takes about 4 minutes and is
  cached at `$OS_COLOR/Loisel2023/derived/l23_mu_inf_eigen_v2.npz`.
- **`ztt.py` evaluators**, all keyword-only, with defaults that reproduce the
  published model bit for bit:
  - `mu_infinity(..., box=, out_range=)`;
  - `Md_star(..., box=, out_range=)`;
  - `mu_d(..., md_star_coeffs=, md_plus_corr=, box=, md_star_range=)`;
  - `md_plus_correction(θs′, (c1, c2))`;
  - `log_inputs`;
  - `smooth_clip` (softplus corners, `CLAMP_WIDTH` = 0.01 decades on inputs,
    `OUT_CLAMP_WIDTH` = 0.001 on outputs).
- **`design/py/fit_ztt_l23.py`** writes `design/ztt_l23/coefficients.json`,
  `metrics.{json,md}`, `probes.json` and two residual-map figures. The fits are
  linear LSQ on the train scenes:
  - Eq. (8) with relative residuals, to eigen µ∞ at every point (Q13 made the
    plan's down-weighted "extrapolated" class moot);
  - µd's M*_d and c(θs′) **jointly and exactly linearly**: with g = 1/c, the
    residual M*_d/t − g_θ is linear in (m*, g₃₀, g₆₀), since g₀ = 1.
  `--check` refits and compares byte for byte.

**Two numerics corrections made during the task.**

1. **δ-truncation 5° → 2°.** I had claimed task 1's sweep showed the angle
   "barely matters". A test said otherwise: 2° vs 8° differ by 0.24%. A
   convergence study (300 L23 points, 80 vs 160 streams) puts 0°–2° within
   1.7e-4 of the reference, with 5° biasing µ∞ high by 8e-4. Production is now
   2° (eigen cache v2), and the Q13 offset moves from +1.42% to **+1.34%**.
2. **Low-albedo error, pinned.** Against the exact isotropic solution, 80
   streams are exact for ω₀ ≥ 0.5 but −7e-4 at ω₀ = 0.1 and −3e-4 at 0.2. That
   is a ≲ 0.1% low bias on the 16% of L23 points with ω₀ < 0.09.

**Results (held out, 664 scenes × 81 λ; `design/ztt_l23/metrics.md`).**

| | median abs | 16 / 50 / 84 % | 99 % |
|---|---|---|---|
| µ∞ **ZTT (L23 µ∞)** vs eigen | **0.21%** | −0.35 / +0.01 / +0.35 | +1.00 |
| µ∞ ZTT (TT2017 µ∞) vs eigen | 1.08% | +0.00 / +0.65 / **+8.61** | **+23.9** |
| µd **L23 refit**, 0° / 30° / 60° | **0.34 / 0.22 / 0.46%** | | ≤ 2.0 |
| µd TT Table A2, 0° / 30° / 60° | 2.05 / 0.50 / **8.75%** | | ≤ 13.1 |

- Mean |error| of the µ∞ refit is 0.30% train and 0.31% held out, against TT's
  quoted 0.19–3.5% for their own fit. TT2017's error is concentrated at high
  bb/a and high η_bb (`fig_mu_inf_residuals.png`), beyond its fitted
  bb/a ≤ 0.1.
- c(θs′) = 1 − 0.10657u − 0.15865u², i.e. c(30°) = 0.983 and c(60°) = 0.907.
  This removes the +8.7% at 60° almost exactly (`fig_mu_d_residuals.png`).
- Against the 6,533 profile-asymptotic points: eigen +1.34%, L23 fit +1.38%,
  TT2017 +1.49% (median). TT2017's upper tail is much wider there: 99th
  percentile +4.2%, against +2.7% for the L23 fit.

**A guard the plan didn't anticipate.** L23's points fill a *triangle* in
(log bb/a, log η_bb), so the clamp box (a rectangle, Q3) has empty corners. In
those corners the bare 16-term polynomial reaches −1.1 and 1.6. Both refit
polynomials therefore also carry a smooth **output** bound: the training range
padded by 5 × `OUT_CLAMP_WIDTH`, capped below 1 for µ∞. It changes held-out µ∞
by > 1e-4 on 1.5% of points and leaves the median error at 0.209% either way.

**Ψ_KLu diagnostic (Q11; no refit). TT's 1 + F(ψ) is ~13% high against L23.**
At nadir only the product Ψ_KLu/µ∞ = KLu(0⁻)/a enters rrs, and L23 measures
that directly:

| θs′ | ψ | TT 1 + F | measured Ψ with L23 µ∞ (16/50/84) | with TT2017 µ∞ |
|---|---|---|---|---|
| 0° | 180.0° | 1.024 | 0.822 / 0.909 / 1.010 | 0.874 / 0.945 / 1.007 |
| 30° | 158.1° | 1.100 | 0.875 / 0.970 / 1.082 | 0.932 / 1.008 / 1.078 |
| 60° | 139.7° | 1.294 | 1.026 / 1.140 / 1.284 | 1.096 / 1.182 / 1.279 |

TT's Ψ/µ∞ overstates L23's KLu/a by about 13% with the L23 µ∞, against about 9%
with TT2017's. The TT2017 µ∞, being too high, partly cancels TT's Ψ_KLu being
too high. Two more observations: the measured Ψ has a ±10% IOP-driven spread
(TT assume IOP-independence to < 2%), and its ψ dependence matches TT's shape
closely (the ratio is ~1.13 at all three ψ). **Prediction for task 6, written
down before it is measured:** swapping in the L23 µ∞ *alone* will lower nadir
rrs by roughly 2% where a/bb dominates, and may worsen the backbone, unless
Ψ_KLu is corrected too (Q16).

**Tests:**
- `test_asymptotic.py` (16): the isotropic transcendental equation, the
  no-scattering limit, energy conservation, truncation convergence,
  determinism, monotonicity, and the pinned profile offset (needs data).
- `test_ztt_l23.py` (11): defaults are the published model, `smooth_clip`
  properties, clamped polynomials flat outside, **committed coefficients
  reproduce `probes.json` through `ztt` to 1e-12** (the gate, no data needed),
  physical over the extended box, the design-matrix order matches `ztt`, and
  exact recovery of known coefficients by both fits.
- The eigen recompute and `--check` refit are bit-identical.

### 7b.8 Task 4 as built — the L23 variant wired in, the hybrid pinned

**Re-baseline, flagged.** `rrs_ZTT`'s default is now `variant="l23"`, so
`forward(mode="ztt")` returns different numbers. Before M7 that path had **no**
value pin; the freeze's value pin covered only the hybrid default path. So
nothing was overwritten, and a new pin was added:
`test_env.test_the_backbone_path_produces_pinned_numbers`. It records the new
`mode="ztt"` values beside the old ones (reached via `variant="tt2017"`). The
hybrid's value pin and the emulator SHA-256 are unchanged.

**Built.**

- **`ztt.py`.**
  - Constants, provenance-docstringed from `design/ztt_l23/coefficients.json`:
    `MU_INF_L23_COEFFS`, `MD_STAR_L23_COEFFS`, `MD_PLUS_CORR_L23`,
    `ZTT_L23_BOX`, `MU_INF_L23_RANGE`, `MD_STAR_L23_RANGE`.
  - New functions `mu_infinity_l23` and `mu_d_l23`.
  - `rrs_ZTT` / `Rrs_ZTT` gain three keyword-only switches:
    - `variant` ∈ `VARIANTS = ("l23", "tt2017")`, default **"l23"**;
    - `mu_inf_model` ∈ `("l23", "l23_closure", "tt2017")`, where
      `"l23_closure"` raises `NotImplementedError` until task 5;
    - `mu_d_model` ∈ `("l23", "tt2017")`, added beyond the prompt so task 6's
      ladder can switch µd alone.
  - Precedence: `mu_inf` > `mu_inf_coeffs` > `mu_inf_model` > `variant`. The
    L23 variant passes `use_ff=True` to `P_bb_from_phase`, so a batch carrying
    `ff_B` gets L23's FF phase function, and Sullivan otherwise. Bad option
    strings raise.
- **`emulator.py`.**
  - `Emulator.backbone_variant`: a static field, default
    `BACKBONE_VARIANT_UNRECORDED = "tt2017"`.
  - `delta_rrs`, `fit`, `fit_l23` and `fit_pb24` use and record it.
  - `save` writes the key **only when it isn't "tt2017"**; `load` reads an
    absent key as "tt2017". So the committed pre-M7 `emulator_l23.npz` is
    untouched (same SHA), and a TT2017 retrain writes the same bytes as before
    M7. Verified: `train_emulator.py` run from the current tree and from a clean
    `git archive` of the last commit (`9f3328a`) give identical files.
- **`hybrid.forward`.** `mode="ztt"` uses `rrs_ZTT`'s default. `"emulator"`
  and `"hybrid"` resolve the emulator *first* and evaluate the backbone with
  `variant=emulator.backbone_variant`. The out-of-domain fallback therefore
  returns the emulator's own backbone.

**The `rrs_ZTT` call-site audit** (Q2a: each site's variant, and why):

| site | variant | why |
|---|---|---|
| `hybrid.forward`, `mode="ztt"` | default ("l23") | the backbone alone *is* the default model |
| `hybrid.forward`, `"hybrid"` / `"emulator"` | `emulator.backbone_variant` | a relative δ belongs to its own backbone |
| `emulator.Emulator.delta_rrs` | `self.backbone_variant` | same |
| `emulator.fit` / `fit_l23` / `fit_pb24` | `backbone_variant=` argument, default "tt2017" | reproduces the shipped weights; retraining on "l23" is Q2b |
| `design/py/train_emulator.py`, `train_emulator_pb24.py` | "tt2017" | they regenerate TT2017-era artefacts |
| `design/py/run_validation.py` (4 sites), `run_pb24_validation.py`, `cross_dataset.py` | "tt2017" | they regenerate the M4/M5 records; the L23 ladder is task 6 |
| `inelastic_corr` (Raman / fluorescence heads) | none needed | trained on L23 truth *ratios* (X2/X1, X4 − X2), never on the backbone |
| `surface_pb24.npz`, `ed_l23.npz` | none needed | backbone-independent |
| tests that rebuild a hybrid by hand (`test_emulator`, `test_hybrid`, `test_validation`) | `emulator.backbone_variant` | the defect class the audit exists for. One test assembled `rrs_ZTT() · (1 + δ)` with the new default and read 4.77% against 0.3% |

**Consequence to know (Q18).** Until an emulator is trained on "l23" (Q2b),
`forward(mode="ztt")` and `forward(mode="hybrid")` use **different backbones**.
So `hybrid − ztt ≠ emulator` term; the decomposition is exact only against
`rrs_ZTT(variant=emulator.backbone_variant)`, and a test asserts both facts.

**First look at the L23 variant** (50-scene fixture, Sullivan Pbb because the
fixture has no FF fields; task 6 does this properly):

| | rRMS 0° / 30° / 60° | median rrs(30°)/rrs(0°) | rrs(60°)/rrs(0°) |
|---|---|---|---|
| L23 truth | — | 0.990 | 0.946 |
| ZTT (TT2017 µ∞) | 4.19 / 3.73 / 7.26% | 0.942 | 0.852 |
| **ZTT (L23 µ∞)** | **2.48 / 3.53 / 2.73%** | 0.959 | **0.938** |

The over-predicted zenith trend (M2's standing caveat) is mostly fixed at 60°,
while 30° is still too strong, consistent with Q16's Ψ_KLu finding. The
synthetic-case test of rrs(0) > rrs(30) > rrs(60) now applies to the TT2017
variant only. Under L23 that toy case gives rrs(30°) marginally (0.2%) above
rrs(0°); the real-scene trend is pinned instead.

**Gates.**
- `variant="tt2017"` is bit for bit the pre-M7 `rrs_ZTT` ✅: the SHA-256 of
  fixture rrs is pinned, and it was also checked on a netCDF batch carrying the
  FF fields.
- Hybrid value pins and the emulator SHA-256 are unchanged ✅.
- Finite rrs and gradients at and far beyond the box (bb/a from 2e-6 to 25,
  η → 0) ✅. *Finite, not positive*: at bb/a ≈ 25 rrs is negative in **both**
  variants, which is structural (Eq. 12's f_L term once b̃b is small).
- float64 grad vs FD for a, bb_p, B_p, θs and the FF weight, L23 variant
  with the FF phase function active, rel < 1e-6 ✅.

**Tests.**
- `test_ztt_l23.py`: +17 (the TT2017 hash pin, the default, switch
  composition and precedence, option validation, 5 gradient gates, 4 beyond-box
  cases, 4 emulator-variant tests).
- `test_env.py`: +1 (the new `mode="ztt"` value pin).
- `test_ztt.py`: +1 (L23-variant zenith trend on real scenes); the two TT2017
  trend tests now name their variant.
- `test_phase.py`, `test_hybrid.py`, `test_validation.py`, `test_emulator.py`:
  updated for the variant.

**A pre-existing finding, not caused by M7.** The committed
`emulator_l23.npz` no longer regenerates bit for bit, at `9f3328a` as well as
now. A regenerated file adds the M5 `envelope/*` keys and its weights differ by
up to 0.02. The record's claim of "bit-identical committed weights" (report §8)
is stale, presumably from the M5 save-format change plus an environment drift.
The shipped file and its SHA pin are unaffected. **Resolved (Q19, answer (a),
2026-10-31):** the report's wording was corrected (`reports/report_rt_elastic_model.md`
§8). The file is regenerated and re-pinned at the next retrain, which waits for
PB24 (Q18).

### 7b.9 Task 5 as built — the closure µ∞, a ceiling

**Q18/Q19 answered (2026-10-31).** The emulator retrain waits for PB24 (Q18),
and the report wording was corrected (Q19a; see §7b.8).

**Built.**

- **`ztt.mu_inf_closure(iops, phase_params, geometry, rrs, wave)`.** Eq. (12)
  solved for the µ∞ that reproduces a reference rrs, with every other term from
  the L23 variant (refit µd, FF Pbb):
  µ∞ = −cos θv Ψ_KLu / [(N/(µd rrs) − R)(bb/a) − 1]. It returns unclipped
  values.
- **`MU_INF_L23_CLOSURE_COEFFS`, `MU_INF_L23_CLOSURE_RANGE` and
  `mu_infinity_l23_closure`**, which serve `mu_inf_model="l23_closure"` (never a
  default). The docstrings say *a ceiling, not physics*.
- **`fit_ztt_l23.py`, `closure_stage`.** Closure µ∞ for all 806,760 samples
  (3,320 scenes × 3 zeniths × 81 λ), on the netCDF batch so the FF fields are
  present. The physical values (0 < µ∞ ≤ 1) on train scenes, all zeniths
  together, go to Eq. (8) exactly as in task 3. Outputs are added to
  `coefficients.json` / `metrics.*` / `probes.json`, plus the new figure
  `fig_mu_inf_closure.png`. Scoring goes through the shipped
  `mu_inf_model="l23_closure"` path (`scored_through_shipped_constants: true`).

**Results** (`design/ztt_l23/metrics.md`).

| θs′ | closure / eigen µ∞, 16 / 50 / 84% | fit vs closure, held out (median abs) | held-out rRMS, **ZTT (L23 µ∞)** | **closure variant** |
|---|---|---|---|---|
| 0° | 0.954 / 0.995 / 1.052 | 0.87% | 2.91% | **1.20%** |
| 30° | 0.970 / 1.001 / 1.046 | 1.68% | 2.56% | **1.43%** |
| 60° | 0.938 / 0.997 / 1.042 | 1.78% | 3.18% | **1.47%** |

- **The ceiling.** µ∞ alone, given the rest of the L23 variant, can buy about
  half of the backbone's remaining rRMS (2.6–3.2% → 1.2–1.5%) on the full
  release with L23's own phase function. The rest is beyond what a µ∞(bb/a, η)
  can absorb: it depends on zenith (the closure µ∞ moves by a median 2.8% across
  the three suns at fixed scene and λ) and isn't smooth in (X, L) (the Eq. (8)
  fit to it is 0.9–1.8%, against 0.21% for the physical µ∞).
- **Almost always physical with FF.** Only 2 of 806,760 closure values fall
  outside (0, 1]. On the fixture (no FF fields, so Sullivan's Pbb), **8.4%**
  exceed 1. Which phase function is used decides whether µ∞ can carry the
  remaining error.
- **The gap is structured, not an offset** (`fig_mu_inf_closure.png`). The
  closure runs up to +25% above the physical µ∞ in particle-dominated water
  at moderate bb/a (η_bb ≲ 0.2, bb/a ~ 0.01–0.1), and about 5% below it in
  clear water. It saturates near 0.92 where the physical µ∞ → 1 (strongly
  absorbing bands). Read with Q16: the other terms' errors, Ψ_KLu's ~13%
  included, partly cancel by regime, which is why the median closure/eigen
  ratio is ~1.00.

**Gates.**
- Reproducible ✅ (`--check` identical).
- Self-consistency ✅: (i) the exact closure µ∞ returns the reference rrs to
  float64 rounding (9e-16 on the release, 1e-12 on the fixture);
  (ii) on every train sample the closure variant's rrs error lies within the
  µ∞ fit error that caused it, |e_rrs| ≤ |e_µ|/(1 − |e_µ|). That holds because
  rrs depends on µ∞ only through D = A + B/µ∞ with 0 < B/µ∞ < D.

**Tests:** `test_ztt_l23.py` +4 (shipped constants match the fit and task 3's
are unmoved, exact self-consistency with the Sullivan contrast pinned, the
closure model equals its fit, the closure beats the physical µ∞ in rrs on the
fixture), and the probes now include the closure value.

### 7b.10 Task 6 as built — the ladder, and the acceptance gate: **PASS**

**Built.** `design/py/run_ztt_l23.py` (deterministic: a rerun's tables are
byte-identical; about 11 s). It writes `design/ztt_l23/ladder.{md,csv}`,
`ladder_per_wavelength.csv`, `fig_ladder_per_wavelength.png` and
`fig_ladder_per_zenith.png`. These are named `ladder.*`, not the prompt's
`metrics.*`, because `fit_ztt_l23.py` already owns those. The script contains:
- the additive ladder, through the task-4 switches;
- the Q16 oracle step (Ψ_KLu/µ∞ replaced by L23's measured KLu/a, via
  `mu_inf=`), with a depth sweep;
- order-independent attribution: each term added alone to TT2017, and removed
  alone from L23;
- per-λ and per-B_p tables, with Gordon and O25 from the M4 ladder.

**Acceptance** — "ZTT (L23 µ∞)" beats "ZTT (TT2017 µ∞)" on held-out scenes at
each zenith: **0° 2.91 vs 4.26, 30° 2.56 vs 4.67, 60° 3.18 vs 8.11% — PASS.**
All held-out scenes: 5.93 → **2.90%**. The TT2017 row reproduces the M4
record exactly (5.95 / 5.93 / 8.11%).

**The ladder** (held-out rRMS %: all / 0° / 30° / 60°):

| step | all | 0° | 30° | 60° |
|---|---|---|---|---|
| ZTT (TT2017 µ∞) | 5.93 | 4.26 | 4.67 | 8.11 |
| + L23 µd | 4.81 | 4.37 | 5.45 | 4.55 |
| + L23 µ∞ | 3.68 | 2.96 | 4.52 | 3.37 |
| **+ FF Pbb = ZTT (L23 µ∞)** | **2.90** | **2.91** | **2.56** | **3.18** |
| closure µ∞ (ceiling) | 1.37 | 1.20 | 1.43 | 1.47 |
| oracle KLu/a (diagnostic) | 9.54 | 8.27 | 9.69 | 10.52 |
| O25 form, refit on L23 | 0.69 | 0.68 | 0.69 | 0.71 |
| standard Gordon | 7.21 | 6.03 | 6.20 | 9.01 |

**Attribution** (held-out pp; ladder step / added alone to TT2017 / removed
alone from L23):

- **µd:** −1.12 / −1.12 / +2.97. It does the 60° work (−3.56 pp there) but
  *hurts* 0° and 30° on its own (+0.12, +0.78) until µ∞ and Pbb join.
- **µ∞:** −1.14 / **+0.89** / +1.70. Alone it makes TT2017 *worse*: the
  task-3 prediction (§7b.7), written down before measuring, is confirmed.
  TT2017's too-high µ∞ was compensating for TT's Ψ_KLu. In the full variant it
  is worth 1.7 pp.
- **FF Pbb:** −0.78 / −0.87 / +0.78. Mostly at 30° (−1.96 pp), consistent in
  both directions.
- The terms interact: no order-free split adds up. The table carries both
  orderings so no single number is over-read.

**Q16 answered by measurement: do not correct Ψ_KLu on its own.** Replacing
ZTT's Ψ_KLu/µ∞ with L23's measured KLu/a, at any sampling depth from 0 to
20 m, gives **7.8–9.5%** held-out, against 2.90%. Worst in the blue: 16% at
470 nm. ZTT's implied K_Lu sits ~11–13% above the measured one at every depth.
So inside Eq. (12), "K_Lu" is an *effective* parameter: TT's other fitted terms
(f_L above all, fitted on their own synthetic set, §2.5/Eq. 31) are tuned to
it. Making one term physically right breaks the balance. Any Ψ_KLu change
would have to be refitted *jointly* with f_L, which is empirical calibration,
not repair (Q20).

**What remains.**
- The closure ceiling (1.37%) shows µ∞ could still buy about half the
  remaining error, but only as an empirical knob.
- **O25, refit on L23, stays far ahead at 0.69%**, and the TT2017-based hybrid
  at 0.30%. The analytic backbone is better, not competitive.
- The residual is concentrated in a hump at 530–590 nm (4.8% at 565 nm, down
  from 8.5%) that only the closure removes.
- Per B_p bin the L23 variant reads 2.5–3.2%, with no trend across L23's
  narrow range.

**Tests:** `test_ztt_l23.py` +2: the committed ladder records a pass (no data
needed), and the gate recomputed on the release (`l23_available`).

### 7b.11 Task 7 — closing M7: notebook, review pass, report, hand-off

**Notebook.** `notebooks/RT/rt_fit_ztt_l23.ipynb`: 17 cells, 3 figures,
executed with no errors (via `nbclient`; `nbconvert` isn't in `ocean14`). It
covers the profile coverage, the eigen µ∞ check, the refits, the phase
function, the variant, the ladder, the oracle lesson, and what may be claimed.

**Report.** `reports/report_rt_elastic_model.md` is now v1.1:
- an executive-summary update, a new **§9 "Update (M7)"**, and dated notes on
  §5 item 6 and §6 item 1;
- reproducibility commands and the Mobley et al. (2002) reference;
- a new figure, `reports/fig_ztt_l23_ladder.png`, drawn by
  `reports/make_report_figures.py` from `design/ztt_l23/ladder.csv` and added
  to `DOCS_FIGURES` (now eight).

The `docs/` copy was regenerated by `docs/figures/make_docs_figures.py`. It is
a generated file and is not hand-edited.

**Review pass** (an independent reviewer over the M7 diff, 5e8b79f..tree). No
serious correctness bug was found on the shipped paths. The FF, eigenproblem,
closure and joint-µd algebra, the orderings and splits, and the variant
contracts were all checked. Findings and dispositions:

| # | finding | disposition |
|---|---|---|
| 1a | Per-sample `(n, K)` `ff_weight` (accepted by `validate`) broadcast to an `(n, n)` cross-product of samples inside the FF Pbb; silent when n == n_wave. The loader's `(n, W, 2)` layout was unaffected | **fixed**: `P_bb_from_phase` aligns component arrays to ψ; regression test |
| 1b | A future emulator trained with `backbone_variant="l23"` on FF batches would silently get Sullivan's Pbb on batches without `ff_B` (Q9's silent fallback) | **logged** for the retrain (hand-off item 1); not live, since the shipped weights are tt2017 |
| 2a | `test_hybrid`'s M3 gate compared tt2017 + δ against `mode="ztt"`, which is now l23 | **fixed**: scored against `rrs_ZTT(variant=emulator.backbone_variant)`; the docstring numbers (4.15/3.90/7.41%) hold again |
| 2b | `hybrid.py` module docstring still claimed `hybrid == ztt + emulator` exactly | **fixed**: restated against the emulator's backbone, with the M7 caveat |
| 3a | The real-scene fixture never exercised the FF path | **fixed**: new `robust/tests/files/l23_ff_small.npz` (12 scenes, 79 kB, carries `bph`/`bd`; `write_fixture(optional=True)`, `npz_reader` serves the optional fields). The default backbone with FF is now value-pinned in CI. `l23_small.npz` is byte-untouched |
| 3b | `test_kernels_conserve_energy` could not fail (row sums are renormalised by construction) | **replaced**: the kernel's first moment must equal the δ-truncated asymmetry parameter g*, computed by independent quadrature (water 2e-8, FF ≤ 4.5e-3) |
| 3c | `test_asymptotic_points_are_zenith_independent` was circular (it re-tested the flag's own definition) | **replaced**: an independent hallmark of the asymptotic regime. KEd, KEu and KLu coincide at 50 m on flagged points (max 0.44%), with a tighter median than unflagged points at every zenith |
| 4a | `coefficients.json["about"]` said +1.4% (it is +1.34% since the 2° truncation) | **fixed** (re-run; coefficients byte-identical) |
| 4b | "Guard invisible on the data" overstated: the µ∞ cap sits ~1 width above the data maximum, and the input box is unpadded | **docs fixed** (`OUT_CLAMP_WIDTH`, `ZTT_L23_BOX`, `output_range`). The measured net effect stays as stated: 1.5% of held-out µ∞ change by > 1e-4, median unchanged |
| 4c | `profile_npz_reader` docstring misdescribed the scene labels | **fixed** |
| 4d | `oracle_mu_inf` trusted the product/batch alignment | **fixed**: it checks zeniths, scene coverage and zenith-major order, and raises |
| — | `ff_mu_for_B`'s second derivative is not exact (the slope is stop-gradient'd) | **logged**: first derivatives are exact and tested; a Hessian user should know |

**Final test counts** (M7 modules): `test_l23_profiles` 14, `test_phase` 28,
`test_asymptotic` 16, `test_ztt_l23` 36. Full suite: **752 passed, 26 skipped**
with the data (the skips are PB24, off disk); **707 passed, 71 skipped** with
`$OS_COLOR` unset. Ruff is clean.

**Hand-off: what comes next** (JXP's Q20 answer (a): L23 is done; PB24 next).

1. **PB24, when back at `$OS_COLOR/SD/v5`** (Q12):
   - re-check c(θs′) over PB24's ten sun angles (Q10c), refitting µd's
     atmospheric correction if L23's three nodes don't interpolate;
   - extend the Ψ_KLu diagnostic to off-nadir ψ, where ZTT's quartic is known
     to fail below 134° (§7.16), and repeat the oracle lesson: change Ψ_KLu
     only together with f_L;
   - µ∞ from PB24 is closure-type only unless the release has profiles;
     otherwise run the eigenproblem on PB24's IOPs, whose phase functions vary
     (B_p 6×), which also tests the eigen µ∞'s phase-function dependence (Q5).
2. **Retrain the emulator on the surviving backbone** (Q2b; JXP: after PB24,
   Q18). Compare with 0.30%, regenerate and re-pin `emulator_l23.npz` (closing
   Q19's stale-weights gap), and decide review finding 1b: an "l23" emulator
   should warn, or refuse, when `ff_B` is absent on a batch it was trained with
   FF.
3. **Elastic report.** Done in this task (§9 of the report, v1.1). Revisit when
   PB24 lands.

## 7c. M8 — ZTT to PB24

*Status: in progress (tasks 1–7, 8a and 8b of 8a–8d done, 2026-11-16; task 7
is the design discussion, §7c.7; 8a is §7c.8; 8b, whose joint refit fails
its predictions, is §7c.9; the interim report of 2026-11-18 is §7c.10;
task 9, the nadir-only variant, is §7c.11–§7c.13: built 2026-11-25,
redefined by Q45 and made `rrs_ZTT`'s default 2026-11-26; 8c and 8d are not
run, Q41). Decisions Q1–Q17 and
their reasoning are in
[`claude_prompts/RT/rt_fit_pb24.md`](../claude_prompts/RT/rt_fit_pb24.md).*

M8 takes the elastic backbone from L23 to PB24 (Pitarch & Brando 2025), the
HydroLight ensemble that varies what L23 holds fixed: the particle phase
function (B_p spans ~6×) and the full viewing geometry (10 θs × 10 θ × 13 φ).
The data layer is split as for L23: `ocpy` reads the netCDFs; `robust` builds
the caches, batches, splits and the above-water geometry on top (Q2, Q3).

### 7c.1 Task 1 as built — the ocpy reader

**Built.** `ocpy/hydrolight/pb24.py` (ocpy branch `pb24`), in the style of
`loisel23.py`:

- `pb24_path` = `$OS_COLOR/SD/v5`, with a `warnings.warn` and `./` when
  `$OS_COLOR` is unset.
- `RESOLUTIONS = {"hyp", "olci"}` (file prefixes `SD_hyp_no_R_`,
  `SD_OLCI_no_R_`), default `"hyp"`; `file_path(index, resolution)`.
- `available(resolution)`: sorted realisation indices on disk.
- `grids(resolution)`: `lambda`, `theta_s`, `theta`, `phi` (float32,
  read-only) from the first available file, cached per session.
  `check_grids(ds, resolution)` raises on any dtype or value difference;
  `load_ds` calls it by default (`verify_grids=True`).
- `load_ds(index, resolution="hyp", engine="netcdf4", verify_grids=True)`:
  one realisation, **eagerly** loaded (`xarray.load_dataset`, file closed),
  values as stored, no refraction or interpolation.
- `READER_VERSION = 1`, `GRID_NAMES`, `N_REALISATIONS = 5000`, for task 2's
  sidecar.
- The module docstring records the files, the variable list with dims, the
  citation (Zenodo 10.5281/zenodo.11637178), and the direction conventions:
  `rrs`/`Q` at the in-water `theta`, `Rrs` at the above-water `theta`, φ the
  azimuth of the *propagation* direction with 0 towards the sun.
- **Engine: `netcdf4`, not `h5netcdf`** (a departure from `loisel23.py`).
  The data are identical either way (`Dataset.equals`), but `h5netcdf`
  decodes the "º" in six attributes (`aw`, `bw`, `bbw`, `theta_s`, `theta`,
  `phi`) as surrogate escapes, and is slower (0.13 s against 0.056 s per
  hyperspectral file).

**Measured.**

- 5,000 realisations in each resolution, indices 1–5000 contiguous.
- Grids identical, bit for bit, across **all** 10,000 files (a full sweep of
  the coordinate variables, 39 s; the committed test samples 10 files per
  resolution). θs = 0–80 by 10 then 87.75; θ = 0–80 by 10 then 87.5;
  φ = 0–180 by 15; λ = 350–800 by 1 (hyp) or the 12 OLCI bands 400–753.
- Every variable is float32 and NaN-free (realisation 1). `C`, `N`, `Y` are
  on a length-1 `scalar` dim. 4-D fields are stored
  `(lambda, phi, theta, theta_s)`, gzip-chunked as one chunk.
- Golden values, reader = direct xarray read = pasted float32, bit for bit
  (`rrs`, `Rrs`, `aph`, `Esdir_Es_ratio`; full table in the log): e.g. hyp
  realisation 1, 443 nm, θs 30°, θ 10°, φ 90°: rrs 0.0071871569,
  Rrs 0.0037851033, aph 0.0881650001, Esdir/Es 0.7778172493.
- **The OLCI files are separate HydroLight runs on the same realisations,
  not a subsample of the hyperspectral ones.** Same `C`, `N`, `Y` and the
  same IOPs at the OLCI bands (bit for bit, realisation 1717), but the AOPs
  differ: `rrs` and `Rrs` up to 0.12%, `Kd` 0.03%, `Esdir_Es_ratio` up to
  2.8% (largest at 400 nm and θs = 87.75°, falling to < 0.2% beyond 700 nm).
  The creation dates differ too (2024-02-07 OLCI, 2024-03-08 hyp). So an
  OLCI-band slice of the hyperspectral set does not reproduce the OLCI set;
  this matters for task 5 (O25 was calibrated on the OLCI files).

**Tests:** `ocpy/tests/test_pb24.py`, 18 tests (3 run without the data; the
rest skip behind `needs_hyp` / `needs_olci` / `needs_both`). The ocpy suite:
168 passed, 7 skipped with the data; 145 passed, 30 skipped with
`$OS_COLOR` unset; in both runs the same 4 pre-existing, unrelated failures
in `test_plot_oc_scene.py` (file-type detection returns `'UNKNOWN'`).

### 7c.2 Task 2 as built — the consolidation caches

**Built.** `robust/rt/data/pb24_cache.py`, the builder
`design/py/build_pb24_cache.py`, and the committed miniature
`robust/tests/files/pb24_cache_small.zip`:

- **Layout.** `$OS_COLOR/SD/derived/pb24_v1/` (`default_cache_dir()`,
  resolved from `ocpy.hydrolight.pb24.pb24_path`; every call takes
  `cache_dir=`). One float32 `.npy` per field, rows = realisations in
  ascending id, λ last: `C`, `N`, `Y` `(n,)` (the length-1 `scalar` dim
  dropped); the ten IOPs `(n, 451)`; the eleven AOPs and `Esdir_Es_ratio`
  `(n, θs, λ)`; `rrs`, `Rrs`, `Q` `(n, θs, θ, φ, λ)` — the files'
  `(λ, θs)` and `(λ, φ, θ, θs)` transposed, nothing else. Constants
  `SCALAR_FIELDS`, `IOP_FIELDS`, `AOP_FIELDS` (`Esdir_Es_ratio` included),
  `TABLE_FIELDS`, `FOUR_D_FIELDS`, `SOURCE_DIMS`, `CACHE_DIMS`; every file's
  dims and dtype are checked against them on read, so a format change
  stops the build.
- **`sidecar.json`**: realisation ids, the grids, per-field file/dims/
  source dims/shape/dtype, source names and byte sizes, `resolution`,
  `four_d_bands`, `cache_version` (`CACHE_VERSION = 1`) and
  `reader_version`; sorted keys, no timestamp.
- **`build(cache_dir=None, realisations=None, resolution="hyp", workers=1,
  progress=False, bands=None)`**: each file opened once through
  `pb24.load_ds`; an ordered `imap` over forked workers (spawned if JAX is
  already imported), so the bytes do not depend on `workers`; rows streamed to `*.npy.partial` (header as
  `np.save`), fsynced, the old sidecar deleted, the arrays renamed, the
  sidecar written last. `bands=` keeps a strictly increasing subset of the
  451 bands in the 4-D fields only (the fixture uses it). Returns a
  `BuildSummary` (sizes, wall time).
- **Readers.** `open_cache(cache_dir=None) → PB24Cache` refuses a missing
  sidecar and a mismatched `CACHE_VERSION` or `READER_VERSION`.
  `PB24Cache.array(name)` (lazy `np.load(mmap_mode="r")`, shape and dtype
  checked against the sidecar), `table(name, realisations)`,
  `four_d(name, realisations, theta_s, theta, phi, bands)` (indices; bands
  index the full grid and are mapped to the stored ones), `four_d_at(...)`
  (exact node values in degrees and nm, no rounding),
  `realisation_index`, `angle_index`, `band_index`. Selectors apply axis by
  axis (outer product, not numpy broadcasting); scalars, slices and evenly
  spaced runs give views of the memmap.
- **`verify(cache_dir, realisations, fields, fraction=0.02, seed=24,
  full=(), workers)`**: re-reads through the ocpy reader; table fields in
  full, 4-D fields in full for `full` and on a `default_rng([seed, id,
  field])` sample elsewhere; equality of the raw 32-bit words (stricter
  than `array_equal(equal_nan=True)`, which is checked too).
- **Builder flags:** `--cache-dir`, `--workers` (default 8),
  `--realisations`, `--band-step`, `--skip-build`, `--check` (the gate),
  `--rebuild-check` (second build beside the cache, SHA-256 + `filecmp` of
  every file, then deleted).

**Measured** (`design/ztt_pb24/cache_build.md`).

- **36,351,031,568 bytes** (36.35 GB): 3 × 11.726 GB 4-D, 12 × 90.2 MB
  (λ, θs), 10 × 9.0 MB IOPs, 368 kB sidecar. Build **286.9 s** with 8
  readers (241 s for the read-and-stream loop).
- **Gate.** All 293,165,000 table values and 181,061,166 of the
  8,794,500,000 4-D values (2.06%: realisations 1, 2500, 5000 in full plus a
  random 2% of each other realisation's three arrays) bit-identical to
  per-file reads (51 s). A second build with 4 readers: all 29 files
  byte-identical, sidecar included.
- **`open_memmap` writes stalled on ZFS.** The first build wrote through
  `np.lib.format.open_memmap` as the task suggested: the reading finished
  in 114 s, then `flush()`'s `msync` of the dirty mapped pages crawled
  (~0.5 MB/s measured after 20 min) and the build was stopped. Streaming each row with plain `write()` produces the
  same bytes (fixture checked against the memmap-written one) at disk
  speed. Readers still memory-map, read-only, which is fast.
- Every field name and dims in the task text match the files (no
  discrepancy).

**Fixture.** `pb24_cache_small.zip`: realisations 1, 993, 2500, the table at
all 451 bands, the 4-D fields at every 10th band (46); 29 members, 2,871,457
bytes unpacked, 2,190,735 bytes as one deterministic zip (`pb24_cache.pack`,
sorted members, fixed timestamps; `unpack` restores it into a temporary
directory once per test session, the `pb24_cache_dir` fixture). Packed on
2026-11-03 at JXP's request so that one file, not 29, enters the tree. **Tests:** `robust/tests/test_pb24_cache.py`, 24 tests: 14 on the
fixture (no data, plus the pack round trip), 5 behind `needs_pb24_hyp` (rebuild reproduces the fixture
byte for byte at 1 and 2 workers, `verify` on it, a crashed build leaves
nothing, a flipped low bit is caught), 5 behind `needs_pb24_cache` (layout;
the Task-1 golden values from the cache equal the reader bit for bit;
`verify` on 1, 2500, 5000 in full). New conftest markers `needs_pb24_hyp`
and `needs_pb24_cache`; `needs_pb24` is unchanged (task 3).

### 7c.3 Task 3 as built — the loader in above-water geometry

**Re-baselined (deliberately).** `Geometry` gained `diffuse_fraction`
(appended, `None` default; the `FROZEN_CONTAINERS` pin in `test_env.py`
moved with it); `robust/tests/files/pb24_small.npz` (M5's OLCI fixture) is
**deleted** — the cache miniature `pb24_cache_small.zip` now feeds the real
loader; every M5 PB24 pin that encoded the in-water pairing is listed in the
task-3 log. No model code or model number changed: L23 pins and the emulator
digest did not move.

**Built.** `robust/rt/data/pb24.py` rewritten on `pb24_cache` (hyp, default)
and `ocpy.hydrolight.pb24.load_ds` (OLCI, per file), one assembly path for
both:

- **A sample is an above-water geometry** `(realisation, θs, θv_air, Δφ)`.
  `Rrs` at its node; `rrs` and `Q` interpolated linearly in θ between the
  in-water nodes to θ_w = asin(sin θv_air / 1.34) (`interp_in_water`,
  `theta_air_to_water`; θ_w ≤ 48.2°, so only nodes 0–50 are used).
  `PB24Batch.theta_w` (new, host-side) carries θ_w; `Geometry.theta_v` is the
  air angle. Task 4 refracts it inside `geometry_to_paper_angles`; until then
  ZTT reads the air angle as if it were in-water, exactly as M5 read the
  in-water node (ψ is unchanged: 42% of the window below 134°).
- **Angle sets** (`ANGLE_MODES`): `"window"` (θs, θv_air ≤ 70: 832 per
  realisation), `"shell"` (468), `"all"` (1300), `"in_water_only"` (the
  in-water nodes 50–87.5 at every θs: 650; un-interpolated, `Rrs` all NaN,
  `theta_v` = the in-water angle). `ANGLE_WINDOW_MAX = 70` (air),
  `CRITICAL_ANGLE = 48.27`, `IN_WATER_ONLY_MIN = 50`.
- **Fills** `IOPs.a_ph = aph`; `PhaseParams.ff_B = (bbph/bph, bbNAP/bNAP)`,
  `ff_weight = (bph, bNAP)/(bph+bNAP)`, `(n, λ, 2)` as L23's (so `rrs_ZTT`'s
  default `"l23"` variant now runs PB24's own FF mixture);
  `Geometry.diffuse_fraction = 1 − Esdir_Es_ratio` at the sample's θs.
  16 realisations have `bNAP = 0` (15 at every band): weight 0, NAP `ff_B`
  from the realisation's other bands or `FF_B_NAP_FILL = 0.015`.
- **`FresnelReport`** on every load (`check_fresnel=True`): every
  realisation read, every θs, Δφ, band, all 1300 geometries whatever the
  selection; streamed histograms per (θs, θv), exact extremes, the
  realisations beyond 5% named; a `UserWarning` if the window fails.
  **`interpolation_error`** → `InterpolationReport` (linear vs a not-a-knot
  cubic through the in-water nodes 0–80).
- **Splits** fixed once: `design/py/make_pb24_splits.py` (cache table only)
  → `design/ztt_pb24/splits.json` (by id; `SPLIT_SEED = 23`,
  `TEST_FRACTION = 0.2`, B_p quantiles (0.4, 0.6) over the 5000
  per-realisation means, the geometry **rule** θv_air ≥ 80 or θs ≥ 80, the
  confound with a 12-seed random reference) and `splits.md`; `--check`
  rebuilds byte-identically. `make_splits(batch, kinds, path)` loads the file,
  raises for a realisation it does not cover or an empty side;
  `build_splits`/`write_splits`/`read_splits` are public.
- **Removed:** `RAW_FIELDS`, `write_fixture`, `npz_reader`, the xarray
  `_read_file`. **Changed defaults:** `resolution="hyp"`, `file_path(...,
  resolution="hyp")`, `B_P_EXPECTED = (0.0009, 0.045)` (hyp bulk B_p reaches
  0.0430). `make_splits` lost `seed`/`test_fraction`/`bp_quantiles` (the file
  holds them). `PB24Batch.validate(grid=None)` checks the batch's own grid
  (OLCI, or a subset of the 1-nm hyp grid, without touching `conventions`).
- conftest: `needs_pb24` = hyp file + cache sidecar; new `needs_pb24_olci`
  (OLCI files + `.mat`) and `pb24_mixed_realisations(n)` (ids straddling both
  saved splits — ids 1–21 are all realisation-train); `pb24_small_batch` from
  the cache miniature; `pb24_reader` and `PB24_SMALL_FIXTURE` gone.

**Measured** (`design/ztt_pb24/geometry_check.md`, `splits.md`).

- **Fresnel check, all 5000 realisations, 451 bands** (2.05 × 10⁹ values in
  the window): median deviation +0.18 / −0.22 / −0.11 / −0.81 / −1.63 /
  −2.16 / −3.34% at θv_air = 10–70; max |dev| 1.56 / 0.85 / 1.60 / 1.34 /
  3.45 / 3.79 / **5.30%**. Holds within 5% on 4,999 realisations; **5
  values of realisation 4492** exceed (θv_air = 70, 356–376 nm, θs 70/80,
  nadir rrs ≈ 3 × 10⁻⁶ sr⁻¹; worst −5.30%). At 80° and 87.5° the flat-surface
  law fails (+4.4 to +20%, +107 to +207%), as Round 2 found.
- **Linear vs cubic** (250 realisations, seed 23, θs ≤ 70): `rrs` median
  0.04–0.38%, 99th percentile 0.22–2.11%, max 2.94% (θv_air = 70, θ_w 44.5,
  between the 40 and 50 nodes); `Q` max 0.90%.
- **Zero `rrs`**: 36,680 values (1350 realisations, θs ≥ 40), **all at the
  in-water node 87.5**, where `Q` is `inf` at the same entries. No air
  sample touches that node: zero in every air set; only `"in_water_only"`
  holds them (fixture: 3 values, realisation 993, θs 80, 730/750/800 nm).
- **Splits:** 1000 / 4000 for each of realisation and B_p band
  ([0.01322, 0.01522]; 194 realisations in both test sets); corr(log B_p,
  log C) = −0.469; B_p-band test/train median of C 0.913, N 1.308, bb_p
  1.168 (random reference C 0.78–1.13, N 0.85–1.21, bb_p 0.83–1.10).
- **Gershun** `a/Knet = mu_tot` holds on the fixture (median 0.9997).

**Tests:** `robust/tests/test_pb24.py`, 60 (52 without the data). Suite
with the data 814 passed, 5 skipped; without `$OS_COLOR` 737 passed, 82
skipped.

### 7c.4 Task 4 as built — the view angle, the diffuse fraction, the Fresnel transfer

**Re-baselined (deliberately)**, all PB24-only. L23 pins, the `mode="ztt"`
pin and the emulator digest did not move:
`test_ztt.py::test_pb24_leaves_the_fitted_scattering_range_on_much_of_the_window`
(ψ now formed from the refracted view angle: full-grid min ψ 44.3° → 83.6°,
window min 65.5° → **90.9°** (Q9d predicted ≈ 91°), share below 134° 42% →
**25%**, below 110.4° 16% → **4.8%**);
`test_emulator.py::test_excluding_an_unusable_backbone_also_narrows_the_geometry`
(excluded share 24% → 18%; its rise with θv_air 3.3× → **2.0×**, assert
> 2.5× → > 1.7×). Every other PB24 test kept its pin.

**Built.**

- **`ztt.geometry_to_paper_angles(geometry, *, theta_v_in_water=False)`**
  refracts `theta_v` with `in_water_zenith` before forming θv_paper and ψ.
  `asin(0) = 0` exactly, so nadir is bit-identical. `rrs_ZTT` and
  `mu_inf_closure` gain the same keyword-only `theta_v_in_water`. It exists for
  PB24's `"in_water_only"` batches, whose in-water nodes 50–87.5° have no
  above-water direction (pass `batch.in_water_only`). `Geometry.theta_v`'s
  docstring now says above-water. `ztt.REFRACTIVE_INDEX` is now
  `conventions.REFRACTIVE_INDEX` (1.34, the same value).
- **The diffuse-fraction seam.** `Md_plus(..., *, H=None)`,
  `mu_d(..., H=None)`, `mu_d_l23(..., *, H=None)`. `rrs_ZTT` passes
  `geometry.diffuse_fraction` into the variant's µd, and `mu_inf_closure` does
  too. `None` is TT's Equation (16) bit for bit, and passing TT's own H changes
  no bit. M7's c(θs′) still multiplies a supplied H (`mu_d_l23`); whether it
  should stay is task 7(i)'s question. `hybrid.forward`, the emulator and
  `Rrs_ZTT` all reach µd through `rrs_ZTT`, so any PB24 batch now runs on
  PB24's own sky.
- **`conventions`:** `REFRACTIVE_INDEX`; `fresnel_transmittance(θ, n)`
  (unpolarised, `1 − (Rs + Rp)/2`, differentiable, JAX);
  `diffuse_transmittance(n)` (uniform sky, T̄ = 0.93249); `TransferLike`
  (a runtime-checkable Protocol: `coefficients(geometry)`, plus an optional
  `spectral_coefficients`); **`FresnelTransfer(A0, B, n, provenance,
  downwelling=False)`**; `FRESNEL_A0/B`, `FRESNEL_TD_A0/B`,
  `FRESNEL_N_TRAINING`, `FRESNEL_TRAINING_DIGEST`, `FRESNEL_PROVENANCE`;
  `default_fresnel_transfer(*, downwelling=False)`; `realisation_digest`;
  `fresnel_normal_equations`, `solve_fresnel`, `fit_fresnel_transfer`.
  `_coefficients` prefers `spectral_coefficients` when a transfer has it, so a
  wavelength-dependent `A` works in `rrs_to_Rrs`, `Rrs_to_rrs` and
  `baselines.rrs_o25`. **The package default is unchanged:** no
  geometry/transfer gives the nadir constants, and a geometry alone still gives
  M5's table. `default_transfer()`/`surface_pb24.npz` carry dated
  "superseded" notes.
- **`design/py/fit_surface_fresnel.py`** (`--quick`, `--dry-run`, `--check`,
  `--out-dir`) → `design/ztt_pb24/surface_fresnel.md` + `.csv`. It streams
  float64 normal equations over chunks of 50 realisations from the cache. It
  self-checks its pairing against `load_batch` (bit for bit) and its per-cell
  fit against `pb24.fit_transfer` (2.9e-14). `--check` refits and compares the
  four constants, the count and the digest exactly.
  `design/py/gen_ztt_nadir_reference.py` →
  `robust/tests/files/ztt_nadir_reference.npz` (made on a read-only
  `git archive fb253f9` extract, i.e. the pre-task-4 code).

**The downwelling factor: a measured addition to the task's form.** The task
specified `A = A0 T(θv)/T(0)`. On a 200/50-realisation probe it beat Lee's
constants only at θv_air ≥ 50°, and it failed at large θs (8.4% at θs = 70°).
Prediction, written before testing: the missing term is the downwelling
transmittance, because `rrs` is per `Ed(0−)` and `Rrs` per `Ed(0+)`. So
`A = A0 T(θv)/T(0) · t_d/T(0)`, `t_d = (1 − H) T(θs) + H T̄`, with H the
data's diffuse fraction. Outcome: the window median halved and θs = 70° fell
to 1.3%. The fitted A0 is **0.5199**, i.e. Lee's 0.52: the nadir constant *is*
the flat-surface transfer at overhead sun. Both forms ship, on the same rows
and with the same digest. The task's form is the default, and the downwelling
form is `downwelling=True`.

**Fit** (4000 training realisations of the realisation split, window,
451 bands, 1,500,928,000 rows, relative weighting): θv-only
**A0 = 0.505895, B = 1.728135**; downwelling **A0 = 0.519932, B = 1.731513**.
Unweighted θv-only: 0.509146 / 1.722688. `Q` form `1/(1 − c Q rrs)`:
c = 0.4900 (≈ 1.7/3.5); it scores no better than `B` (window 2.74% vs 2.72%),
as M5 also found.

**Held out** (1000 test realisations, all 1300 air geometries, all bands;
median |Rrs_pred/Rrs − 1|, %):

| θv_air | Fresnel θv-only | Fresnel + downwelling | nadir constants | M5 table | per-cell refit (2600) |
|---|---|---|---|---|---|
| 0 | 3.50 | 1.53 | 1.58 | 1.31 | 0.99 |
| 20 | 3.28 | 1.31 | 1.42 | 1.18 | 0.87 |
| 40 | 2.73 | 0.93 | 1.40 | 6.39 | 0.81 |
| 50 | 2.28 | 0.72 | 3.20 | 10.53 | 0.88 |
| 60 | 1.97 | 1.05 | 6.88 | 16.05 | 1.11 |
| 70 | 1.53 | 2.36 | 17.64 | 21.55 | 1.09 |
| **window** (q90, q99) | **2.72** (7.42, 11.36) | **1.32** (3.04, 5.77) | **2.73** (16.31, 28.81) | **5.02** (22.46, 44.41) | **0.94** (2.77, 4.47) |
| **shell** (q90, q99) | **15.36** (58.7, 62.2) | **8.80** (59.2, 64.3) | **38.15** (84.0, 107.3) | **26.33** (50.9, 70.1) | **2.29** (7.30, 10.88) |

Per θs in the window, θv-only vs downwelling: 2.87/1.41 at 0°, 2.15/1.12 at
60°, **8.38/1.36 at 70°**. The full per-θv, per-θs and per-band tables for
both sets are in `surface_fresnel.md`.

**Reading.** (i) Correctly paired, M5's table is worse than no table in the
window (5.02% vs 2.73%), confirming §7.10's correction note. (ii) The θv-only
form does what its physics allows: it removes the large-θv failure of the
constants (q90 16.3% → 7.4%, 17.6% → 1.5% at 70°), but it pays for ignoring
θs everywhere else. (iii) With the downwelling factor, two numbers come within
1.4× of the 2600-number refit in the window (1.32% vs 0.94%). The residual is
at 70° view (2.4%) and in the UV (1.8%). (iv) In the shell every two-number
form fails at θv_air = 87.5° (58%): the flat-surface law does not describe a
5 m/s surface there (task 3's Fresnel check, +107 to +207%). The per-cell
table, which is fitted there, does not fail. (v) 66 of the 1000 test
realisations were in M5's 1–400 fitting pool; that can only flatter the M5
column.

**Sanity check of the data H in µd** (25 realisations, nadir only, against
PB24's `mu_d`; the full diagnostic is task 6's): median |error| is 4.57% with
TT's H (V = 15 km) and 3.99% with the data's. Per θs, TT's H → data H: 0°
4.0 → 1.4%, 30° 1.9 → 0.5%, 60° 9.2 → 5.9%, 70° 14.0 → 7.4%.

**Tests.** `test_ztt.py` +8: nadir vs the pre-change reference (strict on the
reference host `profx`, ulp-scale elsewhere); nadir paper angles bit-identical
to the unrefracted formula; refraction off nadir and `theta_v_in_water`; `None`
H is TT's bit for bit (also through `rrs_ZTT`, both variants); H changes `rrs`
by exactly the µd ratio; vmap/jit with the field set; float64 grad vs FD at
θv = 37.3° and w.r.t. `diffuse_fraction` (directional and elementwise, rel
1e-6); the fixture batch runs with its own H. `test_conventions.py` +12:
Round 2 values; agreement with the loader's check; gradient; coefficients;
round trips (both forms, spectral H); the downwelling factor; `rrs_o25`
accepts it; the default unchanged; the shipped constants; **the leak guard**
(the digest equals that of the realisation split's training ids, and differs
from the digest of all ids or of train plus any one test id); streamed fit
determinism; a held-out data test. Suite with the data 834 passed, 5 skipped;
without `$OS_COLOR` 756 passed, 83 skipped.

### 7c.5 Task 5 as built — O25 reproduced and scored

**Nothing re-baselined.** No pin moved. `fit_o25_table` gained one
keyword-only option whose `None` default is bit-identical (tested). The L23
pins, the `mode="ztt"` pin and the emulator digest are untouched.

**The published LUT, as verified.** The O25 checkout
(`~/Oceanography/python/O25` = `/mnt/tank/Oceanography/python/O25`, commit
`9978fad`, GPL-3.0) is read at run time and never copied in (Q17a). Each of
`Data/G0w.txt`, `G1w.txt`, `G0p.txt`, `G1p.txt` is 130 rows × 10 columns:
- **13 blocks of 10 rows, one per O25 relative azimuth** Δφ_O25 = 0, 15, …, 180°;
- **row = θs** (0–80 by 10, 87.75);
- **column = above-water θv** (0–80 by 10, 87.5).

So file row `10b + i`, column `j` is G(θs_i, θv_j, Δφ_O25 = 15b). This was
read from `get_G_O25_4D.py` and its MATLAB twin, whose docstrings say
"13x13x10x4" where the arrays are 10×10×13×4. Two independent checks
confirm it:
- the θv = 0 column is exactly azimuth-free in the files (a nadir view is
  HydroLight's polar cap), while the θs = 0 rows are not;
- the refit agrees with the files only under this reading.

**The azimuth is mirrored.** PB24's `phi` is the azimuth of radiance
*propagation*, zero towards the sun (the sensor looks away from the sun). O25's
Δφ = 0 is "looking at the sun" (Pitarch et al. 2025, Fig. 8). Hence
**Δφ_O25 = 180° − φ_PB24**. `o25_published_table()` stores block `b` at
`dphi = 180 − 15b`, in PB24's convention, which is what `Geometry.dphi` carries
for PB24 samples. `azimuth="o25"` keeps O25's labelling for the diagnosis.
O25's own code labels the last θs node 87.5; this has no effect at PB24's
nodes (measured below).

**API** (`baselines`):
- `O25_DIR_ENV`, `O25_PUBLISHED_FILES` (in `O25Table` order Gw0, Gw1, Gp0, Gp1
  = G0w, G1w, G0p, G1p);
- `O25_PUBLISHED_THETA_S/THETA_V/DPHI`;
- `o25_checkout_dir(path=None)`: explicit path, then `$O25_DIR`, then `../O25`
  beside the repo;
- `o25_published_table(path=None, *, azimuth="pb24")`: a `FileNotFoundError`
  that names the path and `$O25_DIR`; a shape check; provenance with the
  checkout's commit from a read-only `git rev-parse`;
- `fit_o25_table(..., rrs_max=None)`: drops **points** (sample × band) with
  `Rrs > rrs_max` before each node's lstsq, and `min_samples` counts after the
  cut. The paper's recipe is
  `fit_o25_table(train=np.ones(n, bool), weighted=False, rrs_max=0.06)`, as
  documented.

The cut is per point because the paper aggregates the (ω, Rrs) points
"irrespective of the wavelength" (§2.2). The per-spectrum alternative is
tested below and loses.

**Reproduction** (`design/py/reproduce_o25.py`):
- data: `load_batch(resolution="olci", angles="all")` in float64, all 5000
  realisations × 1300 geometries × 12 bands = 78 M points, the files' own
  water IOPs;
- 58,573–59,925 points per node after the cut (of 60,000);
- relative difference refit/published − 1 over nodes:

| coefficient | window median | window max | outside median | outside max | signed median |
|---|---|---|---|---|---|
| Gw0 | 0.064% | 0.069% | 0.064% | 0.075% | +0.064% |
| Gw1 | 0.027% | 0.066% | 0.019% | 0.096% | −0.021% |
| Gp0 | 0.002% | 0.003% | 0.002% | 0.003% | −0.002% |
| Gp1 | 0.001% | 0.006% | 0.002% | 0.013% | +0.001% |

**The prediction's outcome.**
- **Magnitude confirmed:** < 1% at every in-window node (max 0.069%), *after*
  mirroring the azimuth. Read as O25's code labels it against PB24's φ, the
  agreement fails badly: worst-coefficient median 16.7%, max 168%.
- **Mechanism not confirmed.** The residual is neither float32 storage nor the
  cut. It is a uniform +0.064% in Gw0, from the water backscattering. The
  calibration used `bb_w = bw/2`, while the PB24 files carry
  `bbw = (0.4992–0.4999) bw` (predicted Gw0 shift +0.072%). With bw/2 the
  largest difference anywhere is 0.020% and the median 0.0011%, which is the
  6-decimal floor of the text files. The committed LUT keeps the files' bbw,
  as specified.

**Diagnosis** (worst-coefficient median and max |rel. diff.|, window; outside max):

| hypothesis | window median | window max | outside max |
|---|---|---|---|
| adopted (mirror) | 0.064% | 0.069% | 0.10% |
| (a) unmirrored, O25's labelling | 16.7% | 168% | 283% |
| (b) zenith swap (mirrored) | 1.01% | 9.2% | 255% |
| (b) zenith swap, unmirrored | 16.5% | 168% | 314% |
| (c) θs-major block order, mirrored / unmirrored | 19.4% / 21.0% | 108% / 127% | 285% / 299% |
| (d) cut per spectrum | 3.45% | 19.0% | 23.8% |
| (d′) no cut | 31.4% | 51.8% | 65.2% |
| (e) relatively weighted | 27.5% | 157% | 297% |
| (f) 87.5 vs 87.75 label | max \|ΔRrs\| = 0 at every θs = 87.75 sample | | |
| (g) bb_w = bw/2 | 0.007% | 0.013% | 0.020% |

(a) and (b) are also the positive controls. The hypotheses were first run in a
scratch probe (300, then 5000 realisations) before the script re-measured
them, so their "predicts" column in `o25_reproduction.md` is not blind.

**The published O25 scored** (true IOPs in, `Rrs`, |pred/true − 1| over all
points; **calibrated on all 5000**, so in-sample on every split):

| cut | published median / q90 | paper-recipe refit median / q90 |
|---|---|---|
| window | 3.87% / 17.7% | 3.88% / 17.7% |
| shell | 6.97% / 26.3% | 6.98% / 26.3% |
| all | 4.68% / 22.1% | 4.69% / 22.1% |
| all, Rrs ≤ 0.06 | 4.74% / 22.2% | 4.76% / 22.2% |

Per θv_air in the window: 2.91% at 0°, 3.29% at 20°, 4.18% at 40°, 5.21% at
60°, 5.78% at 70°. Per θs over all θv: 3.46% at 0°, 5.08% at 60°, 7.87% at 80°.
The two models predict the same Rrs to 0.069% at every point. Indexing the
published table with O25's unmirrored labelling against PB24's dphi costs
window 3.87% → 7.58% and shell 6.97% → 13.4%. 1.32% of the points have
Rrs > 0.06.

**Artefacts** (`design/ztt_pb24/`):
- `o25_refit_lut.npz` (39 kB, deterministic zip, our work on open data);
- `o25_reproduction.csv` (1300 rows: our refit per coefficient, n_points,
  dphi in both conventions; the published values and per-node differences are
  deliberately absent, Q17a, and the `.md` carries the quantiles) and `.md`;
- `o25_published_score.csv` and `.md`.

`--check` recomputes and compares the CSVs and the LUT byte for byte. Wall
time 525 s (load 60, refit 89, four diagnosis refits 349, scoring 24); peak
RSS 26 GB.

**Tests.** `test_o25_published.py` (15 tests):
- the reader on synthetic files that encode their own (file, block, row, col);
- the real layout against `np.loadtxt`;
- the azimuth-free nadir column;
- **the node-polynomial identity**: `Rrs_o25` at six published nodes equals
  the files' polynomial to rtol 1e-12 under `jax_x64`;
- the committed refit agrees with the files to < 0.1% in the window, while
  unmirrored it is off by > 30%;
- an OLCI positive control;
- `rrs_max`: `None` is bit-identical, it matches a hand-made lstsq per node
  bit for bit, it counts against `min_samples`, and it recovers a known table
  through corrupted bright points;
- checkout absent, `$O25_DIR` resolution, bad shape.

Marker `needs_o25_checkout` in conftest.

### 7c.6 Task 6 as built — the baseline

**Nothing re-baselined; no model code or number changed.** Two additive
package helpers (`asymptotic.KernelGrid`/`ff_kernel_grid`, and the new
`robust/rt/data/pb24_eigen.py`), one runner, one test file. L23 pins, the
`mode="ztt"` pin and the emulator digest are untouched (suite green).

**Built.**
- `design/py/run_pb24_baseline.py` → `design/ztt_pb24/baseline_*` (11 CSVs,
  `baseline_report.md`, 5 PNGs). Flags: `--quick` (50 realisations, seed 6,
  every 10th band; refuses the default out dir), `--out-dir`, `--check`,
  `--skip-eigen` / `--eigen-only` / `--rebuild-eigen`, `--workers`
  (default and maximum 6, staggered spawn pool; task 5c), `--cache-dir`,
  `--realisations`. Run inside `systemd-run --user --scope -p MemoryMax=80G`.
- **Streaming and statistics.** Chunks of 10 realisations (`CHUNK`); per
  value `e = pred/true − 1`, binned into a log10|e| histogram (−6…3, 0.002 dex,
  4,502 bins incl. under/overflow) keyed by split category × angle category ×
  band and by each breakdown; medians and q90 from the histograms over **all
  values** (±0.23% of the value); rRMS and counts are exact float64 sums over
  all values, summed per chunk and then in chunk order (bit-identical for any
  worker count: quick runs at 3 and 8 workers gave identical bytes, PNGs and
  the eigen product included). Non-physical predictions (≤ 0 or non-finite)
  stay in the median/q90 and are counted; rRMS with them and, labelled,
  without. The only exclusion is a zero truth (in-water 87.5° node), counted.
- **Models** (names identical in every artefact; headers and cells come
  from one `Column` tuple): standard Gordon; ZTT with TT2017 / L23 / L23-closure
  µ∞ × Sullivan / PB24 FF Pbb (all six exist: the variant's own pair through
  `rrs_ZTT`, the crossed one through its public `P_bb=`); the L23-trained
  hybrid (`hybrid.rrs_forward`) without and with `on_out_of_domain="ztt"`,
  called separately on 350–750 and 751–800 nm (the out-of-domain mask is per
  sample over a call's bands); O25 published (`Rrs`); the O25 form refit per
  split (float64 normal equations of `fit_o25_table`'s relatively weighted
  objective, equal to it to 1e-7 in a test) and the paper's unweighted,
  Rrs ≤ 0.06 objective on the realisation split; the common `rrs` table with
  O25 through the task-4 Fresnel transfer (with downwelling, and θv-only) and
  the transfer alone on PB24's true `Rrs`.
- **Cuts:** window, window ∩ ψ ≥ 134°, shell, everything, in-water-only (ZTT
  and Gordon, `theta_v_in_water=True`); per band (CSV), band group, θs,
  θv, ψ bin, B_p bin (equal-count over the 5000 realisation means), water
  class; sides: all, realisation held out/train, B_p band held out/train; the
  geometry split's sides are the shell/window (its refit fitted on the window).
- **Eigen µ∞ product** `$OS_COLOR/SD/derived/pb24_mu_inf_eigen_v1.npz`
  (16,703,239 B; beside, not inside, the `pb24_v1` cache): every (realisation,
  λ), 2,255,000 solves, 80 streams, 2° truncation, water + FF(B_ph) +
  FF(B_NAP) with each realisation's λ-mean ratios (λ variation ≤ 1.05%); FF
  kernels on 97 geometric B nodes 0.0008–0.06, linear in log B; interpolation
  error against exact kernels on 40 realisations (seed 15, 18,040 solves):
  median 5.5e-6, max 3.8e-5. Built in 185 s (kernels 20, solves 149, check
  16) at 20 workers before the OOM policy; provenance JSON, no timestamp.

**Headline: window, realisation split held out** (median / q90 / rRMS % /
non-physical % of values; primary bands; full tables in `baseline_report.md`):

| model | median | q90 | rRMS | non-phys. |
|---|---|---|---|---|
| standard Gordon | 7.84 | 21.0 | 12.95 | 0 |
| ZTT (TT2017 µ∞), Sullivan | 10.42 | 73.0 | 1.3e6 | 5.20 |
| ZTT (TT2017 µ∞), FF | 8.70 | 75.0 | 1.3e6 | 5.20 |
| ZTT (L23 µ∞), Sullivan | 11.70 | 117 | 1.5e5 | 6.86 |
| ZTT (L23 µ∞), FF (package default) | 10.33 | 119 | 1.5e5 | 6.86 |
| ZTT (L23 closure µ∞), Sullivan | 10.12 | 180 | 1.2e5 | 9.39 |
| ZTT (L23 closure µ∞), FF | 9.17 | 182 | 1.2e5 | 9.39 |
| hybrid, no fallback, 350–750 | 7.31 | 111 | 1.4e6 | 5.46 |
| hybrid, fallback, 350–750 | 10.60 | 82 | 1.4e6 | 5.46 |
| O25 published (in-sample) `Rrs` | 4.08 | 18.1 | 10.46 | 0 |
| O25 refit, weighted `Rrs` | 1.51 | 5.61 | 3.51 | 0 |
| O25 refit, unweighted ≤ 0.06 `Rrs` | 3.92 | 17.9 | 10.27 | 0 |

Everything (window + shell), same side: Gordon 9.28 / 26.1; ZTT TT2017 FF
10.13 / 170; ZTT L23 FF 14.29 / 182 (non-physical 12.2%); hybrid no fallback
9.35 / 187; O25 published 4.88 / 22.6; O25 refit 2.00 / 6.87. 751–800 nm
(hybrid, out of domain): 6.44% median without and 9.19% with the fallback.
In-water-only: Gordon 37.4%, every ZTT 109–121% median, 38–40% non-physical.
Shell, geometry split (O25 refit on the window only): 12.97% vs 3.26% when
the shell nodes are fitted (realisation split). The rRMS of every ZTT/hybrid
row is set by a handful of near-pole values (10⁵–10⁶ %); the physical-only
rRMS can exceed the all-finite one because dropping the moderate negative
values leaves those positive spikes over fewer values.

**Common `rrs` table** (window, realisation held out, median / q90 %): the
transfer alone costs 1.30 / 2.89 with the downwelling factor and 2.71 / 6.79
θv-only; O25 published → rrs 4.51 / 18.3 (θv-only 5.68); O25 refit → rrs 2.06 /
6.15 (3.47). So the mapping adds ~0.4–0.6 pp to O25's native median; in the
shell the downwelling form fails (transfer alone 9.11%, O25 published → rrs
23.6% vs 11.7% θv-only), as task 4's θs ≥ 80° numbers foreshadowed.

**Diagnostics, prediction then outcome.**
- **ψ and non-physical share (Q9d): confirmed.** Window ψ_min 90.9°; 4.81%
  of window geometries below 110.4°, 25.0% below 134°. ZTT (TT2017 µ∞),
  Sullivan is non-physical on 5.19% of window values (11.3% of spectra), all
  realisations, against M5's 22%. The hybrid's fallback fired on 99.6% of
  window samples (nadir, Δφ = 0 and L23's B_p range are its whole domain).
- **µd (Q10): first half not confirmed, second confirmed.** Span of the median
  signed deviation over θs 0–70°: TT H V = 15 km 18.1 pp, V = 40 km 17.0 pp,
  data H 9.1 pp (half, not "most"; criterion < 0.5×), data H × c(θs′) 6.4 pp.
  With the data H the L23 M*_d still runs +8–10% at θs 60–70° and the median
  |dev| is 2.9% at bb/a < 0.1 and 19.5% at bb/a ≥ 0.59. c(θs′) cancels the
  in-window trend (−2.1% at 60°, −5.7% at 70°) but overcorrects outside
  (−13.9% at 80°, −26.9% at 87.75°). Table A2's M*_d with the data H spans
  8.7 pp.
- **Ψ_KLu/µ∞ vs KLu/a at nadir: first half not confirmed, second confirmed.**
  Median ratio at θs ≤ 30°: L23 µ∞ 1.19–1.21 (criterion 1.05–1.20; L23 gave
  1.11–1.13), TT2017 1.14–1.15, closure 1.08–1.10, **eigen 1.20–1.21**: with
  the physical µ∞ ZTT's implied K_Lu is 20% above PB24's at nadir, falling to
  1.08 at θs = 80°. Oracle rung (Ψ_KLu/µ∞ := KLu/a), held out: median 9.22%
  vs 6.96% for the L23 variant, worse at every θs ≤ 40°.
- **Eigen µ∞ (Q15): confirmed.** At fixed (bb/a, η_bb) (0.1 dex bins, 499
  bins with ≥ 30 points and ≥ 4× B_p span, 76% of points) the B_p slope
  implies a span of **6.2%** (point-weighted median; q10 1.2%, q90 13.7%)
  across B_p 0.001–0.036; 83% of points exceed 2%; within-bin sd falls from
  0.65% to 0.18% once ln B_p is added. Eq. (8)'s sixteen-term form refit to
  the eigen µ∞ leaves 2.3% rms with a monotone B_p trend (median +1.6% at
  B_p < 0.003, −2.0% at > 0.03). Variants vs eigen, median |dev|: TT2017
  1.75%, L23 0.91%, closure 6.1%; L23 holds to ~1% up to bb/a 0.1, then
  −1.6% at 0.1–0.59 and +54% beyond (its clamp), TT2017 +5% / −10%.
- **bb_w:** the files' `bbw` is `conventions.bb_w` × 0.9967 at 350–750 nm
  (0.764 at 800 nm under the clamp, 0.998 with `mode="extrapolate"`);
  `bbw/(bw/2)` 0.999–1.000.

**Reproducibility and cost.** Full run 6,299 s at 6 workers (fits 275 s,
scores 5,951 s, tables, diagnostics and figures 68 s), in its own scope:
`memory.peak` 80 GiB = the cap, of which anon 40.5 GB (6 × 6.5 GB, as
predicted) and the rest the memmapped cache in page cache, reclaimed at the
cap; scope PSI 0.00 when sampled 10 min into scoring, `memory.events` oom 0. `--check` (6 workers, same scope): the eigen product rebuilt byte-identical (380 s), every CSV, the markdown and all five PNGs byte-identical; 6,787 s in all.

**Tests:** `robust/tests/test_pb24_baseline.py` (16 with the data; 15 + 1
skip without): the kernel grid (exact at nodes, energy-conserving, close
between nodes, refuses to extrapolate); the eigen product (deterministic
round trip, version and shape checks; the release product reads back,
skipping without it); histogram quantiles within a bin; the runner end to end
on the fixture (headers are the column objects, every model is in the
registry, the hybrid's 751–800 nm rows are separate, the transfer-error rows
are present, every value counted, the markdown generated from the CSVs with
each prediction before its outcome, the streamed O25 fit equals
`fit_o25_table`); plus task 5c's worker-policy tests.

### 7c.7 Task 7 — the design discussion (no code)

*Written 2026-11-16 (Fable 5.1). The options, predictions and questions
Q21–Q29 are in
[`claude_prompts/RT/rt_fit_pb24.md`](../claude_prompts/RT/rt_fit_pb24.md)
Q&A/Design; JXP's answers there fixed task 8's scope (below). This section records
what task 6's numbers say for design, and one finding measured on the way.*

**How task 6 reads for design** (window, realisation held out, median).

1. The error is in the geometry: every model's error grows with θv_air
   (Gordon 6.5 → 11.2%, O25 refit 1.2 → 2.5%, ZTT (L23 µ∞, FF) 4.7 →
   15.3%, hybrid 2.2 → 14.4%), and Gordon, with no view-angle term, beats
   ZTT beyond θv_air ≈ 15–25°. Per ψ, ZTT is 4.5–5.8% at ψ ≥ 155° (Gordon
   8.5–8.7%) and 11–12% at 134–145° (Gordon 6.8%). ZTT's ψ terms (Ψ_KLu,
   f_L, cos θv) are the problem; its phase-function terms are exact for
   PB24 and worth 1–1.7 pp.
2. At nadir the structure works (4.7%) and the L23-trained hybrid
   transfers to PB24's B_p range (2.2%, against O25 refit's 1.2%).
3. µd is nearly solved (0.52% at bb/a < 0.1 with the data H and c(θs′));
   what remains is M⁺_d's sky-tied form (0.859, P3) and the bb/a ≥ 0.59
   clamp (13.6% on 4.6% of pairs).
4. The physical µ∞ exposes Ψ_KLu rather than fixing rrs: ZTT's K_Lu/a at
   nadir is 20% above PB24's with an IOP spread of 1.03–1.68, and the
   oracle worsens rrs because f_L is tuned to the wrong Ψ_KLu.
5. O25's form is the standard (1.51%, zero non-physical); its residual has
   a 1–2% B_p signature (2.43% at B_p ≤ 0.011, 1.11% at ≥ 0.018), and its
   node values vary smoothly enough in geometry for a parametric form.

**Measured: Eq. (12) has a pole at finite bb/a.** With the package's own
`f_L` and `psi_KLu` (scratch, no data): the denominator
`D = (a/bb)(1 + |cos θv| Ψ_KLu/µ∞) + (1 − f_L)/b̃b + f_L` has its last two
terms negative for B_p < 0.03 at nadir and for every B_p off-nadir
(f_L = 1.03–1.11 from Table A3 × the sin ψ scaling), at −(f_L − 1)/b̃b ≈ −0.9
to −20. D < 0 above bb/a = (1 + |cos θv|Ψ_KLu/µ∞)/[(f_L − 1)/b̃b − f_L]:
for B_p = 0.005, 0.49 at nadir and 0.17 at ψ = 135°; for 0.015, 2.6 and
0.61. PB24 has 37% of its (realisation, λ) pairs above bb/a = 0.1. This is
the second sign-flip mechanism beside Ψ_KLu < 0 at ψ < 110.4° (§7.16), and
it explains the non-physical values inside ZTT's own ψ domain (1.2–5.6% at
ψ ≥ 134°), the lowest-B_p bin being worst for every ZTT variant, and the
10⁵–10⁶% rRMS. Any ZTT-family backbone needs f_L ≤ 1/(1 − b̃b) or a
smooth floor on D; the emulator cannot repair a pole (§7.12's oracle).

**Recommended for task 8** (each with a prediction in the Q&A):
(i) a PB24 diffuse-fraction table H(θs′, λ) behind the per-sample seam and a
c(θs′) + M*_d refit on the window suns, as `variant="pb24"`; (ii) Eq. (8)
with ln B_p terms over PB24's range; (iii) two diagnostics (the BRDF-shape
ratio rrs(θv, Δφ)/rrs(nadir), and a nadir ceiling with oracle KLu/a plus a
refit f_L(λ)), then a joint Ψ_KLu/f_L refit that is **linear in D-space**
(closure target D* = β(ψ)/bb/(µd·rrs), as §7b.9's closure µ∞ was linear in
1/µ∞), with an IOP-dependent Ψ_KLu and a floor on D; (iv) a second arm, B:
O25's bivariate form with the FF Pbb ratio explicit at single-scattering
order and parametric geometry, run beside the recalibrated ZTT under a
decision rule fixed before the fits (ZTT stays only if it beats Gordon's
7.84% with < 1% non-physical and holds L23; B wins if better by > 2 pp);
(v) the emulator retrain on the surviving backbone with cos θv, cos Δφ and
800 nm features, minibatched from the cache, finding 1b as a
`DomainWarning` with `strict=`. Task 8's gate is proposed to become "beat
Gordon in the window, hold L23, report the shell and in-water-only without
gating" (Q29).

**Predicted before any test** (the ones a reader should hold the record
to): the joint ZTT refit reaches 4–6% in the window with < 1% non-physical,
not O25's 1.5%; arm B reaches ≤ 1.3% with the Pbb factor and flattens its
B_p bins; the B-aware µ∞ alone changes rrs by < 0.5 pp; the nadir ceiling
(oracle KLu/a + refit f_L) is ≤ 2.5%; the hybrid on arm B reaches ≤ 0.7%.

**Decided (JXP, 2026-11-16, Q21–Q29).** (i) as recommended, as
`variant="pb24"`; (ii) Eq. (8) refit alone, **no B_p term** (the trend stays
a recorded residual); (iii) D1, D2, then the D-space joint refit with an
IOP-independent Ψ_KLu and f_L = FL_AVE(λ) per band × s(ψ); (iv) **arm A
only** — the O25-form backbone gets its own prompt doc — under the decision
rule above; (v) **no emulator retrain in M8**. The gate is Q29's. Task 8 is
now 8a (H, µd, µ∞), 8b (Ψ_KLu/f_L, floor), 8c (ladder, gate), 8d (close
M8); Q30 (F(ψ) basis) and Q31 (`"pb24"` as default on a pass) are open.

### 7c.8 Task 8a as built — H, µd and µ∞ fitted to PB24

**Nothing re-baselined.** A third `rrs_ZTT` variant, `"pb24"`, beside
`"l23"` (still the default, Q31 decides in 8c) and `"tt2017"`, both bit for
bit; additive constants and functions; one package data file.

**Built.**
- `design/py/fit_ztt_pb24.py` → `design/ztt_pb24/fit_*` (coefficients,
  metrics, probes, markdown, two figures) and
  `robust/rt/files/diffuse_fraction_pb24.npz`. Fits on the realisation
  split's 4,000 training realisations, all 451 bands, by a **streamed
  Householder QR** (`StreamingLSQ`: the triangular factor of `[D | b]` is
  updated chunk by chunk, 250 realisations in id order; conditioning is the
  design's own, not squared; `--check` is byte-identical).
- **(h) The diffuse-fraction table** `H(θs′, λ) = 1 − Esdir_Es_ratio`
  (Q21a): an above-surface quantity, bit-identical across all 5,000 files
  (asserted on the training ones, reported on all), 10 × 451, served by
  `ztt.diffuse_fraction_pb24` bilinearly in **(sec θs′, λ)**, flat outside.
  The variable was chosen by measurement, not as written in the task
  (cos θs′): leaving each interior node out, sec θs′ reproduces H to
  0.11/0.14/0.21/0.39/1.0/3.1% at 10–60° where cos θs′ gives
  0.14/0.39/0.80/1.6/3.3/6.9%; in M⁺_d the 60° case costs 0.24% at most.
  It is the default H of `"pb24"`; a `Geometry.diffuse_fraction` overrides
  it.
- **(d) µd** (Q21b): Eq. (17)'s M*_d jointly with c(θs′) on TT's M⁺_d with
  the table H, against PB24's `mu_d` on the window suns (0–70°; 14.4 M rows),
  M7's exact linearisation generalised to eight suns (seven free g_θ = 1/c
  nodes, then the quadratic by LSQ). Box = PB24's training range (bb/a
  6e-5–17, η_bb 9e-6–1), outputs bounded as M7.
- **(i) µ∞** (Q22a): Eq. (8)'s sixteen terms to the task-6 eigen product on
  every training (realisation, λ) (1.8 M rows), relative residuals, same
  box, **no B_p term**.
- `ztt.py`: `MU_INF_PB24_COEFFS`, `MD_STAR_PB24_COEFFS`, `MD_PLUS_CORR_PB24`,
  `ZTT_PB24_BOX`, `MU_INF_PB24_RANGE`, `MD_STAR_PB24_RANGE`,
  `ZTT_PB24_N_TRAINING`/`_DIGEST` (the leak guard), `mu_infinity_pb24`,
  `mu_d_pb24`, `diffuse_fraction_pb24`, `H_PB24_FILE`; `"pb24"` in
  `VARIANTS`, `MU_INF_MODELS`, `MU_D_MODELS`; `rrs_ZTT` wires it with the FF
  Pbb as `"l23"`. Ψ_KLu and f_L are TT's until 8b.

**Results, held out** (1,000 realisations; `fit_metrics.md`).

| term | PB24 fit | L23 fit, same H | TT (A2 / TT2017) |
|---|---|---|---|
| µd per sun 0–70°, median % | 0.51 / 0.50 / 0.50 / 0.96 / 0.41 / 0.63 / 0.52 / 0.71 | 0.55 … 2.25 (60°), 5.69 (70°) | 1.34 … 5.90, 7.45 |
| µd, 80° / 87.75° (extrapolation) | −4.6 / −14.9 | −13.9 / −26.9 | +5.0 / −4.4 |
| µd by bb/a < 0.1 / 0.1–0.59 / 0.59–2 / > 2 | 0.4–0.5 / 0.83 / 1.93 / 2.99 | 0.4–0.8 / 1.12 / 12.3 / 31.0 | 1.5–1.9 / 3.8 / 10.5 / 71 |
| µ∞ vs eigen, all, median % | 1.10 | 0.90 | 1.78 |
| µ∞ by bb/a < 0.001 / 0.001–0.01 / 0.01–0.1 / 0.1–0.59 / 0.59–2 / > 2 | 0.70 / 0.78 / 1.21 / 1.96 / 1.80 / 2.68 | 0.18 / 0.25 / 1.01 / 2.39 / 48 / 166 | 3.5 / 0.27 / 0.95 / 5.1 / 9.9 / 99 |
| µ∞ B_p trend, median signed, B_p < 0.003 → > 0.03 | +1.69 → −3.11 | +1.08 → −3.05 | +1.09 → −0.03 |

**Predictions, outcomes.** H within 1% leaving 30°/60° out: 30° yes, 60° no
at double spacing (1.15% median, 3.1% max), µd effect < 0.3% yes. µd < 0.5%
at every window sun: **no**, 0.4–1.0%; the cause is the quadratic c(θs′),
whose seven free nodes (0.9968, 0.9929, 0.9895, 0.9682, 0.9462, 0.9298,
0.9158 at 10–70°, a step between 30° and 40°) it misses by up to 0.85%
(Q32). µd < 3% beyond bb/a 0.59: yes (1.9%, 3.0%). µ∞ ≈ 0.9% with the B_p
trend remaining: yes, 1.10% and +1.7 → −3.1%; the cubic in X exceeds 1% at
bb/a > 2: yes, 2.7%. The cost of the five-decade range is in the bulk
(0.7–0.8% at bb/a < 0.01 where the L23 fit has 0.2%); capping X at bb/a = 2
or 0.59 was measured (1.20%, 1.25% overall, worse) and not shipped.

**Gate.** `--check` identical (JSON, markdown, the H file, both PNGs);
probes through the shipped evaluators to 1e-12 without data; shipped
constants equal the committed JSON; the training digest pins the fitting
set; evaluators vs the script's designs 1.7e-7 / 2.3e-8 where no guard
acts; float64 gradients vs FD through the table and constants to 1e-6;
finite far outside the box; the miniature run recovers a synthetic Eq. (8)
to 1e-6 and passes `--check`. L23 pins, the `mode="ztt"` pin and the
emulator digest unchanged. Suite 890 passed / 5 skipped with the data, 810 /
85 without; ruff clean.

**Tests:** `robust/tests/test_ztt_pb24.py` (25 items, 17 functions): the committed fit through
`ztt`, the leak guard, the metrics' headline, the H table against the
miniature's files (bit for bit, every realisation), interpolation
properties (exact at nodes, linear in sec θs′ and in λ, flat outside,
monotone, shapes) and its gradient, the variant's composition and default
H, gradients and finiteness, the script's design matrices, `StreamingLSQ`
against `lstsq` and its chunk determinism, exact recovery by the joint µd
fit at eight suns and by the µ∞ fit, the node-to-quadratic step, and the
end-to-end miniature run. `test_ztt.py`'s per-variant H test now uses each
variant's own default.

### 7c.9 Task 8b as built — Ψ_KLu and f_L refit jointly; the predictions fail

**Nothing re-baselined.** `"l23"` and `"tt2017"` bit for bit; the two new
`rrs_ZTT` options (`angular_model`, `floor`) default to each variant's own
pair and to no floor there. `DEFAULT_VARIANT` stays `"l23"`.

**Built.**
- `design/py/fit_ztt_pb24_angular.py` → `design/ztt_pb24/angular_*`
  (coefficients, metrics, probes, markdown, three figures). Window (θs,
  θv_air ≤ 70°) of the realisation split, all 451 bands. **Linear in
  D-space**: with 8a's µd and µ∞ and the exact FF Pbb, Equation (12)
  inverts to a closure denominator `D* = [β(ψ)/bb]/(µd · rrs_PB24)` per
  (sample, λ), and `D* − (a/bb)(1 + |cos θv|/µ∞) − 1/b̃b =
  (a/bb)(|cos θv|/µ∞) F(ψ) − (1/b̃b − 1) f_L(ψ, λ)` is linear in the
  coefficients of F and f_L. One streamed pass (1.50 G rows; chunks of 10
  realisations, 4 staggered workers in a `systemd-run` scope, 15 min)
  accumulates the **block normal equations** — the F block, the per-band
  f_L blocks and their cross terms, float64, summed in chunk order — the
  sufficient statistics of every linear fit in that column space; the
  alternating passes for the bilinear f_L (12 rounds, fixed), the order
  sensitivity and the residuals then run in memory. Weighting 1/D* per row.
- **D1, the BRDF-shape test**: rrs(θv, Δφ)/rrs(nadir) at fixed
  (realisation, θs, λ), per (θv_air, Δφ) node, for TT's pair on the 8a
  terms, the O25 refit LUT (in Rrs) and the final variant.
- **D2, the nadir ceiling**: Ψ_KLu/µ∞ := PB24's KLu/a plus a per-band
  f_L(λ), nadir only, linear, with 8a's µd and with PB24's own.
- `ztt.py`: `PSI_KLU_PB24_COEFFS` (F as a polynomial in u = 1 + cos ψ,
  Legendre-accumulated in t = 2u − 1, converted exactly; five terms, TT's
  order, decided before the fit), `FL_AVE_PB24` on `FL_AVE_PB24_WAVE` (451
  values, mean 1, rounded to 1e-6), `FL_S_PB24`, `D_FLOOR_PB24` = (0.5, 0.01);
  `F_psi_pb24`, `psi_KLu_pb24`, `f_L_pb24`, `denominator_floor_pb24` (a
  one-sided softplus); `ANGULAR_MODELS`; `rrs_ZTT(variant="pb24")` complete,
  its docstring stating that off-nadir Ψ_KLu is a calibration through rrs,
  physical only at nadir.

**Results, held out** (1,000 realisations, window; `angular_metrics.md`).

| | ZTT (PB24), 8b | 8a variant (TT's pair) | note |
|---|---|---|---|
| median \| err \| | **10.86%** | 8.96% | Gordon 7.84% |
| q90 / rRMS (finite) / non-physical | 24% / 21% / **0%** | 88% / 2.5e5% / 5.87% | unfloored 8b: 0.08% |
| by θs, 0° → 70° | 7.7 → 18.7% | 9.8 → 12.4% | |
| by θv_air, 0° → 70° | 11.4 → 10.0% | 4.4 → 13.9% | |
| ψ ≥ 155° / 110.4–134° | 9.9 / 12.8% | 5.0 / 12.8% | |
| bb/a < 0.001 / 0.001–0.01 / 0.01–0.1 / 0.1–0.59 / 0.59–2 / > 2 | 15.0 / 13.0 / 7.4 / 11.3 / 14.8 / 149% | 5.1 / 5.3 / 9.7 / 12.0 / 155 / 171% | |
| D1 shape, pooled per θv 10° → 70° | 0.4 → 3.8% | 1.6 → 12.9% | O25 refit (Rrs): 0.5 → 2.8% |
| D2 nadir ceiling (oracle KLu/a + f_L(λ)) | 2.84% (2.74% with PB24's µd) | | criterion 4% |
| Ψ_KLu over 91–180° | 0.742–0.885, minimum near 113° | 1.02 (180°) … 1.32 (135°) | |
| nadir Ψ_KLu/µ∞ ÷ KLu/a, 0° → 70° | 1.04 → 0.71 (16% median \| dev \|) | 1.20 at every sun | |
| floor footprint (> 1e-4) | 0.35% | | D* ≥ 1.096 on the training window |

**Predictions, outcomes.** D1's "> 5% at θv ≥ 40°" yes (7.7%; 5.6% at 30°
already); "largest toward Δφ = 0" no — toward Δφ = 180° (129% at θv = 70°);
"O25 below 2% everywhere" no (2.1–2.8% pooled at θv ≥ 50°, 5.3% per node).
D2's "≤ 2.5%" no, narrowly (2.84%); below the 4% criterion, so the
structure is sound at nadir. The joint refit's "4–6%" no (10.86%);
"non-physical < 1%" yes (0%); "ψ ≥ 155° ≤ 3%" no; "110.4–134° < 10%" no;
"monotone, within [0.8, 2.5]" no; "nadir within 5%" no; "floor under 1%"
yes.

**Why.** F(ψ) is exhausted: 3 to 7 terms give 15.5% rRMS in D alike. One
function of ψ alone cannot carry both the nadir sun trend (K_Lu/a·µ∞ rises
0.85 → 1.15 from θs = 0° to 70°, which TT's quartic follows at a constant
1.20×) and the off-nadir view shape; dominated by 103 off-nadir geometries
per sun, the refit follows the shape (D1 good) and loses the level (the by-θs
column). In clear water D ≈ (a/bb)(1 + |cos θv| Ψ/µ∞), only Ψ/µ∞ matters,
and its nadir spread at fixed θs (0.89–1.44, 16–84%) is IOP dependence
that Ψ(ψ)/µ∞(X, L) does not have — the Q24 choice. **Measured in scratch**
(the same fit with wider F columns, F(ψ) × modifiers; not shipped; held
out, floored): (1, X) 7.97%; (1, X, L) **6.76%**; (1, X, L, cos θs_w)
**5.83%** with the by-θs run 5.0 → 8.0% and D1 1.75% at θv = 70°;
+ X cos θs_w 5.69%; all 0% non-physical. The question (Q33 in the prompt
doc) is which form 8c should ladder; the shipped form is Q24's.

**Gate.** `--check` identical (JSON, markdown, PNGs). Probes through
`rrs_ZTT(variant="pb24")` to 1e-12 without data, with the table H and with
the data's H; the floor bit-invisible on every probe; constants == the
committed JSON; leak digest 8a's. On the fixture: the closure D* returns
rrs to 1e-13; the script's D-space pieces equal `rrs_ZTT`'s to 1e-12; the
block normal equations equal a direct `lstsq` for both passes, and the
statistics' residual the explicit one; a synthetic (F, s, FL) recovered to
1e-8; Legendre → u to 1e-13; gradients vs FD through θv, Δφ, B_p to 1e-6;
finite and differentiable where the unfloored D is negative; the miniature
run passes its own `--check`. Suite 908 passed / 5 skipped with the data,
828 / 85 without; ruff clean.

**Tests:** `robust/tests/test_ztt_pb24_angular.py` (18): the committed fit
through `rrs_ZTT`, the metrics' claims recomputed, the floor's properties,
`f_L_pb24`'s interpolation and overrides, `psi_KLu_pb24` as a polynomial in
cos ψ, the conversion, the switches (bit-identity of the other variants;
the variant composed from every override), gradients, the closure, the
D-space pieces, the normal equations, the synthetic recovery, the end-to-end
miniature run. `test_ztt_pb24.py`'s composition test gains the two switches.

### 7c.10 Task 8bb — the interim report (no code)

`design/ztt_pb24/report_ztt_pb24_interim.md` (2026-11-18, Fable 5.1): the
state of the ZTT-to-PB24 fit after 8a and 8b, written to stand alone —
the acceptance rule, the data and conventions, Equation (12) and its
pieces as MyST math with a term-by-term table of what `"pb24"` replaces,
the closure-space form of the joint refit, the task 6 headline, 8a's
H/µd/µ∞ and 8b's D1/D2/refit results with the prediction-versus-outcome
table, why the Q24 form fails, the Q33 scratch table as "measured, not
shipped", and Q33's options marked unanswered. Six committed figures reused
by relative link; every number copied from `baseline_report.md`,
`fit_metrics.md` and `angular_metrics.md`. No code or number changed.

### 7c.11 Task 9 — a nadir-only variant, discussion opened (no code)

2026-11-25 (Fable 5.2). JXP proposes "ZTT (PB24_nadir)": the M7 pattern
fitted on PB24 at θv = 0 only, for satellite Rrs already corrected to
nadir. Nothing built or measured. The reading and questions Q34–Q44 are in
`rt_fit_pb24.md`, Q&A/ZTT (PB24_nadir): at nadir ψ stays within 135.5–180°
for the window suns, each of µd, Ψ_KLu/µ∞ and f_L has its own PB24
observable (`mu_d`, nadir `KLu`, nadir `rrs`), and the known numbers are
Gordon 6.52%, ZTT (L23 µ∞, FF) ≈ 4.7% and the D2 ceiling 2.84% (held out).
The open choices are the rung to ship (Q35), the gate and default (Q42),
and whether this closes Q33 and replaces 8c (Q41).

### 7c.12 Task 9b as built — "ZTT (PB24_nadir)"; the gate fails

2026-11-25 (Fable 5.2). Decisions Q34–Q44: nadir only, TT's form (an
IOP-independent Ψ_KLu(ψ), Q35 (b)), TT's factorisation Ψ_KLu/µ∞ (Q36),
Ψ_KLu fitted to the measured K_Lu and f_L by closure (Q37 (a)), no B_p term
(Q38), fitted in rrs (Q39), a `DomainWarning` off-nadir (Q40), 8c not run
(Q41), PB24 alone (Q44).

**Built.** `design/py/fit_ztt_pb24_nadir.py` → `design/ztt_pb24/nadir_*`
(coefficients, metrics, probes, per-band CSV, three figures); in `ztt.py`
`rrs_ZTT(variant="pb24_nadir")` with `psi_KLu_pb24_nadir`,
`f_L_pb24_nadir` and their constants; 8a's H, µd and µ∞ and 8b's floor are
reused. `conventions.DomainWarning` (moved from `hybrid`, re-exported).
`robust/tests/test_ztt_pb24_nadir.py` (15 items).

**The fit.** Training side of the realisation split, θv = 0, suns 0–70°,
451 bands (14.4 M rows, in memory, ~95 s). Ψ_KLu: per sun the geometric mean
of (KLu/a)·µ∞, then 1 + F(ψ), three terms in u = 1 + cos ψ (worst node
misfit 0.73%), held flat below ψ = 130°. f_L = FL_AVE(λ)·(s0 + s1 sin ψ) by
linear closure in D-space with that Ψ_KLu.

**Measured** (held out; `nadir_metrics.md`). Gate (Q42): window median
**11.00%** (< 4.0% required), non-physical 0%, L23 **11.79%** rRMS
(≤ 3.40% required): **fail**; the default stays `"l23"` and the variant is
opt-in. For scale: Gordon 6.52%; 8a's terms with TT's Ψ_KLu and f_L 4.36%
(1.39% non-physical; 0% floored; L23 3.39%); the D2 ceiling 2.84%.
Diagnostics, not shipped: Ψ_KLu = 1 + F(ψ)·(1, X, L) 4.81% (L23 8.07%); a
direct K_Lu/a = N(θs)·Q(X, L) 3.51% (L23 5.94%); the least-squares optimum
of any IOP-independent Ψ_KLu through rrs 11.03%.

**Why.** PB24's nadir K_Lu/K∞ is not IOP-independent: at θs = 0 it runs
from 1.00 at bb/a < 0.001 to 0.50 at bb/a > 0.6. One Ψ_KLu(ψ) fitted to all
of it is 20% low in clear water, where K_Lu is half of Equation (12)'s
denominator; TT's is right there and wrong in turbid water (the bb/a pole).
No PB24-calibrated K_Lu, with or without IOP dependence, transfers to L23.
Q45 asks what the variant should become.

### 7c.13 Task 9c as built — "ZTT (PB24_nadir)" redefined, and the default

2026-11-26 (Fable 5.2). JXP's answer to Q45: option (b), and make it the
default.

**The variant now.** `rrs_ZTT(variant="pb24_nadir")` = 8a's H table, µd and
µ∞ (`diffuse_fraction_pb24`, `mu_d_pb24`, `mu_infinity_pb24`), the FF Pbb,
**TT's own Ψ_KLu and f_L** (`angular_model="tt"`), and 8b's floor. Nothing
new is fitted. It is `variant="pb24", angular_model="tt"` under its own
name, with a stated domain: a concrete `theta_v` beyond `NADIR_TOL_DEG`
(0.5°) or a concrete bb/a beyond `NADIR_BB_OVER_A_MAX` (0.5946) raises a
`DomainWarning`; traced values pass silently. The measured-K_Lu fit of 9b
(§7c.12) is kept as a record behind `angular_model="pb24_klu"`
(`psi_KLu_pb24_nadir`, `f_L_pb24_nadir`); no variant uses it.

**The default moved: a deliberate re-baseline.** `DEFAULT_VARIANT` is
`"pb24_nadir"` (was `"l23"` since M7), so `forward(mode="ztt")` evaluates
it. Pins moved, old values kept beside the new, by name:
`test_env.py::test_the_backbone_path_produces_pinned_numbers` (mean
2.891558e-3 → 2.915895e-3; `[0, 40]` 1.203589e-3 → 1.174192e-3) and
`test_ztt_l23.py::test_default_backbone_with_ff_on_real_scenes_is_pinned`
(3.135152e-3 → 3.165416e-3; 1.204367e-3 → 1.174950e-3). Tests that were
about the L23 variant and reached it through the default now name it
(`variant="l23"`): in `test_ztt.py` the θs gradient (the new default's H
table has a node at 30°, where a central difference straddles the kink), the
zenith trend, the pre-task-4 nadir reference (its `forward_ztt` entry is
dropped; that path is pinned in `test_env`), the µd-ratio and vmap/jit
tests and the PB24-fixture H test; in `test_ztt_l23.py` the closure round
trip and the M7 acceptance gate; in `test_emulator.py` the three
unusable-backbone tests (the new default is floored, so never unusable).
`"l23"`, `"tt2017"` and `"pb24"` are bit for bit; the hybrid stays pinned to
its emulator's backbone (`"tt2017"`), so its numbers and the emulator digest
do not move.

**Measured** (`design/ztt_pb24/nadir_metrics.md`, regenerated; held out,
nadir, suns 0–70°). Window median **4.36%** (Gordon 6.52%, the L23 variant
4.73%), q90 21.2%, non-physical 0%; 3.42% at θs = 0; **4.03%** inside
bb/a ≤ 0.5946 (95.4% of values); 67% and 228% in the two bins beyond. In Rrs
through the shipped downwelling Fresnel transfer 4.91% (4.42% at θs = 0;
Gordon 7.37%). B_p-band split held out: 4.59%. L23 held-out rRMS: 3.39% with
TT's H, 3.64% as called by default (PB24's H table); the L23 variant 2.90%.
The Q42 gate: median clause **missed** (4.36% ≥ 4.0%), non-physical and L23
clauses passed; the default is by decision (Q45), which `nadir_metrics.json`
records.

**Also changed.** `design/py/fit_ztt_pb24_nadir.py` scores the variant as
redefined (ladder base → + µd → + µ∞ → + floor) with the measured-K_Lu fit
as record rows, a bb/a-domain table, probes for both, and relabelled
figures; `--check` identical. `reports/report_rt_elastic_model.md` is v1.2:
a summary paragraph, §10 "Update (M8)", three figures reused as copies of
committed `design/ztt_pb24/` figures (`make_report_figures.py::
copy_pb24_figures`; `DOCS_FIGURES` now eleven). 8c and 8d were not run
(Q41); this section and the report's §10 close the ZTT arm of M8.

**Hand-off.** (1) Task 10: a prompt doc to optimise the O25 form for nadir
viewing. (2) Why PB24-calibrated K_Lu models fail on L23 at small sun
angles (8.2% at 0°, 1.5% at 60° for the direct fit). (3) The emulator
retrain on the surviving backbone (Q28), including a `DomainWarning` for an
"l23" emulator without `ff_B` (review finding 1b). (4) µ∞'s B_p term (Q22)
stays unbuilt: at nadir the variant's error is flat in B_p. (5) A nadir
refit of the Fresnel transfer's two numbers (0.84% against 1.53%) is
measured and not shipped.

### 7c.14 Task 10 — the O25-nadir prompt doc (no code)

2026-11-26 (Fable 5.2). `claude_prompts/RT/rt_fit_o25_nadir.md` opens
milestone M9: optimise the O25 form for nadir viewing on PB24. It records
what M8 measured (the node refit reads 1.16% median in `Rrs` at nadir, held
out, against 3.09% as published and 4.91% for ZTT (PB24_nadir)), six draft
tasks and questions Q1–Q16. M9's record will be §7d.

## 7d. M9 — the O25 form at nadir

*Status: **complete** (tasks 1–7 and step 6b done, 2026-12-08;
§7d.1–§7d.7). Decisions Q1–Q33 and the tasks are in
[`claude_prompts/RT/rt_fit_o25_nadir.md`](../claude_prompts/RT/rt_fit_o25_nadir.md).*

M9 takes the O25 form (Pitarch et al. 2025), refit per node already the best
elastic model scored on PB24 at nadir (1.16% median in `Rrs`, held out), and
optimises it for nadir viewing: the fitting objective, and G's smooth in θs.
The four-coefficient, wavelength-independent form is kept (Q4 (a), Q5 (a)).

### 7d.1 Task 1 as built — the O25 module, and the nadir code in the package

2026-12-07 (Opus 5.5). A refactor: **no number moved.**

**The O25 code** (Q12, Q19 (b)). Everything O25 left
`robust/rt/baselines.py` for a new `robust/rt/o25.py`, verbatim but for its
docstring: `O25_L23_REFIT`, `O25_RRS_CEILING`, `o25_coefficients`,
`Rrs_o25`, `rrs_o25`, `fit_o25`, `O25Table`, `fit_o25_table`, and the
published-LUT reader (`O25_DIR_ENV`, `O25_PUBLISHED_*`, `o25_checkout_dir`,
`o25_published_table`). `baselines` keeps standard Gordon and re-exports
nothing. Every importer now uses `from robust.rt import o25 as O25`: the
tests (`test_conventions`, `test_o25_published`, `test_pb24_baseline`,
`test_validation`, `conftest.o25_checkout_available`) and seven `design/py`
scripts (`reproduce_o25`, `run_pb24_baseline`, `run_pb24_validation`,
`run_validation`, `run_ztt_l23`, `train_emulator_pb24`,
`fit_ztt_pb24_angular`). `robust.rt.__init__` imports `o25`; the Sphinx API
page and `docs/model/{baselines,overview}.md` point at the new module. The
30 O25 tests of `test_baselines.py` moved to `test_o25.py` unchanged (19 stay;
49 before). `hybrid.py` and `validation.py` mention O25 only in prose, which
needed no change. Two strings that `reproduce_o25.py` writes into its
committed report still say `baselines.o25_published_table`; they were left,
because changing them would break its byte-for-byte `--check`.

**The nadir code** (Q15 (b)), from `design/py/fit_ztt_pb24_nadir.py`:

- `robust.rt.data.pb24`: `NadirBatch` (`(n, S, W)` reflectances, H, KLu,
  µd; `(n, W)` a, bb_w, bb_p, B_p; `(n, W, 2)` the FF mixture; `window`,
  `take`, and `iops()`/`phase_params()`/`geometry()` flattened
  realisation-major over `n·S` rows), `load_nadir`, `nadir_azimuth_spread`,
  `split_realisations`, `NADIR_IOP_FIELDS`. The batch holds only dataset
  quantities. ZTT's pieces (Equation (12), ψ, KLu/a, Gordon) stay in the
  script, whose `Nadir` now subclasses `NadirBatch` and extends `_subset`.
- `robust.rt.validation`: `error_stats` (was `stat`), `bin_labels`,
  `bin_index`, `nadir_summary` (was `summary`; the bins, classes and an
  optional domain are now arguments, so O25 can be scored without ZTT's
  bb/a domain), `l23_zenith_scores` (the scoring half of the L23 check), and
  the bins `NADIR_{BBA,ETA,BP}_EDGES`.
- `robust.rt.conventions`: `fit_nadir_transfers`, `apply_nadir_transfer`,
  `nadir_transfers` and the two shipped-transfer names. They went to
  `conventions` rather than `validation` because the Fresnel fit they wrap
  lives there.

The script imports them back; its `raw_iops_of` is gone (the probes read the
batch's own IOPs, the same arithmetic) and `B_p` is `(n, W)` (it was
`(n, 1, W)`).

**Tests.** `test_pb24_nadir.py`, 14 functions (15 cases), on the cache
miniature and synthetic data, no `$OS_COLOR`: shapes; IOPs as component sums;
`rrs`/`Rrs` read at the nadir node, with an azimuth spread of 0; agreement
with `load_batch`'s θv = 0 samples; `take`; ascending ids; container order;
the committed splits; the scoring against hand-computed answers; and the
nadir transfer, which a refit recovers and which equals the shipped
`FresnelTransfer` at nadir to 1e-12.

**Gate: passed.** `fit_ztt_pb24_nadir.py --check` identical and
`reproduce_o25.py --check` byte-identical (all three files). The suite: 946
passed, 5 skipped with the data (931 passed, 5 skipped before; the 15 new are
`test_pb24_nadir.py`); 862 passed, 89 skipped, none failed with `$OS_COLOR`
and `$PAB_DATA_DIR` unset and `$O25_DIR` pointing nowhere. ruff check and
format clean on `robust` and `design`. No O25 identifier is left in
`baselines.py` (its docstring names the new module and the prompt doc).

### 7d.2 Task 2 as built — the nadir baseline under every objective

2026-12-07 (Opus 5.5). `design/py/run_o25_nadir.py` (`--check`) writes
`design/o25_nadir/baseline_*`: `node_tables.json`, `metrics.{json,md}`,
`per_band.csv`, `breakdowns.csv` and three figures. It runs in 71 s in one
process.

**What it does.** The O25 form at θv = 0 is fitted as a node table (four G's
per sun, ten suns) on the realisation split's 4,000 training realisations,
once per objective, as one closed-form weighted `lstsq` per sun. The eight
objectives are P0/P1/P2, the same with the 0.06 cut, PACE and PACE5. Q25
dropped BAND. Each table is scored on the 1,000 held-out realisations, suns
0–70°, all 451 bands. The references are O25 as published (the LUT's θv = 0
column, the same at all 13 azimuths, in sample), ZTT (PB24_nadir) and Gordon,
through the shipped downwelling transfer. Also scored:

- two OLCI-band fits (the probe's);
- one P2 fit to PB24's `rrs`;
- `rrs` through the inverse transfer;
- the B_p-band split (refit on its own training side);
- L23 (never fitted).

**Added to the package.**

- `robust.rt.o25`: `O25_OBJECTIVES`, `O25_PACE5_FRACTION`, `o25_albedos`,
  `o25_objective_weights`, `fit_o25_weighted` (rows scaled by √w, zero
  weights dropped) and `Rrs_o25_nodes`.
- `robust.pace.noise`: `PACE_NOISE_CSV`, `read_sigma_typical`, and
  `sigma_typical_at`, which is NaN outside 400–699 nm (Q23 (b)).
- `robust.rt.conventions`: `invert_nadir_transfer`.

The tests are in `test_o25_nadir.py`: 15 functions with 8 parametrised
cases. `fit_o25_weighted` agrees with `fit_o25_table` (both P2 and P0c) to
1e-9. The script runs end to end on the miniature and passes `--check`. The
committed run's digest and gate record are checked.

**Results** (held out, `Rrs`, median / q90 %): P0 2.89 / 6.95, P1 1.87 /
6.06, **P2 1.16 / 3.77**, P0c 3.11 / 11.38, P1c 2.08 / 6.63, **P2c 1.13 /
3.72**, PACE 4.55 / 8.77, PACE5 1.66 / 5.49. The references read: published
3.09 / 11.68, ZTT 4.91 / 23.06, Gordon 6.53 / 17.39.

- In `rrs`, P2 reads 1.68% through the transfer and 1.37% fitted to `rrs`
  directly. ZTT reads 4.36% and Gordon 6.52%, as in M8.
- On the B_p-band split, P2 reads 0.96% and P2c 0.91%.
- On L23 (held out, `Rrs`), P2 reads 1.45% and P2c 1.41%, against 5.22% for
  the published table and 0.71% for the L23 refit.
- No node table produces a non-physical value.

**The predictions.**

- P2 and P0c reproduce: **as predicted**.
- PACE reads 4.55%: **outside** the predicted 2–3.5%. It is worse than P0c
  both in the red and in the blue, so its band prediction failed too.
- PACE5 reads 1.66%, between P2 and P1: **as predicted**.

PACE has the lowest RMS in PACE noise units of all models (7.28, against
8.23 for P2), which is what it minimises, so the fitter is right. The
objective itself is the problem. Within a band it is an absolute fit, and
PB24's `Rrs` runs to 0.19 sr⁻¹, five times the brightest PACE match-up.

**Gate.** The committed numbers reproduce: P2 1.1632 / 3.7715 / 2.3899 and
P0c 3.1103 / 11.3769 / 6.4048, both to every digit; the published table
3.0930 / 11.6810 / 6.5451 (q90 3.08 × 10⁻⁴ pp from the committed value).
The probe table reproduces in every cell but one. Its P2c absolute RMSE is
1.1045 × 10⁻³, which prints as 1.10 against the doc's 1.11. That one-digit
miss is recorded (`probe_misses`) and was not adjusted. The probe's
`Rrs`-bin shares are of the *training* window rows, not the held-out ones;
they reproduce exactly there. The strict gate therefore reads FAIL, on that
single cell.

### 7d.3 Task 3 as built — ceilings and the θs polynomial, measured

2026-12-07 (Opus 5.5). `design/py/ceilings_o25_nadir.py` (`--check`; 89 s)
writes the following to `design/o25_nadir/`:

- `ceilings_scores.csv`, `ceilings_residuals.csv`, `ceilings_bbw.csv`;
- `poly_scores.csv`, `poly_coefficients.csv`, `poly_node_tables.csv`;
- `ceilings_report.md` and `poly_fig_delta.png`.

The objectives are P2, P2c and PACE5 (Q26 (c)). Fits are on the realisation
split's training side; scores are held out at the window suns. Nothing ships
and nothing is thresholded. The tests are in `test_o25_nadir.py`: the joint
polynomial fit equals the stacked fit to every point, a cubic is recovered
exactly, the exact constraint holds, and the script runs on the miniature
with `--check`.

**The joint polynomial fit, exactly and cheaply.** Each sun's weighted
problem is reduced to its 4 × 4 QR factor (R_k, Qᵀy_k). The Legendre
coefficients θ then minimise Σ c_k‖R_k M_k θ − Qᵀy_k‖², which is identical
to the joint fit to all 14 M training points. The node G's that the factors
give agree with the direct `lstsq` to rounding. The θs = 0 constraint uses
the null-space method. The variable is t ∈ [−1, 1] over
µ = cos θs_w ∈ [0.7129, 1].

**Ceilings under P2** (held out, median %; the node table reads 1.16 with
40 numbers):

| form | median | Δ | numbers |
|---|---|---|---|
| + ω_w³, ω_p³ | 0.87 | −0.29 | 60 |
| + ω_w ω_p | 1.09 | −0.07 | 50 |
| + both | 0.82 | −0.35 | 70 |
| G's linear in H (a spectral factor per sun) | 0.92 | −0.25 | 80 |
| free G per (sun, band) | 0.86 | −0.30 | 18,040 |
| G's per B_p bin | 1.04 | −0.12 | 240 |

P2c gives the same within 0.04 pp.

- **H is not a sky input here.** PB24's H is a function of (θs, λ) alone:
  its spread across realisations at a fixed sun and band is exactly 0. So
  "G's linear in H" is a smooth spectral factor, and the H residual cannot
  be separated from band and sun. The report says so.
- **B_p.** At fixed (ω_w, ω_p), the node table's signed residual falls
  monotonically with B_p: +1.48, +1.18, +0.42, +0.01, −0.35, −0.21% over
  the six bins. 80% of points sit in the 0.01–0.02 bin, where it is zero.
  Per-B_p tables halve the error in the two lowest bins (1.26 → 0.61 and
  2.22 → 0.54%) but move the window median only 0.12 pp.
- **PACE5** gains −0.30 pp from the cubic terms and nothing from a free
  per-band G (+0.03).

**The water model (Q9).** `conventions.bb_w` is 0.35% above the files'
bb_w. With `mode="extrapolate"` it costs +0.01 pp. With the default
`"clamp"` it costs +0.09 pp and +0.7 pp in q90, because its table stops at
750 nm and the clamped value is up to 31% high at 800 nm.

**The θs polynomial** (largest |Δ| against the node table's per-sun median,
0–70°, pp; equal sun weights):

| degree | P2 | P2c | PACE5 |
|---|---|---|---|
| 1 | 1.275 | 1.403 | 1.683 |
| 2 | 0.287 | 0.316 | 0.243 |
| 3 | 0.037 | 0.037 | 0.045 |
| 4 | 0.034 | 0.036 | 0.055 |
| 5 | 0.017 | 0.020 | 0.031 |

- The Q3 prediction (a cubic within 0.05 pp at every sun) holds **as
  predicted** for all three objectives.
- The worst sun for degrees 3–4 is 30° (+0.03 to +0.05 pp).
- Weighting θs = 0 more (2×, 4×, 8×, exact) moves the θs = 0 Δ from +0.019
  to 0 for P2. It raises the cubic's worst Δ only to 0.043 pp, and the
  window median does not move (1.165–1.169%).
- Outside the window every polynomial extrapolates poorly: the P2 cubic
  reads +0.96 pp at 80° and +1.62 pp at 87.75°.

### 7d.4 Task 4 — the design discussion

2026-12-07 (Fable 5.2). **No code, no run, no new number.** Six questions,
Q27–Q32, are in the prompt doc's Q&A/Design, each with options and a
recommendation drawn from §7d.2 and §7d.3. They are **open until JXP
answers**; task 5 builds what the answers say, not what is recommended
here.

| | question | recommendation |
|---|---|---|
| Q27 | which objective ships | P2 (1.16 / 3.77%; L23 1.45%) |
| Q28 | the degree in cos θs_w | cubic, 16 numbers (largest \|Δ\| 0.037 pp) |
| Q29 | the θs = 0 weight | the exact constraint (Δ = 0 at θs = 0; 0.043 pp at 30°) |
| Q30 | the task-6 gate | medians ≤ 1.21% (window, θs = 0), q90 ≤ 4%, no non-physical value, L23 below 2.90% pooled and per sun |
| Q31 | reopen Q4 or Q5 | no; the cubic terms (−0.29 pp, 20 numbers) go to the hand-off |
| Q32 | the water model | no default changed; `mode="extrapolate"` documented beyond 750 nm |

- **PACE5 and the degree rule.** With θs = 0 weighted 8× or exactly,
  PACE5's cubic reads 0.051 and 0.053 pp, degree 4 misses at every weight
  (0.055–0.061), and the rule would ask for degree 5. P2 and P2c stay at or
  below 0.043 pp.
- **The L23 line of the gate** is ambiguous between the pooled score and
  each sun. Only PACE5 is sensitive to it (2.44% pooled, 3.90% at 60°).
- **The ceilings have no L23 score.** Task 3 scored them on PB24's
  realisation split only, which is the main reason Q31 recommends against
  shipping the cubic terms now.
- Above 70° the polynomial is extrapolated with a `DomainWarning` (Q21);
  not asked again.

### 7d.5 Task 5 as built — "O25 (PB24_nadir)" fitted and shipped

2026-12-07 (Opus 5.5). JXP took every task 4 recommendation: P2 (Q27 (a)),
a cubic (Q28 (a)), θs = 0 exact (Q29 (d)), the gate with L23 pooled and per
sun (Q30 (a)), the four-coefficient form (Q31 (a)), no water-model default
changed (Q32 (a)). **No pinned number moved**; the package only gained names.

- **The fit.** `design/py/fit_o25_nadir.py` (`--check`; 5 s, one process)
  is task 3's fit (`ceilings_o25_nadir.sun_factors`, `fit_poly`) at those
  choices: per-sun 4 × 4 QR factors of the P2-weighted node problems on the
  4,000 training realisations (1,804,000 points per sun, all 451 bands, the
  files' bb_w), the Legendre series in t fitted jointly to the window suns,
  the θs = 0 G's held to the node fit by the null-space method. It writes
  `design/o25_nadir/pb24_nadir_{coefficients.json, probes.json, fit.md}`.
  Predictions, both met: the 16 coefficients equal task 3's (P2, 3, exact)
  row to 1.9e-13 (relative; the CSV prints 13 digits), and |G_poly(0) −
  G_node(0)| = 2.8e-17.
- **The model** (`robust/rt/o25.py`): `O25_PB24_NADIR_LEGENDRE` (4 × 4),
  `O25_PB24_NADIR_MU_RANGE` (cos θs_w at 70° and 0°),
  `O25_PB24_NADIR_THETA_S_MAX` (70°), `O25_PB24_NADIR_THETA_V_TOL` (0.5°),
  the leak guard (`O25_PB24_NADIR_N_TRAINING`, `_TRAINING_DIGEST`) and
  `_PROVENANCE`; `o25_pb24_nadir_coefficients(theta_s)` (µ =
  sqrt(1 − sin²θs/n²), the Legendre recurrence in jnp: smooth at every
  node, dµ/dθs = 0 at θs = 0); `Rrs_o25_nadir` and `rrs_o25_nadir` with the
  forward signature `(iops, phase_params, geometry, wave)`, `phase_params`
  and `wave` ignored. `rrs` goes through the shipped downwelling Fresnel
  transfer by default (`FRESNEL_TD_A0/B`, using `geometry.diffuse_fraction`
  when set), the transfer task 2's `rrs` scores use. A concrete θv > 0.5°
  or θs > 70° raises `DomainWarning`; traced values pass. The docstring
  states elastic only (Q14), the bb_w cost of each `conventions.bb_w` mode
  (Q32), and that these are our coefficients for the published form (Q13).
  Not wired into `forward` (Q12 (b) waits for task 6).
- **Tests** (`robust/tests/test_o25_pb24_nadir.py`, 25 cases): the
  constants equal the JSON exactly; the digest is the realisation split's
  training side; the 30 probes (three per node sun, 80° and 87.75°
  included) re-evaluate through the package without the data to 1e-12 in
  G, `Rrs` and `rrs` (measured 6e-16); the θs = 0 G's equal the node fit to
  1e-15; float64 `jax.grad` in a, bb_w, bb_p and θs against central
  differences at the ten node suns and three between (rtol 1e-6; θs = 0 a
  stationary point); no slope jump at the nodes; the transfer equals the
  NumPy nadir transfer; the domain warnings; the script end to end on the
  miniature with `--check`.

### 7d.6 Task 6 as built — the acceptance gate: **passed**

2026-12-07 (Opus 5.5). `design/py/accept_o25_nadir.py` (`--check`; 25 s,
one process) scores the shipped model **through the package**
(`Rrs_o25_nadir` / `rrs_o25_nadir`, float64; the script refuses to run in
float32) with `run_o25_nadir.py`'s own scoring, breakdown and L23
functions, imported, so task 2's committed files did not change. Beside it:
the P2 node table, refit here (it reproduces task 2's committed window and
per-sun scores exactly), O25 as published and ZTT (PB24_nadir). It writes
`design/o25_nadir/acceptance_{metrics.json, metrics.md, breakdowns.csv,
per_band.csv, fig_per_sun.png}`.

**The gate (Q30 (a)), held out, realisation split, nadir, suns 0–70°, all
451 bands, `Rrs`: PASS on every clause.**

| clause | O25 (PB24_nadir) | bar |
|---|---|---|
| window median | 1.165% (node table 1.163) | ≤ 1.21%, ≤ node + 0.05 pp |
| θs = 0 median | 1.163% (node table 1.163) | ≤ 1.21%, ≤ node + 0.05 pp |
| q90 | 3.78% | ≤ 4% |
| non-physical values | 0 at every sun | none |
| L23 rRMS, pooled; 0° / 30° / 60° | 1.44; 0.86 / 1.12 / 2.06% | < 2.90% each |

Reported, not gated:
- `rrs` 1.71 / 4.01% (node table 1.68 / 4.01). The package transfer equals
  task 2's NumPy transfer exactly.
- 80° and 87.75°: 3.80 and 4.89%, against the node table's 2.88 and 3.21%
  (the extrapolation measured in task 3).
- B_p-band split, each form refit on its own training side: 0.97% (node
  table 0.96%).
- Every `Rrs` breakdown is within 0.061 pp of the node table's. The
  largest gaps are η_bb > 0.9 (+0.061) and 500–550 nm (+0.060).
- PACE noise units: median 0.113 σ, 80.8% within 1 σ.

Every prediction written before the run held. Q12 (b), whether `forward`
can select it, is put to JXP as **Q33** with the numbers; nothing in
`forward` changed. Tests: three more in `test_o25_pb24_nadir.py` (the
script end to end on the miniature with `--check`; the float64 guard; the
committed gate).

**6b — the opt-in mode (Q33 (c)), 2026-12-08 (Opus 5.5).** JXP chose (c):
`forward` can select the model now, the default stays ZTT, and the emulator
retrain against it is the next milestone's first item.

- `robust.rt.hybrid.MODES` is now `("ztt", "emulator", "hybrid",
  "o25_nadir")`. This is a deliberate edit of a frozen enumeration (§8.0),
  made together with its two pins in `test_env.py`.
- `rrs_forward(..., mode="o25_nadir")` is exactly `o25.rrs_o25_nadir`.
- `forward(..., mode="o25_nadir")` is exactly `o25.Rrs_o25_nadir`, the
  model's own `Rrs`, bit for bit. It is **not** `rrs_to_Rrs` of the
  `rrs`: O25 is defined above the surface, so a round trip through the
  nadir constants would add a transfer error that is not the model's. For
  this mode alone, the two entry points are related by the shipped
  downwelling Fresnel transfer. The return convention of §8.0 (`forward`
  gives `Rrs`, `rrs_forward` gives `rrs`) holds.
- The emulator, `check_domain` and `on_out_of_domain` are ignored, as for
  `"ztt"`; an invalid `on_out_of_domain` still raises.
- `inelastic` must be `None`: the model is elastic only (Q14), and this
  raises `ValueError`.
- Every existing mode, default and pinned number is unchanged.
- Tests (in `test_o25_pb24_nadir.py`): both entry points equal the model
  bit for bit; the mode loads no emulator and rejects `inelastic`; it is
  differentiable through `forward`.
- `docs/model/forward.md` and `overview.md` list the mode.

### 7d.7 Task 7 — M9 closed

2026-12-08 (Fable 5.2). No package code changed and no number was
recomputed.

**Written.** `reports/report_rt_elastic_model.md` is now version 1.3. Its new
§11 "Update (M9)" covers the model, the objective study, the ceilings, the
gate, the opt-in mode, the limits and the hand-off. The document map is now
§12. Three figures are reused as byte-for-byte copies of committed ones:

| `reports/` | `design/o25_nadir/` |
|---|---|
| `fig_o25_nadir_objectives.png` | `baseline_fig_objectives.png` |
| `fig_o25_nadir_rrs_bins.png` | `baseline_fig_rrs_bins.png` |
| `fig_o25_nadir_per_sun.png` | `acceptance_fig_per_sun.png` |

`reports/make_report_figures.py` gained `O25_NADIR_FIGURES` and
`copy_o25_nadir_figures`, and `DOCS_FIGURES` in
`docs/figures/make_docs_figures.py` now lists fourteen figures. The docs
build fails if a listed figure is missing, so the three new PNGs must be
committed with the report.

**The review** (the diff since `dac7fd3`, and the uncommitted step 6b). No
error was found in a fit or in a gated number: the training and held-out
sides are separate everywhere, the window is θs ≤ 70°, and the joint
polynomial fit and its θs = 0 constraint are right. Findings, ranked; none
was fixed in code:

1. **Licence, for JXP.** `run_o25_nadir.py:480` writes the θv = 0 column of
   the published LUT (10 suns × 4 G's, 40 numbers, read from the GPL-3.0
   checkout) into the committed `baseline_node_tables.json`
   (`published_theta_v_0`), and prints its θs = 0 row in
   `baseline_metrics.md`. That is against "nothing from the O25 checkout is
   committed" (Q13; M8 Q17 (a)). The provenance string beside it holds a
   local absolute path. Because of it, the script's `--check` is
   byte-identical only with the checkout present.
2. **The extrapolation numbers in `o25.py` are another fit's.**
   `o25.py:999` and the warning text at `:1100` quote +0.96 / +1.62 pp at
   80° / 87.75°. Those are the equal-weight cubic's. The shipped
   θs = 0-exact cubic reads +0.92 / +1.68 (`acceptance_metrics.md`).
3. **A stale docstring.** `Rrs_o25_nadir` (`o25.py:1124`) says "task 6
   scores this model". Task 6 has: 1.165 / 3.78%.
4. **Noise units on `rrs` rows.** `run_o25_nadir.score` (`:283`) divides
   every error by PACE's *above-water* σ. The `rrs` rows of the noise-unit
   columns in `acceptance_metrics.md` are therefore not meaningful. The
   `Rrs` rows are. Reported, never gated.
5. **Two checks that are stated and not enforced.**
   `accept_o25_nadir.py:304` records whether the refit node table
   reproduces task 2, but it is not a gate clause, and the gate does not
   compare the run's digest with the shipped one.
6. **Thin tests.** The exact-constraint fit is tested only for satisfying
   the constraint, at degrees 1 and 2 (`test_o25_nadir.py:319`). Both
   synthetic polynomial tests use an all-true window (`:296`, `:316`). The
   "equals task 3" check (`fit_o25_nadir.py:192`) compares the same code
   with itself. `test_committed_tables_reproduce_their_probe_numbers`
   (`:232`) compares no committed number.
7. **`rrs_o25_nadir` without H.** The transfer uses the direct beam alone
   when `geometry.diffuse_fraction` is unset (`o25.py:1222`). The 1.71%
   that `hybrid.py`'s docstring quotes was measured with PB24's H. A design
   question, in the hand-off.
8. **`hybrid.py`'s module docstring** still says "all three options"
   (`:5`) and, since M8, wrongly that `mode="ztt"` is "ZTT (L23 µ∞)"
   (`:21`).
9. **Reporting details in `run_o25_nadir.py`.** A fixed sentence says every
   median cell agrees whenever any probe cell misses (`:797`). The
   committed-number gate compares the median only (`:565`). Both scripts
   exit 0 on a gate FAIL.
10. **Dead code.** `ceilings_o25_nadir.py`: `CEILINGS` (`:88`), three
    computed and unwritten entries (`:434`, `:467`, `:474`), a stale
    docstring (`:239`). `pb24.split_realisations` (`pb24.py:2418`) tests a
    leak that `setdiff1d` has already made impossible.
    `validation.error_stats` (`:1162`) returns fewer keys for an empty
    selection.

Fixed, prose only: `docs/model/forward.md` and `overview.md` still said
"three modes" in two sentences and a heading beside the four-value `MODES`.
Not fixed and older than M9: `docs/reports/index.md` describes the elastic
report as version 1.0 with 3 figures, and `docs/conf.py:248` says "eight
figures".

**The hand-off** is report §11 ("Hand-off"): the emulator retrain against
O25 (PB24_nadir) as the next milestone's first item, with the space and the
geometry to decide first (Q33 (c)); PACE noise outside 400–699 nm
(Q23 (c)); the cubic ω terms, unmeasured on L23 (Q31); and what tasks 6 and
6b left open (the transfer behind `rrs_o25_nadir`, θs > 70°, the water
model, the P2c probe digit, finding 1).


**Fixed after the review** (2026-12-08, Opus 5.5). These are findings 1, 2,
3 and 8. The rest stay open, as the hand-off says.

- **Finding 1 (licence).** `run_o25_nadir.py` no longer writes the
  published G's. `published_theta_v_0` now records only the checkout's
  commit and the azimuth spread, and the θs = 0 row is gone from
  `baseline_metrics.md`. Task 2's files were regenerated, and only those
  lines changed: no score, CSV or figure moved, and `--check` is
  identical. The values remain in the git history (commit `3530cea`); only
  JXP can decide whether that needs rewriting.
- **Findings 2 and 3.** `o25.py` now quotes the shipped cubic's
  extrapolation (+0.92 / +1.68 pp; 3.80 / 4.89%) and task 6's scores.
- **Finding 8.** `hybrid.py`'s module docstring names the fourth mode and
  the current `"ztt"` default.

### 7d.8 Step 8b as built — the inelastic terms on `mode="o25_nadir"`

2026-12-25 (Opus 5.5), from JXP's answers to IQ1–IQ6
(`rt_fit_o25_nadir.md`, Q&A/Inelastic RT). Q14 is reversed for `forward`
only: the fitted model stays elastic.

**Built.**

- `hybrid.py`:
  - `_check_o25_elastic` is gone. The `a_ph` / `a_cdom` / emulator
    fail-fast checks moved into `_check_inelastic_inputs`, which every mode
    shares.
  - The composition law moved into `_apply_inelastic_Rrs` (in `Rrs`, no
    transfer). `_apply_inelastic` calls it between its two conversions,
    with the same arithmetic in the same order. Its `None` and all-off
    branches still return the same object.
  - `_o25_nadir_Rrs` composes onto `Rrs_o25_nadir`.
    `forward(mode="o25_nadir")` returns it, and `rrs_forward` puts it
    through O25's own transfer.
  - With `inelastic=None` or every process off, both functions take the
    step 6b code path unchanged.
  - `corrections=None` loads the trained δ_R/δ_F heads (IQ2).
- `INELASTIC_THETA_S_MAX = 60` and `_warn_inelastic_sky`: a concrete
  θs > 60° with a process on raises `DomainWarning`; traced angles stay
  silent (IQ3 (a)).
- `o25.o25_nadir_Rrs_to_rrs` is the single definition of O25's `Rrs` →
  `rrs` transfer. `rrs_o25_nadir` calls it too.
- The limits below 400 nm and beyond 750 nm are documented on the mode
  (IQ4); there is no warning for them.

**Tests.**

- `test_o25_nadir_inelastic.py` has 18 tests on the committed L23
  inelastic fixture:
  - the hand composition to 1e-12, with the heads, analytic only, Raman
    only, and with CDOM;
  - the default corrections are the heads;
  - `None` and all-off are bit-identical for both functions;
  - `rrs_forward` is O25's transfer of `forward`;
  - float64 finite-difference gradients in `a`, `bb_w`, `bb_p`, `a_ph`,
    `phi_C` (exactly linear) and θs (at 12° and 45°, off the sky anchors);
  - the 60° warning, including silence under `jit`;
  - the input guards.
- In `test_o25_pb24_nadir.py`, step 6b's "elastic only" `ValueError` test
  was replaced, renamed `test_forward_mode_o25_nadir_needs_no_emulator`.
  It now checks that a Raman-only call ignores the emulator.

**The L23 number.** `design/py/o25_nadir_inelastic_l23.py` (`--check`)
writes `design/o25_nadir/inelastic_l23.{md,csv}`. It scores through the
package `forward` on L23 scene_test, which has 1,992 samples. Every row
matches task 8's prediction to the printed digit:

| model | truth | median % | rRMS % | 400–750 nm median / rRMS % |
|---|---|---|---|---|
| O25 + Raman + fl | X4 | 0.67 | 2.62 | 0.58 / 1.33 |
| O25 + Raman | X2 | 0.69 | 2.63 | 0.60 / 1.36 |
| O25 elastic | X1 | 0.62 | 1.44 | 0.59 / 1.36 |
| ZTT + Raman + fl | X4 | 2.57 | 4.69 | 2.43 / 4.30 |
| oracle (true terms) | X4 | 0.60 | 1.42 | 0.56 / 1.33 |

The rRMS excess over the oracle is all at 350–400 nm (3.36 / 6.56%), where
the Raman excitation is clamped.

**Gate.** See the 2026-12-25 step 8b log in `rt_fit_o25_nadir.md` for what
ran and what could not run on this machine.

### 7d.9 Task 9: ready for a PR (2026-12-25, Fable 5.2)

No model code or number changed. The work was the checks and the docs site.

**The checks, as found.** CI on `fit-pb24` had been red on two jobs for the
whole branch. Both were reproduced on `profx` in fresh environments built
from the workflow's own install lines.

| job | cause | fix |
|---|---|---|
| sphinx (`-W`) | 54 warnings from M7–M9 docstrings: prose with a colon on the first line of a `#:` comment (napoleon reads "type: description"), `\|error\|` read as a substitution, and roles pointing at modules that are not on the API page | the docstrings reworded at source; two families added to `nitpick_ignore_regex` in `docs/conf.py` (choice sets `{"a", "b"}`; shape strings that start with an ellipsis) |
| pytest, 88 tests | `ocpy.hydrolight.pb24` is only on ocpy's `pb24` branch, and CI installs ocpy's main | the workflow installs `ocpy@pb24`, until that branch is merged |
| pytest, 4 tests | CI installs the newest jax; 0.12.2 moves float32 results past the committed references' tolerances (6e-7 to 2e-5 relative), and 0.11.1 does not | the workflow installs `jax<0.12` |

The four jax-sensitive tests are `test_kernel_jit_and_vmap`,
`test_inelastic_default_regression_close_everywhere`,
`test_nadir_matches_the_pre_task4_reference` and
`test_tt2017_variant_is_bit_for_bit_the_pre_m7_model`. No tolerance or
reference was changed.

**The docs.** A new chapter, `docs/model/o25_nadir.md`, describes
"O25 (PB24_nadir)": the form, the fit, a worked example on the L23 fixture,
the PB24 and L23 scores, the inelastic composition of step 8b, the domain
warnings and the limits. Pages updated to point at it and to stop describing
three modes: `model/forward.md`, `model/overview.md`, `model/baselines.md`,
`using/limitations.md`, `using/validation.md`, `index.md`, `references.md`,
`reports/index.md` (the elastic report is version 1.3 with twelve sections
and ten figures) and `api.rst` (the PB24 and O25 blurbs).

**Left open.**

- `docs/reports/report_rt_*.md` are generated on every build and listed in
  `.gitignore`, but both are tracked, so a docs build dirties the tree.
- `docs/using/limitations.md` quotes the elastic report's §5 "verbatim" with
  line numbers 201–224. §5 is now at lines 242–268 and has gained one M7
  parenthetical that the quote lacks.
- Outside the pages listed above, the docs site still describes the model
  as it was at M4–M5. M7's and M8's changes to `mode="ztt"` (the L23 refit,
  then "ZTT (PB24_nadir)" as its default) are in the report's §9–§10 and
  were not carried through the chapters. This pass covered the O25 model
  only.
- `robust.rt.asymptotic`, `robust.rt.phase`, `robust.rt.data.pb24_cache`,
  `robust.rt.data.pb24_eigen` and `robust.pace.noise` are not on the API page.

## 8. Cross-cutting conventions (as implemented)

### 8.0 The frozen `forward` API (M5 task 15)

`robust.rt.forward` is the shared engine for training-data generation and for the
separately designed inversion. Both need it to stop moving, so as of M5 task 15 its call
surface is **frozen and pinned by tests** (`robust/tests/test_env.py`, "M5 task 15"):

```python
forward(iops, phase_params, geometry, wave=None, mode="hybrid", *,
        emulator=None, check_domain=True, on_out_of_domain="warn") -> Rrs
```

Frozen means these four things are asserted, and a change to any of them fails the suite:

1. **The signature** — parameter names, order, kind (positional-or-keyword vs
   keyword-only), and defaults.
2. **The pytree field order** of `IOPs`, `PhaseParams`, `Geometry`. Order is part of the
   API, not an implementation detail: these are registered pytrees, so `tree_flatten`'s
   leaf order is observable and anything that zips leaves would silently misalign.
3. **That every optional container field defaults to `None`** — which is what makes
   appending one safe.
4. **The enumerations the signature refers to**, `MODES` and `OUT_OF_DOMAIN_POLICIES`.

**Permitted — but still a deliberate act.** The signature test asserts *exact* equality,
so even a permitted change fails it until `FROZEN_FORWARD` is edited in the same commit.
That is the point: the freeze does not decide what may change, it decides that nothing
changes by accident.

- Appending a **keyword-only** argument whose default preserves existing behaviour.
- Appending a field to `IOPs` / `PhaseParams` / `Geometry` that **defaults to `None`** and
  changes nothing when left unset. M1 designed for this (§3.2) and M5 task 14 did it —
  400 tests passed untouched and no call site changed (§7.17).
- Adding new *functions* alongside `forward`, or new optional parameters to them.
- Changing anything private (leading underscore), or any docstring.

**Forbidden**

- Renaming, reordering, or removing a parameter or a container field.
- Changing a parameter from positional-or-keyword to keyword-only, or the reverse.
- Changing what an existing default *does* — including indirectly. `emulator=None`
  resolves through `emulator.load_default()`, and `on_out_of_domain` consults the
  emulator's own `Envelope` (§7.13); repointing either changes `forward`'s numbers without
  touching its signature, which is why Q13's promotion rule is itself a test (§7.15).
- Changing the **return convention**: `forward` returns above-water `Rrs`, and the
  subsurface counterpart is the separately named `hybrid.rrs_forward`. Scoring happens in
  `rrs` (design §6), so the two must never be confused.

**Edits made under the freeze.** M9 (Q33 (c), §7d.6) appended `"o25_nadir"`
to `MODES`, an opt-in analytic mode. No existing mode, default or number
changed, and the pins in `test_env.py` were edited in the same change.
Step 8b of M9 (§7d.8) let `mode="o25_nadir"` accept `inelastic`, which had
raised `ValueError` since step 6b. The signature, `MODES` and every
existing output are unchanged; `hybrid.INELASTIC_THETA_S_MAX` was added.

**What an audit of the freeze found, and what closed it.** A signature pin is worth less
than it looks, because the ways a downstream caller actually gets hurt mostly leave the
signature alone. Four gaps were found and closed:

1. **The numbers were unpinned.** `emulator=None` resolves through `load_default()`, and
   Q13's promotion rule explicitly *permits* that file to change (§7.15) — so training data
   generated today need not match a regeneration tomorrow, with every test green. Now the
   shipped weights are pinned **by SHA-256 digest** and `forward`'s output **by value** on
   the committed fixture. Changing the default model stays allowed; it becomes a deliberate
   edit with a diff.
2. **The `Rrs` convention could have slipped off-nadir.** Every hybrid test runs on L23,
   which is nadir-only, so wiring §7.10's geometry-aware transfer into `forward` *for
   off-nadir geometries only* would have passed the entire suite while changing every
   number a multi-angular caller sees. Now pinned at an off-nadir geometry.
3. **`rrs_forward` was not frozen**, though scoring and training both happen in `rrs`
   (design §6) — arguably making it the more load-bearing surface of the two. Now frozen
   against the same tuple.
4. **The `Emulator` pytree contract was untested.** `config` and `envelope` are static and
   the arrays are leaves, and the inversion is told to rely on that — but every test in the
   suite *closed over* an emulator rather than passing it through `jit`/`grad`, and
   closures are not flattened. Dropping the `static` metadata would have stayed green until
   an inversion tried to differentiate w.r.t. the weights. Now exercised as an argument
   across both transforms.

**What the freeze still does not cover, deliberately.** Dtype beyond the pinned float32
default, batch-rank conventions past two axes, and the `features()` trailing-axis rule
(`B_p` reads as a spectrum iff its last axis is `n_wave`, so a batch of exactly 81 samples
on the 81-band grid is ambiguous — documented in `emulator.py`, untested). These are noted
rather than fixed; the first two are cheap to add when a caller needs them, the third wants
an API change rather than a test.

### 8.1 Other cross-cutting conventions

*Filled in as they land. Intended (from the design + coding plan):*

- **Conventions asserted once** at the package boundary: `A_RRS = 0.52`,
  `B_RRS = 1.7` (Lee 2002, matching BING); the canonical L23 wavelength grid
  (350–750 nm, 81 bands); the pure-water `bb_w(λ)` model.
- **Testing** — BING layout: `robust/tests/test_*.py`, one module per `rt`
  module, with `conftest.py` fixtures and a `files/` fixtures dir; CPU-
  deterministic (fixed seeds, float64 where the finite-difference check needs
  it). Recurring first-class gates: **gradient correctness** and **golden
  values** (pinned against the raw L23 netCDF and the ZTT paper).
- **Differentiability** — everything on the `forward` path is pure JAX, `jit`/
  `vmap`-friendly, and gradient-checked.
- **Lint/format** — `ruff`, configured in `ruff.toml` at the repo root:
  `select = E/F/I/W/UP/B`, line length 88, `target-version = py312`, and
  `quote-style = "double"` for the formatter. Matching the sibling PAB project,
  so the two repos lint the same way (JXP's answer to Q2). Both `ruff check` and
  `ruff format --check` are CI-gated, scoped to `robust/` — the pre-existing
  scripts under `reports/py/` and `context/RT/` predate the config and report 48
  findings, mostly `E702` (`import glob, os`) and `E501`; cleaning them is a
  separate decision. Two rules are ignored **because of `jaxtyping`**: `F722`
  (pyflakes parses a shape string like `" 81"` as a forward reference and reports
  a syntax error) and `UP037` (pyupgrade offers to strip quotes that are the
  shape specification). Docstrings are NumPy-style with `Parameters`/`Returns`,
  plus light `jaxtyping` annotations on public signatures.
- **Units** — m⁻¹ (`a`, `b`, `bb`), sr⁻¹ (`Rrs`, `rrs`), nm (λ), degrees
  (geometry angles), m s⁻¹ (wind); `B_p = bb_p / b_p` dimensionless.
- **Notebooks** — one explainer per milestone in `notebooks/RT/`
  (`rt_elastic_coding_<M>.ipynb`), committed **with outputs** (executed via
  `jupyter nbconvert --execute`) so it reads without a kernel, and written so any
  data-dependent section degrades to a message when `$OS_COLOR` is absent. Same
  split as the prose docs: the notebook *explains and demonstrates*, the
  implementation record *states current fact*, the prompt Logs carry the dated
  narrative.

---

## 9. Module index (current)

```
robust/
  __init__.py          ✅ package root (pre-existing)
  rt/
    __init__.py        ✅ submodule imports + forward() re-export
    conventions.py     ✅ M1  A/B, Rrs<->rrs, grid, bb_w, validators;
                             M8: FresnelTransfer; M9: the nadir transfer (§7d.1)
    types.py           ✅ M1  IOPs / PhaseParams / Geometry pytrees
    data/
      __init__.py      ✅ re-exports l23
      l23.py           ✅ M1  L23 elastic batches + seeded splits;
                             M7: depth-profile product, FF fields (§7b.5-6)
      pb24.py          ✅ M5  PB24 batches; M8: on the caches, above-water
                             geometry, Fresnel check, saved splits (§7c.3);
                             M9: NadirBatch, load_nadir, split_realisations (§7d.1)
      pb24_cache.py    ✅ M8  PB24 memmap caches: build/open/verify (§7c.2)
      pb24_eigen.py    ✅ M8  the eigen µ∞ product: save/load (§7c.6)
    ztt.py             ✅ M2  ZTT; M7: variant="l23" (default) / "tt2017",
                             µ∞/µd refits, closure µ∞, clamps (§7b.7-9);
                             M8: variant="pb24", the H table (§7c.8), the
                             angular refit + floor, angular_model= (§7c.9)
    phase.py           ✅ M7  Fournier–Forand (Mobley 2002), L23 FF mixture
    asymptotic.py      ✅ M7  µ∞ from the asymptotic RTE eigenproblem (fitting-only); M8 KernelGrid (§7c.6)
    emulator.py        ✅ M3  relative-δ Flax MLP + Optax training, save/load;
                             M7: backbone_variant (§7b.8)
    hybrid.py          ✅ M3  forward()/rrs_forward(), MODES, DomainWarning,
                             on_out_of_domain policy (M4); M9: mode
                             "o25_nadir" (opt-in, §7d.6), with inelastic
                             composed in Rrs (step 8b, §7d.8)
    validation.py      ✅ M4  rrms(); per-λ/zenith/B_p, throughput, grads;
                             M9: error_stats, nadir_summary, l23_zenith_scores (§7d.1)
    baselines.py       ✅ M2  standard Gordon (PR05: see §6.4); O25 moved out in M9
    o25.py             ✅ M4  O25 (moved from baselines in M9, §7d.1): the L23
                             refit, O25Table, fit_o25_table(rrs_max=),
                             o25_published_table (§7c.5); M9 task 5:
                             "O25 (PB24_nadir)", Rrs_o25_nadir /
                             rrs_o25_nadir, O25_PB24_NADIR_* (§7d.5);
                             o25_nadir_Rrs_to_rrs (step 8b, §7d.8)
    files/
      emulator_l23.npz ✅ M3  trained MLP(16,16) weights (6.5 kB, committed)
      diffuse_fraction_pb24.npz ✅ M8 PB24's H(θs′, λ), 10 × 451 (17 kB; §7c.8)
  tests/
    __init__.py        ✅
    conftest.py        ✅ needs_l23 marker, jax_x64 fixture
    files/             ✅ empty (.gitkeep); M1 caches an L23 batch here
    test_env.py        ✅ 12 tests — the M0 gate
    test_conventions.py ✅ 27 tests — M1 task 1
    test_types.py      ✅ 32 tests — M1 task 2
    test_l23.py        ✅ 46 tests — M1 task 3 (+ cached-fixture layer)
    test_baselines.py  ✅ 19 tests — M2 task 1
    test_ztt.py        ✅ 28 tests + 1 xfail — M2 task 3
    test_emulator.py   ✅ 29 tests — M3 task 1
    test_hybrid.py     ✅ 22 tests — M3 task 2 (the strengthened gate)
    files/l23_small.npz ✅ 213 kB, 50 scenes x 3 zeniths (raw fields)
    files/l23_profile_fixture.npz ✅ M7 556 kB, 16 scenes x 8 depths x 3 zeniths
    test_l23_profiles.py ✅ M7 14 tests — task 1
    test_phase.py      ✅ M7 28 tests — task 2
    test_asymptotic.py ✅ M7 16 tests — task 3
    test_ztt_l23.py    ✅ M7 34 tests — tasks 3-6 (incl. the acceptance gate)
    test_ztt_pb24.py   ✅ M8 25 tests — task 8a (the PB24 fit, the H table)
    test_ztt_pb24_angular.py ✅ M8 18 tests — task 8b (Ψ_KLu/f_L refit, the floor, D-space gates)
    test_ztt_pb24_nadir.py   ✅ M8 15 tests — task 9b–9c (the default variant: probes, gate and decision record, DomainWarnings)
    test_pb24_cache.py ✅ M8 24 tests — task 2
    test_pb24.py       ✅ M5; M8 60 tests — task 3 (above-water geometry)
    files/pb24_cache_small.zip ✅ M8 2.2 MB zip, 3 realisations, 4-D at every 10th band
    files/ztt_nadir_reference.npz ✅ M8 pre-task-4 nadir outputs (θv = 0 bit-identity gate)
    test_o25_published.py ✅ M8 15 tests — task 5 (published LUT reader, rrs_max)
    test_o25.py        ✅ M9 the O25 half of test_baselines.py, moved (§7d.1)
    test_pb24_nadir.py ✅ M9 the nadir batch, scoring and transfer (§7d.1)
    test_o25_nadir.py  ✅ M9 the objectives, run_o25_nadir.py end to end (§7d.2)
    test_o25_pb24_nadir.py ✅ M9 28 tests — "O25 (PB24_nadir)": constants, probes, gradients (§7d.5); the gate (§7d.6)
    test_o25_nadir_inelastic.py ✅ M9 step 8b: o25_nadir with inelastic, on the L23 fixture (§7d.8)

design/py/
  train_emulator.py          ✅ M3 real training run (~60 s; --dry-run, --out)
  run_validation.py          ✅ M4 the §6 protocol; writes design/validation/
  build_l23_profile_product.py ✅ M7 caches the profile product; coverage figure
  fit_ztt_l23.py             ✅ M7 µ∞ (eigen), µd, closure fits; --check
  fit_ztt_pb24.py            ✅ M8 task 8a H table, µd, µ∞ fitted to PB24 → ztt_pb24/fit_*; --check
  fit_ztt_pb24_angular.py    ✅ M8 task 8b D1, D2, the Ψ_KLu/f_L refit in D-space → ztt_pb24/angular_*; --check
  fit_ztt_pb24_nadir.py      ✅ M8 task 9b–9c "ZTT (PB24_nadir)" scored (ladder, gate, domain, Rrs, L23) + the measured-K_Lu fit as a record → ztt_pb24/nadir_*; --check
  run_ztt_l23.py             ✅ M7 the ladder + acceptance gate
  explore_mu_inf_eigen.py    ✅ M7 exploratory (Q13 evidence), not pipeline
  build_pb24_cache.py        ✅ M8 builds/verifies the PB24 cache; --check, --rebuild-check
  run_pb24_baseline.py       ✅ M8 task 6 baseline on PB24 → ztt_pb24/baseline_*; --check
  make_pb24_splits.py        ✅ M8 the saved PB24 splits (splits.json/.md); --check
  check_pb24_geometry.py     ✅ M8 Fresnel check (all 5000) + interpolation error
  fit_surface_fresnel.py     ✅ M8 FresnelTransfer fit + held-out table (surface_fresnel.md/.csv); --check
  gen_ztt_nadir_reference.py ✅ M8 writes ztt_nadir_reference.npz (run on the pre-change tree)
  reproduce_o25.py           ✅ M8 O25 paper-recipe refit vs published LUT + published score; --check
  run_o25_nadir.py           ✅ M9 task 2 O25 node tables at nadir under eight objectives → o25_nadir/baseline_*; --check
  ceilings_o25_nadir.py      ✅ M9 task 3 ceilings, bb_w cost, the θs polynomial → o25_nadir/ceilings_*, poly_*; --check
  fit_o25_nadir.py           ✅ M9 task 5 fit "O25 (PB24_nadir)" → o25_nadir/pb24_nadir_*; --check
  accept_o25_nadir.py        ✅ M9 task 6 the acceptance gate (passed) → o25_nadir/acceptance_*; --check
  o25_nadir_inelastic_l23.py ✅ M9 step 8b o25_nadir + inelastic on L23 → o25_nadir/inelastic_l23.*; --check
design/ztt_l23/              ✅ M7 coefficients, metrics, probes, ladder, figures
design/validation/
  metrics.md                 ✅ M4 every model x split, per zenith, per B_p bin
  metrics.csv                ✅ M4 the same table, machine-readable
  rrms_per_wavelength.csv    ✅ M4 the per-λ ladder for every model
  rrms_per_wavelength.png    ✅ M4 that ladder as a figure
  unseen_zenith.png          ✅ M4 the unseen-60° comparison, with the seed spread

notebooks/RT/
  rt_elastic_coding_1.ipynb  ✅ M0 explainer (executed, 2 figures)
  rt_elastic_coding_2.ipynb  ✅ M1 explainer (executed, 3 figures)
  rt_elastic_coding_3.ipynb  ✅ M2 explainer (executed, 3 figures)
  rt_elastic_coding_4.ipynb  ✅ M3 explainer (executed, 6 figures)
  rt_elastic_coding_5.ipynb  ✅ M4 explainer (executed, 3 figures)
  rt_fit_ztt_l23.ipynb       ✅ M7 explainer (executed, 17 cells, 3 figures)

.github/workflows/
  ci.yml                     ✅ pytest (py3.12, py3.14) + ruff check/format
ruff.toml                    ✅ lint + format configuration
```

---

## 10. Continuous integration

`.github/workflows/ci.yml` — runs on **every branch** and on pull requests (all
milestone work happens on feature branches, so a main-only trigger would give no
signal while a milestone is being built), with a concurrency group so superseded
runs on the same ref cancel.

**Job `test`** — matrix `python-version: [3.12, 3.14]`, `fail-fast: false`. 3.12
is the floor declared in `setup.py` (and `jax` 0.11 requires ≥ 3.12); 3.14 is what
`ocean14` runs. Steps: install a **lean** dependency set
(`jax flax optax jaxtyping numpy scipy xarray pytest`), then `ocpy` with
`--no-deps`, then `pip install -e . --no-deps`, then `pytest -q -ra`.

Two deliberate departures from `pip install -r requirements.txt`:

- **The lean set.** `requirements.txt` is the developer's full environment. Via
  `ocpy` it pulls `cartopy`, `geopandas`, `healpy`, `netcdf4`, plus
  `bing`/`emcee`/`bokeh`/`seaborn` — none of which the test suite imports.
  Installing only what the tests use keeps CI fast and makes a red build mean
  "our code broke" rather than "a geospatial wheel failed to build".
- **`ocpy --no-deps`.** `robust` touches exactly one ocpy module,
  `ocpy.hydrolight.loisel23`, which needs only `numpy` + `xarray`. So the real
  integration is exercised without the heavy extras. If a later test reaches a
  part of ocpy that needs more, that is the moment to add the dependency.

`bing` is **not** installed in CI: nothing in the suite imports it yet. M1 may add
a test cross-checking `A_RRS`/`B_RRS` against `bing.rt` — when it does, either add
`bing` here or guard the test with `pytest.importorskip`.

**Job `lint`** — `ruff check robust/` **and** `ruff format --check robust/`, with
`ruff==0.16.0` pinned. Q2 is now resolved (JXP: yes to both), so `ruff.toml` pins
the rule selection and "clean" is a property of the repo rather than of whichever
ruff got installed; the version pin stays for determinism, since a new ruff can
still add rules inside the selected categories. Scoped to `robust/` because the
pre-existing scripts under `reports/py/` and `context/RT/` predate the config.

**Why the suite is green in CI without the reference data.** `$OS_COLOR` is unset
on the runner, so `ocpy` warns and falls back to `./`, `l23_available()` returns
`False`, and the `needs_l23` tests skip. Verified locally with `OS_COLOR` unset:
**12 passed, 1 warning**. `-ra` prints the skip reasons, so a skip that should
have been a pass shows up in the log instead of passing silently.

**One bug fixed to get here.** `setup.py` set `provides = ['retrieve-or-bust']`;
`provides` is legacy distutils metadata that must be a *module* name, so the
hyphen made `pip install -e .` fail with `ValueError: illegal provides
specification`. That is why nothing was ever pip-installed in `ocean14` and why
`pytest` only worked from the repo root. The key is removed (it is superseded by
`Provides-Dist` and does nothing useful); `pip install -e . --no-deps` now
succeeds. `bing`/`ocpy` carry the same line harmlessly because their names have no
hyphen.

**M3's packaging change.** `setup.py` gained `package_data` for
`robust/rt/files/*.npz` and `robust/tests/files/*.npz` — without it an installed
copy imports fine and then fails at the first `forward(mode='hybrid')`, because
the trained weights (`robust/rt/files/emulator_l23.npz`, 6.5 kB, committed)
would not ship. Committing the weights is also what lets CI exercise a *trained*
hybrid rather than a zero-initialised one; the M3 gate itself trains a
deterministic 400-step toy fit on the committed fixture, so it runs in CI too.

**Suite size at M3.** `pytest -q` → **227 passed** with `$OS_COLOR`; **206
passed, 21 skipped** without it, which is what CI sees. The suite was 171 at
M2's close.

**Badge** in `README.md`. It will read "no status" until `ci.yml` reaches the
default branch — the workflow file has to exist on `main` for the badge's default
view to resolve.

*Living document; updated at the close of each milestone.*
