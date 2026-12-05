# Alternating-code full-profile inversion

This document describes how Sanya alternating-code (AC) data are turned into
altitude profiles of electron density, ion and electron temperature,
line-of-sight velocity and topside H⁺ fraction. It covers what the model
assumes, how to run it, what it writes, and what is not yet validated.
Command-line details for every waveform are in the
[Sanya analysis guide](sanya/README.md).

The full-profile fit does not fit each range gate separately. It fits smooth
profiles directly to the measured complex lag products, and the forward model
carries every source range through the coded range–lag response, so range
smearing is part of the model rather than a correction applied afterwards.
The independent gated fits are an earlier stage. They supply starting values
and the density calibration, and are not results of this inversion.

## Experiment

| Quantity | Value |
|---|---|
| Carrier | 430.2 MHz |
| Code | 64 strong alternating codes (the `m32-reference.bc` table), 32 bauds of 20 µs, 640 µs pulse |
| Interpulse period | 21.33 ms |
| Sampling | 100 kHz complex, two samples per baud; 1334 samples from 667 µs after transmission |
| Native range cell | one baud, 2.998 km of slant range |
| Lags | 62 lags, 10–620 µs at 10 µs spacing; odd lags are half-baud lags |

Raw frames are accepted only if waveform 3, code family 51, 100 kHz, 1334
samples and a 640 µs pulse all match (`campaign.rs`). Only complete 64-code
cycles are decoded.

## Processing chain

```
raw frames ─ index ─ decode ─ gated fits ─┬─ joint fit   (one profile per beam visit or window)
                        │                 └─ shared fit  (one H⁺ transition per 30 min window, all beams)
L2 densities ───────────┘
IRI reference tables (references/<window>.h5) ── joint and shared fits
```

| Stage | Executable | Writes |
|---|---|---|
| Index | `syisr_ac index RAW_DIR PHASE_TABLE L2_FILE ROOT` | `ROOT/campaign.h5`: dwells and jobs |
| Decode | `syisr_ac decode ROOT RANKS` | `ROOT/decoded/<dwell>.h5`: screened, background-subtracted complex lag products per code cycle |
| Gated fits | `syisr_ac fit …` | `ROOT/fits/<job>.h5`: independent per-gate fits and the empirical density gain |
| Joint fit | `syisr_joint ROOT JOBS DRAWS OUT` | `OUT/joint-nominal/<job>.h5` (nominal fit), then `OUT/joint-fits/<job>.h5` (with bootstrap) |
| Shared fit | `syisr_shared ROOT WINDOW OUT PREVIOUS MAX_ITER` | `OUT/shared-windows/<window>.h5` and `OUT/joint-fits/<job>.h5` |

The `sanya` recipes (`sanya/config/ac-*.json`) run the same executables with
fixed scientific settings. Prefer them: see [Recipe and environment](#recipe-and-environment).

## Decoding (`decode.rs`, `screen.rs`)

1. **Screening.** Voltages are searched for strong coded or Doppler-shifted
   echoes (the full Doppler band every fourth pulse), single-pulse power bursts
   and ADC clipping. Masks cover the bracketing pulses, the whole 640 µs
   waveform and receiver margins. Decoded amplitudes are never clipped or
   rejected as outliers.
2. **Receiver background.** Lag products of the quiet samples 1200–1250
   (about 12 ms after transmission) estimate the receiver noise ACF. It is
   subtracted from every product before decoding.
3. **Stationary coherent echoes.** At each sample, the per-code means of the
   two halves of the dwell are cross-correlated. Where three adjacent samples
   exceed eight standard deviations, the code-mean voltage is subtracted (with
   a finite-sample correction) within ten samples of the detection.
4. **Decoding.** Each gate and lag is a weighted sum of voltage products
   chosen so that, for a homogeneous target, the alternating-code cross terms
   cancel. Odd lags combine the two half-baud branches. A product is invalid
   if any voltage it uses is masked.

Gates are native one-baud cells below 400 km. Above 400 km, consecutive native
cells are grouped into non-overlapping windows whose altitude width grows to
150 km at 2000 km (`grid.rs`). This averaging width is a chosen prescription,
not a measured scale height. The decoded product stores the gate edges, so
the gate geometry travels with the data.

## Forward model (`ac_range.rs`, `fullprofile.rs`, `coupled.rs`)

For gate *g* and lag *ℓ* the model is

  m(g, ℓ) = Σ_s ∫ K(g, ℓ; s, f) S(f; θ(z_s)) n_e(z_s) M(θ) / (G R_s²) df

with:

- *s*, the native 20 µs source cells within ±40 cells of every cell in the gate.
  Each is integrated as two exact 10 µs subintervals.
- *K*, the decoded range–lag–frequency response of the 64 codes. It keeps the
  decoder weights, both half-baud branches, the receiver filter applied before
  the products are formed, and every cross-lag term. The frequency grid is
  ±50 kHz in 500 Hz steps.
- *S*, the ion-line spectrum at the plasma state θ of that source cell (`theory.rs`).
  Above 500 km the ions are O⁺ and H⁺; He⁺ is zero in the current recipes.
  Below 500 km the O⁺/NO⁺/O₂⁺ proportions come from the dated IRI reference
  table and are not fitted. A finite-beam magnetized-electron model is used
  where the beam is within 4.5° of perpendicular to **B** and the `brownian`
  settings are given.
- *M*, the density-dependent spectral mass (Debye term), *R_s*, the source
  range, and *G*, one empirical system gain for the profile.

The receiver filter is not measured separately. It is a 21-tap zero-phase
filter whose power spectrum is fitted to the first ten lags of the measured
noise ACF, after a Hann taper (`ac_range::fir`).

Physical profiles vary inside every gate integral: density, temperatures,
velocity and composition are evaluated at each source cell, not at the gate
centre. A gate is therefore never treated as a point measurement.

### Range offset and clutter

The first receive sample is taken to be 667 µs after transmission, less
`SYISR_RANGE_DELAY_US` (`raw_delay_us` in the recipe). The example recipes use
0. The June 2025 production fits use 171 µs. With that delay, catalogued
satellite echoes on 1 June 2025 have a median range residual of −0.01 km
(standard error 0.5 km). Check the delay with satellite echoes for each
campaign rather than copying it. Gates whose native
cells reach the decoder's flagged ground-clutter samples, plus a two-sample
margin, are excluded from the likelihood.

## Profile model (`spline.rs`, `h_transition.rs`)

Four fields are clamped cubic B-splines with the same knots: log *n*_e,
log *T*_i, log *T*_e and line-of-sight velocity *v*. The basis functions
are nonnegative and sum to one.

Breakpoints start at 100 km with 15 km spacing up to 400 km. Above 400 km
the spacing grows linearly towards 150 km at 2000 km and stops at the fit
ceiling. The last interval may be shorter.

| Ceiling | Spline controls per field | Spacing at the ceiling |
|---|---|---|
| 1000 km | 42 | ≈ 66 km (last interval 14 km) |
| 1300 km | 46 | ≈ 91 km (last interval 21 km) |
| 1500 km | 48 | ≈ 108 km (last interval 36 km) |

This is the chosen model resolution. Effective resolution has not been
measured. `SYISR_SPLINE_TOPSIDE=coarse` selects a coarser topside variant.

### H⁺ transition

The recipes set `SYISR_H_MODEL=iri_sigmoid`. H⁺ is then not a spline but a
two-parameter transition in a diffusive-height coordinate:

  f_H(z) = T(z) · σ(u),  u = H_I(h₅₀)/w · ∫_{h₅₀}^{z} dζ / H_I(ζ)

- *H*_I = k *T*_i,IRI / (15 m_u g) is a fixed reference scale height from
  the IRI table, made nondecreasing.
- *h*₅₀ is the altitude where H⁺ is half the ions, bounded to 550–2000 km.
- *w* is the local width, with d*f*_H/d*z* = 1/(4*w*) at *h*₅₀, bounded to
  20–300 km.
- *T*(*z*) is a C² onset, zero below 500 km and one above 530 km.

**Zero H⁺ below 500 km is prescribed, not measured.** A crossing above the
fitted domain is allowed and is then poorly constrained.

A Gaussian He⁺ envelope (amplitude 0–0.5 of the non-H⁺ ions, centre
550–1600 km, σ 50–500 km) exists in the code. The `ac_joint` and
`ac_shared` recipes fix it to zero (`SYISR_NO_HELIUM`, `SYISR_FIX_HELIUM_ZERO`).
HPLA Memo 71 used a run with the envelope free.

Without `SYISR_H_MODEL`, H⁺ is a bounded B-spline with every second
breakpoint (about twice the plasma knot spacing). This is the older model,
and it is what the Slurm scripts run unless the variable is set.

### Profile ends

Splines have controls only between 100 km and the ceiling. Source cells
outside that range take the constant end values, together with their own
1/*R*² factor. Gates below 130 km or within 30 km of the ceiling are flagged
`constant_extrapolated_profile_halo`. Gates below 200 km are flagged
`molecular_species_omitted`. That flag predates the IRI heavy-ion
proportions and now means only that the molecular ions are prescribed, not
fitted.

## Density calibration

Radar power is not absolutely calibrated. In the gated stage, each gate at
300–450 km with a matched L2 density gives a gain *G* = *n*_e,L2 *M* /
(*P* *R*²). The profile gain is the median of these, required from at least
three gates. If a profile has no gain, the median of the same beam's gains
within ±1 h is used, with a fractional error of at least 0.25.
`SYISR_GAIN_TABLE` substitutes one constant gain per beam.

**Absolute densities are therefore tied to the L2 product. A density
comparison with L2 is not an independent check.**

## Likelihood and solver

Data are the signed real and imaginary parts of each decoded product,
averaged over the selected dwells. Code cycles are grouped in blocks of
four, never across dwells. The working standard deviation of each real and
imaginary component is the standard error over those blocks. At least 8
code cycles and 6 blocks are required; otherwise the product gets no
weight. **Correlations between lags and between gates are not modelled.**

The joint fit (`syisr_joint`) minimizes the weighted sum of squared
residuals over all controls. It uses a projected Levenberg–Marquardt solver
in transformed coordinates, with box bounds:

| Coordinate | Bound |
|---|---|
| *T*_i | 150–6000 K |
| *T*_e | 150–12000 K |
| *v* | ±2 km/s |
| H⁺, He⁺ coordinates | 0–1 |

Each coordinate's step is limited separately, so one weak coordinate cannot
slow the whole profile. The fit has converged when the largest normalized
gradient (gradient over the square root of the curvature) is below 0.03.
Up to three continuations follow if it is still above 0.05. If the first
solve has not converged (or, with the older spline H⁺ model, always), two
alternative H⁺ starts are tried and the lower objective is kept.

Starting controls are a weighted, bounded projection of the gated estimates
onto the spline basis (`initialization.rs`). `SYISR_JOINT_SEED_ROOT` offers
an earlier converged solution, or a time interpolation of 30 min solutions.
The seed is used only if it lowers the objective.

### Shared composition

`syisr_shared` fits all beams of one 30 min window together. Each beam keeps
its own *n*_e, *T*_i, *T*_e and *v* profiles and its own gain. The beams
share one H⁺ transition (*h*₅₀, *w*) and one fixed scale-height shape.

- **Elimination.** Beam-local normal equations are eliminated by Schur
  complement, so no dense all-beam Jacobian is formed.
- **Robust loss.** A Huber loss with threshold 3 acts on each standardized
  residual. It downweights outliers without removing products.
- **Time smoothing.** Passing an earlier complete stage as `PREVIOUS` adds
  a smoothness penalty on the H⁺ fraction between neighbouring windows, at
  600–1300 km in 100 km steps. Each difference is scaled by 0.15
  √(|Δt|/30 min). This is a regularization choice, not a measurement error.
- **Uncertainty.** `SYISR_SHARED_COVARIANCE_ONLY=1` evaluates the marginal
  Gauss–Newton covariance of the shared H⁺ coordinates and each beam's
  profile at an accepted solution. It is data-only, with no temporal prior.

Windows run in parallel through MPI, and beam cells within a window through
Rayon. State is checkpointed every 25 iterations.

## Uncertainty

For the joint fit, `DRAWS ≥ 32` resamples the four-cycle blocks with
replacement within each dwell. Every lag and altitude uses the same resampled
blocks. Each draw also scales the gain by exp(*ε*σ_G), with *ε* a standard
normal draw and σ_G the gain error (at least 0.15), then refits the whole
profile. Percentile intervals (68 % and 95 %) are reported only where at
least 32 draws converged. Gates are flagged `joint_bootstrap_failures` when
fewer than 80 % converged.

The intervals are conditional on the spline spacing, the response model, the
receiver filter, the prescribed composition below 500 km and the H⁺
transition shape. They do not include calibration bias, receiver-response
error or knot-placement error. The `conditional_standard_error` in the
nominal fit is the inverse curvature with fixed and bound-active coordinates
held fixed, not a marginal error.

## Outputs

Each product is an HDF5 file with a JSON document (`json_utf8`) and the
recipe that produced it (`sanya_analysis_json_utf8`). The schema is
`syisr-ac-joint-spline-profile-v3`.

| Field | Content |
|---|---|
| `gates[]` | Gate altitude, slant range, width, fitted node, `ne_m3`, 68/95 % intervals, flags, `observed` and `prediction` (62 complex lags) |
| `spline`, `control_altitude_km`, `control_nodes` | Knot vector and fitted controls |
| `h_transition` | Fixed shape, *h*₅₀, *w*, 10 % and 90 % altitudes |
| `nominal_fit` | Status, iterations, χ², degrees of freedom, normalized gradient, active bounds, objective history, conditional covariance |
| `product_sigma`, `bootstrap_*` | Working standard deviations and bootstrap draws |

The `forward_model` text stored in these products describes the older
spline H⁺ model even when `SYISR_H_MODEL=iri_sigmoid` was used. Use
`h_transition` and the stored recipe to tell which model ran.

A gate's `prediction` and `observed` are the same 62 complex lags the
likelihood used. Compare them before interpreting any profile.

## Recipe and environment

The `sanya` recipe clears every inherited `SYISR_*` and `TRISTATIC_*`
variable, then sets the scientific ones. Running `syisr_joint` or
`syisr_shared` directly (for example from the Slurm scripts in
`operations/`) uses whatever the shell sets.

| Variable | Effect | `ac_joint` / `ac_shared` recipe |
|---|---|---|
| `SYISR_H_MODEL=iri_sigmoid` | Two-parameter H⁺ transition (required by `syisr_shared`) | set |
| `SYISR_NO_HELIUM`, `SYISR_FIX_HELIUM_ZERO` | He⁺ fixed to zero | set |
| `SYISR_AUTODIFF_JOINT` | Automatic-differentiation derivatives | set |
| `SYISR_RANGE_DELAY_US` | Receiver delay subtracted from raw time | `raw_delay_us` |
| `SYISR_MAX_ALTITUDE_KM` | Gate and spline ceiling, 600–1500 km | `top_km` |
| `SYISR_BROWNIAN_CONFIG` | Near-perpendicular magnetized-electron model | `brownian` |
| `SYISR_GAIN_TABLE` | Constant gain per beam | not set |
| `SYISR_JOINT_SEED_ROOT`, `SYISR_BASELINE_ROOT` | Warm starts and gated baselines from other roots | not set |
| `SYISR_H_SPLINE` | Fix H⁺ to a time spline of shared solutions | not set |
| `SYISR_TI_ROUGHNESS` | Gaussian prior on second differences of log *T*_i | not set |
| `SYISR_CLUTTER_MARGIN`, `SYISR_KEEP_CLUTTER_GATES` | Clutter exclusion margin, or keep all gates | not set |
| `SYISR_SPLINE_TOPSIDE=coarse` | Coarser topside knots | not set |

## Running

The order is index, decode, gated fits, then a joint or shared fit; the
[Sanya guide](sanya/README.md) gives the setup. Validate a pilot before a
campaign:

```sh
sanya run ac-joint.json            # with "jobs": "<one job id>" and "bootstrap_draws": 0
syisr_joint ac-input validate 0 ac-joint   # every pilot converged, normalized gradient < 0.05
```

Then run all jobs with at least 32 draws. `operations/ac_day_slurm.sh`,
`ac_joint_slurm.sh` and `ac_shared_slurm.sh` are restartable Slurm drivers.
Set `SYISR_H_MODEL=iri_sigmoid` and the helium variables yourself when
using them.

## Validation status

Checked by the tests:

- B-spline partition of unity and linear precision.
- The finite-cell coded response against explicit code quadrature (`ac_range`).
- Cancellation of the homogeneous ACF and background on native and wide gates.
- Recovery of noiseless profiles through range mixing.
- Jacobians against finite differences.
- Dependence of the density Jacobian on spectral mass and the Debye term.

Not yet established:

- **Short-lag response.** Converged real-data fits show a common odd/even
  short-lag mismatch, with a median branch ratio of about 1.13. On 1 June
  2025 the mean standardized real residual over all 200–500 km gates is
  +0.70σ at 10 µs, −0.41σ at 20 µs and +0.65σ at 30 µs. The filter inferred
  from noise is almost an impulse (centre tap 0.9994), so it cannot explain
  the mismatch. The transmitted waveform and the receiver impulse response
  must be measured before quantitative H⁺ claims.
- **Lag covariance.** The likelihood is diagonal, so χ² values and
  intervals are not calibrated.
- **Effective resolution** and sensitivity to knot spacing.
- **Coherent echoes.** Residual satellite and clutter contamination, and
  possible removal of low-Doppler ionospheric signal by the coherent-echo
  subtraction.
- **Composition shape.** He⁺ is fixed at zero, and a single transition
  shape is assumed.

Plots that look smooth are not evidence of validation. HPLA Memo 114
describes the method in full. Memos 57 and 58 derive the corresponding
long-pulse inversion, Memo 59 gives the gated AC fits, and Memos 71 and 75
use this inversion for composition and velocity.
