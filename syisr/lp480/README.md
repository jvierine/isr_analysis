# 480 µs uncoded long pulse (LP480) full-profile inversion

Sanya transmits a 480 µs uncoded pulse every 16 ms at 430.2 MHz. It records 1324
complex samples at 10 µs spacing from 767 µs after transmission, and scans eleven beam
positions. The inversion fits every 30-minute UTC window directly to complex lag
products. It produces per-beam profiles of electron density, ion and electron
temperature and line-of-sight velocity, plus one H⁺ transition shared by all
fitted beams. Running it, the JSON fields and the input and output files are described
in the [Sanya analysis guide](../sanya/README.md). Install steps are in the
[top-level README](../README.md).

## Processing chain

| Stage | Command (`syisr_lp480` subcommand or `sanya` recipe) | Writes |
|---|---|---|
| Index | `lp480-index.json` | `index.h5`: every frame, header clock converted from Beijing time to UTC, receiver delay applied |
| L2 import | `syisr_lp480 import-l2 INPUT L2_FILE...` | quality-screened reference densities |
| Prepare | `lp480-prepare.json` | `products/<job>.h5`: screened pulse covariances in 10 s blocks, range–Doppler spectra |
| Background | `syisr_lp480 receiver-affine-reference QUIET_DIR AUDIT OUT` | `background.h5`: quiet complex reference plus measured response to noise power |
| Calibration | `lp480-calibration.json` | `calibration.h5`: one empirical density gain per beam |
| Profile fit | `lp480-profile.json` | `<output>/<window>.h5`, one file per window |

A job is one beam in one window, typically 150–180 s of exposure.

## Model

- **Screening.** 8-pulse groups give 128-point Hann Doppler spectra. Narrow,
  neighbour-confirmed excesses above Q3 + 6 IQR, or broadband power bursts, remove
  the group and its neighbours. Quartiles are pooled over the whole beam-window.
  This removes transient echoes such as satellites, but not persistent ground clutter.
- **Lag products.** Lags 1–47 (10–470 µs). The summation start depends on the lag, so
  every lag covers the same scatter delays. Gates are spaced 15 km below 400 km,
  wider above, with 3–13 samples per gate. The independent range resolution is about
  75 km, set by the pulse. Products are not normalized by pulse overlap.
- **Background.** The per-block mean voltage is removed. Then a fixed quiet reference is
  subtracted, scaled by each block's far-range noise power. Working weights are
  block scatter plus reference errors, diagonal only.
- **Forward model.** 5 km source cells with exact rectangular-pulse weights,
  `Ne/(G_b r²)`, and a collisionless incoherent-scatter spectrum (magnetized
  electrons, IGRF-14 at the observation date). Ions are H⁺, He⁺, O⁺, NO⁺, O₂⁺ and N⁺,
  with heavy-ion proportions fixed from IRI-2020. Beams that come within 3° of
  perpendicular to B are not fitted (the 45° and 60° north beams). A finite-beam
  magnetized model exists for near-perpendicular looks (`brownian` field).
- **Profiles.** Clamped cubic splines in log Ne, log Ti, log Te and velocity per beam,
  from 100 km to each beam's ceiling (1800 km for most beams, set by the longest
  lag that fits in the recording).
- **Composition.** H⁺ follows one scale-height-skewed sigmoid per window, shared by all
  fitted beams, zero below 500 km with a 500–530 km onset. He⁺ is fixed at zero.
- **Priors and solver.** Robust (pseudo-Huber) data loss, weak neighbouring-window
  priors on every parameter, profile-curvature regularization increasing with
  altitude, and a soft topside temperature-gradient prior. The optimizer status
  (`converged`, `data_stable_gradient_pending`, others) is stored and never
  promoted.
- **Calibration.** One density gain per beam for the whole recording, matched to L2
  density or IRI. Density is therefore not an independent absolute measurement.
- **Range origin.** The 2024 products use a satellite-calibrated range relabel
  (−162 µs two-way delay) for topside interpretation. Fitted values and the
  original spline coordinates are kept.

## Outputs and quality flags

Each window file stores the status, the shared composition parameters, the
objective history, and for each beam the altitude grid, profiles, short-lag
detection significance, temperature data support, residual RMS, observed, predicted
and residual lag products, and spline controls. Maps draw values without support at
half opacity. These flags are preliminary support information, not calibrated
uncertainties. `sanya uncertainty-normal` recomputes the data curvature of a
saved fit for error propagation.

## Source

[lp480.rs](../src/lp480.rs) (indexing, screening, lag products, range support),
[lp480_fit.rs](../src/lp480_fit.rs) (forward model and profile fit),
[lp480_profile.rs](../src/lp480_profile.rs), [lp480_l2.rs](../src/lp480_l2.rs),
[lp480_receiver.rs](../src/lp480_receiver.rs), [syisr_lp480.rs](../src/bin/syisr_lp480.rs).
Working notes on checks and decisions are in
[../agents/lp480_processing.md](../agents/lp480_processing.md).
