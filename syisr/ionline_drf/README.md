# SYISR 430 MHz ion-line Digital RF channel

Converts a wideband (16 MHz complex) SYISR raw receiver whose passband contains
the transmitter frequency into a 200 kHz complex64 Digital RF channel centred on
that frequency (from the frame headers: 430 MHz in November 2026, 432 MHz on
2026-12-02; the channel keeps the name `ionline-430`), written with
the Rust [`rdigital_rf`](https://github.com/jvierine/rdigital_rf) writer. Output
is readable by upstream Python `digital_rf` and by `rdigital_rf`.

Processing per receive window (one record per pulse):

1. Records whose receive tuning differs from the selected centre are skipped
   (the plasma-line campaigns alternate 436/444 MHz records; only 436 MHz covers
   430 MHz, at -6 MHz).
2. Complex input is I + jQ from the (Q, I) int32 pairs and is mixed by
   exp(+j 2 pi f_mix m / 16 MHz) with m the absolute UTC sample index, so the
   mixing phase is continuous across pulses.
3. A 2401-tap Kaiser lowpass (unit DC gain; flat to 80 kHz; -6 dB at 100 kHz;
   >= 90 dB beyond 120 kHz) is evaluated centred on every 80th input sample.
   Output k therefore has time k / 200 kHz exactly; the 75 us filter delay is
   removed, not shifted. Only outputs with full filter support inside the
   receive window are written; inter-pulse gaps stay Digital RF gaps.

Timing: header clocks are Beijing time with 25 us ticks; raw sample n of a pulse
is at UTC header time + gate front + n / 16 MHz. Receiver hardware delay is not
corrected. Per-pulse Digital Metadata (`ionline-430/metadata`, `pulse@*.h5`)
retains the raw 1024-byte header, code phase, tuning, source byte offset and
noise estimates. `processing.h5` keeps taps, response, delay, mixing and
conventions; `catalogue.h5` keeps file framing and exclusions; `units/` keeps
per-minute pulse tables and mean power profiles. This is an anti-alias filter
only: no matched or regularized inverse code filtering is applied.

Work is split into 60 s UTC units, each owning its Digital RF and metadata
files, so independent Slurm tasks never share an output file. Units are
restartable: a unit is complete once `units/unit-<n>.h5` exists.

```sh
cargo test --release --lib
sbatch --nodelist=NODE run.slurm RAW_DIR OUT_ROOT 436000000 PREFIX [PREFIX...]
```

Pulse times come from each file's frame cadence, anchored at the median of
header - j * IPP over sampled frames. Header clocks within 4 ticks (100 us) are
accepted with the deviation recorded (a periodic +1 tick latch jitter occurs);
files whose sampled headers disagree more are excluded whole, never repaired.
2026-11-21 frames store one complex pair fewer than declared; 2026-11-25 four more.

Validation and noise temperature:

```sh
ionline_spectrum OUT_ROOT START_UNIX SECONDS spectrum.h5 spectrum      # PSDs vs aliased FIR
ionline_noise series OUT_ROOT noise_power.h5                           # per-minute far-range power
conda run -n base python scripts/gdsm_sky.py noise_power.h5 sky.h5      # PyGDSM GSM2016, 430 MHz
ionline_noise fit noise_power.h5 sky.h5 noise_temperature.h5 noise_temperature
```

For a standard narrowband raw recording (e.g. the 100 kHz receiver),
`sbatch noise_raw.slurm OUT_DIR TAG TAIL_SAMPLES RAW_FILE...` runs
`ionline_noise raw`, which replaces `series`. Those raw samples carry a receiver
DC offset comparable to the noise, so it is removed per pulse; the primary
estimate is the median over non-DC bins of the per-bin median periodogram,
which also rejects narrowband spurs. For beam-swinging experiments pass
`--elevation-raw CODE` (keep one beam; other beams are excluded, never mixed)
and `--dwell` (one value per contiguous beam dwell instead of per UTC minute);
files without a readable frame pair are listed in `excluded_files`. For
month-long series, `ionline_noise fit ... --per-day-gain` adds fits with one
gain per UTC day and a common T_rx, with a whole-day bootstrap; `--all-gain`
draws T_sys and the figure with the all-data fit when the night sky range is
too narrow to constrain the night fit.

The fit is P = g (T_rx + T_sky) on night minutes (Sun below -18 deg). T_rx is
referred to the antenna with unit sky coupling, so sidelobe and ground pickup,
losses and any far-range echo are inside T_rx; the beam is the published 2022
Gaussian approximation, not a measured pattern.

The AC decoder (`syisr_ac decode-drf`, `src/drf_input.rs`) reads this channel:
two samples per 10 us baud, 1.499 km native cells; `ionline_drf/pp.slurm` runs
decode, job assembly and the gated fits. Runs never span a beam change, and
`INTEGRATION_S` gives one job per (UTC slot, beam) for beam-swinging
experiments. Set `SYISR_RADAR_FREQUENCY_HZ` when the transmitter is not at
430.2 MHz, `SYISR_MAX_ALTITUDE_KM` for the gate top, and link IRI tables into
`OUT_ROOT/references` for NO+/O2+ below 500 km (H+ fraction fitted above).

The lag kernel takes the receiver FIR from `processing.h5` (`SYISR_RX_FIR`, set
by `pp.slurm`): each decoder sample is a point sample of the echo from ideal
rectangular bauds through that filter, integrated over continuous scatterer
delay. The filter smooths baud transitions, so the two samples of a half-baud
(odd) lag stay more correlated than the sample-cell model with noise-derived taps
predicts (11-12 % for the 2026-12-02 filter); all 62 lags are fitted.
