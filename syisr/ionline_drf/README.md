# SYISR 430 MHz ion-line Digital RF channel

Converts a wideband (16 MHz complex) SYISR raw receiver whose passband contains
430 MHz into a 200 kHz complex64 Digital RF channel `ionline-430`, written with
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
