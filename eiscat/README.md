The EISCAT plasma analysis belongs here. GUISDAP is a reference for recorded
formats, metadata, filters and experiment responses. The fit path uses Rust.
Ruisdap on Avaruus is the viewer for exported products.

`cargo run --manifest-path eiscat/Cargo.toml -- inspect FILE.mat.bz2` checks
native records. Verified examples are BELLA 1.0 VHF (28,946 complex data
values per record) and BEATA 2.3 UHF (321,319 complex data values per record).
The existing Rust BEATA 2.2 fit uses a version-specific decoded lag address
map and spectral response. Validate the maps, responses, range geometry and
calibration for each of these versions before fitting plasma parameters.

Revontuli data root: `/mnt/data/juha/eiscat/2026-12-04_05/`.
December 5 BELLA VHF has two separate recordings. December 4 CARES BEATA UHF
is a separate comparison. There is no December 5 UHF in the checked archive.

The Rust pilot runs the same `syisr_ac::coupled::Problem` solver as Sanya's
alternating-code gated fit, with one local plasma state per altitude gate.
EISCAT supplies the measured complex response and its frequency quadrature
instead of Sanya's code/receiver kernel. The Python exporter is an offline
conversion of reference tables. The recording reader, gating, empirical
component errors, fit, HDF5 output, and plot are Rust.

```sh
cargo run --release --manifest-path eiscat/Cargo.toml -- fit-gates \
  layout.h5 pilot.h5 0 90000 90300 /path/to/recordings/*.mat.bz2
```

Inputs must belong to one UTC date and beam. The two time limits are numeric
UTC HHMMSS and the stop is exclusive. The pilot uses code 1 nonzero ion-line
lags, a single receiver block, 25 km altitude bins, IGRF along the Tromsø ray,
fixed O+ and a fixed Debye-shape density of 1e11 m^-3. The fitted amplitude
has no absolute density calibration. Temperatures and spectral velocities
are diagnostics pending transmitter/receiver calibration, response-sign and
background checks. The receiver block index is zero based.

BELLA fits extend to 1338 km slant range, with 25 km altitude bins and paired altitude and
slant-range axes for the 30-degree beam. Set `EISCAT_IRI_DRIVER` and
`EISCAT_IRI_DATA` to prescribe IRI composition. Build
`iri_profile_driver.f90` against upstream IRI-2026 and point the data variable
at its coefficients. The adapter evaluates IRI over Tromsø at the midpoint
of each window and fixes the six ion fractions. HDF5 records the fractions
per gate. This first implementation uses the Tromsø vertical IRI profile,
so it does not capture composition changes along the oblique beam. Ne is
fitted to the radar observations with the analytic radar equation.

For a shorter integration, set `EISCAT_WINDOW_SECONDS` and run
`eiscat/run_windows.sh`. Set `EISCAT_INITIAL_PROFILE_DIR` and
`EISCAT_INITIAL_WINDOW_SECONDS` to seed temperatures and line-of-sight
velocity from the enclosing longer window. Each fit uses only the new
window's observations. `EISCAT_JOBS` controls concurrent fit windows.

To include the 80–90 km BELLA bin, provide IRI composition and set
`EISCAT_MSIS_DRIVERS` to three space-delimited values: observed 81-day
mean F10.7, observed previous-day F10.7, and daily Ap. The NRLMSISE-00
neutral densities over Tromsø give an effective molecular-ion
momentum-transfer rate, applied to the ion spectrum with a
number-conserving BGK response. This uses a single effective rate across
the ion mixture. Set `EISCAT_EQUAL_TEMPERATURE_BELOW_KM` to fit one shared
temperature below the selected gate-center altitude. The HDF5 gate
metadata records the rate and whether the temperatures were tied.

Run the multiscale BELLA fit on a 128-core allocation with
`bash eiscat/run_bella_multiscale.sh LAYOUT RECORD_DIRECTORY NEW_OUTPUT_DIRECTORY`.
The 30-, 9-, and 1-minute stages are run in sequence with single-threaded
window fits scheduled concurrently. Finer stages initialize density,
temperatures and velocity by interpolating the two neighboring coarse
profiles in time when both are available. All stages independently fit
their corresponding native records. The electron-response cache evaluates
the same interpolation rows on demand. For a paired comparison, set
`EISCAT_EAGER_ELECTRON_CACHE=1` to precompute all rows.

Gate products contain the four-parameter covariance and standard errors
estimated by projecting the individual records through the final fit
Jacobian. The same records contribute to multiple complex lags, and the
covariance retains those correlations and the first temporal lag with
a Bartlett weight of one half. The errors are local linear estimates
conditional on the prescribed atmosphere and composition. Errors are
withheld for fixed and active-bound parameters. The shared uncertainty
is reported for both temperatures where they are tied.

Build `bella_replay` from `eiscat/plots/Cargo.toml`, then run it with the fit
output directory and an empty frame directory. Encode the PNG sequence at
2 frames per second. The frame times come from the stage markers and
filesystem completion times. Preserve subsecond modification times when
copying results for a replay. The system-temperature trace uses the
noise diode calibration increment and matched background power.

```sh
ffmpeg -framerate 2 -i 'frames/%06d.png' -vf 'fps=30,scale=1920:1080' \
  -c:v libx264 -pix_fmt yuv420p -movflags +faststart bella-replay.mp4
```

To show measured processor activity in demo mode, run
`python3 eiscat/monitor_cpu.py "$cores" > core-load.log` on the Linux fit
host while running the fitter on the same comma-separated CPU list with
`taskset -c "$cores"`. Select one hardware thread per physical core.
Copy the log into the finished run directory and use `BELLA_REPLAY_DEMO=1`.
The upper-right grid uses the most recent 250 ms measurement at each
replay frame. Green indicates at least 50% busy time and red indicates
less. These counters include any other processes scheduled on those CPUs.

On Avaruus, run `bash code/eiscat/run_bella_live.sh` from the
`bella-20261204-demo` experiment directory. The live MPI dashboard shows
core slots assigned to each cadence and elapsed wall time including MPI
startup. Ranks can borrow idle CPU slots on the same node and use Rust
threads for record decoding and altitude gates. A fine window can start
as soon as the earlier-cadence windows needed to seed it have finished.
`run_bella_mpi.py --shared-memory` uses the same queue on one node without
MPI transport. Bind its process to one hardware thread per physical core.

The live launcher enables the narrow decoded BELLA zero lag, which adds
one real observation where supported. The 29 positive lags run from
45 to 1305 microseconds. The separately archived long-pulse power has
a 202 km slant-range response and is exported as a diagnostic with its
matched far-range background removed. The product records the variance
of the common background mean and its covariance with the raw power.
The archived background groups contain only zero lag. A nonzero-lag
noise template would require matched noise-only recordings or a verified
receiver/correlator response.

### BELLA covariance and gate-width validation

For matched validation runs, set `EISCAT_VALIDATE_HOLDOUT=1` at both
cadences. This withholds the same recurring 12-second UTC blocks from
training and scores the fitted lag predictions on those records.
Set `EISCAT_LAG_COVARIANCE=estimate` for the 9-minute parents, then
`EISCAT_LAG_COVARIANCE=fit` for the 1-minute fit that reads those parents.
Leave covariance unset for the diagonal baseline.
Set `EISCAT_TOPSIDE_GATE_WIDTH_KM=50` to test wider gates at and above
450 km. The default width in that region is 25 km.

Run `conda run -n base python eiscat/validate_bella_range_response.py bellaVinit.mat response.h5`
for the offline spatial-response check. Render the HDF5 with the
`bella_width` Rustplotlib binary in `eiscat/plots`. This check uses a fixed
ion-line shape and equal lag-group weights.

Run `bash code/eiscat/run_bella_covariance.sh RUN_DIRECTORY` from the BELLA
experiment directory for the full-record 30-, 9-, and 1-minute pass.
The 1-minute stage tries 25, 50, 75, 100, 125, and 150 km altitude gates
at centers from 450 to 750 km. It accepts the narrowest converged fit
with record-based standard errors at most 25% in density and 100 m/s in
velocity. Exhausted gates retain diagnostics and have NaN plasma
parameters. The gate group records the requested width and sampled
slant-range bounds. Input samples are capped at 1,338 km slant range.
The 1-minute stage uses lag correlations from nearby 25 km, 9-minute
fits, including for wider gates. Wider-gate error estimates use the
records actually fitted at that width.

BEATA 2.3 UHF uses the versioned `beataT_2.3init.mat` lag layout.
In the native records the decoded 10-microsecond lag is the sum of 14
components. The fit uses their individual correlations and their share
of the response, without counting the aggregate a second time. Set
`EISCAT_BEATA_SHORT_LAGS=0` for the decoded-only reference fit. The
broad zero-lag power is exported with its matched receiver background
subtracted. It is available separately from the local ion-line fit.

The same MPI launcher accepts a BEATA configuration with a single UTC
day of native records, the BEATA layout and
`EISCAT_MULTISCALE_COVARIANCE=1`. Set `EISCAT_EXPERIMENT_LABEL=BEATA`
for the terminal display.

`eiscat-analysis plasma-lines beata23 OUTPUT.h5 RECORDS...` exports
the native eight range-gate spectra. The Rustplotlib `plasma_lines`
binary renders their time-frequency overview.

`eiscat-analysis filter-leo-voltage INPUT.mat.bz2 OUTPUT.h5` prepares
a LEO 2.1 UHF receiver dump with a nominal 100 kHz full-width baseband
filter. It preserves the 1 MHz sample clock and records the number of
filter-transient samples at each dump edge.
It stores a separate transmit-time pickup array when the transmitting
record shows repeated phase coherence in the first part of the pulse.
Those samples come from the same ADC stream as the received echoes.

### EISCAT UHF beam park raw voltage

`spade_profiles` reads the compressed MATLAB level-4 LEO beam-park
voltage records. It builds a transmit replica for each phase code from
the recorded transmitter pickup. For ion-line data it filters the
complex voltage to a nominal 100 kHz passband and samples it every 4 µs.
It uses eight pairs of short matched filters per pulse. Each pair
provides both mean decoded power and a complex lag. The lag can be
shorter than the filter window. Both estimators subtract the equivalent
far-range reference for the same pulse. The outputs are uncalibrated
voltage moments in slant range.

```sh
RAYON_NUM_THREADS=48 spade_profiles raw profiles-24us.h5
RAYON_NUM_THREADS=48 spade_profiles raw profiles-4us.h5 6737 8 1
spade_compare profiles-4us.h5 paired-10min.h5 paired-10min.png
```

In the second example, the optional arguments are record count, window
length in samples, and lag in samples. `spade_compare` applies the same
record mask to both estimates. It removes strong bursts that cover at
least 10% of the 650–1400 km gates and computes means and standard
errors across the retained 12.8 s records in 10-minute bins. A bin
requires at least ten records. Far-range scores are an empirical
background check. Residual clutter, correlated records and range
sidelobes can contribute to both estimators.

To inspect a narrow echo, use the longer replica and search Doppler
within each individual pulse. The following example searches around
853 km in one specified raw record. The output includes matched power
in range and baseband frequency averaged over 0.1 seconds.

```sh
spade_target target.h5 853 RECORD.mat.bz2
spade_target_plot target.h5 target.png 'EISCAT UHF · UTC record start time'
```

For the standard ISR analysis, `spade_ac` recovers the 128 alternating
codes from the measured transmit pickup and checks their Walsh
representation. The 64 transmitted bauds are 30 µs long. The
decoder uses complex receive lag products at 10–240 µs with the
orthogonal code-pair weights. The below-baud lags are decoded from
products that cross a baud boundary. It applies the receiver guard
before accumulating each gate, and widens gates from about 4.5 km in
the E region to as much as 75 km on the topside.

```sh
RAYON_NUM_THREADS=64 spade_ac raw spade-ac-standard-full.h5
RAYON_NUM_THREADS=1 mpirun -np 128 --bind-to core spade_fit spade-ac-standard-full.h5 standard-fit
spade_ac_plot spade-ac-standard-full.h5 standard-echo.png 'EISCAT UHF · 17–18 September 2023'
spade_fit_plot standard-fit standard-plasma.png 'EISCAT UHF · 17–18 September 2023'
```

`spade_fit` uses the shared EISCAT/SYISR gated ion-line solver with
the decoder's filter and baud response, five-minute integrations,
a nominal molecular-to-O+ transition, and a single shared temperature
below 150 km. Its density proxy includes transmit-power and range
corrections. Absolute density requires receiver calibration. The
reported uncertainties are conditional on the model and the
per-lag weights. Gates that fail the signal or fit checks are NaN.

SPADE fits each gate from coarse to fine with centered 60, 40, 20, 10,
and 5 minute windows. A valid coarse fit seeds the finer fit and supplies
the plotted value if the finer fit fails. Each integration must pass its
own signal and fit-quality checks. Wider windows require continuous
coverage. Each gate stores its integration duration and record count.
The stacked plot accepts the decoded HDF5 file after the maximum range
argument to display radar diagnostics.

### SPADE coherent topside trial

`SPADE_COHERENT_TRIAL=1 spade_ac RAW OUTPUT.h5` compares the
conventional 10 µs alternating-code lag with 30 and 60 µs sliding
windows at the same lag. Samples are corrected with the measured
transmit code before summation. Both windows are evaluated in the same
voltage pass, and their covariances are referenced to the same
far-range delay interval. Use `spade_window_trial` to make the
paired comparison over 10-minute integrations. Its far-range score
distribution is an empirical control, not a false-alarm probability.

Optional diagnostic controls are `SPADE_REMOVE_REPEAT_MEAN` for
pulse-code-synchronous voltage, `SPADE_RECEIVER_MASK_US` for comma-separated
`LO:HI` fast-time intervals, and `SPADE_CROSS_BAUD_ONLY` to remove
correlation products whose samples share a transmitted baud. These
affect the observed covariance and must be included in any subsequent
receiver and range response used to fit plasma parameters.

Use `spade_density_proxy COHERENT.h5 FIT.h5 OUTPUT.h5 OUTPUT.png` in the plots
crate to compare the coherent products with the ionosonde-calibrated gated
density. Each proxy is the median of the signed real lag multiplied by slant
range squared and divided by transmitter power and receiver power within the
gated-fit time window. A single coefficient per coherent window transfers the
gated fit's density scale by matching positive values between 250 and 450 km.
The signed proxy is saved in HDF5 and nonpositive values have no log colour.
The transferred scale does not account for the coherent range response or
establish an independent topside density calibration.

For a transmitter-off control, set `SPADE_TX_OFF_CODE` to a recorded
transmitter-on MAT dump from the same experiment and enable
`SPADE_COHERENT_TRIAL`. The receiver voltages from the off intervals go
through the same decoding and covariance subtraction with that captured
code. Their reported transmit power stays zero, so the density proxy
excludes them.
