# ISR Analysis Pipeline

Tools for collective Thomson scatter radar ionospheric plasma-parameter analysis. The pipeline handles space-object contamination, radio-frequency interference, and coded/uncoded long-pulse modes.

[Sanya ion-line processing](syisr/sanya/README.md) uses the Rust executables in `syisr/`. The Sanya README gives the build, configuration, commands, and HDF5 output paths for alternating-code, LP480, and tri-static fits.

![Lag-profile inversion example](figs/lpi_example_2023-09-05.png)

## Quick start

```bash
# 1. Clone the repo
git clone https://github.com/jvierine/isr_analysis.git ~/src/isr_analysis
cd ~/src/isr_analysis

# 2. Create the Python virtual environment (once per machine)
bash setup_env.sh

# 3. Edit or create a config file under config/
cp config/millstone_2023-09-05.json config/my_experiment.json
# ... edit data_dir, output_dir, radar_freq_hz, etc. (${VAR} environment references are expanded)

# 4. Run (replace 24 with your core count)
mpirun -np 24 ~/venv/isr_analysis/bin/python3 \
    run_analysis.py config/my_experiment.json
```

## Setup details

### Python environment

`setup_env.sh` creates `~/venv/isr_analysis` with `--system-site-packages` so
it inherits system-installed numpy/scipy/matplotlib/h5py, then pip-installs:

| Package | Purpose |
|---------|---------|
| `pyfftw` | Fast FFT via FFTW3 (needs `libfftw3-dev`) |
| `digital_rf` | Read raw DigitalRF HDF5 voltage data |
| `mpi4py` | MPI parallelisation |
| `jcoord` | Geographic coordinate conversion |

Activate the environment (optional, only needed for interactive use):
```bash
source ~/venv/isr_analysis/bin/activate
```

### ISR theory lookup tables

Plasma-parameter fitting requires a precomputed spectral interpolation table.
The table is cached in `./data/` and regenerated automatically if it does not
exist or if you change `radar_freq_hz` in the config.  The `fit_lpi`, `fit_lp`,
and legacy `fit_ionline` paths all use this same lazy loader.  When launched
under `mpirun`, table generation is collective and the spectra are divided
among the MPI ranks; rank 0 writes the completed cache after an all-rank
reduction. Generation takes ~10–30 minutes depending on the machine and rank
count; subsequent runs load the cached file.

Override the cache directory with `"table_dir": "/path/to/tables"` in your
JSON config.

## Configuration

Config files live in `config/`. Key fields:

```json
{
  "experiment":    "my_experiment",
  "data_dir":      "/path/to/raw/digitalrf/experiment",
  "output_dir":    "/path/to/results",         // optional
  "max_time_s":    600,                          // omit for full dataset
  "radar_freq_hz": 440200000,                    // default 440.2 MHz
  "table_dir":     "./data",                     // optional, default ./data

  "steps": {
    "lpi":      { "enabled": true,  "channel": "zenith-l", "range_gate_us": 60, ... },
    "fit_lpi":  { "enabled": true,  "channel": "zenith-l", "max_dt": 300, ... },
    "long_pulse":{ "enabled": false, ... },
    "fit_lp":   { "enabled": false, ... }
  }
}
```

See `config/millstone_2023-09-05.json` for a complete annotated example.

## Analysis modes

### Coded long pulse (LPI)

High-range-resolution bottom-side analysis. Run in order:

1. `outlier_lpi.py` — lag-profile inversion; estimates ACFs per range gate
2. `fit_lpi.py` — fits ACFs to Te, Ti, vi, ne profiles

Driven by the `lpi` and `fit_lpi` steps in the config.

### Uncoded long pulse

Low range resolution, optimised for the topside where SNR is low. Run in order:

1. `avg_range_doppler_spec.py` — range-Doppler spectral averaging
2. `fit_lp.py` — fits Doppler spectra to Te, Ti, vi, ne

Driven by the `long_pulse` and `fit_lp` steps in the config.

### Single-pulse satellite CFAR

`single_pulse_satellite_cfar.py` searches every eligible pulse with the
simultaneously measured `tx-h` waveform.  It dispatches sweeps 1--32, 300, and
800 to their correct gates, selects `zenith-l` or `misa-l` from the recorded
transmit/receive antenna state, and coherently sums non-overlapping groups of
eight complex64 voltage samples before decimation.  The range search therefore
has eight times fewer gates (1.199 km spacing), while the pulse-time keys and
the 11-sample receiver-delay correction remain on the original 1 MHz clock.
The detector uses complex64 FFTW transforms with at least 4x waveform zero
padding and applies two-dimensional CA-CFAR.  Separated echoes in one pulse are
retained.

The output is a compact Digital Metadata channel.  Its keys are the original
absolute pulse samples (Unix microseconds at 1 MHz), and each record contains
arrays of detected range, Doppler, SNR, CFAR, and provenance values.  MPI ranks
first write independent compressed HDF5 chunks, making an interrupted run
restartable; rank 0 creates the metadata channel only when all chunks exist.

```bash
mpirun -np 50 ~/venv/isr_analysis/bin/python3 \
    single_pulse_satellite_cfar.py \
    --data /path/to/usrp-rx0-r_20240407T100000_20240409T110000 \
    --output /path/to/usrp-rx0-r_20240407T100000_20240409T110000/metadata/satellite_detections \
    --receiver-delay-samples 11 --decimation-factor 8 --fft-padding 4 \
    --max-doppler-hz 60000
```

The fixed receiver delay is subtracted from the receive-window start before
range conversion; the transmit array is not circularly rolled.  Positive
Doppler denotes increasing complex baseband phase.  Catalogue association is
performed as a later stage so detections remain independent of TLE coverage.

## Output files

Results go to `output_dir` (or alongside the raw data if unset):

```
lpi_<rg_us>/zenith-l/
  lpi-<unix_t>.h5    ACF per range gate and lag
  lpi-<unix_t>.png   diagnostic image

lpi_<rg_us>/zenith-l/
  pp-<unix_t>.h5     Te, Ti, vi, ne profiles
  pp-<unix_t>.png    diagnostic plot
```

## Plotting plasma parameters

After the fitting step has produced `pp-*.h5` files, use `plot_pp.py` to
produce a 4-panel time-vs-range summary (Te, Ti, vi, Ne):

```bash
python3 plot_pp.py <pp_directory> [channel]
```

For example, to plot the LPI fit results from the 2023-09-05 run:

```bash
python3 plot_pp.py \
    ${MILLSTONE_ROOT}/results/2023-09-05/lpi_60/zenith-l \
    zenith-l
```

The script saves a PNG (`ppar-<channel>-<start_time>.png`) and an HDF5 file
(`ppar-<channel>-<start_time>.h5`) in the current directory with merged
time-series arrays (range, Te, Ti, vi, ne, uncertainties, space-object masks).

**Electron density calibration** — the raw `ne` values in the `pp-*.h5` files
are uncalibrated. A `magic_constant` (default `75800958.63 × 10`) converts
them to absolute density in m⁻³. If you have run the calibration workflow
(using `plasma_line_clicker.py` and `estimate_magic_constant.py`), place
`magic_const.h5` in the same directory as the `pp-*.h5` files and it will be
picked up automatically.

> Code is still under active development.

## Reusable range–Doppler processing

The Rust [range–Doppler estimator](crates/range-doppler) handles configurable
within-pulse spectra, overlapping fast-time gates, UTC integration windows and
signed-spectrum normalization. It has no instrument file-format dependencies.
The [SYISR uncoded-long-pulse driver](syisr/lower_hybrid) handles SYISR binary
records, experiment checks, beam geometry, transient screening and HDF5 products.
Animation export uses Rustplotlib's reusable streaming `AnimationWriter` API.

The [SYISR 2 ms ion-line profile analysis](syisr/ulp2ms/) provides raw pulse
screening, signed lag products, full range/lag covariance, and joint
5000-km profile inversion with either knot composition or a global
sigmoid-H/Gaussian-He model. Scientific products remain external HDF5 files.

Rust libraries
--------------

The shared Rust implementation lives in [rust/](rust/README.md): outlier-resistant
lag-profile inversion, measured-waveform ambiguity functions, clutter mitigation,
sample-variance weights, and SIMD/CUDA lag-product kernels.
