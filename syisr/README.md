# Sanya incoherent scatter radar (SYISR) analysis

Rust and Python code for the Sanya 430.2 MHz incoherent scatter radar. The main
products are full-profile plasma-parameter inversions of electron density, ion and
electron temperature, line-of-sight velocity and topside H⁺ fraction. They are fitted
directly to complex lag products for two waveforms:

| Waveform | Full-profile method | Executables | Description |
|---|---|---|---|
| Alternating code, 640 µs (32 × 20 µs bauds, 64 codes) | Cubic B-spline profiles through the full coded range–lag response; per-visit joint fit or shared-composition fit per 30 min | `syisr_ac`, `syisr_joint`, `syisr_shared` | [FULL_PROFILE.md](FULL_PROFILE.md) |
| Uncoded long pulse, 480 µs (LP480) | Per-beam cubic profiles with exact finite-pulse range weighting; one shared H⁺ transition per 30 min window | `syisr_lp480` | [lp480/README.md](lp480/README.md) |

The `sanya` front end runs both chains, and the tri-static fit, from JSON recipes. The
[Sanya analysis guide](sanya/README.md) is the reference for every configuration field,
processing stage, input file and output file.

## Install

Requirements:

- Rust stable with Cargo (edition 2021/2024), from <https://rustup.rs>.
- The HDF5 C library and headers, version 1.10 or newer. On macOS use
  `brew install hdf5`. On Debian or Ubuntu use `apt install libhdf5-dev`. With conda use
  `conda install -c conda-forge hdf5`, then `export HDF5_DIR=$CONDA_PREFIX`.
- MPI only for the cluster scripts that call `mpirun`. The Rust executables use
  threads (Rayon) and need no MPI.
- Python 3 with `numpy`, `h5py` and `matplotlib` for the helper scripts in
  `operations/` and the project folders. A conda base environment is enough.
- Optional: a local IRI-2020 build to generate the dated reference profiles
  (`operations/lp480_references.py`, `operations/iri_*_driver.f90`), and a TeX
  installation for the LaTeX labels drawn by the `plots/` renderers.

Build the analysis executables from this directory:

```sh
git clone https://github.com/jvierine/isr_analysis.git
cd isr_analysis/syisr
export HDF5_DIR=/path/to/hdf5        # only if HDF5 is not on the default search path
cargo build --release --locked --bin sanya --bin syisr_ac --bin syisr_joint \
  --bin syisr_shared --bin syisr_lp480 --bin tristatic
export PATH="$PWD/target/release:$PATH"
cargo test --release --locked --all-targets   # optional
```

Keep the executables together in one directory. `sanya` starts the waveform-specific
executable from its own directory. If the build links against a non-system HDF5,
add an rpath at build time:
`RUSTFLAGS="-C link-arg=-Wl,-rpath,$HDF5_DIR/lib"`.

The figure renderers are a separate crate built with
[rustplotlib](https://github.com/jvierine/rustplotlib):

```sh
cd plots && cargo build --release      # executables in plots/target/release/
```

## Configuration files

Recipes live in [`sanya/config/`](sanya/config/). Copy the one you need next to the
experiment's prepared input directory and edit it. Relative paths resolve from the
directory that contains the JSON file.

```sh
cp sanya/config/lp480-profile.json /data/sanya/202405/
cd /data/sanya/202405
sanya check lp480-profile.json      # validate fields and print the command; opens no data
sanya run   lp480-profile.json
```

| Recipe | Stage |
|---|---|
| [lp480-index.json](sanya/config/lp480-index.json) | Index raw LP480 frames, apply the receiver delay and header clock offset |
| [lp480-prepare.json](sanya/config/lp480-prepare.json) | Screen pulses, form lag products / pulse covariances in 10 s blocks |
| [lp480-calibration.json](sanya/config/lp480-calibration.json) | Empirical per-beam density gain against matched L2 (or IRI) density |
| [lp480-profile.json](sanya/config/lp480-profile.json) | LP480 full-profile fit, one HDF5 file per 30 min UTC window |
| [ac-decode.json](sanya/config/ac-decode.json) | Decode alternating codes, screen, subtract receiver background |
| [ac-gated.json](sanya/config/ac-gated.json) | Independent gated fits and density calibration (starting values) |
| [ac-joint.json](sanya/config/ac-joint.json) | AC joint full-profile fit per beam visit |
| [ac-shared.json](sanya/config/ac-shared.json) | AC full-profile fit with one shared H⁺ transition per 30 min window |
| [tristatic.json](sanya/config/tristatic.json) | Sanya–Danzhou–Wenchang three-component velocity and common temperatures |

Every recipe has a schema `version` (currently 1), the transmitter frequency `radar_hz`,
a scattering model `brownian`, and one `operation`. The `brownian` field takes the
near-perpendicular finite-beam magnetized model, or `null` for the oblique model with
a 3° aspect guard. The fields that matter most are `input`/`output`, `window`
(`"all"` or a Unix UTC start such as `"1715365800"`), `top_km`, `iterations`,
`previous` (warm start from an earlier result directory) and `raw_delay_us`. The full
field table, required inputs and outputs of each stage are in
[sanya/README.md](sanya/README.md#configuration). Field validation is in
[src/sanya/config.rs](src/sanya/config.rs).

Raw recordings, L2 density files, IRI reference tables and receiver calibration data
are not in Git. Each prepared input directory must hold the files the
[guide](sanya/README.md#processing-stages-and-files) lists, for example `index.h5`,
`products/`, `references/<window>.h5`, `background.h5` and `calibration.h5` for LP480.

## Cluster scripts

The Slurm scripts in `operations/` and the project folders are written for a cluster
with a shared file system. They take site paths from the environment:

| Variable | Meaning |
|---|---|
| `DATA_ROOT` | Root of raw (`L0/…`) and level-2 (`L2/…`) data |
| `OUTPUT_ROOT` | Where products are written |
| `CONDA_ROOT` | Conda installation (default `/opt/conda`), also used as `HDF5_DIR` |
| `SLURM_BIN` | Directory of `sbatch`/`squeue` if not on `PATH` |
| `SYISR_IRI_DIRECTORY` | Local IRI-2020 build for dated reference tables |
| `SYISR_TABLE_ROOT` | Supplied beam gain/beamwidth and range tables (Barker-88 project) |

Calendar LP480 processing (one Slurm job per day, chained by dependencies) is driven by
`operations/lp480_next_calendar.sh`, `lp480_prepare_calendar.sh`,
`lp480_corrected_submit.py` and `lp480_corrected_daily_slurm.sh`. The year-long AC
controller and campaign scripts are `operations/ac_*_slurm.sh` and
`run_joint_campaign.sh`. `operations/lp480_year_zenith.py` and
`lp480_year_beams.py` collect one year of fitted windows into compact HDF5 cubes for
`plots/src/bin/lp480_year_summary.rs`.

## Directory map

| Path | Contents |
|---|---|
| `src/` | `syisr-ac` library and executables: readers, decoding, screening, spectra, splines, AC and LP480 fits, drifts, tri-static, geomagnetic field |
| `sanya/` | Analysis guide and JSON recipes |
| `lp480/` | LP480 method summary |
| `operations/` | Cluster drivers, calendar processing, IRI/SAMI2 helpers, product export |
| `plots/` | rustplotlib figure programs (maps, storm panels, year summaries, memo figures) |
| `agents/` | Working notes on processing decisions and validation checks |
| `barker88/` | 390 µs 13-chip Barker, 88-beam equatorial plasma bubble analysis (March 2023); own crate and [README](barker88/README.md) |
| `ulp2ms/` | 2 ms uncoded long-pulse processor; own crate and [README](ulp2ms/README.md) |
| `lower_hybrid/`, `lhw_ac/` | Lower-hybrid and near-perpendicular experiments |
| `epbrti/`, `lfm_epb/` | Equatorial plasma bubble RTIs and LFM reconstructions |
| `dregion/`, `ionline_drf/`, `plasmaline_cuda/`, `calibration/` | D region, ion-line receiver response, plasma line, range calibration |
| `m32-reference.bc` | Alternating-code phase table |

## Conventions

- Fitted line-of-sight velocity is **positive toward the radar** (same sign as SYISR
  L2). Vector products are east/north/up or magnetic perpendicular-east,
  perpendicular-meridional (up) and along-B.
- Raw header clocks are Beijing time. Products use UTC; 30 min windows are named
  by their Unix UTC start.
- Use each beam's stored gate edges for altitude plots. Sample spacing (1.5 km
  for LP480, 3.0 km for AC) is not the independent range resolution.
- Scientific data products are HDF5. Most store a JSON document in a `json_utf8`
  byte dataset.
- Density is calibrated empirically (L2 or IRI) and is not an independent
  absolute measurement. Support flags in the products are not calibrated
  uncertainties.
