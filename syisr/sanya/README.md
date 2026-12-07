# Sanya ion-line analysis

Fits electron density, ion and electron temperature, line-of-sight velocity, and topside H⁺ fraction to complex radar lag measurements. Sanya alternating-code and 480 µs long-pulse (LP480) data have separate decoders and range responses. The shared full-profile fit estimates one H⁺ transition per time window and separate density, temperature, and velocity profiles for each beam. The tri-static fit uses Sanya, Danzhou, and Wenchang to estimate three velocity components and common ion and electron temperatures.

## Build

From the repository root, with Rust, Cargo, and the HDF5 C development library installed:

```sh
cd syisr
cargo build --release --locked --bin sanya --bin syisr_ac --bin syisr_joint \
  --bin syisr_shared --bin syisr_lp480 --bin tristatic
export PATH="$PWD/target/release:$PATH"
```

Set `HDF5_DIR` before building if HDF5 is outside the compiler's search path. Keep the executables together. The `sanya` command starts the waveform-specific executable from its own directory.

## Full-profile fit from prepared May 2024 data

From `syisr/`, copy the configuration next to the prepared `may-input/` directory. Replace the experiment path below with yours.

```sh
experiment=/data/sanya/202405
cp sanya/config/lp480-profile.json "$experiment/"
cd "$experiment"
sanya check lp480-profile.json
sanya run lp480-profile.json
```

The input directory must contain `index.h5`, `products/<job>.h5`, dated `references/<window>.h5`, the calibrated covariance background in `background.h5`, and matching gains in `calibration.h5` and `calibration_metadata.h5`. The example writes **one HDF5 file per UTC window** to `may-profile-v1/<window>.h5`. For example, 10 May 2024 at 18:30 UTC is `may-profile-v1/1715365800.h5`. Each file's `json_utf8` dataset contains the window status, shared composition parameters, and a `beams` array with the per-beam altitude grids and estimates.

## Configuration

Each [example JSON file](config/) specifies a schema `version` (currently 1), the transmitted `radar_hz`, the scattering model `brownian`, and one `operation`. Edit the JSON directly. Relative paths resolve from the directory containing the JSON. `check` validates the fields and prints the command; data files are opened during `run`.

| Field | Meaning |
|---|---|
| `input`, `output` | Input campaign directory and result directory. For tri-static fits, `output` is a filename. Use a separate result directory when changing a profile configuration. |
| `window`, `jobs` | For shared fits, `window` is `"all"` or a quoted Unix UTC start time such as `"1715365800"`. For independent alternating-code fits, `jobs` selects job IDs by substring, or `"all"`. |
| `top_km`, `iterations`, `previous` | Spline ceiling in km, maximum solver iterations, and optional previous-stage directory. Set `previous` to `null` on the first pass. |
| `coarse_topside`, `profile_curvature` | LP480 options for wider topside knot spacing and regularization of the evaluated profile curvature. |
| `raw_delay_us` | Positive receiver delay to subtract before converting raw time to slant range. May LP480 uses 162 µs. Match the alternating-code decode and profile settings. |
| `brownian` | Use the object in the profile example to fit close to perpendicular to the magnetic field. Supply effective power beamwidth in degrees, angular quadrature order, internal frequency step in Hz, and the four collision rates in s⁻¹. Use the same model for gain calibration and fitting. The example values are model inputs. Setting `null` selects the oblique model, which excludes aspect angles within 3° of perpendicular. |
| Tri-static settings | `table_hz` is the pointing-table frequency. Specify each remote receiver's raw **total-path** delay in µs. `search_half_width_km` is in equivalent half-path range, `last_lag` counts 10 µs lags, `peak_fraction` sets the relative gate-selection threshold, and `min_snr` sets the detection threshold. |

## Processing stages and files

Run each JSON file with `sanya run FILE.json`. Paths below are from the supplied examples. Raw recordings, level-2 (L2) densities, reference profiles, and receiver calibration data must be supplied for the experiment.

| Configuration | Required input | Files written |
|---|---|---|
| [lp480-index](config/lp480-index.json) | Raw LP480 files in `raw/LP480/` | `may-input/index.h5` |
| [lp480-prepare](config/lp480-prepare.json) | LP480 index and raw data | `may-input/products/<job>.h5` |
| [lp480-calibration](config/lp480-calibration.json) | Products, dated reference profiles, background, matched L2 density | `may-input/calibration.h5`, `may-input/calibration_metadata.h5` |
| [lp480-profile](config/lp480-profile.json) | Prepared LP480 campaign and beam gains | `may-profile-v1/<window>.h5` |
| [ac-decode](config/ac-decode.json) | `ac-input/campaign.h5`, raw dwells, code table | `ac-input/decoded/<dwell>.h5` |
| [ac-gated](config/ac-gated.json) | Decoded dwells and matched L2 data for density calibration | `ac-input/fits/<job>.h5` |
| [ac-joint](config/ac-joint.json) | Gated fits, decoded dwells, code table, dated reference profiles | `ac-joint/joint-fits/<job>.h5` |
| [ac-shared](config/ac-shared.json) | Same inputs as ac-joint | `ac-shared-v1/shared-windows/<window>.h5` and `ac-shared-v1/joint-fits/<job>.h5` |
| [tristatic](config/tristatic.json) | Sanya decoded and joint fits, plus remote campaign indices, decoded dwells and accessible raw headers in the corresponding station trees | `common-volume.h5`, with site projections, magnetic and geographic velocities, temperatures and formal errors |

**LP480 preparation.** Import L2 densities with `syisr_lp480 import-l2 may-input L2_FILE...`. The supplied calibration configuration requires them. Production fitting requires pulse covariance products and a quiet receiver covariance reference with the independently measured response to changing noise power. Given a prepared quiet-covariance directory and a receiver-variation audit, `syisr_lp480 receiver-affine-reference QUIET_DIR VARIATION_AUDIT OUTPUT_DIR` writes the required `OUTPUT_DIR/background.h5`. Place that file in `may-input/` before fitting.

**Alternating-code preparation.** Create the campaign with `syisr_ac index RAW_DIR PHASE_TABLE L2_FILE ac-input`. Use absolute paths for the raw data, code table, and L2 file. Copy the code table to `ac-input/m32-reference.bc` for the joint fitters. Supply dated IRI tables under `ac-input/references/<window>.h5`. Run decode and gated fits before either full-profile stage. For tri-static analysis, prepare separate remote directories whose names begin with `DZ` and `WC`. Inspect `decode-failures/`, `fit-failures/`, `joint-failures/`, or the shared fit's `failures/` and `unsupported-windows/` when expected results are missing.

**LP480 uncertainty.** To recompute the data curvature of a saved fit using its nominal configuration:

```sh
sanya uncertainty-normal lp480-profile.json may-profile-v1/1715365800.h5 normal-1715365800.h5
```

The output contains normal matrices and profile derivatives for error propagation. The per-altitude standard deviations supplied to collaborators are a downstream product.

## Source and tests

| Change | Source |
|---|---|
| JSON fields, validation, command arguments | [config.rs](../src/sanya/config.rs), [sanya.rs](../src/bin/sanya.rs) |
| Alternating-code decoding, profile likelihood, shared fit | [decode.rs](../src/decode.rs), [fullprofile.rs](../src/fullprofile.rs), [sharedcomposition.rs](../src/sharedcomposition.rs) |
| Long-pulse range response and profile fit | [lp480.rs](../src/lp480.rs), [lp480_fit.rs](../src/lp480_fit.rs) |
| Spectra, splines, H⁺ transition | [theory.rs](../src/theory.rs), [kinetic.rs](../src/sanya/kinetic.rs), [spline.rs](../src/spline.rs), [h_transition.rs](../src/h_transition.rs) |
| Bistatic geometry and three-site fit | [tristatic.rs](../src/tristatic.rs), [tri-static executable](../src/bin/tristatic.rs) |

Run `cargo test --release --locked --all-targets` from `syisr/`. When adding a configuration field, update the corresponding JSON example and its validation.

### Annual alternating-code processing

Run `bash operations/ac_year_controller.sh /absolute/path/to/year.env` from the SYISR workspace on the Slurm host. The controller reads the observation days from `DAYS_FILE`. It schedules the Sanya fits, their uncertainties and monthly exports. `VISIT_RANKS` and `VISIT_THREADS` set the number of independent per-visit fitting processes and the CPU threads per process (defaults 32 and 2). `GATED_RANKS` sets the parallelism of the gated Sanya fits and raw decode (default 48). `MAX_TRI` and `TRI_CPUS` set the maximum number of concurrent tri-static days and CPUs per day (defaults 1 and 4).

To include tri-static observations, set `TRI_BIN` to the tri-static executable, `TRI_STEER` to the measured steering scale, `TRI_DELAYS_US` to the comma-separated Danzhou and Wenchang total-path timing offsets in microseconds, and `TRI_TIMING_STATUS` to their calibration basis. Put dated overrides in `$YEAR_ROOT/tristatic-calibration/YYYYMMDD.env`. Remote recordings are read from `$RAW_ROOT/{DZ,WC}/YYYYMMDD`. After the Sanya visit fits finish, the three-station fit uses the matched common-volume lag measurements to estimate ion velocity, ion temperature and electron temperature. It takes electron density and H⁺ fraction from the Sanya profile. Each completed observation day is linked under `$YEAR_ROOT/exports/tristatic/YYYYMM/YYYYMMDD`. Read `joint-fit.h5` for the estimates and formal errors, `geometry.txt` for the timing assumptions and `echo-delay.h5` for the measured echo offsets. An absent remote station directory is recorded as `YYYYMMDD.no-remote`.
