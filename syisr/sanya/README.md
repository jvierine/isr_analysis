# Sanya ion-line analysis

Start here for the Sanya monostatic and Sanya–Danzhou–Wenchang common-volume fits. A JSON recipe selects the waveform, calibration, scattering theory and fit stage. A stage consumes the standard campaign HDF5 inputs. Prepared products from the alternating code and the 480 µs long pulse have different range and lag responses.

## Run a recipe

Build the Rust executables in the parent directory with an HDF5 installation available. On systems with a separate HDF5 prefix, set `HDF5_DIR` before building. Copy the example JSON files into your experiment directory and edit the relative paths there.

```sh
cargo build --release --bin sanya --bin syisr_ac --bin syisr_joint --bin syisr_shared --bin syisr_lp480 --bin tristatic
target/release/sanya check /data/sanya/may/lp480-profile.json
target/release/sanya run /data/sanya/may/lp480-profile.json
```

`check` validates the settings and prints the executable and arguments. `run` uses the recipe's directory as the working directory. Both accept absolute paths. Unknown fields and unsupported recipe versions fail validation. The launcher clears inherited experiment-specific environment overrides. Thread and MPI rank settings still apply. Keep the launcher and stage executables together. Use a fresh result directory when you change a fit. Interrupted stages can reuse a directory carrying the same recipe. Check the native failure records and the number of successful fits after running a campaign.

## Choose the waveform

| Stage | Inputs and result |
|---|---|
| [Alternating-code decode](config/ac-decode.json) | Start from an indexed campaign with its code reference and accessible raw dwells. Produces screened, signed complex lag products for each dwell. |
| [Gated AC fits](config/ac-gated.json) | Uses the decoded products and matched density reference. Provides initial profiles and empirical density gains. At least 32 bootstrap draws are required. |
| [Independent AC full profiles](config/ac-joint.json) | Fits all gates of each selected beam together. Supplies the per-beam joint fits for tri-static processing. Use zero bootstrap draws for a nominal pilot or at least 32 for resampling. |
| [Shared AC full profiles](config/ac-shared.json) | Fits a window of beams with common H⁺ composition. Uses beam-specific temperature, density and velocity profiles. |
| [LP480 index](config/lp480-index.json) and [preparation](config/lp480-prepare.json) | Read the raw headers, apply the clock and receiver-delay settings and form the lag products in the input root's `products` directory. |
| [LP480 calibration](config/lp480-calibration.json) | Requires a measured background, dated plasma reference profiles and prepared products. The example requires a matched level-2 density reference for the beam gains. |
| [LP480 full profiles](config/lp480-profile.json) | Fits all supported, calibrated beams in a window. Records beams without an empirical gain. |
| [Tri-static](config/tristatic.json) | Reads Sanya decoded products and independent joint fits plus Danzhou and Wenchang receiver inputs. Writes a common-volume HDF5 file with fitted site amplitudes, scalar temperatures, vector drift and formal errors. |

For AC, the campaign inventory is `campaign.h5` and the code reference is `m32-reference.bc`. See the [campaign guide](../README.md) for indexing, voltage masking and associating level-2 data. Supply matching dated IRI transition shapes for the sigmoid recipe. Match the decode and full-profile delay and altitude settings. For LP480 the input root contains `index.h5`, `products/`, `references/<unix-seconds>.h5`, and `background.h5`. Construct the quiet receiver reference with the same covariance convention as the science data. Import a matched L2 file with `syisr_lp480 import-l2 INPUT L2_FILE...` before calibration. Only set `require_l2` to false if an IRI density anchor is scientifically appropriate. The gain metadata identifies the reference used. Run calibration again after changing the scattering theory. A fit can use a prepared input tree directly.

## Settings that change the scientific result

**Geometry and time.** Use Unix UTC seconds for a window or select `"all"`. The positive `raw_delay_us` is subtracted once from raw arrival time. The May LP480 monostatic value is +162 µs. The AC example uses zero additional correction. Supply the value established for the specific experiment and receiver, accounting for any correction already applied to the data. Slant range is converted to altitude for each beam. The tri-static example specifies separate *total-path* delays, the 440 MHz pointing table and the 430.2 MHz carrier. Each receiver uses its own Bragg vector at the scattering volume. The lag limit is a count of 10 µs lags. The peak search width is in equivalent half-path kilometres and the detection threshold is dimensionless.

**Scattering model.** Set `brownian` to a JSON object to include near-perpendicular scattering, or `null` to use the original oblique model and aspect guard. Aspect is the angle away from perpendicular to the local field. The new model averages power over a Gaussian cut in aspect. `beam_fwhm_deg` is its effective full power width. `angle_samples` sets the quadrature order per angular interval; an interval crossing perpendicular is split there. `step_hz` is the internal quadrature step before integration over the measurement bin. The four rates are in inverse seconds. The heavy-ion rate also applies to helium when that species is enabled. The example rates and 1° width illustrate how to run the model. Determine suitable values for the selected windows and evaluate sensitivity before interpreting observed changes. Joint fits should use the same scattering configuration as the gated seed and density gain. For a common-volume analysis the single effective width and rates apply to all sites.

**Profiles and composition.** The full-profile recipes fit one scalar ion temperature and one scalar electron temperature per beam and altitude. H⁺ has a two-parameter skewed transition above a prescribed onset at 500–530 km. He⁺ is fixed to zero. The shared model holds the transition common across beams in a window. The AC spline ceiling is configurable from 1000 to 1500 km and the LP480 ceiling from 1000 to 2000 km in 5 km increments. The LP480 recipe can select more widely spaced topside knots and curvature regularization on the evaluated profiles. `previous` names an earlier stage for initialization and neighboring-window regularization when those files exist. Use a distinct output directory for each stage. Read the [full-profile fitting notes](../FULL_PROFILE.md) and HPLA Memo 112 for equations and limitations.

**Checking the result.** Compare predicted with measured real *and* imaginary lags. Check gain coverage, signal, active parameter bounds and errors for each claimed profile. Near magnetic perpendicular the answer also depends on long-lag sensitivity, the effective beam width and the prescribed collision rates. Tri-static velocity components depend on the conditioning of the three look directions. The joint tri-static fit uses Sanya density and composition as inputs. Estimates and uncertainties in the collaborator products retain the format described in HPLA Memo 111. Named-recipe HDF5 products written by the standard campaign writer carry the recipe as an additional UTF-8 byte dataset.

For an LP480 nominal result, run `sanya uncertainty-normal lp480-profile.json FIT.h5 NORMAL.h5` to reproduce its likelihood and export the normal matrix for uncertainty propagation with the same settings. The two HDF5 paths are relative to the recipe. This intermediate contains curvature information; the delivered per-parameter standard errors require the downstream propagation step.

## Where to change the implementation

- [Recipe types and validation](../src/sanya/config.rs) define the public configuration. [The launcher](../src/bin/sanya.rs) dispatches to the existing waveform programs.
- [Thermal Brownian response](../src/sanya/kinetic.rs) computes the finite-beam spectrum. [Theory selection](../src/theory.rs) joins it to the oblique model and computes the calibrated spectrum used in the likelihood.
- [AC profile construction](../src/fullprofile.rs), [LP480 profile construction](../src/lp480_fit.rs) and [tri-static analysis](../src/bin/tristatic.rs) supply the waveform response and geometry.
- [Hydrogen transition](../src/h_transition.rs), [spline basis](../src/spline.rs) and [coupled fit](../src/coupled.rs) define the profiles and their likelihood. [Rustplotlib figures](../plots/src/bin/sanya_methods.rs) evaluate the same profile and spectrum routines used by the analysis.
