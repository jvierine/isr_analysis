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
