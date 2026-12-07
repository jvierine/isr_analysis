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
