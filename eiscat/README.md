Run `gated_fit` with MATLAB and EISCAT GUISDAP on the MATLAB path. Supply an
extracted experiment directory, a new output directory, start and stop UTC
vectors, and an integration duration in seconds. The fit uses GUISDAP's native
range gates and writes its HDF5 plasma parameters, uncertainties and status.

For the December 2026 campaign, keep the two December 5 VHF BELLA runs separate
(08:59–13:01 and 17:29–21:44 UTC, clipped to recorded coverage). The December 4
CARES UHF BEATA run is a separate comparison (10:11–23:02 UTC). A 60 s integration
is the initial setting. Review fit status before scientific use.
