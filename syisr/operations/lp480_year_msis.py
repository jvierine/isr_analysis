"""NRLMSISE-00 neutral atmosphere over Sanya for every 30-minute window of a year.

Usage: lp480_year_msis.py YEAR OUTPUT.h5

Evaluates NRLMSISE-00 (pymsis version 0, as in Zhang et al. 2024,
doi:10.1029/2024JA032514) at each window midpoint above the radar
(18.3492 N, 109.6222 E) on a 10 km grid, 200-600 km. Daily F10.7, its
81-day mean and the Ap history come from pymsis' space-weather table.
The output supplies the O, N2 and O2 densities and neutral temperature that
the ion-neutral collision frequency in the along-B momentum balance needs.
"""
import argparse
from datetime import datetime, timezone

import h5py
import numpy as np
import pymsis

LAT, LON = 18.3492, 109.6222
HEIGHT = np.arange(200., 601., 10.)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("year", type=int)
    p.add_argument("output")
    a = p.parse_args()
    t0 = int(datetime(a.year, 1, 1, tzinfo=timezone.utc).timestamp())
    nt = (int(datetime(a.year + 1, 1, 1, tzinfo=timezone.utc).timestamp()) - t0) // 1800
    start = t0 + 1800 * np.arange(nt, dtype=np.int64)
    dates = (start + 900).astype("datetime64[s]")
    out = pymsis.calculate(dates, LON, LAT, HEIGHT, version=0)
    out = np.squeeze(out)  # (time, height, variable)
    assert out.shape == (nt, HEIGHT.size, len(pymsis.Variable)), out.shape
    with h5py.File(output := a.output, "w") as f:
        f["window_start_utc_s"] = start
        f["altitude_km"] = HEIGHT
        for name, var in [("n_o_m3", pymsis.Variable.O), ("n_n2_m3", pymsis.Variable.N2),
                          ("n_o2_m3", pymsis.Variable.O2), ("t_neutral_k", pymsis.Variable.TEMPERATURE)]:
            f.create_dataset(name, data=out[..., var].astype(np.float64), compression="gzip")
        f.attrs["model"] = "NRLMSISE-00 via pymsis (version=0) at window midpoints"
        f.attrs["latitude_deg"], f.attrs["longitude_deg"] = LAT, LON
        f.attrs["generator"] = "syisr/operations/lp480_year_msis.py"
    print(output, nt)


if __name__ == "__main__":
    main()
