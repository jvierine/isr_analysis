"""Verify all Mother’s Day HDF5 exports retain their archived nominal fits."""
from pathlib import Path
import sys
import zipfile

import h5py
import numpy as np

export, reference, package = map(Path, sys.argv[1:])
expected = {p.name for p in reference.glob('*.h5') if p.stem.isdigit() and 1714867200 <= int(p.stem) < 1715990400}
present = {p.name for p in export.glob('*.h5') if p.stem.isdigit()}
assert len(expected) == 574, len(expected)
assert present == expected, (sorted(expected-present), sorted(present-expected))
fields = ('ne_std_m3','ti_std_k','te_std_k','velocity_los_std_m_s','h_fraction_std')
counts = dict.fromkeys(fields, 0)
velocity_f_region = []
for name in sorted(expected):
    with h5py.File(export/name) as out, h5py.File(reference/name) as original:
        assert np.array_equal(out['json_utf8'][:], original['json_utf8'][:]), name
        uncertainty = out['parameter_uncertainty']
        assert len(uncertainty) == 9, name
        for beam in uncertainty.values():
            z = beam['altitude_km'][:]
            for field in fields:
                error = beam[field][:]
                assert error.shape == z.shape and not np.isinf(error).any() and np.all(error[np.isfinite(error)] >= 0)
                counts[field] += np.isfinite(error).sum()
            velocity_f_region.extend(beam['velocity_los_std_m_s'][:][(z >= 250) & (z <= 500)])
print('Verified windows:',len(expected),'finite profile samples by parameter:',counts)
print('250–500 km LOS sigma 10th/50th/90th percentiles (m/s):',
      np.nanpercentile(velocity_f_region,[10,50,90]))
assert all(count > 0 for count in counts.values())
tmp = package.with_suffix('.partial.zip')
with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,allowZip64=True) as z:
    z.writestr('README.txt', 'Sanya, 5–17 May 2024 UTC, 30-minute nominal fits and provisional data-only local parameter standard errors.\n'
              'See parameter_uncertainty in each HDF5. Beam coordinates and nominal fit are retained.\n'
              'NaN means unavailable or locally unidentifiable. The errors assume the archived ACF working weights and fixed gain/background.\n'
              'Correlated ACF errors and nonlinear coverage are not calibrated.\n')
    for name in sorted(expected):
        z.write(export/name, 'h5/'+name)
tmp.replace(package)
