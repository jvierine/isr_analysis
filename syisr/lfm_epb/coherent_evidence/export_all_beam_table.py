"""LaTeX all-beam comparison from retained HDF5; no hidden upper-density cuts."""
import sys,h5py,numpy as np
from pathlib import Path
source=Path(sys.argv[1]);target=Path(sys.argv[2])
def sci(v):
 if not np.isfinite(v):return '--'
 m,e=f'{v:.1e}'.split('e');return '$'+m+r'\times10^{'+str(int(e))+'}$'
with h5py.File(source) as h:
 data=h['summary'][()];lines=[r'\begin{tabular}{@{}rrrrrr@{}}',r'\toprule Beam & Peak $N_{e,app}$ & Median/mean & Strong cells & Minutes & $C_{\rm LP}/C_b$\\',r' & (m$^{-3}$) & at that peak & & & (quiet check)\\\midrule']
 for row in data:
  i,az,el,peak,ratio,n,mins,pp,low,sat,satp,aspect,check=row
  lines.append(f'{int(i)} & {sci(peak)} & {sci(ratio)} & {int(n)} & {int(mins)} & '+(f'{check:.3f}' if np.isfinite(check) else '--')+r'\\')
 lines.extend([r'\bottomrule',r'\end{tabular}']);target.write_text('% Exported from all-beam HDF5 summary.\n'+'\n'.join(lines)+'\n')
 print(target)
