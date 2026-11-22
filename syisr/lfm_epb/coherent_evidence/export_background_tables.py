"""Export flat-background factors and revised peak comparison from HDF5."""
from pathlib import Path
import sys,h5py,numpy as np
root=Path(sys.argv[1]);target=Path(sys.argv[2]);target.mkdir(parents=True,exist_ok=True)
def sci(v):
 m,e=f'{v:.1e}'.split('e');return '$'+m+r'\times10^{'+str(int(e))+'}$'
with h5py.File(root/'background_equalized.h5') as gain,h5py.File(root/'all_beam_assessment.h5') as old:
 rows=old['summary'][()];gains=gain['summary'][()]
 lines=[r'\begin{tabular}{@{}rrrrrr@{}}',r'\toprule Beam & $G_b$ & Peak $N_{e,app}$ & Median/mean & Strong cells & Minutes\\',r' & & (m$^{-3}$) & at that peak & & \\\midrule']
 for row,g in zip(rows,gains):
  i=int(row[0]);factor=f'{g[1]:.3f}'+(r'$^\dagger$' if not g[2] else '')
  lines.append(f'{i} & {factor} & {sci(row[3]*g[1])} & {sci(row[4])} & {int(row[5])} & {int(row[6])}'+r'\\')
 lines.extend([r'\bottomrule',r'\end{tabular}']);(target/'all_beam_table.tex').write_text('% From background_equalized and original assessment HDF5.\n'+'\n'.join(lines)+'\n')
 s=gain['horizontal_log_slopes_per100km'][()];test=s[s[:,2]==1];med=np.median(test[:,4:],axis=0);good=(gains[:,2]>0)&(gains[:,0]!=11)
 values={'gainMin':f'{gains[good,1].min():.3f}','gainMax':f'{gains[good,1].max():.3f}', 'holdBiasMax':f'{100*np.max(abs(np.expm1(gains[good,15]))):.1f}', 'holdRmsMin':f'{gains[good,16].min():.3f}','holdRmsMax':f'{gains[good,16].max():.3f}', 'eastBefore':f'{100*np.expm1(med[0]):+.1f}', 'northBefore':f'{100*np.expm1(med[1]):+.1f}', 'eastAfter':f'{100*np.expm1(med[2]):+.1f}', 'northAfter':f'{100*np.expm1(med[3]):+.1f}'}
 (target/'background_metrics.tex').write_text('% Quiet holdout diagnostic values, not confidence limits.\n'+''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in values.items()))
 print(values)
