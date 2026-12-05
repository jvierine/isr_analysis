"""Independent cross-beam lag diagnostic at equal mapped cross-field heights."""
from pathlib import Path
import sys,h5py,numpy as np
from scipy.signal import correlate,correlation_lags
from scipy.ndimage import gaussian_filter1d
root=Path(sys.argv[1])
with h5py.File(root/'all88_rti.h5') as h:
    t=h['time_unix_UTC_s'][()];r=h['range_km'][()];sig=h['signed_signal'][()];noise=h['decoded_noise_power'][()];actual=h['actual_mean_pulse_time_utc'][()]
with h5py.File(root/'flux_geometry.h5') as h:gr=h['range_km'][()];uv=h['uv_km'][()][:,:,4];height=h['altitude_km'][()][:,:,4]
with h5py.File(root/'flux_background.h5') as h:hb=h['height_km'][()];bg=h['range_squared_snr'][()]
use=(t%86400>=11*3600)&(t%86400<=16*3600);tu=t[use];results=[]
for level in np.arange(-150,251,25):
    series=[];us=[];ids=[]
    for b in range(88):
        order=np.argsort(uv[b,:,1]);vv=uv[b,order,1]
        if level<vv[0] or level>vv[-1]:continue
        rg=np.interp(level,vv,gr[order]);u=np.interp(level,vv,uv[b,order,0]);alt=np.interp(rg,gr,height[b])
        if not 180<alt<800:continue
        k=np.searchsorted(r,rg);k=np.clip(k,1,len(r)-1);f=(rg-r[k-1])/(r[k]-r[k-1])
        z=((1-f)*sig[:,b,k-1]+f*sig[:,b,k])/noise[:,b]*rg**2
        baseline=np.array([np.interp(alt,hb,p) for p in bg]);z/=baseline
        z=np.clip(z,0,1.1);valid=np.isfinite(z)&np.isfinite(actual[:,b])
        if valid.sum()<.8*len(t):continue
        z=np.interp(tu,actual[valid,b],z[valid]);z=1-z
        z-=gaussian_filter1d(z,100);z-=z.mean();std=np.std(z)
        if std<.04:continue
        series.append(z/std);us.append(u);ids.append(b)
    if len(series)<4:continue
    series=np.array(series);us=np.array(us);ref=np.argmin(abs(us));a=series[ref]
    for j,b in enumerate(series):
        du=us[j]-us[ref]
        if not 5<abs(du)<100:continue
        lags=correlation_lags(len(b),len(a));valid=abs(lags)<=40
        cc=correlate(b,a)/len(a);idx=np.flatnonzero(valid)[np.argmax(cc[valid])];lag=lags[idx]*30
        if abs(lag)<30 or cc[idx]<.5:continue
        speed=du*1000/lag
        if 10<speed<400:results.append([level,ids[ref],ids[j],du,lag,cc[idx],speed])
res=np.array(results).reshape(-1,7)
if len(res):
    order=np.argsort(res[:,6]);w=res[order,5]**2;v=res[order,6][np.searchsorted(np.cumsum(w),w.sum()/2)]
else:v=np.nan
with h5py.File(root/'drift_diagnostic.h5','w') as h:
    h['height_beams_separation_lag_correlation_speed']=res
    h.attrs['weighted_median_eastward_m_s']=v
    h.attrs['method']='Cross-correlate clipped depletion proxy across beams at equal IGRF-mapped v. Use actual beam mean times,30second lag grid, select eastward10--400m/s candidates only. This sign/speed selection is an explicit prior, not independent proof of drift direction.'
print('DRIFT_CANDIDATES',len(res),'MEDIAN_EAST_M_S',v,'QUANTILES',np.quantile(res[:,6],[.1,.5,.9]) if len(res) else [],flush=True)
