"""Three explicitly distinct along-B scientific MP4 views.

Rustplotlib supplies fixed axes and Storm. Original measurements/estimates stay
unchanged. Spatial inpainting is a visualization, not additional measurements.
Drift interpolation assumes field-line symmetry and local frozen flow with
Gaussian time weighting; it is not a full electrodynamic simulation.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import sys,os,re,subprocess
import numpy as np,h5py
from PIL import Image,ImageFont,ImageDraw
from scipy.ndimage import distance_transform_edt,gaussian_filter
from scipy.spatial import ConvexHull,Delaunay,QhullError
import imageio_ffmpeg
from context_inset import inset
root=Path(sys.argv[1]);assets=Path(sys.argv[2]);out=root/os.environ.get('SYISR_MOVIE_DIRECTORY','movies');out.mkdir(exist_ok=True)
base=Image.open(assets/'movie_axes.png').convert('RGB');assert base.size==(1920,1440),base.size
wide=Image.new('RGB',(2400,1440),'white');wide.paste(base,(0,0));wide.paste(inset(root,'cross'),(1930,390));base=wide
fontpath=next((p for p in ['/usr/share/fonts/dejavu/DejaVuSerif.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf'] if Path(p).exists()),None)
font=ImageFont.truetype(fontpath,31) if fontpath else ImageFont.load_default(size=31)
small=ImageFont.truetype(fontpath,24) if fontpath else ImageFont.load_default(size=24)
text=Path(__file__).parent.joinpath('figures/src/storm.rs').read_text()
lut=np.array([[float(v) for v in row] for row in re.findall(r'\[([0-9.]+), ([0-9.]+), ([0-9.]+)\]',text)])*255
assert len(lut)>200
with h5py.File(root/'flux_morphology.h5') as h:
    peak_matched=bool(h.attrs.get('power_peak_calibration',''));cutoff=float(h.attrs.get('minimum_background_snr',3));x=h['u_km'][()];y=h['v_km'][()];t=h['time_unix_UTC_s'][()];q=h['relative_echo'][()];support=h['measurement_support'][()]
with h5py.File(root/'expanded_coverage.h5') as h:
    assert np.array_equal(x,h['u_km'][()]) and np.array_equal(y,h['v_km'][()])
    expanded=h['support'][()]>.05
with h5py.File(root/'drift_diagnostic.h5') as h:speed=float(h.attrs['weighted_median_eastward_m_s'])/1000
constraint_mask=support>.05
with h5py.File(root/'radar_support_mask.h5') as h:
    assert np.array_equal(x,h['u_km'][()]) and np.array_equal(y,h['v_km'][()])
    mask=h['radar_mask'][()].astype(bool)
nt,ny,nx=q.shape
xx,yy=np.meshgrid(x,y);points=np.column_stack([xx.ravel(),yy.ravel()])
# Exact cell-centre raster mapping, with no smoothing of nominal model pixels.
def edges(v):return np.r_[v[0]-(v[1]-v[0])/2,(v[1:]+v[:-1])/2,v[-1]+(v[-1]-v[-2])/2]
u=-1000+(np.arange(1440)+.5)*2000/1440
v=900-(np.arange(936)+.5)*1300/936
ix=np.clip(np.searchsorted(edges(x),u)-1,0,nx-1);iy=np.clip(np.searchsorted(edges(y),v)-1,0,ny-1)
inside_x=(u>=edges(x)[0])&(u<=edges(x)[-1]);inside_y=(v>=edges(y)[0])&(v<=edges(y)[-1])
lagmaps={}
for lag in range(-10,11):
    query=x+speed*lag*30
    j=np.clip(np.searchsorted(x,query)-1,0,nx-2);f=((query-x[j])/(x[j+1]-x[j])).astype('f4')
    lagmaps[lag]=(j,f,((query>=x[0])&(query<=x[-1])),np.exp(-.5*(lag*30/120)**2))
names=['epb_nominal.mp4','epb_spatial_2deg.mp4','epb_drift_inpaint.mp4']
titles=['Nominal beam response','Artificial 2 deg beams + spatial inpainting','Drift-assisted flux-tube inpainting']
notes=['Fixed radar footprint; SNR-limited range coverage.','Spatial gap fill is interpolated, not measured.',f'Eastward drift {speed*1000:.0f} m/s; temporal window +/-5 min.']
ffmpeg=imageio_ffmpeg.get_ffmpeg_exe();writers=[]
for name in names:
    cmd=[ffmpeg,'-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','2400x1440','-r','12','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(out/name)]
    writers.append(subprocess.Popen(cmd,stdin=subprocess.PIPE))
low=h5py.File(root/'low_altitude/beam_drift_only.h5');lg=low['cross'];low_index=lg['flat_index'][()];assert tuple(lg['shape'][()])==(ny,nx)
coverage=[];validation=[]
for it in range(nt):
    known=mask[it];nom=q[it];nknown=int(known.sum())
    # Image-only nearest-seeded smooth fill within the current convex coverage
    # envelope. Artificial2degree footprints seed the expansion, then remaining
    # interior gaps are spatially interpolated. Nominal anchors never change.
    if nknown>10:
        near=distance_transform_edt(~known,return_distances=False,return_indices=True)
        filled=nom[tuple(near)];distance=np.hypot(xx-xx[tuple(near)],yy-yy[tuple(near)])
        expanded_seed=known|(expanded&(distance<=14.))
        smooth=gaussian_filter(filled,1.2)
        spatial=np.where(known,nom,smooth)
        nseed=int(expanded_seed.sum());sample=points[expanded_seed.ravel()][::max(1,nseed//10000)]
        try:
            hull=ConvexHull(sample);polygon=sample[hull.vertices]
            domain=(Delaunay(polygon).find_simplex(points)>=0).reshape(ny,nx)
        except QhullError:domain=known.copy()
        # Keep explicit artificial footprints near nominal support, while
        # interpolation bridges the interior of the supported envelope.
        domain|=expanded_seed
    else:spatial=nom.copy();domain=known.copy()
    total=np.zeros((ny,nx),dtype='f4');weight=np.zeros_like(total);valtotal=np.zeros_like(total);valweight=np.zeros_like(total)
    for lag,(j,f,valid,wt) in lagmaps.items():
        jt=it+lag
        if jt<0 or jt>=nt:continue
        m=constraint_mask[jt].astype('f4');z=q[jt]*m
        wm=(m[:,j]*(1-f)+m[:,j+1]*f)*valid[None,:]*wt
        zm=(z[:,j]*(1-f)+z[:,j+1]*f)*valid[None,:]*wt
        total+=zm;weight+=wm
        if abs(lag)>=2:valtotal+=zm;valweight+=wm
    physics=np.where(known,nom,total/np.maximum(weight,1e-20));pmask=known|(weight>.1)
    check=known&(valweight>.1)&(nom<.9)
    check.ravel()[low_index]=False
    rmse=float(np.sqrt(np.mean((valtotal[check]/valweight[check]-nom[check])**2))) if check.any() else np.nan
    lower=lg['relative_echo'][it];lower_flags=lg['support_class'][it];direct=lower_flags==3
    nom=nom.copy();nom.ravel()[low_index]=np.nan_to_num(lower);known=known.copy();known.ravel()[low_index]=direct
    spatial.ravel()[low_index]=np.nan_to_num(lower);domain.ravel()[low_index]=direct
    physics.ravel()[low_index]=np.nan_to_num(lower);pmask.ravel()[low_index]=lower_flags>0
    validation.append(rmse);coverage.append([known.mean(),domain.mean(),pmask.mean()])
    utc=datetime.fromtimestamp(float(t[it]),timezone.utc);bjt=utc+timedelta(hours=8)
    for k,(z,m) in enumerate([(nom,known),(spatial,domain),(physics,pmask)]):
        field=np.clip(z[np.ix_(iy,ix)],0,1);valid=m[np.ix_(iy,ix)]&inside_y[:,None]&inside_x[None,:]
        c=field*(len(lut)-1);ii=np.floor(c).astype(int);frac=c-ii
        rgb=np.rint(lut[ii]*(1-frac[:,:,None])+lut[np.minimum(ii+1,len(lut)-1)]*frac[:,:,None]).astype('u1');rgb[~valid]=255
        image=base.copy();image.paste(Image.fromarray(rgb),(240,240));draw=ImageDraw.Draw(image);draw.rectangle((240,240,1680,1176),outline='black',width=1)
        for line,position,ft in [(titles[k],(960,55),font),('Looking along B; flux-tube extension only above 250 km'+('; F-peak power matched' if peak_matched else ''),(960,105),font),(utc.strftime('%Y-%m-%d %H:%M:%S UTC')+' | Beijing '+bjt.strftime('%m-%d %H:%M:%S'),(960,160),small),(notes[k],(960,1325),small),(f'60 s integration;30 s steps; background SNR cutoff {cutoff:g}; relative echo',(960,1370),small)]:
            draw.text(position,line,font=ft,fill='black',anchor='mm')
        writers[k].stdin.write(image.tobytes())
        if it in [0,nt//3,nt//2,nt-1]:image.save(out/f'check_{k}_{it:05d}.png')
    if it%50==0:print('MOVIE_FRAME',it,nt,flush=True)
for writer in writers:
    writer.stdin.close();assert writer.wait()==0
with h5py.File(out/'movie_diagnostics.h5','w') as h:
    h['time_unix_UTC_s']=t;h['nominal_spatial_physics_coverage_fraction']=coverage;h['model_level_temporal_rmse']=validation
    h.attrs['flux_tube_minimum_altitude_km']=250.
    h.attrs['low_altitude_prior']=low.attrs['prior']
    h.attrs['display_geometry']='Physical radar support uses the unshifted angular/range response. Advected constraint support is retained separately for temporal interpolation.'
    h.attrs['physics_prior']='IGRF flux-tube symmetry plus fixed horizontal advection at inferred speed, Gaussian time weighting sigma120s, support window+/-300s. Nominal supported pixels remain unchanged. No electrodynamic solver.'
    h.attrs['validation']='Model-level temporal consistency only, using neighbours>=60s away to avoid directly overlapping integration windows. Not independent raw-data validation.'
    h.attrs['spatial_prior']='Artificial2degree footprint case with nearest-seeded Gaussian spatial gap interpolation in convex coverage envelope; visual interpolation, not measured response.'
    h.attrs['eastward_drift_m_s']=speed*1000
print('THREE_MP4S_COMPLETE',nt,flush=True)
