"""Full-depth along-B cut with modest drift-aligned edge-preserving regularization.

Derived display/model product. The raw measurements, original inverse result,
beam widths and meridian250km restriction are unchanged. No independent claim
of spatial resolution or field-aligned invariance is introduced by this step.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import os,sys,re,subprocess
import numpy as np,h5py
from scipy import sparse
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
from context_inset import inset
from cut_stabilization import sample,ray_normals,stabilize,bridge_small_gaps
root=Path(sys.argv[1]);pilot=len(sys.argv)>2 and sys.argv[2]=='pilot';out=root/'stable_cut';out.mkdir(exist_ok=True)
with h5py.File(root/'flux_morphology.h5') as h:
 x=h['u_km'][()];y=h['v_km'][()];t=h['time_unix_UTC_s'][()];q=h['relative_echo'][()];support=h['measurement_support'][()]>.05
with h5py.File(root/'radar_support_mask.h5') as h:radar=h['radar_mask'][()].astype(bool)
with h5py.File(root/'flux_geometry.h5') as h:central=h['uv_km'][:,:,4,:]
with h5py.File(root/'drift_diagnostic.h5') as h:speed=float(h.attrs['weighted_median_eastward_m_s'])/1000
normals=ray_normals(x,y,central);xx,yy=np.meshgrid(x,y);nt,ny,nx=q.shape
base=Image.new('RGB',(2400,1440),'white');base.paste(Image.open(root/'movie_assets/movie_axes.png').convert('RGB'),(0,0));base.paste(inset(root,'cross'),(1930,390))
fp=next(p for p in ['/usr/share/fonts/dejavu/DejaVuSerif.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf'] if Path(p).exists());font=ImageFont.truetype(fp,31);small=ImageFont.truetype(fp,24)
lut=np.array([[float(v) for v in a] for a in re.findall(r'\[([0-9.]+), ([0-9.]+), ([0-9.]+)\]',Path(__file__).parent.joinpath('figures/src/storm.rs').read_text())])*255
maps={}
for lag in range(-10,11):
 u=x+speed*lag*30;j=np.clip(np.searchsorted(x,u)-1,0,nx-2);f=((u-x[j])/(x[j+1]-x[j])).astype('f4');maps[lag]=(j,f,(u>=x[0])&(u<=x[-1]),np.exp(-.5*(lag*30/120)**2))
def aligned(it,lag):
 j,f,ok,wt=maps[lag];m=support[it+lag].astype('f4');a=q[it+lag]*m
 den=(m[:,j]*(1-f)+m[:,j+1]*f)*ok;num=(a[:,j]*(1-f)+a[:,j+1]*f)*ok
 return num/np.maximum(den,1e-20),den,wt

def field(it):
 total=np.zeros((ny,nx),dtype='f4');weight=np.zeros_like(total);neighbors=[]
 for lag in maps:
  if not 0<=it+lag<nt:continue
  z,m,wt=aligned(it,lag);total+=z*m*wt;weight+=m*wt
  if abs(lag)==1:neighbors.append((z,m))
 original=np.where(radar[it],q[it],total/np.maximum(weight,1e-20));original_mask=radar[it]|(weight>.1)
 result=stabilize(original,original_mask,neighbors,x,y,normals)
 result,stable_mask=bridge_small_gaps(result,original_mask,x,y,normals)
 return original,original_mask,result,stable_mask

def render(it,z,mask,title):
 u=-1000+(np.arange(1440)+.5)*2000/1440;v=900-(np.arange(936)+.5)*1300/936
 # Preserve original model cells in the exported image; no raster blur.
 edges=lambda a:np.r_[a[0]-(a[1]-a[0])/2,(a[:-1]+a[1:])/2,a[-1]+(a[-1]-a[-2])/2]
 ix=np.clip(np.searchsorted(edges(x),u)-1,0,nx-1);iy=np.clip(np.searchsorted(edges(y),v)-1,0,ny-1)
 zz=np.clip(z[np.ix_(iy,ix)],0,1);valid=mask[np.ix_(iy,ix)]&(u>=x[0])[None,:]&(u<=x[-1])[None,:]&(v>=y[0])[:,None]&(v<=y[-1])[:,None]
 c=zz*(len(lut)-1);ii=np.floor(c).astype(int);f=c-ii;rgb=np.rint(lut[ii]*(1-f[...,None])+lut[np.minimum(ii+1,len(lut)-1)]*f[...,None]).astype('u1');rgb[~valid]=255
 image=base.copy();image.paste(Image.fromarray(rgb),(240,240));d=ImageDraw.Draw(image);d.rectangle((240,240,1680,1176),outline='black',width=1)
 utc=datetime.fromtimestamp(float(t[it]),timezone.utc);bjt=utc+timedelta(hours=8)
 for text,pos,ft in [(title,(960,55),font),('Looking along B; full-depth cross-field cut',(960,105),font),(utc.strftime('%Y-%m-%d %H:%M:%S UTC')+' | Beijing '+bjt.strftime('%m-%d %H:%M:%S'),(960,160),small),((f'Eastward drift {speed*1000:.0f} m/s; 3-frame stabilization; light cross-ray regularization' if 'Original' not in title else f'Eastward drift {speed*1000:.0f} m/s; original drift-filled estimate'),(960,1325),small),('60 s integrations, 30 s steps; no extra raster smoothing; relative echo',(960,1370),small)]:d.text(pos,text,font=ft,fill='black',anchor='mm')
 return image

def prediction(it,z,A):
 with h5py.File(root/'measurement_time_quadrature.h5') as h:dt=h['delta_seconds'][it];tw=h['weights'][it]
 row=np.repeat(np.arange(A.shape[0]),np.diff(A.indptr));nr=A.shape[0]//88;beam=row//nr;iy=A.indices//nx;u=x[A.indices%nx];result=np.zeros(A.shape[0])
 for k in range(2):
  query=u-speed*dt[beam,k];j=np.clip(np.searchsorted(x,query)-1,0,nx-2);f=(query-x[j])/(x[j+1]-x[j]);value=z[iy,j]*(1-f)+z[iy,j+1]*f
  result+=np.bincount(row,weights=A.data*tw[beam,k]*value,minlength=A.shape[0])
 return result

if pilot:
 A=sparse.load_npz(root/'flux_operator.npz');scores=[]
 with h5py.File(out/'pilot.h5','w') as outdata:
  for it in [379,459,689,900]:
   original,mask,result,stable_mask=field(it)
   with h5py.File(root/'flux_full_calibrated_parts'/f'frame_{it:05d}.h5') as h:observed=h['observed_relative_echo'][()].ravel();weights=h['row_weights'][()].ravel();raw_pred=h['predicted_relative_echo'][()].ravel()
   error=lambda p:np.sqrt(np.sum(weights*np.nan_to_num((p-observed)**2))/np.sum(weights))
   errors=[error(raw_pred),error(prediction(it,original,A)),error(prediction(it,result,A))];scores.append([it,*errors])
   render(it,original,mask,'Original drift-filled cut').save(out/f'before_{it:05d}.png');render(it,result,stable_mask,'Stabilized full-depth 2D cut').save(out/f'after_{it:05d}.png')
  outdata['frame_original_fit_filled_stabilized_rmse']=scores
  outdata.attrs['validation']='Weighted measurement-space fit check on four pilot frames; not independent physical validation.'
 print('STABILIZATION_PILOT',scores,flush=True)
else:
 writer=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','2400x1440','-r','12','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'epb_stabilized_full_depth.mp4')],stdin=subprocess.PIPE)
 with h5py.File(out/'stabilized_cut.h5','w') as h:
  h['u_km']=x;h['v_km']=y;h['time_unix_UTC_s']=t;zout=h.create_dataset('relative_echo',q.shape,dtype='f4',chunks=(1,ny,nx),compression='gzip',compression_opts=1);mout=h.create_dataset('supported',q.shape,dtype='u1',chunks=(1,ny,nx),compression='gzip',compression_opts=1);classes=h.create_dataset('support_class',q.shape,dtype='u1',chunks=(1,ny,nx),compression='gzip',compression_opts=1)
  h.attrs['support_classes']='0 unsupported;1 original drift-filled coverage;2 narrow agreeing cross-ray gap interpolation. Neither class is an independent local measurement.'
  h.attrs['prior']='Full-depth cross-field cut only. Original flux model retained. Drift-aligned +/-30s temporal averaging with contrast guard0.18; tangential5tap Gaussian sigma3km, halfwidth6km with contrast guard0.18. Original support retained; holes bridged only with agreeing support within6km on both sides across the ray. Meridian250km rule unchanged.'
  metrics=[];previous=None
  for it in range(nt):
   original,mask,result,stable_mask=field(it);zout[it]=np.where(stable_mask,result,np.nan);mout[it]=stable_mask;classes[it]=np.where(mask,1,np.where(stable_mask,2,0))
   if previous is not None:
    old,om,st,sm=previous;a,am=sample(old,om,x,y,xx-speed*30,yy);b,bm=sample(st,sm,x,y,xx-speed*30,yy);ok=mask&stable_mask&(am>.9)&(bm>.9)
    metrics.append([it,float(np.sqrt(np.mean((original[ok]-a[ok])**2))),float(np.sqrt(np.mean((result[ok]-b[ok])**2)))])
   previous=(original,mask,result,stable_mask);image=render(it,result,stable_mask,'Stabilized full-depth 2D cut');writer.stdin.write(image.tobytes())
   if it in [379,459,689,900]:image.save(out/f'final_{it:05d}.png')
   if it%50==0:print('STABLE_CUT_FRAME',it,nt,flush=True)
  h['frame_motion_compensated_change_before_after']=metrics;h.attrs['temporal_metric']='Motion-compensated frame-to-frame change includes actual evolution; decrease alone is not proof that removed variation was noise.'
 writer.stdin.close();assert writer.wait()==0;print('STABLE_CUT_COMPLETE',nt,flush=True)
