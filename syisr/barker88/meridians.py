"""Meridian sections of curved flux-tube reconstruction with drift gap filling.

Geometry is five fixed ECEF planes normal to magnetic east at the 400-km
reference. Vertical coordinates are true geodetic altitude, not tangent height.
Support is inherited from cross-field constraints: it is not proof that each
point along the field line was directly observed. This is a symmetry lift.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import os,sys,re,subprocess
import numpy as np,h5py
from scipy.ndimage import map_coordinates
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
from context_inset import inset
root=Path(sys.argv[1]);out=root/os.environ.get('SYISR_MERIDIAN_DIRECTORY','meridians');out.mkdir(exist_ok=True)
base=Image.open(root/'movie_assets/meridian_axes.png').convert('RGB');assert base.size==(2400,1600),base.size
base.paste(inset(root,'meridian',(460,470)),(1630,850))
fonts=['/usr/share/fonts/dejavu/DejaVuSerif.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf']
fp=next(p for p in fonts if Path(p).exists());font=ImageFont.truetype(fp,32);small=ImageFont.truetype(fp,25)
lut=np.array([[float(v) for v in row] for row in re.findall(r'\[([0-9.]+), ([0-9.]+), ([0-9.]+)\]',Path(__file__).parent.joinpath('figures/src/storm.rs').read_text())])*255
with h5py.File(root/'flux_morphology.h5') as h:
 x=h['u_km'][()];y=h['v_km'][()];t=h['time_unix_UTC_s'][()];q=h['relative_echo'][()];support=h['measurement_support'][()]>.05
with h5py.File(root/'radar_support_mask.h5') as h:radar=h['radar_mask'][()].astype(bool)
with h5py.File(root/'drift_diagnostic.h5') as h:speed=float(h.attrs['weighted_median_eastward_m_s'])/1000
uv=[];offsets=[]
for k in range(5):
 with h5py.File(root/f'meridians/meridian_geometry_{k}.h5') as h:
  uv.append(h['uv_km'][()]);offsets.append(float(h.attrs['magnetic_east_offset_km']));north=h['magnetic_north_km'][()];alt=h['altitude_km'][()]
uv=np.array(uv);shape=uv.shape[:-1]
# Fractional array coordinates retain nonuniform adaptive model grid spacing.
def coordinates(u,v):
 cx=np.interp(u,x,np.arange(len(x)),left=-100,right=-100);cy=np.interp(v,y,np.arange(len(y)),left=-100,right=-100)
 return np.nan_to_num(np.array([cy,cx]),nan=-100.)
coords=coordinates(uv[...,0],uv[...,1]);lagmaps={}
for lag in range(-10,11):lagmaps[lag]=(coordinates(uv[...,0]+speed*lag*30,uv[...,1]),np.exp(-.5*(lag*30/120)**2))
writer=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','2400x1600','-r','12','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','18','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'epb_magnetic_meridians.mp4')],stdin=subprocess.PIPE)
product=h5py.File(out/'meridian_sections.h5','w');product['time_unix_UTC_s']=t;product['magnetic_east_offset_km']=offsets;product['magnetic_north_km']=north;product['altitude_km']=alt
values=product.create_dataset('relative_echo',(len(t),*shape),dtype='f4',chunks=(1,1,*shape[1:]),compression='gzip',compression_opts=1)
flags=product.create_dataset('support_class',(len(t),*shape),dtype='u1',chunks=(1,1,*shape[1:]),compression='gzip',compression_opts=1)
product.attrs['support_classes']='0 unsupported; 1 current-frame flux-tube support; 2 drift-inpainted flux tube. These are projected cross-field constraints, not direct local along-field measurements.'
product.attrs['geometry']='Five fixed magnetic-meridian ECEF planes normal to horizontal IGRF B cross local up at 400 km above radar. WGS84 altitude. At or above250km: trace along curved dated IGRF14 to perpendicular reference plane. Below250km: direct physical beam coordinates and horizontal eastward drift only.'
product.attrs['prior']='At or above250km only: field-aligned invariant relative echo; fixed eastward advection; Gaussian time weighting sigma120s, +/-300s. Current-frame supported estimates retained.'
product.attrs['eastward_drift_m_s']=speed*1000
low=h5py.File(root/'low_altitude/beam_drift_only.h5');lg=low['meridian'];low_index=lg['flat_index'][()];assert tuple(lg['shape'][()])==shape
product.attrs['flux_tube_minimum_altitude_km']=250.
product.attrs['low_altitude_prior']=low.attrs['prior']
product.attrs['support_classes']='0 unsupported;1 current flux-tube support;2 drift-filled flux tube;3 direct beam below250km;4 drift-filled beam below250km'
coverage=[]
for it in range(len(t)):
 known=map_coordinates(radar[it].astype('f4'),coords,order=1,mode='constant',cval=0)>.5
 nominal=map_coordinates(q[it],coords,order=1,mode='constant',cval=0)
 total=np.zeros(shape,dtype='f4');weight=np.zeros(shape,dtype='f4')
 for lag,(c,wt) in lagmaps.items():
  jt=it+lag
  if jt<0 or jt>=len(t):continue
  m=support[jt].astype('f4');weight+=wt*map_coordinates(m,c,order=1,mode='constant',cval=0)
  total+=wt*map_coordinates(q[jt]*m,c,order=1,mode='constant',cval=0)
 valid=known|(weight>.1);z=np.where(known,nominal,total/np.maximum(weight,1e-20));classes=np.where(known,1,np.where(valid,2,0)).astype('u1')
 z.ravel()[low_index]=np.nan_to_num(lg['relative_echo'][it]);classes.ravel()[low_index]=lg['support_class'][it];valid=classes>0
 assert not np.any(np.isin(classes.ravel()[low_index],[1,2]))
 values[it]=np.where(valid,z,np.nan);flags[it]=classes;coverage.append([np.isin(classes,[1,3]).mean(),np.isin(classes,[2,4]).mean()])
 im=base.copy();draw=ImageDraw.Draw(im);utc=datetime.fromtimestamp(float(t[it]),timezone.utc);bjt=utc+timedelta(hours=8)
 draw.text((1200,55),'Magnetic-meridian sections | curved field-line flux-tube inpainting',font=font,fill='black',anchor='mm')
 draw.text((1200,110),utc.strftime('%Y-%m-%d %H:%M:%S UTC')+' | Beijing '+bjt.strftime('%m-%d %H:%M:%S'),font=font,fill='black',anchor='mm')
 draw.text((1200,160),f'Eastward drift {speed*1000:.0f} m/s | 60 s integration, 30 s steps | flux-tube extension only above 250 km',font=small,fill='black',anchor='mm')
 for k in range(5):
  c=np.clip(z[k,::-1],0,1)*(len(lut)-1);ii=np.floor(c).astype(int);f=c-ii
  rgb=np.rint(lut[ii]*(1-f[...,None])+lut[np.minimum(ii+1,len(lut)-1)]*f[...,None]).astype('u1');rgb[~valid[k,::-1]]=255
  # Stipple only model-filled regions; nominal colour is unmodified beneath it.
  a,b=np.indices(valid[k].shape);stipple=np.isin(classes[k,::-1],[2,4])&(a%7==0)&(b%7==0);rgb[stipple]=(rgb[stipple].astype(float)*.45).astype('u1')
  panel=Image.fromarray(rgb).resize((700,500),Image.Resampling.NEAREST);left=160+740*(k%3);top=240+660*(k//3)
  im.paste(panel,(left,top));draw.rectangle((left,top,left+700,top+500),outline='black',width=1)
  cut_y=top+round((1100-250)/1000*500);draw.line((left,cut_y,left+700,cut_y),fill='#555555',width=1)
  draw.text((left+350,top-27),f'{chr(65+k)}: magnetic east offset {offsets[k]:+.0f} km',font=small,fill='black',anchor='mm')
 for j,line in enumerate(['Dark = depleted; stipple = drift-filled','White = insufficient support','Flux-tube extension only above 250 km.']):draw.text((1630,1340+j*42),line,font=small,fill='black')
 writer.stdin.write(im.tobytes())
 if it in [0,len(t)//3,len(t)//2,len(t)-1]:im.save(out/f'meridian_sections_{it:05d}.png')
 if it%50==0:print('MERIDIAN_FRAME',it,len(t),flush=True);product.flush()
writer.stdin.close();assert writer.wait()==0
product['current_and_inpainted_fraction']=coverage;product.close();print('MERIDIAN_MP4_COMPLETE',len(t),flush=True)
