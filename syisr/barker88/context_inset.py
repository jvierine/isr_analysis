"""Small physical-geometry context for both movie families; no data inference.

ENU coordinates and field curves come from the same dated Rust IGRF geometry.
Orthographic camera is fixed. Coloured surfaces identify sections, not density.
"""
from pathlib import Path
import numpy as np,h5py
from PIL import Image,ImageDraw,ImageFont
COLORS=['#2a66a5','#469a74','#b98913','#b74e38','#8d4b96']
def inset(root,kind,size=(460,560)):
 root=Path(root);w,h=size;im=Image.new('RGB',size,'white');d=ImageDraw.Draw(im)
 fp=next(p for p in ['/usr/share/fonts/dejavu/DejaVuSerif.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf','/System/Library/Fonts/Supplemental/Times New Roman.ttf'] if Path(p).exists())
 ft=ImageFont.truetype(fp,max(16,int(w/23)));tiny=ImageFont.truetype(fp,max(14,int(w/28)))
 sx=np.array([.8,.6,0.]);sy=np.array([-.3,.4,.8660254]);scale=w/3300
 def project(p):
  p=np.asarray(p);return np.column_stack([w*.5+p@sx*scale,h*.65-p@sy*scale])
 def line(p,color,width=1):d.line([tuple(v) for v in project(p)],fill=color,width=width)
 def arrow(a,b,color):
  v=project([a,b]);d.line([tuple(x) for x in v],fill=color,width=2);delta=v[1]-v[0];delta/=max(np.linalg.norm(delta),1e-9);side=np.array([-delta[1],delta[0]])
  d.polygon([tuple(v[1]),tuple(v[1]-delta*11+side*4),tuple(v[1]-delta*11-side*4)],fill=color)
 with h5py.File(root/'meridians/context_geometry.h5') as f:
  r=f['reference_enu_km'][()];u=f['u_axis'][()];v=f['v_axis'][()];b=f['b_axis'][()]
  for a in f['earth_grid'].values():line(a[()],'#c3cbd1')
  if kind=='cross':
   corners=np.array([r+u*uu+v*vv for uu,vv in [(-1000,-400),(1000,-400),(1000,900),(-1000,900)]])
   d.polygon([tuple(p) for p in project(corners)],fill='#d6e5ed',outline='#286184',width=2)
  else:
   # Draw the actual boundary of each geodetic-altitude sampled plane.
   for k in range(5):
    with h5py.File(root/f'meridians/meridian_geometry_{k}.h5') as f2:p=f2['enu_km'][()]
    boundary=np.concatenate([p[0],p[1:,-1],p[-1,-2::-1],p[-2:0:-1,0],p[0,:1]])
    line(boundary,COLORS[k],2)
    tip=project([p[-1,-1]])[0];label=(w*(.13+.18*k),65)
    d.line([tuple(tip),(label[0],label[1]+22)],fill=COLORS[k],width=1)
    d.text(label,chr(65+k),font=ft,fill=COLORS[k],anchor='mt')
  for a in f['field_lines'].values():line(a[()],'#46505a',2)
  view=b if kind=='cross' else -np.array([b[1],-b[0],0.])/np.hypot(b[0],b[1])
  arrow(r-view*450,r,'#111111')
  origin=np.zeros(3);s=project([origin])[0];d.ellipse((s[0]-4,s[1]-4,s[0]+4,s[1]+4),fill='black');d.text((s[0]+8,s[1]+3),'SYISR',font=tiny,fill='black')
  arrow(origin,origin+np.array([450.,0.,0.]),'#657786');arrow(origin,origin+np.array([0.,450.,0.]),'#657786')
  for p,label in [(np.array([500.,0.,0.]),'E'),(np.array([0.,500.,0.]),'N')]:d.text(tuple(project([p])[0]),label,font=tiny,fill='#46505a')
 d.rectangle((0,h-120,w,h),fill='white')
 d.text((w/2,15),'Cut geometry',font=ft,fill='black',anchor='mt')
 if kind=='cross':
  text=['Plane perpendicular to B','Through SYISR zenith at 400 km','Arrow: view along B','Curves: dated IGRF field lines']
 else:text=['A: -150   B: -75   C: 0 km','D: +75   E: +150 km magnetic east','View from magnetic east','Curves: dated IGRF field lines']
 for i,s in enumerate(text):d.text((w/2,h-100+25*i),s,font=tiny,fill='black',anchor='mm')
 return im
