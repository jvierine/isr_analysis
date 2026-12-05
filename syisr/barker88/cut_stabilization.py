"""Light edge-preserving regularization of a reconstructed physical 2D cut.

Tangential samples are in kilometres on the nonuniform model grid. The range
of the filter is gated by echo contrast, to avoid averaging cavity edges.
Temporal samples must already be aligned by eastward drift. No image resizing.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

def sample(z,mask,x,y,u,v):
 c=np.array([np.interp(v,y,np.arange(len(y)),left=-100,right=-100),np.interp(u,x,np.arange(len(x)),left=-100,right=-100)])
 m=map_coordinates(mask.astype('f4'),c,order=1,mode='constant',cval=0)
 a=map_coordinates(np.nan_to_num(z)*mask,c,order=1,mode='constant',cval=0)
 return a/np.maximum(m,1e-20),m

def ray_normals(x,y,central_uv):
 directions=np.gradient(central_uv,axis=1);directions/=np.maximum(np.linalg.norm(directions,axis=-1,keepdims=True),1e-20)
 xx,yy=np.meshgrid(x,y);_,index=cKDTree(central_uv.reshape(-1,2)).query(np.column_stack([xx.ravel(),yy.ravel()]))
 d=directions.reshape(-1,2)[index].reshape(len(y),len(x),2)
 return -d[...,1],d[...,0]

def stabilize(current,mask,neighbors,x,y,normals,halfwidth_km=6.,contrast=.18):
 # Center gets half the temporal weight; +/-30s each get one quarter.
 total=current.copy()*.5*mask;weight=.5*mask.astype('f4')
 for z,m in neighbors:
  guard=np.exp(-.5*((z-current)/contrast)**2);w=.25*m*guard
  total+=np.nan_to_num(z)*w;weight+=w
 temporal=np.where(mask,total/np.maximum(weight,1e-20),0)
 xx,yy=np.meshgrid(x,y);nu,nv=normals
 total=np.zeros_like(current);weight=np.zeros_like(current)
 for offset,wt in zip(np.linspace(-halfwidth_km,halfwidth_km,5),[.135335,.606531,1.,.606531,.135335]):
  z,m=sample(temporal,mask,x,y,xx+offset*nu,yy+offset*nv)
  guard=np.exp(-.5*((z-temporal)/contrast)**2);w=wt*m*guard
  total+=z*w;weight+=w
 return np.where(mask,total/np.maximum(weight,1e-20),0)

def bridge_small_gaps(z,mask,x,y,normals,maxgap_km=6.,contrast=.18):
 """Bridge only narrow holes bracketed by agreeing values on both sides."""
 xx,yy=np.meshgrid(x,y);nu,nv=normals;values=[];found=[]
 for sign in [-1,1]:
  value=np.zeros_like(z);seen=np.zeros_like(mask)
  for distance in [maxgap_km/2,maxgap_km]:
   a,m=sample(z,mask,x,y,xx+sign*distance*nu,yy+sign*distance*nv);take=(m>.8)&~seen;value[take]=a[take];seen|=take
  values.append(value);found.append(seen)
 fill=~mask&found[0]&found[1]&(abs(values[0]-values[1])<contrast)
 return np.where(fill,(values[0]+values[1])/2,z),mask|fill
