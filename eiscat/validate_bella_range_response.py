"""Offline validation of gate coverage with the recorded BELLA range kernels."""
import argparse
import h5py
import numpy as np
from scipy.io import loadmat

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("init_mat")
parser.add_argument("output_h5")
args = parser.parse_args()

m = loadmat(args.init_mat, squeeze_me=True,
            variable_names=["lpg_wr","lpg_h","lpg_w","lpg_nt","lpg_dt","lpg_lag","lpg_bcs","lpg_code","lpg_bac","p_dtau"])
wr = m["lpg_wr"].tocsc()
unit = float(m["p_dtau"]) * 299792458 / 2e9
height = lambda r: np.sqrt(6371.**2 + r*r + 6371.*r) - 6371.
groups = np.flatnonzero((m["lpg_bcs"]==115) & (m["lpg_code"]==1) &
                        ((m["lpg_lag"]>0) | (m["lpg_bac"]==0)))
edges = np.arange(0, 901, .25)
z = (edges[:-1]+edges[1:])/2
path = args.output_h5
with h5py.File(path,"w") as out:
    out.attrs["description"] = "Equal-weight lag-group spatial response using BELLA lpg_wr; fixed ion-line shape, no fitted plasma parameter resolution implied."
    out["altitude_km"] = z
    for center in [200,475,550,650,725]:
        print("Altitude",center)
        for width in [25,50]:
            profiles=[]
            for g in groups:
                r=(m["lpg_h"][g]+np.arange(m["lpg_nt"][g])*float(m["lpg_dt"][g]))*unit
                r = r[np.abs(height(r)-center)<width/2]
                if not len(r): continue
                w=wr[:,g].tocoo()
                weights=w.data
                if weights.sum()<=0: continue
                dz=height(r[:,None]+(w.row[None,:]+1-m["lpg_h"][g])*unit)
                mass=np.broadcast_to(weights/(weights.sum()*len(r)),dz.shape)
                profiles.append(np.histogram(dz.ravel(),edges,weights=mass.ravel())[0])
            profile=np.mean(profiles,axis=0)
            quantile=np.interp([.1,.9],np.cumsum(np.maximum(profile,0))/np.maximum(profile,0).sum(),z)
            layer=np.exp(-.5*((z-center)/(20./2.35482))**2)
            retention=(profile*layer).sum()
            print(width, "km", "central 80% width",round(quantile[1]-quantile[0],1),
                  "20 km layer retained",round(100*retention,1))
            grp=out.create_group(f"{center}km/{width}km")
            grp["response"]=profile
            grp.attrs["central_80_percent_width_km"] = quantile[1]-quantile[0]
            grp.attrs["injected_20_km_layer_peak_retention"] = retention
print(path)
