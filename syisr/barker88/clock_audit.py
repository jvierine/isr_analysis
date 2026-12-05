"""Audit midnight civil-clock counter carry without modifying timestamps."""
import os
from pathlib import Path
from datetime import datetime
import struct
import numpy as np,h5py
p=Path(os.environ['DATA_ROOT']+'/L0/2023/Barker/20230313/2023_03_13_17_29_09.dat1-1-19')
bad=[];neighbors=[];previous=None
with p.open('rb') as f:
    frame=0
    while True:
        b=f.read(1024)
        if not b:break
        assert len(b)==1024 and struct.unpack_from('<I',b)[0]==0xaaaa5555
        n=struct.unpack_from('<I',b,768)[0]+1
        try:datetime(2000+b[13],b[12],b[15],b[14],b[17],b[16])
        except ValueError:
            bad.append([frame,*b[12:20]])
            if len(bad)<=12:print('BAD_CLOCK',frame,list(b[12:20]),'PREVIOUS',previous,flush=True)
        if previous is not None and (previous[2]>=24 or previous[4]>=60 or previous[5]>=60) and len(neighbors)<12:
            neighbors.append([frame,*b[12:20]])
        previous=list(b[12:20]);f.seek(n*8,1);frame+=1
print('CLOCK_AUDIT_COMPLETE','bad',len(bad),'total',frame,'NEXT',neighbors,flush=True)
with h5py.File(os.environ['OUTPUT_ROOT']+'/barker88/20230313/clock_audit.h5','w') as h:
    h['invalid_frame_and_raw_clock_bytes']=np.array(bad)
    h['following_frame_and_raw_clock_bytes']=np.array(neighbors)
    h.attrs['source']=str(p)
