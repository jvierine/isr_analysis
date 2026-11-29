"""Exclude raw-time bursts and only admit complete, uncontaminated code windows."""
import numpy as np

def intervals(mask):
    edge=np.diff(np.r_[False,np.asarray(mask,dtype=bool),False].astype('i1'))
    return np.column_stack((np.flatnonzero(edge==1),np.flatnonzero(edge==-1)))

def detect(power_2us,threshold=4.):
    p=np.asarray(power_2us,dtype='f8')
    finite=p[np.isfinite(p)&(p>0)]
    if not len(finite):raise ValueError('no usable noise floor')
    floor=float(np.median(finite))
    return (~np.isfinite(p))|(p>threshold*floor),floor

def accepted_windows(bad,ne,nt,step,bin_samples=32,guard_samples=256,edge_samples=512):
    """No partial-code estimates: reject every window intersecting guarded bursts."""
    bad=np.asarray(bad,dtype=bool);starts=np.arange((ne-nt)//step+1,dtype='i8')*step
    prefix=np.r_[0,np.cumsum(bad,dtype='i8')]
    lo=np.clip((starts-guard_samples)//bin_samples,0,len(bad))
    hi=np.clip((starts+nt+guard_samples+bin_samples-1)//bin_samples,0,len(bad))
    return (prefix[hi]==prefix[lo])&(starts>=edge_samples)&(starts+nt<=ne-edge_samples)

def guarded_clean_runs(bad,ne,bin_samples=32,guard_samples=256,edge_samples=512):
    bad_runs=intervals(bad)*bin_samples
    bad_runs[:,0]=np.maximum(0,bad_runs[:,0]-guard_samples)
    bad_runs[:,1]=np.minimum(ne,bad_runs[:,1]+guard_samples)
    clean=[];start=edge_samples
    for left,right in bad_runs:
        if left>start:clean.append((start,min(int(left),ne-edge_samples)))
        start=max(start,int(right))
    if start<ne-edge_samples:clean.append((start,ne-edge_samples))
    return np.asarray([(l,r)for l,r in clean if r>l],dtype='i8').reshape(-1,2)


def detect_stft(qi, threshold_db=20., nfft=256, hop=32):
    """Flag all raw-time bins touched by a high-SNR Hann STFT window.

    SNR is excess power divided by the per-frequency noise estimate. Estimate
    noise from the time-median exponential periodogram, corrected by ln(2).
    This assumes interference occupies fewer than half the windows per bin.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    qi = np.asarray(qi)
    voltage = qi[:, 1].astype('f4') + 1j*qi[:, 0].astype('f4')
    windows = sliding_window_view(voltage, nfft)[::hop]
    spectrum = np.fft.fft(windows*np.hanning(nfft).astype('f4'), axis=1)
    power = (spectrum.real**2+spectrum.imag**2)
    floor = np.median(power, axis=0)/np.log(2)
    floor = np.maximum(floor, np.finfo('f8').tiny)
    ratio = np.max(power/floor, axis=1)
    flagged = ratio > 1 + 10**(threshold_db/10)
    bad = np.zeros((len(qi)+hop-1)//hop, dtype=bool)
    # A flagged window contaminates every hop-sized time bin it touches.
    for shift in range((nfft+hop-1)//hop):
        indices = np.flatnonzero(flagged)+shift
        bad[indices[indices<len(bad)]] = True
    # Mark incomplete trailing support conservatively.
    last = (len(windows)-1)*hop+nfft
    bad[last//hop:] = True
    return bad, ratio
