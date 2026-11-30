"""Render a plasma-line MP4 from every completed two-receiver minute.

Reuses saved range-Doppler products; no CUDA processing is repeated.

    python render_movie.py plan   --output OUT --movie MOVIE
    python render_movie.py frames --output OUT --movie MOVIE --shard i --shards n
    python render_movie.py encode --movie MOVIE

OUT is the processing output folder (it contains dual-channel-hour/).
The plan step freezes the frame list in MOVIE/manifest.h5 so all workers agree.
Frames use rustplotlib via the splice_channels and masked_exposure binaries.
"""
import argparse
import pathlib
import shutil
import subprocess
import time

import h5py
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CENTERS = (436000000, 444000000)


def plan(a):
    root = a.output / 'dual-channel-hour'
    times = []
    for d in sorted(root.iterdir()):
        if d.name.isdigit() and all(
                (d / str(c) / 'matched-step2us.h5').is_file() for c in CENTERS):
            times.append(int(d.name))
    if not times:
        raise SystemExit('no completed minute pairs')
    a.movie.mkdir(parents=True, exist_ok=True)
    tmp = a.movie / 'manifest.partial.h5'
    with h5py.File(tmp, 'w') as f:
        f['integration_start_utc_s'] = np.asarray(times, dtype='i8')
        f['gap_before_seconds'] = np.r_[0, np.diff(times) - 60].astype('i8')
        f.attrs.update(source=str(root), frame_count=len(times),
                       gaussian_sigma_frequency_bins=a.sigma,
                       gaussian_sigma_range_bins=a.sigma,
                       range_max_km=a.range_max, color_min_db=a.vmin)
    tmp.replace(a.movie / 'manifest.h5')
    gaps = int(np.sum(np.diff(times) - 60) // 60)
    print('PLAN', len(times), 'minutes', times[0], times[-1] + 60,
          'missing', gaps, flush=True)


def frames(a):
    with h5py.File(a.movie / 'manifest.h5') as f:
        times = f['integration_start_utc_s'][:]
        root = pathlib.Path(f.attrs['source'])
    out = a.movie / 'frames'
    out.mkdir(exist_ok=True)
    for i, t in enumerate(times):
        target = out / f'frame-{i:05}.png'
        if i % a.shards != a.shard or target.is_file():
            continue
        work = a.movie / f'minute-{t}'
        display, plots = work / 'display', work / 'plots'
        subprocess.run([str(a.bin_extract / 'splice_channels'), str(root / str(t)),
                        str(display), str(a.limits), str(a.sigma), str(a.sigma)],
                       check=True, stdout=subprocess.DEVNULL)
        subprocess.run([str(a.bin_render / 'masked_exposure'), str(display), str(plots),
                        'rf', 'video', str(a.range_max), str(a.vmin)],
                       check=True, stdout=subprocess.DEVNULL)
        tmp = target.with_suffix('.partial')
        shutil.copyfile(plots / 'profile-01-rustplotlib-preview.png', tmp)
        tmp.replace(target)
        # The display field is regenerable from the saved products.
        shutil.rmtree(display)
        print('FRAME', i, int(t), flush=True)


def encode(a):
    with h5py.File(a.movie / 'manifest.h5') as f:
        n = int(f.attrs['frame_count'])
    out = a.movie / 'frames'
    while len(list(out.glob('frame-*.png'))) < n:
        time.sleep(5)
    mp4 = a.movie / 'plasma-lines.mp4'
    subprocess.run([a.ffmpeg, '-hide_banner', '-loglevel', 'warning', '-y',
                    '-framerate', str(a.fps), '-i', str(out / 'frame-%05d.png'),
                    '-vf', 'fps=24', '-frames:v', str(n * 24 // a.fps),
                    '-c:v', 'libx264', '-preset', 'medium', '-crf', str(a.crf),
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(mp4)],
                   check=True)
    print('MOVIE', n, 'frames', mp4, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=('plan', 'frames', 'encode'))
    p.add_argument('--output', type=pathlib.Path)
    p.add_argument('--movie', type=pathlib.Path, required=True)
    p.add_argument('--limits', type=pathlib.Path,
                   help='native display file whose color_limits_db sets the shared scale')
    p.add_argument('--sigma', type=float, default=10.)
    p.add_argument('--range-max', type=float, default=500.)
    p.add_argument('--vmin', type=float, default=-0.1)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--bin-extract', type=pathlib.Path,
                   default=HERE / 'rust_extract/target/release')
    p.add_argument('--bin-render', type=pathlib.Path,
                   default=HERE / 'rust_render/target/release')
    p.add_argument('--ffmpeg', default='ffmpeg')
    p.add_argument('--fps', type=int, default=4)
    p.add_argument('--crf', type=int, default=20)
    a = p.parse_args()
    if a.step == 'plan' and a.output is None:
        p.error('plan needs --output')
    if a.step == 'frames' and a.limits is None:
        p.error('frames needs --limits')
    {'plan': plan, 'frames': frames, 'encode': encode}[a.step](a)


if __name__ == '__main__':
    main()
