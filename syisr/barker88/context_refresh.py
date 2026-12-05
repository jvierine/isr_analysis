"""Refresh small geometry insets without recomputing scientific image rasters."""
from pathlib import Path
import os,sys,subprocess
import imageio_ffmpeg
from PIL import Image
from context_inset import inset
root=Path(sys.argv[1]);directory=root/sys.argv[2];kind=sys.argv[3]
size=(460,560) if kind=='cross' else (460,470)
position=(1930,390) if kind=='cross' else (1630,850)
context=inset(root,kind,size);png=directory/'cut_geometry_inset.png';context.save(png)
names=['epb_nominal.mp4','epb_spatial_2deg.mp4','epb_drift_inpaint.mp4'] if kind=='cross' else ['epb_magnetic_meridians.mp4']
for name in names:
 source=directory/name;temp=directory/('refresh_'+name)
 subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-hide_banner','-loglevel','error','-i',str(source),'-loop','1','-i',str(png),'-filter_complex_threads','1','-filter_complex',f'[0:v][1:v]overlay={position[0]}:{position[1]}:shortest=1','-an','-c:v','libx264','-preset','veryfast','-crf','18','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)],check=True)
 os.replace(temp,source);print('CONTEXT_REFRESHED',name,flush=True)
for path in list(directory.glob('check_*.png'))+list(directory.glob('meridian_sections_*.png')):
 image=Image.open(path).convert('RGB');image.paste(context,position);image.save(path)
