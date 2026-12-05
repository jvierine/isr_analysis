//! Cross-field pilot reconstruction figures, native scientific raster export.
use anyhow::Result;
use rustplotlib::*;
use std::path::Path;
#[path="../storm.rs"]mod storm;
fn read(h:&hdf5::File,k:&str)->Result<Vec<f64>>{Ok(h.dataset(k)?.read_raw::<f64>()?)}
fn edges(v:&[f64])->Vec<f64>{let mut e=vec![v[0]-(v[1]-v[0])/2.];e.extend(v.windows(2).map(|p|(p[0]+p[1])/2.));e.push(v[v.len()-1]+(v[v.len()-1]-v[v.len()-2])/2.);e}

fn main()->Result<()>{
 let a:Vec<_>=std::env::args().collect();let dir=Path::new(&a[1]);let out=Path::new(&a[2]);std::fs::create_dir_all(out)?;
 let mut paths:Vec<_>=std::fs::read_dir(dir)?.filter_map(|p|p.ok()).map(|p|p.path()).filter(|p|p.extension().is_some_and(|x|x=="h5")&&p.file_name().is_some_and(|x|x.to_string_lossy().starts_with("frame_"))).collect();paths.sort();
 let mut f=Figure::new(IntendedUse::ArticleWide);f.width_mm=278.;f.height_mm=128.;f.font_pt=9.;f.latex.font_pt=9.;f.raster_dpi=500.;f.latex.cache=out.join("latex-cache");
 let scale=f.scale(Scale::new([0.,1.],Normalization::Linear,storm::palette()?)?);
 for (i,path) in paths.iter().take(3).enumerate(){let h=hdf5::File::open(path)?;let x=read(&h,"u_km")?;let y=read(&h,"v_km")?;let z=h.dataset("relative_echo")?.read_raw::<f32>()?;let w=h.dataset("measurement_support")?.read_raw::<f32>()?;
 let t=h.attr("time_unix_UTC_s")?.read_scalar::<f64>()?;let m=((t%86400.)/60.).round() as i32;
 let mut axes=Axes::new([x[0],x[x.len()-1]],[y[0],y[y.len()-1]],format!("Cross-field east (km), {:02}:{:02} UTC",m/60,m%60),if i==0{"Cross-field upward (km)"}else{""});
 axes.xticks=(-2..=2).map(|i|i as f64*200.).filter(|v|*v>=x[0]&&*v<=x[x.len()-1]).collect();axes.yticks=(-5..=6).map(|i|i as f64*100.).filter(|v|*v>=y[0]&&*v<=y[y.len()-1]).collect();
 if i>0{axes.yticks=vec![];}
 let mut p=Panel::new(Rect::new(20.+i as f64*79.,7.,72.,98.),axes);
 p.pcolormesh(edges(&x),edges(&y),z.iter().zip(w).map(|(z,w)|if w>0.05{*z as f64}else{f64::NAN}).collect(),scale)?;f.panels.push(p);}
 f.colorbars.push(Colorbar::new(Rect::new(257.,7.,3.,98.),scale,"Relative echo",vec![0.,0.5,1.]));
 f.save(out.join("flux_pilot.png"))?;f.save(out.join("flux_pilot.pdf"))?;Ok(())
}
