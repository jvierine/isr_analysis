//! All-beam quiet F-region peak power cross-calibration diagnostics.
use anyhow::Result;use rustplotlib::*;use std::path::Path;
#[path="../storm.rs"]mod storm;
fn r(h:&hdf5::File,k:&str)->Result<Vec<f64>>{Ok(h.dataset(k)?.read_raw::<f64>()?)}
fn median(mut v:Vec<f64>)->f64{v.retain(|x|x.is_finite());v.sort_by(f64::total_cmp);v[v.len()/2]}
fn fig(out:&Path,width:f64,height:f64)->Figure{let mut f=Figure::new(IntendedUse::ArticleWide);f.width_mm=width;f.height_mm=height;f.font_pt=10.;f.latex.font_pt=10.;f.raster_dpi=400.;f.latex.cache=out.join("latex-cache");f}
fn main()->Result<()>{let a:Vec<_>=std::env::args().collect();let h=hdf5::File::open(&a[1])?;let out=Path::new(&a[2]);std::fs::create_dir_all(out)?;let heights=r(&h,"height_km")?;let gain=r(&h,"relative_power_gain")?;let azel=r(&h,"beam_az_el_deg")?;let amp=r(&h,"fitted_peak_power_proxy")?;let reference=r(&h,"common_peak_reference")?;
let norm=median(amp.iter().enumerate().map(|(j,v)|v/gain[j%88]/reference[j/88]).collect());
let before=r(&h,"normalized_median_profiles_before")?;let after=r(&h,"normalized_median_profiles_after")?;let palette=storm::palette()?;
let mut f=fig(out,220.,140.);
for i in 0..2 {let mut axes=Axes::new([-0.1,2.5],[200.,750.],"Relative peak-density proxy",if i==0{"Altitude (km)"}else{""});axes.xticks=vec![0.,1.,2.];axes.yticks=if i==0{vec![200.,300.,400.,500.,600.,700.]}else{vec![]};let left=20.+i as f64*99.;let mut p=Panel::new(Rect::new(left,12.,82.,105.),axes);
for b in 0..88 {let c=palette.sample(azel[b*2]/360.);let color=format!("#{:02x}{:02x}{:02x}",c[0],c[1],c[2]);let data=if i==0{&before}else{&after};let mut l=Line::new(heights.iter().enumerate().map(|(j,h)|[data[b*heights.len()+j]/norm,*h]).collect(),color);l.width_pt=0.45;l.opacity=0.65;p.push(Layer::Line(l));}
f.panels.push(p);f.labels.push(Label::new(if i==0{"Before"}else{"After peak matching"},left+41.,7.));}
f.save(out.join("peak_power_profiles.png"))?;f.save(out.join("peak_power_profiles.pdf"))?;
let pre=r(&h,"heldout_uncorrected_peak_ratio")?;let post=r(&h,"heldout_corrected_peak_ratio")?;let mut f=fig(out,220.,100.);
for i in 0..2 {let mut axes=Axes::new([0.,89.],[-2.5,0.6],"Beam number",if i==0{"log10 relative peak"}else{""});axes.xticks=vec![1.,20.,40.,60.,80.];axes.yticks=if i==0{vec![-2.,-1.,0.]}else{vec![]};let left=20.+i as f64*99.;let mut p=Panel::new(Rect::new(left,12.,82.,65.),axes);let data=if i==0{&pre}else{&post};
for row in data.chunks(88){let mut l=Line::new(row.iter().enumerate().map(|(b,q)|[b as f64+1.,if *q>0.{q.log10()}else{f64::NAN}]).collect(),"#336d86");l.opacity=0.18;l.width_pt=0.55;p.push(Layer::Line(l));}
f.panels.push(p);f.labels.push(Label::new(if i==0{"Held out: before"}else{"Held out: after"},left+41.,7.));}
f.save(out.join("peak_power_validation.png"))?;f.save(out.join("peak_power_validation.pdf"))?;Ok(())}
