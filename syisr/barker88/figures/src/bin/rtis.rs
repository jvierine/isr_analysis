//! Representative measured RTIs from the full88-beam sliding-window product.
use anyhow::Result;use rustplotlib::*;use std::path::Path;
#[path="../storm.rs"]mod storm;
fn main()->Result<()>{let a:Vec<_>=std::env::args().collect();let h=hdf5::File::open(&a[1])?;let out=Path::new(&a[2]);std::fs::create_dir_all(out)?;
let compare=a.get(3).is_some_and(|s|s=="compare");
let t=h.dataset("time_unix_UTC_s")?.read_raw::<f64>()?;let r=h.dataset("range_km")?.read_raw::<f64>()?;let ids=h.dataset("beam_index")?.read_raw::<i64>()?;let angles=h.dataset("beam_az_el_deg")?.read_raw::<f64>()?;let z=h.dataset("signed_snr")?.read_raw::<f32>()?;
let hour:Vec<_>=t.iter().map(|x|(x%86400.)/3600.).collect();let xe:Vec<_>=(0..=t.len()).map(|i|hour[0]-1./240.+i as f64/120.).collect();let re:Vec<_>=(0..=r.len()).map(|i|r[0]-(r[1]-r[0])/2.+i as f64*(r[1]-r[0])).collect();
let mut f=Figure::new(IntendedUse::ArticleWide);f.width_mm=400.;f.height_mm=400.;f.font_pt=10.;f.latex.font_pt=10.;f.raster_dpi=500.;f.latex.cache=out.join("latex-cache");let scale=f.scale(Scale::new([-15.,15.],Normalization::Linear,storm::palette()?)?);
for b in 0..ids.len(){let col=b%2;let row=b/2;let left=20.+col as f64*184.;let top=13.+row as f64*92.;
let mut axes=Axes::new([hour[0],hour[t.len()-1]],[100.,1100.],"UTC,13 March2023",if col==0{"Slant range (km)"}else{""});axes.xticks=vec![10.,14.,18.];axes.xticklabels=Some(vec!["10:00".into(),"14:00".into(),"18:00".into()]);axes.yticks=if col==0{vec![200.,600.,1000.]}else{vec![]};
let mut p=Panel::new(Rect::new(left,top,171.,68.),axes);let mut values=Vec::new();for j in 0..r.len(){for it in 0..t.len(){let v=z[(b*t.len()+it)*r.len()+j];values.push(if !v.is_finite(){f64::NAN}else if v>0.{10.*(v as f64).log10()}else{-15.});}}
p.pcolormesh(xe.clone(),re.clone(),values,scale)?;f.panels.push(p);f.labels.push(Label::new(format!("{} beam {}: ${:.1}^\\circ, {:.1}^\\circ$",if compare{if col==0{"Measured"}else{"Predicted"}}else{""},ids[b]+1,angles[2*b],angles[2*b+1]),left+85.,top-3.));}
f.colorbars.push(Colorbar::new(Rect::new(380.,13.,3.,344.),scale,"Signal / noise (dB)",vec![-15.,0.,15.]));let name=if compare{"measured_predicted_rtis"}else{"all88_representative_rtis"};f.save(out.join(format!("{name}.png")))?;f.save(out.join(format!("{name}.pdf")))?;Ok(())}
