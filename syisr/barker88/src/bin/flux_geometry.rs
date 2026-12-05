//! Dated IGRF field-line map for angular quadrature of every archived pointing.
use anyhow::Result;
use barker88::geometry as g;
fn main()->Result<()> {
 let a:Vec<_>=std::env::args().collect();let input=hdf5::File::open(&a[1])?;let out=hdf5::File::create(&a[2])?;
 let rank:usize=a[3].parse()?;let size:usize=a[4].parse()?;
 let angles=input.dataset("beams_az_el_deg")?.read_raw::<f64>()?;
 let ranges:Vec<_>=(0..=177).map(|i|100.+i as f64*6.).collect();
 let table=hdf5::File::open(&a[5])?;let widths=table.dataset("one_way_fwhm_deg")?.read_raw::<f64>()?;
 let mut indices=vec![];let mut uv=vec![];let mut alt=vec![];let mut aspect=vec![];
 for ib in (rank..angles.len()/2).step_by(size){
  let az=angles[2*ib];let el=angles[2*ib+1];indices.push(ib as u64);
  for &r in &ranges {
   for (p,_) in g::beam_quadrature_with_widths(r,az,el,[widths[2*ib],widths[2*ib+1]]){
    let q=g::map_field_line(p)?;uv.extend([q[0],q[1]]);alt.push(g::geodetic(p)[2]);
    aspect.push(g::bunit(p)?.dot(&g::ray(az,el)).asin().to_degrees());
   }
  }
 }
 out.new_dataset_builder().with_data(&indices).create("beam_index")?;
 out.new_dataset_builder().with_data(&ranges).create("range_km")?;
 out.new_dataset::<f64>().shape((indices.len(),ranges.len(),9,2)).create("uv_km")?.write_raw(&uv)?;
 out.new_dataset::<f64>().shape((indices.len(),ranges.len(),9)).create("altitude_km")?.write_raw(&alt)?;
 out.new_dataset::<f64>().shape((indices.len(),ranges.len(),9)).create("aspect_from_perpendicular_deg")?.write_raw(&aspect)?;
 let (p,u,v,b)=g::reference()?;let reference:Vec<_>=[p,u,v,b].iter().flat_map(|x|x.as_slice().iter().copied()).collect();
 out.new_dataset::<f64>().shape((4,3)).create("reference_ecef_axes")?.write_raw(&reference)?;
 println!("GEOMETRY rank={rank} beams={}",indices.len());Ok(())
}
