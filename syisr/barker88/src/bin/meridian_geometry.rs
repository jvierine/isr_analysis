//! Fixed magnetic-meridian plane lookup; true WGS84 altitude, curved IGRF mapping.
use anyhow::Result;
use barker88::geometry as g;
fn main()->Result<()> {
 let a:Vec<_>=std::env::args().collect();let rank:usize=a[2].parse()?;
 let east_offset=[-150.,-75.,0.,75.,150.][rank];
 let north:Vec<f64>=(0..=280).map(|i|-700.+5.*i as f64).collect();
 let heights:Vec<f64>=(0..=200).map(|i|100.+5.*i as f64).collect();
 let origin=g::ecef(g::LAT,g::LON,0.);let [east,north_axis,up]=g::axes(g::LAT,g::LON);
 let (_,_,_,b)=g::reference()?;
 let mn=(b-up*b.dot(&up)).normalize();let me=mn.cross(&up).normalize();
 let mut uv=vec![];let mut enu=vec![];let mut error: f64=0.;
 for &h in &heights {for &n in &north {
   let base=origin+me*east_offset+mn*n;let mut z=h;
   for _ in 0..8 {let p=base+up*z;let dh=h-g::geodetic(p)[2];z+=dh;if dh.abs()<1e-8{break}}
   let p=base+up*z;enu.extend_from_slice(g::enu(p).as_slice());error=error.max((g::geodetic(p)[2]-h).abs());
   match g::map_field_line(p){Ok(q)=>uv.extend([q[0],q[1]]),Err(_)=>uv.extend([f64::NAN,f64::NAN])}
 }}
 anyhow::ensure!(error<1e-6,"altitude coordinate failed");
 let out=hdf5::File::create(format!("{}/meridian_geometry_{rank}.h5",a[1]))?;
 out.new_dataset_builder().with_data(&north).create("magnetic_north_km")?;
 out.new_dataset_builder().with_data(&heights).create("altitude_km")?;
 out.new_dataset::<f64>().shape((heights.len(),north.len(),2)).create("uv_km")?.write_raw(&uv)?;
 out.new_attr::<f64>().create("magnetic_east_offset_km")?.write_scalar(&east_offset)?;
 out.new_attr::<f64>().create("max_altitude_error_km")?.write_scalar(&error)?;
 out.new_attr::<f64>().create("magnetic_north_azimuth_deg")?.write_scalar(&mn.dot(&east).atan2(mn.dot(&north_axis)).to_degrees())?;
 out.new_dataset::<f64>().shape((heights.len(),north.len(),3)).create("enu_km")?.write_raw(&enu)?;
 if rank==0{context(&a[1])?;}
 println!("MERIDIAN {rank} offset={east_offset} altitude_error_km={error}");Ok(())
}

fn context(dir:&str)->Result<()> {
 let out=hdf5::File::create(format!("{dir}/context_geometry.h5"))?;
 let (r,u,v,b)=g::reference()?;let origin=g::enu(r);
 let [e,n,z]=g::axes(g::LAT,g::LON);
 let vecenu=|p:nalgebra::Vector3<f64>|vec![p.dot(&e),p.dot(&n),p.dot(&z)];
 for (name,p) in [("reference_enu_km",origin),("u_axis",nalgebra::Vector3::from_column_slice(&vecenu(u))),("v_axis",nalgebra::Vector3::from_column_slice(&vecenu(v))),("b_axis",nalgebra::Vector3::from_column_slice(&vecenu(b)))]{out.new_dataset_builder().with_data(p.as_slice()).create(name)?;}
 let lines=out.create_group("field_lines")?;
 for (i,offset) in [-150.,0.,150.].iter().enumerate(){
  let seed=r+u* *offset;let mut points=vec![];
  for sign in [-1.,1.] {let mut p=seed;let mut side=vec![];
   for _ in 0..250 {let h=g::geodetic(p)[2];if !(20. ..=1400.).contains(&h){break}side.push(g::enu(p));let step=sign*10.;let k1=g::bunit(p)?;let k2=g::bunit(p+k1*step/2.)?;let k3=g::bunit(p+k2*step/2.)?;let k4=g::bunit(p+k3*step)?;p+=(k1+k2*2.+k3*2.+k4)*step/6.;}
   if sign<0.{side.reverse();}else if !side.is_empty(){side.remove(0);}points.extend(side);
  }
  let data:Vec<f64>=points.iter().flat_map(|p|p.as_slice().iter().copied()).collect();lines.new_dataset::<f64>().shape((points.len(),3)).create(format!("line_{i}").as_str())?.write_raw(&data)?;
 }
 let earth=out.create_group("earth_grid")?;
 for (i,lat) in [10.,15.,20.,25.].iter().enumerate(){let data:Vec<f64>=(0..101).flat_map(|j|g::enu(g::ecef(*lat,100.+j as f64*0.2,0.)).as_slice().to_vec()).collect();earth.new_dataset::<f64>().shape((101,3)).create(format!("lat_{i}").as_str())?.write_raw(&data)?;}
 for (i,lon) in [100.,105.,110.,115.,120.].iter().enumerate(){let data:Vec<f64>=(0..101).flat_map(|j|g::enu(g::ecef(10.+j as f64*0.15,*lon,0.)).as_slice().to_vec()).collect();earth.new_dataset::<f64>().shape((101,3)).create(format!("lon_{i}").as_str())?.write_raw(&data)?;}
 Ok(())
}
