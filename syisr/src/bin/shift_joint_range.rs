//! shift_joint_range IN_JOINT_FITS_DIR OUT_DIR DELAY_US
//!
//! Range-corrected copies of syisr_joint profiles for use as initial guesses
//! (SYISR_JOINT_SEED_ROOT) after a receiver delay correction. Every gate's
//! slant range is reduced by c * DELAY_US / 2 and its altitude recomputed on
//! the job's beam; altitude edges and spline control altitudes are mapped the
//! same way. Fitted values are unchanged: only their positions move. The copies
//! record `range_shift_km` and are seeds, not results.
include!("../glibc217.rs");
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use std::path::Path;
use syisr_ac::campaign;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 4, "shift_joint_range IN_JOINT_FITS_DIR OUT_DIR DELAY_US");
    let (inp, out) = (Path::new(&a[1]), Path::new(&a[2]));
    let delay_us: f64 = a[3].parse()?;
    let dr = 299792.458 * delay_us * 1e-6 / 2.;
    std::fs::create_dir_all(out)?;
    let mut n = 0;
    for e in std::fs::read_dir(inp)? {
        let p = e?.path();
        if p.extension().is_none_or(|x| x != "h5") {
            continue;
        }
        let mut v: Value = campaign::load(&p)?;
        let el = v["job"]["el"].as_f64().context("job elevation")?;
        let shift_alt = |z: f64| campaign::altitude(campaign::range(z, el) - dr, el);
        if let Some(gates) = v["gates"].as_array_mut() {
            for g in gates {
                let r = g["range_km"].as_f64().context("gate range")? - dr;
                g["range_km"] = r.into();
                g["altitude_km"] = campaign::altitude(r, el).into();
            }
        }
        for key in ["altitude_edges_km", "control_altitude_km", "h_control_altitude_km"] {
            if let Some(list) = v[key].as_array_mut() {
                for z in list.iter_mut() {
                    if let Some(x) = z.as_f64() {
                        *z = shift_alt(x).into();
                    }
                }
            }
        }
        v["range_shift_km"] = (-dr).into();
        campaign::save(&out.join(p.file_name().unwrap()), &v)?;
        n += 1;
    }
    println!("{n} profiles shifted by {:.3} km in slant range", -dr);
    Ok(())
}
