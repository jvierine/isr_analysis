//! beam_gain_table OUT.h5 FITS_DIR...
//!
//! One constant density gain per beam from the gated fits in FITS_DIR (each
//! fit's own L2-matched calibration_gain): the median over all fits of the
//! beam, with fractional error 1.4826 x the median absolute fractional
//! deviation. Beams without matched gains are left out. Output is the
//! SYISR_GAIN_TABLE file read by syisr_joint and export_joint_beams.
include!("../glibc217.rs");
use anyhow::{ensure, Result};
use std::collections::BTreeMap;
use std::path::Path;
use syisr_ac::{campaign, fitting::Profile};

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 3, "beam_gain_table OUT.h5 FITS_DIR...");
    let mut beams: BTreeMap<(i64, i64), (f64, f64, Vec<f64>)> = BTreeMap::new();
    for dir in &a[2..] {
        for e in std::fs::read_dir(Path::new(dir))? {
            let p = e?.path();
            if p.extension().is_none_or(|x| x != "h5") {
                continue;
            }
            let Ok(v) = campaign::load::<Profile>(&p) else { continue };
            let Some(g) = v.calibration_gain.filter(|g| g.is_finite() && *g > 0.) else { continue };
            let key = ((v.job.az * 100.).round() as i64, (v.job.el * 100.).round() as i64);
            beams.entry(key).or_insert((v.job.az, v.job.el, vec![])).2.push(g);
        }
    }
    ensure!(!beams.is_empty(), "no calibrated fits");
    let (mut az, mut el, mut gain, mut err, mut n) = (vec![], vec![], vec![], vec![], vec![]);
    for (_, (baz, bel, mut g)) in beams {
        let m = median(&mut g);
        let mut dev: Vec<f64> = g.iter().map(|x| (x / m - 1.).abs()).collect();
        let e = 1.4826 * median(&mut dev);
        println!("beam az {baz:.1} el {bel:.1}: {} fits, gain {m:.4e}, fractional error {e:.3}", g.len());
        az.push(baz);
        el.push(bel);
        gain.push(m);
        err.push(e);
        n.push(g.len() as f64);
    }
    let f = hdf5::File::create(&a[1])?;
    for (name, v) in [("azimuth_deg", &az), ("elevation_deg", &el), ("gain", &gain), ("fractional_error", &err), ("fit_count", &n)] {
        f.new_dataset_builder().with_data(v.as_slice()).create(name)?;
    }
    f.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("description")?.write_scalar(
        &"Constant density gain per beam: median of the L2-matched gains of all gated fits of the beam; fractional_error is 1.4826 x median absolute fractional deviation. Ne = gain x (density-normalized power) x range^2."
            .parse::<hdf5::types::VarLenUnicode>()?,
    )?;
    Ok(())
}
