//! Place measured receiver power on an explicitly assumed temperature scale.
use anyhow::{ensure, Result};
use hdf5::File;
use std::collections::BTreeMap;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() == 4,
        "spade_tsys DECODED.h5 POINTING.h5 OUTPUT.h5 REFERENCE_K"
    );
    let reference: f64 = args[3].parse()?;
    ensure!(reference.is_finite() && reference > 0.);
    let decoded = File::open(&args[0])?;
    let mut by_time = BTreeMap::new();
    for name in decoded
        .member_names()?
        .into_iter()
        .filter(|s| s.starts_with("batch_"))
    {
        let g = decoded.group(&name)?;
        let times = g.dataset("end_unix_s")?.read_raw::<f64>()?;
        let noise = g.dataset("receiver_power")?.read_raw::<f64>()?;
        ensure!(times.len() == noise.len());
        for (time, power) in times.into_iter().zip(noise) {
            if time.is_finite() && power.is_finite() && power > 0. {
                by_time.insert(time.to_bits(), power);
            }
        }
    }
    let meta = File::open(&args[1])?.group("batch_0000")?;
    let times = meta.dataset("end_unix_s")?.read_raw::<f64>()?;
    let powers: Vec<_> = times
        .iter()
        .map(|time| by_time.get(&time.to_bits()).copied().unwrap_or(f64::NAN))
        .collect();
    let mut valid: Vec<_> = powers.iter().copied().filter(|x| x.is_finite()).collect();
    ensure!(
        !valid.is_empty(),
        "No matching receiver power and pointing records"
    );
    let mid = valid.len() / 2;
    let median = *valid.select_nth_unstable_by(mid, f64::total_cmp).1;
    let estimate: Vec<_> = powers.into_iter().map(|p| reference * p / median).collect();
    let out = File::create_excl(&args[2])?;
    out.new_attr::<f64>()
        .create("assumed_median_system_temperature_k")?
        .write_scalar(&reference)?;
    out.new_attr::<f64>()
        .create("median_receiver_power_adu2")?
        .write_scalar(&median)?;
    let group = out.create_group("batch_0000")?;
    for key in ["end_unix_s", "azimuth_deg", "elevation_deg"] {
        let values = meta.dataset(key)?.read_raw::<f64>()?;
        group.new_dataset_builder().with_data(&values).create(key)?;
    }
    group
        .new_dataset_builder()
        .with_data(&estimate)
        .create("estimated_system_temperature_k")?;
    println!(
        "{} of {} records with temperature estimates",
        valid.len(),
        times.len()
    );
    Ok(())
}
