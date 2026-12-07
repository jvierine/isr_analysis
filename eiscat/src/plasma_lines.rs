//! Plasma-line ACF extraction from the native BELLA and BEATA data blocks.
use crate::mat4;
use anyhow::{ensure, Context, Result};
use bzip2::read::BzDecoder;
use hdf5::File;
use num_complex::Complex64 as C;
use std::{f64::consts::TAU, io::Read};

pub fn run(args: &[String]) -> Result<()> {
    ensure!(
        args.len() >= 3,
        "plasma-lines bella|beata23 OUTPUT RECORD..."
    );
    let (offsets, ngates, dt, inversion, bands): (&[usize], usize, f64, f64, &[f64]) =
        match args[0].as_str() {
            "bella" => (&[14098, 28571], 5, 0.6e-6, -1., &[-5.2e6, -3.6e6]),
            "beata23" => (&[304519], 8, (4. / 15.) * 1e-6, 1., &[-3.85e6]),
            _ => anyhow::bail!("unsupported mode"),
        };
    const N: usize = 150;
    let mut times = Vec::new();
    let mut result = vec![Vec::new(); offsets.len()];
    let mut day = None;
    for path in &args[2..] {
        let mut bytes = Vec::new();
        BzDecoder::new(std::fs::File::open(path)?).read_to_end(&mut bytes)?;
        let dump = mat4::parse(&bytes)?;
        let meta = &dump.get("d_parbl").context("missing parameters")?.real;
        let name = dump.get("d_ExpInfo").context("missing experiment")?.text();
        ensure!(
            (args[0] == "bella" && name.contains("bella_lowel_1.0v"))
                || (args[0] == "beata23" && name.contains("beata_fixed_2.3u")),
            "wrong experiment"
        );
        if meta[7] <= 0. || meta[21] <= 0. {
            continue;
        }
        if let Some(date) = &day {
            ensure!(date == &meta[..3], "mixed UTC dates");
        } else {
            day = Some(meta[..3].to_vec());
        }
        let data = dump
            .get("d_data")
            .context("missing correlations")?
            .complex();
        times.push(meta[3] * 3600. + meta[4] * 60. + meta[5]);
        for (band, &start) in offsets.iter().enumerate() {
            ensure!(
                start + 75 * ngates <= data.len(),
                "truncated plasma-line block"
            );
            for gate in 0..ngates {
                for bin in 0..N {
                    let f = (bin as f64 - N as f64 / 2.) / N as f64;
                    let mut power = data[start + gate].re;
                    for lag in 1..75 {
                        power += 2.
                            * (data[start + lag * ngates + gate]
                                * C::from_polar(1., -TAU * f * lag as f64))
                            .re;
                    }
                    result[band].push(power / meta[21]);
                }
            }
        }
    }
    ensure!(!times.is_empty(), "no transmitting records");
    let out = File::create_excl(&args[1])?;
    out.new_dataset_builder()
        .with_data(&times)
        .create("utc_seconds_of_day")?;
    out.new_dataset_builder()
        .with_data(&day.unwrap())
        .create("utc_ymd")?;
    for (i, power) in result.iter().enumerate() {
        let group = out.create_group(&format!("band_{i}"))?;
        let nominal: Vec<_> = (0..N)
            .map(|j| bands[i] + inversion * (j as f64 - N as f64 / 2.) / (N as f64 * dt))
            .collect();
        group
            .new_dataset_builder()
            .with_data(&nominal)
            .create("nominal_signed_frequency_hz")?;
        group
            .new_dataset::<f64>()
            .shape((times.len(), ngates, N))
            .create("power_native")?
            .write_raw(power)?;
    }
    Ok(())
}
