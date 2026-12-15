//! Plasma-line ACF extraction from the native BELLA and BEATA data blocks.
use crate::mat4;
use anyhow::{ensure, Context, Result};
use bzip2::read::BzDecoder;
use hdf5::File;
use num_complex::Complex64 as C;
use rayon::prelude::*;
use rustfft::FftPlanner;
use std::io::Read;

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
    let beata = args[0] == "beata23";
    const N: usize = 150;
    let fft = FftPlanner::<f64>::new().plan_fft_forward(N);
    let observations = args[2..]
        .par_iter()
        .map(|path| {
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
                return Ok(None);
            }
            let data = dump
                .get("d_data")
                .context("missing correlations")?
                .complex();
            let mut spectra = Vec::with_capacity(offsets.len());
            let mut scratch = vec![C::default(); fft.get_inplace_scratch_len()];
            for &start in offsets {
                ensure!(
                    start + 75 * ngates <= data.len(),
                    "truncated plasma-line block"
                );
                let mut band = Vec::with_capacity(ngates * N);
                for gate in 0..ngates {
                    let mut acf = [C::default(); N];
                    // BEATA 2.3 archives 75 consecutive lags for each range gate.
                    let sample = |lag| {
                        data[start
                            + if beata {
                                gate * 75 + lag
                            } else {
                                lag * ngates + gate
                            }]
                    };
                    acf[0].re = sample(0).re;
                    for lag in 1..75 {
                        let value = sample(lag);
                        acf[lag] = value;
                        acf[N - lag] = value.conj();
                    }
                    fft.process_with_scratch(&mut acf, &mut scratch);
                    band.extend(
                        acf[N / 2..]
                            .iter()
                            .chain(&acf[..N / 2])
                            .map(|v| v.re / meta[21]),
                    );
                }
                spectra.push(band);
            }
            let time = meta[3] * 3600. + meta[4] * 60. + meta[5];
            Ok(Some(([meta[0], meta[1], meta[2]], time, spectra)))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut observations = observations.into_iter().flatten().collect::<Vec<_>>();
    ensure!(!observations.is_empty(), "no transmitting records");
    observations.sort_by(|a, b| a.1.total_cmp(&b.1));
    let day = observations[0].0;
    let mut times = Vec::with_capacity(observations.len());
    let mut result = vec![Vec::new(); offsets.len()];
    for (date, time, spectra) in observations {
        ensure!(date == day, "mixed UTC dates");
        times.push(time);
        for (output, band) in result.iter_mut().zip(spectra) {
            output.extend(band);
        }
    }
    let out = File::create_excl(&args[1])?;
    out.new_dataset_builder()
        .with_data(&times)
        .create("utc_seconds_of_day")?;
    out.new_dataset_builder()
        .with_data(&day)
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
        if beata {
            let range_unit_km = 299_792_458. * (2. / 15.) * 1e-9 / 2.;
            let range: Vec<_> = (0..ngates)
                .map(|gate| (7176. + 4830. * gate as f64) * range_unit_km)
                .collect();
            group
                .new_dataset_builder()
                .with_data(&range)
                .create("slant_range_km")?;
        }
        group
            .new_dataset::<f64>()
            .shape((times.len(), ngates, N))
            .create("power_native")?
            .write_raw(power)?;
    }
    Ok(())
}
