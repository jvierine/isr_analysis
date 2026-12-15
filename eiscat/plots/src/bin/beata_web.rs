use anyhow::{ensure, Result};
use hdf5::File;
use serde_json::json;
use std::{fs, io::Write, path::Path};

const MINUTES: usize = 1440;

fn write_grid(path: &Path, values: &[f32]) -> Result<()> {
    let mut out = std::io::BufWriter::new(fs::File::create(path)?);
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(
        args.len() == 5,
        "beata_web PROFILE_DIR PLASMA_H5 OUTPUT_DIR DATE LAG_LAYOUT"
    );
    let layout = File::open(&args[4])?;
    let radar_frequencies = layout.dataset("radar_frequency_hz")?.read_raw::<f64>()?;
    let radar_hz = radar_frequencies[0];
    ensure!(
        radar_frequencies.iter().all(|&f| f == radar_hz),
        "Mixed radar frequencies"
    );
    let out = Path::new(&args[2]);
    fs::create_dir_all(out)?;
    let profiles = fs::read_dir(&args[0])?
        .collect::<std::io::Result<Vec<_>>>()?
        .into_iter()
        .map(|entry| entry.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "h5"))
        .collect::<Vec<_>>();
    ensure!(!profiles.is_empty(), "No ion fit profiles");
    let first = File::open(&profiles[0])?;
    let altitude_edges =
        eiscat_plots::beata_altitude_edges(&first.dataset("altitude_km")?.read_raw::<f64>()?);
    let altitude: Vec<_> = altitude_edges
        .windows(2)
        .map(|p| (p[0] + p[1]) * 0.5)
        .collect();
    let mut fields = vec![vec![f32::NAN; altitude.len() * MINUTES]; 4];
    let mut diagnostics = vec![f32::NAN; 3 * MINUTES];
    for profile in profiles {
        let h = File::open(profile)?;
        let time = h.dataset("record_utc_seconds_of_day")?.read_raw::<f64>()?;
        let minute = (time[0] / 60.) as usize;
        if minute >= MINUTES {
            continue;
        }
        let pointing = h.dataset("azimuth_elevation_deg")?.read_raw::<f64>()?;
        if h.attr_names()?
            .iter()
            .any(|name| name == "system_temperature_k")
        {
            diagnostics[minute] = h.attr("system_temperature_k")?.read_scalar::<f64>()? as f32;
        }
        diagnostics[MINUTES + minute] = pointing[0].rem_euclid(360.) as f32;
        diagnostics[2 * MINUTES + minute] = pointing[1] as f32;
        let heights = h.dataset("altitude_km")?.read_raw::<f64>()?;
        for (height, result) in heights.into_iter().zip(eiscat_plots::screened_values(&h)?) {
            let Some(row) = altitude_edges
                .windows(2)
                .position(|p| (p[0]..p[1]).contains(&height))
            else {
                continue;
            };
            for (grid, value) in fields.iter_mut().zip(result) {
                grid[row * MINUTES + minute] = value as f32;
            }
        }
    }
    for (name, field) in ["ne", "ti", "te", "vi"].into_iter().zip(&fields) {
        write_grid(&out.join(format!("{name}.f32")), field)?;
    }

    write_grid(&out.join("diagnostics.f32"), &diagnostics)?;
    let plasma = File::open(&args[1])?;
    let time = plasma.dataset("utc_seconds_of_day")?.read_raw::<f64>()?;
    let band = plasma.group("band_0")?;
    let frequency = band
        .dataset("nominal_signed_frequency_hz")?
        .read_raw::<f64>()?;
    let range = band.dataset("slant_range_km")?.read_raw::<f64>()?;
    let power = band.dataset("power_native")?.read_raw::<f64>()?;
    let frequencies = frequency.len();
    ensure!(
        power.len() == time.len() * range.len() * frequencies,
        "Plasma spectrum dimensions changed"
    );
    let mut spectra = Vec::new();
    for gate in 0..range.len() {
        let mut total = vec![0.; frequencies * MINUTES];
        let mut count = vec![0u32; frequencies * MINUTES];
        for (record, seconds) in time.iter().enumerate() {
            let minute = (*seconds / 60.) as usize;
            if minute >= MINUTES {
                continue;
            }
            for channel in 0..frequencies {
                let sample = power[(record * range.len() + gate) * frequencies + channel];
                let index = channel * MINUTES + minute;
                if sample.is_finite() && sample > 0. {
                    total[index] += sample;
                    count[index] += 1;
                }
            }
        }
        let mut valid = total
            .iter()
            .zip(&count)
            .filter(|&(_, &n)| n > 0)
            .map(|(&sum, &n)| sum / f64::from(n))
            .collect::<Vec<_>>();
        ensure!(!valid.is_empty(), "No finite plasma spectra in gate");
        valid.sort_unstable_by(f64::total_cmp);
        let reference = valid[valid.len() / 2];
        let values = total
            .iter()
            .zip(count)
            .map(|(&sum, n)| (10. * (sum / f64::from(n) / reference).log10()) as f32)
            .collect::<Vec<_>>();
        let filename = format!("plasma-{gate}.f32");
        write_grid(&out.join(&filename), &values)?;
        let mut calibration = vec![f32::NAN; 3 * frequencies * MINUTES];
        if let Some(row) = altitude_edges
            .windows(2)
            .position(|p| (p[0]..p[1]).contains(&range[gate]))
        {
            for (channel, &frequency_hz) in frequency.iter().enumerate() {
                for minute in 0..MINUTES {
                    let fit_cell = row * MINUTES + minute;
                    let log_ne = f64::from(fields[0][fit_cell]);
                    let te = f64::from(fields[2][fit_cell]);
                    let ti = f64::from(fields[1][fit_cell]);
                    if !log_ne.is_finite()
                        || !te.is_finite()
                        || !ti.is_finite()
                        || !values[channel * MINUTES + minute].is_finite()
                    {
                        continue;
                    }
                    let ion_ne = 10_f64.powf(log_ne);
                    if let Ok(estimate) =
                        guisdap_core::calibration::estimate(frequency_hz, radar_hz, te, ti, ion_ne)
                    {
                        let i = 3 * (channel * MINUTES + minute);
                        calibration[i] = estimate.plasma_density_m3 as f32;
                        calibration[i + 1] = ion_ne as f32;
                        calibration[i + 2] = estimate.calibration_multiplier_ratio as f32;
                    }
                }
            }
        }
        let calibration_file = format!("calibration-{gate}.f32");
        write_grid(&out.join(&calibration_file), &calibration)?;
        spectra.push(
            json!({ "range_km": range[gate], "file": filename, "calibration": calibration_file }),
        );
    }
    let palette = |map: rustplotlib::ColorMap| {
        (0..128)
            .flat_map(|i| map.sample(f64::from(i) / 127.))
            .collect::<Vec<_>>()
    };
    fs::write(
        out.join("index.json"),
        serde_json::to_vec(&json!({
            "date": args[3].to_string_lossy(), "altitude_km": altitude,
        "altitude_edges_km": altitude_edges,
            "frequency_mhz": frequency.iter().map(|x| x * 1e-6).collect::<Vec<_>>(),
            "spectra": spectra, "minutes": MINUTES, "nominal_magic_constant": 0.70,
        "diagnostics": "diagnostics.f32",
        "palettes": {
            "storm": palette(rustplotlib::ColorMap::storm()),
            "diverging": palette(rustplotlib::ColorMap::diverging())
        }
        }))?,
    )?;
    Ok(())
}
