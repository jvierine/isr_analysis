use anyhow::{ensure, Result};
use rustplotlib::*;
use std::{collections::BTreeMap, path::Path};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() >= 2, "expected OUTPUT PROFILE_DIRECTORY ...");
    let mut profiles = BTreeMap::new();
    let mut record_date = None;
    for directory in &args[1..] {
        for entry in std::fs::read_dir(directory)? {
            let path = entry?.path();
            if path.extension() != Some("h5".as_ref()) {
                continue;
            }
            let file = hdf5::File::open(&path)?;
            let date = file.dataset("utc_ymd")?.read_raw::<f64>()?;
            if let Some(day) = &record_date {
                ensure!(day == &date, "mixed UTC dates");
            } else {
                record_date = Some(date);
            }
            let time = file
                .dataset("record_utc_seconds_of_day")?
                .read_raw::<f64>()?;
            let slot = (time[0] / 180.).floor() as usize;
            profiles.insert(slot, path);
        }
    }
    ensure!(!profiles.is_empty(), "no fitted windows");
    let first = *profiles.first_key_value().unwrap().0;
    let last = *profiles.last_key_value().unwrap().0;
    let time_edges: Vec<_> = (first..=last + 1).map(|i| i as f64 / 20.).collect();
    let range_edges: Vec<_> = (0..=100).map(|i| i as f64 * 10.).collect();
    let nt = last - first + 1;
    let mut figure = Figure::new(IntendedUse::Custom {
        width_mm: 223.,
        font_pt: 10.,
    });
    let calibrated =
        hdf5::File::open(profiles.values().next().unwrap())?.link_exists("electron_density_m3");
    figure.height_mm = if calibrated { 258. } else { 198. };
    let date = record_date.unwrap();
    figure.labels.push(Label::new(
        format!("{:04}-{:02}-{:02} UTC", date[0], date[1], date[2]),
        102.,
        6.,
    ));
    let mut fields = vec![
        ("ion_temperature_k", "Ion temperature (K)", [0., 3500.]),
        (
            "electron_temperature_k",
            "Electron temperature (K)",
            [0., 5000.],
        ),
        (
            "spectral_velocity_m_s",
            r"Spectral velocity (m s$^{-1}$)",
            [-1000., 1000.],
        ),
    ];
    if calibrated {
        fields.insert(
            0,
            (
                "electron_density_m3",
                r"$\log_{10} N_e$ (m$^{-3}$)",
                [10., 12.],
            ),
        );
    }
    for (panel, (key, label, limits)) in fields.into_iter().enumerate() {
        let scale = figure.scale(Scale::new(
            limits,
            Normalization::Linear,
            if key == "spectral_velocity_m_s" {
                ColorMap::diverging()
            } else {
                ColorMap::storm()
            },
        )?);
        let mut grid = vec![f64::NAN; 100 * nt];
        for (&slot, path) in &profiles {
            fill(path, key, slot - first, nt, &mut grid)?;
        }
        let y = 12. + panel as f64 * 60.;
        let mut p = Panel::new(
            Rect::new(23., y, 155., 46.),
            Axes::new(
                [time_edges[0], *time_edges.last().unwrap()],
                [0., 1000.],
                "UTC hour",
                "Slant range (km)",
            ),
        );
        p.pcolormesh(time_edges.clone(), range_edges.clone(), grid, scale)?;
        figure.panels.push(p);
        figure.colorbars.push(Colorbar::new(
            Rect::new(182., y, 3., 46.),
            scale,
            label,
            vec![limits[0], (limits[0] + limits[1]) / 2., limits[1]],
        ));
    }
    figure.save(&args[0])
}

fn fill(path: &Path, key: &str, slot: usize, nt: usize, grid: &mut [f64]) -> Result<()> {
    let h = hdf5::File::open(path)?;
    let read = |name: &str| h.dataset(name)?.read_raw::<f64>();
    let altitude = read("altitude_km")?;
    let values = read(key)?;
    let bounds = read("active_bounds")?;
    let elevation = read("azimuth_elevation_deg")?[1].to_radians();
    // Invert the fitter's ray geometry at each display cell. Use the actual
    // 25 km fit boundaries; a sample-weighted range centroid is not an edge.
    for r in 0..100 {
        let center = (r as f64 + 0.5) * 10.;
        let height = (6371_f64.powi(2) + center * center + 2. * 6371. * center * elevation.sin())
            .sqrt()
            - 6371.;
        let Some(i) = altitude
            .iter()
            .position(|z| height >= z - 12.5 && height < z + 12.5)
        else {
            continue;
        };
        if bounds[i] > 0. {
            continue;
        }
        let status = h
            .dataset(&format!("gates/{}/status_utf8", altitude[i]))?
            .read_raw::<u8>()?;
        if status == b"converged" {
            let v = values[i];
            grid[r * nt + slot] = if key == "electron_density_m3" {
                let se = h
                    .dataset(&format!(
                        "gates/{}/conditional_standard_error_scaled_power_ti_te_v_h_he",
                        altitude[i]
                    ))?
                    .read_raw::<f64>()?[0]
                    * 1e11;
                if v > 0. && se.is_finite() && se / v <= 0.5 {
                    v.log10()
                } else {
                    f64::NAN
                }
            } else {
                v
            };
        }
    }
    Ok(())
}
