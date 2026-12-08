use anyhow::{ensure, Result};
use rustplotlib::*;
use std::{collections::BTreeMap, path::Path};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() >= 2, "expected OUTPUT PROFILE_DIRECTORY ...");
    let cadence: usize = std::env::var("EISCAT_WINDOW_SECONDS")
        .unwrap_or_else(|_| "180".into())
        .parse()?;
    ensure!(
        cadence > 0 && 86400 % cadence == 0,
        "Invalid integration duration"
    );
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
            let slot = (time[0] / cadence as f64).floor() as usize;
            profiles.insert(slot, path);
        }
    }
    ensure!(!profiles.is_empty(), "no fitted windows");
    let full_day = std::env::var("EISCAT_FULL_UTC_DAY").as_deref() == Ok("1");
    let (first, last) = if full_day {
        (0, 86400 / cadence - 1)
    } else {
        (
            *profiles.first_key_value().unwrap().0,
            *profiles.last_key_value().unwrap().0,
        )
    };
    let time_edges: Vec<_> = (first..=last + 1)
        .map(|i| i as f64 * cadence as f64 / 3600.)
        .collect();
    let first_profile = hdf5::File::open(profiles.values().next().unwrap())?;
    let vhf = (first_profile
        .dataset("azimuth_elevation_deg")?
        .read_raw::<f64>()?[1]
        - 30.)
        .abs()
        < 0.05;
    let (lo, hi, step) = if vhf {
        (137.5, ray_height(1338., 30_f64.to_radians()), 25.)
    } else {
        (50., 600., 10.)
    };
    let mut range_edges: Vec<_> = (0..=((hi - lo) / step) as usize)
        .map(|i| lo + i as f64 * step)
        .collect();
    if vhf {
        *range_edges.last_mut().unwrap() = hi;
    }
    let low_gates =
        vhf && first_profile.link_exists("msis_observed_f107_81day_previous_day_and_daily_ap");
    if low_gates {
        range_edges.splice(..0, [80., 90., 112.5]);
    }
    let lo = range_edges[0];
    let nr = range_edges.len() - 1;
    let nt = last - first + 1;
    let mut figure = Figure::new(IntendedUse::Custom {
        width_mm: 252.,
        font_pt: 10.,
    });
    let calibrated =
        hdf5::File::open(profiles.values().next().unwrap())?.link_exists("electron_density_m3");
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
    if std::env::var("EISCAT_TEMPERATURES_ONLY").as_deref() == Ok("1") {
        fields.retain(|(key, _, _)| matches!(*key, "electron_temperature_k" | "ion_temperature_k"));
        fields.swap(0, 1);
    }
    let panel_count = fields.len();
    figure.height_mm = 32. + 51. * panel_count as f64;
    for (panel, (key, label, limits)) in fields.into_iter().enumerate() {
        let colors = if key == "spectral_velocity_m_s" {
            ColorMap::diverging()
        } else {
            ColorMap::storm()
        };
        let muted = ColorMap::new(
            (0..256)
                .map(|i| {
                    colors
                        .sample(i as f64 / 255.)
                        .map(|v| 0.55 * v as f64 / 255. + 0.45 * 0.69)
                })
                .collect(),
        )?;
        let scale = figure.scale(Scale::new(limits, Normalization::Linear, colors)?);
        let flagged_scale = figure.scale(Scale::new(limits, Normalization::Linear, muted)?);
        let gray_scale = figure.scale(Scale::new(
            [0., 1.],
            Normalization::Linear,
            ColorMap::new(vec![[0.82; 3]; 2])?,
        )?);
        let mut grid = vec![f64::NAN; nr * nt];
        let mut flagged = grid.clone();
        let mut unavailable = grid.clone();
        for (&slot, path) in &profiles {
            fill(
                path,
                key,
                slot - first,
                nt,
                &range_edges,
                vhf,
                &mut grid,
                &mut flagged,
                &mut unavailable,
            )?;
        }
        let y = 12. + panel as f64 * 51.;
        let bottom = panel + 1 == panel_count;
        let mut axes = Axes::new(
            [time_edges[0], *time_edges.last().unwrap()],
            [lo, hi],
            if bottom { "UTC hour" } else { "" },
            if vhf {
                "Altitude (km)"
            } else {
                "Slant range (km)"
            },
        );
        if !bottom {
            axes.xticks.clear();
        } else if full_day {
            axes.xticks = (0..=8).map(|i| (3 * i) as f64).collect();
        }
        if low_gates {
            axes.yticks = vec![80., 150., 250., 350., 450., 550., 650., 750.];
        } else if vhf && panel_count == 2 {
            axes.yticks = vec![150., 250., 350., 450., 550., 650., 750.];
        }
        let mut p = Panel::new(Rect::new(23., y, 155., 46.), axes);
        p.pcolormesh(
            time_edges.clone(),
            range_edges.clone(),
            unavailable,
            gray_scale,
        )?;
        p.pcolormesh(
            time_edges.clone(),
            range_edges.clone(),
            flagged,
            flagged_scale,
        )?;
        p.pcolormesh(time_edges.clone(), range_edges.clone(), grid, scale)?;
        if vhf {
            let x = time_edges[nt];
            let dx = (x - time_edges[0]) * 0.014;
            for range in [160., 300., 450., 600., 750., 900., 1050., 1200., 1338.] {
                let altitude = ray_height(range, 30_f64.to_radians());
                if altitude < lo || altitude > hi + 1e-8 {
                    continue;
                }
                p.push(Layer::Line(Line::new(
                    vec![[x - dx, altitude], [x, altitude]],
                    "#323232",
                )));
                figure.labels.push(Label::new(
                    format!("{range:.0}"),
                    183.,
                    y + 46. * (hi - altitude) / (hi - lo),
                ));
            }
            let mut label = Label::new("Slant range (km)", 195., y + 23.);
            label.rotation = -90.;
            figure.labels.push(label);
        }
        figure.panels.push(p);
        figure.colorbars.push(Colorbar::new(
            Rect::new(if vhf { 205. } else { 182. }, y, 3., 46.),
            scale,
            label,
            vec![limits[0], (limits[0] + limits[1]) / 2., limits[1]],
        ));
    }
    figure.labels.push(Label::new(
        "Muted: uncertain fit. Gray: gate without a finite estimate.",
        124.,
        figure.height_mm - 3.,
    ));
    figure.save(&args[0])
}

fn ray_height(range: f64, elevation: f64) -> f64 {
    (6371_f64.powi(2) + range * range + 2. * 6371. * range * elevation.sin()).sqrt() - 6371.
}

fn fill(
    path: &Path,
    key: &str,
    slot: usize,
    nt: usize,
    edges: &[f64],
    altitude_axis: bool,
    grid: &mut [f64],
    flagged: &mut [f64],
    unavailable: &mut [f64],
) -> Result<()> {
    let h = hdf5::File::open(path)?;
    let read = |name: &str| h.dataset(name)?.read_raw::<f64>();
    let altitude = read("altitude_km")?;
    let values = read(key)?;
    let elevation = read("azimuth_elevation_deg")?[1];
    if altitude_axis {
        ensure!(
            (elevation - 30.).abs() < 0.05,
            "VHF right axis assumes 30 degree elevation"
        );
    }
    let field = match key {
        "electron_density_m3" => 0,
        "ion_temperature_k" => 1,
        "electron_temperature_k" => 2,
        _ => 3,
    };
    let mut good = Vec::new();
    for (i, z) in altitude.iter().enumerate() {
        let group = h.group(&format!("gates/{z}"))?;
        let status = group.dataset("status_utf8")?.read_raw::<u8>()?;
        let se = group
            .dataset("conditional_standard_error_scaled_power_ti_te_v_h_he")?
            .read_raw::<f64>()?[field];
        good.push(
            status == b"converged"
                && se.is_finite()
                && (!(field == 1 || field == 2) || *z >= 150. || se <= 0.5 * values[i])
                && (field != 0 || se * 1e11 <= 0.5 * values[i]),
        );
    }
    for (r, pair) in edges.windows(2).enumerate() {
        let center = (pair[0] + pair[1]) * 0.5;
        let height = if altitude_axis {
            center
        } else {
            ray_height(center, elevation.to_radians())
        };
        if !altitude_axis && !(137.5..512.5).contains(&height) {
            continue;
        }
        let index = r * nt + slot;
        let Some(i) = altitude.iter().position(|z| match *z {
            80. => (80. ..90.).contains(&height),
            100. => (90. ..112.5).contains(&height),
            750. if altitude_axis => (737.5..*edges.last().unwrap()).contains(&height),
            _ => (z - 12.5..z + 12.5).contains(&height),
        }) else {
            unavailable[index] = 0.;
            continue;
        };
        let value = if field == 0 {
            values[i].log10()
        } else {
            values[i]
        };
        if value.is_finite() {
            if good[i] {
                grid[index] = value;
            } else {
                flagged[index] = value;
            }
        } else {
            unavailable[index] = 0.;
        }
    }
    Ok(())
}
