//! Render the four standard gated ion-line fit products.
use anyhow::{ensure, Result};
use hdf5::File;
use rustplotlib::*;
use std::{fs, path::Path};

const KEYS: [&str; 4] = ["relative_density", "te_k", "ti_k", "vi_m_s"];

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        (3..=6).contains(&args.len()),
        "spade_fit_plot WINDOW_DIR OUTPUT.png UTC_LABEL [MAX_RANGE_KM] [DIAGNOSTICS.h5] [DENSITY_CALIBRATION.h5]"
    );
    let top = args
        .get(3)
        .map(|x| x.parse::<f64>())
        .transpose()?
        .unwrap_or(2000.);
    ensure!(top > 80. && top <= 2000.);
    let mut paths: Vec<_> = fs::read_dir(&args[0])?
        .filter_map(|p| p.ok().map(|x| x.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "h5"))
        .collect();
    paths.sort();
    ensure!(!paths.is_empty());
    let first = File::open(&paths[0])?;
    let start = first.attr("utc_start_unix_s")?.read_scalar::<f64>()?;
    let end = File::open(paths.last().unwrap())?
        .attr("utc_end_unix_s")?
        .read_scalar::<f64>()?;
    let step = first.attr("utc_end_unix_s")?.read_scalar::<f64>()? - start;
    let bins = ((end - start) / step).round() as usize;
    let ranges = first.dataset("slant_range_km")?.read_raw::<f64>()?;
    let calibration = args.get(5).map(File::open).transpose()?;
    let widths = first.dataset("gate_width_km")?.read_raw::<f64>()?;
    let mut grid = vec![vec![f64::NAN; bins * ranges.len()]; KEYS.len()];
    for p in &paths {
        let file = File::open(p)?;
        let bin = ((file.attr("utc_start_unix_s")?.read_scalar::<f64>()? - start) / step).round()
            as usize;
        for (i, key) in KEYS.iter().enumerate() {
            let field = file.dataset(key)?.read_raw::<f64>()?;
            for (j, mut value) in field.into_iter().enumerate() {
                if i == 0 {
                    value = value.log10();
                }
                grid[i][j * bins + bin] = value;
            }
        }
    }
    if let Some(file) = &calibration {
        let density = file.dataset("ne_m3")?;
        ensure!(density.shape() == [bins, ranges.len()]);
        ensure!(file.dataset("slant_range_km")?.read_raw::<f64>()? == ranges);
        let times = file.dataset("utc_unix_bounds")?.read_raw::<[f64; 2]>()?;
        ensure!(times
            .iter()
            .enumerate()
            .all(|(i, t)| t[0] == start + i as f64 * step && t[1] == t[0] + step));
        for (bin, row) in density
            .read_raw::<f64>()?
            .chunks_exact(ranges.len())
            .enumerate()
        {
            for (j, &value) in row.iter().enumerate() {
                if !value.is_finite() {
                    for panel in &mut grid {
                        panel[j * bins + bin] = f64::NAN;
                    }
                } else {
                    grid[0][j * bins + bin] = value.log10();
                }
            }
        }
    }
    let n = grid[0].iter().filter(|x| x.is_finite()).count();
    ensure!(n > 0, "No usable fitted gates");
    let date_origin = (start / 86400.).floor() * 86400.;
    let x: Vec<_> = (0..=bins)
        .map(|i| (start - date_origin + i as f64 * step) / 3600.)
        .collect();
    let mut y: Vec<_> = ranges
        .iter()
        .zip(&widths)
        .map(|(r, w)| r - w / 2.)
        .collect();
    y.push(ranges[ranges.len() - 1] + widths[widths.len() - 1] / 2.);
    let mut figure = Figure::new(IntendedUse::Custom {
        width_mm: 220.,
        font_pt: 9.,
    });
    figure.height_mm = 251.;
    figure.labels.push(Label::new(&args[2], 110., 7.));
    let limits = [
        if calibration.is_some() {
            [10., 12.]
        } else {
            [-2.8, -1.0]
        },
        [0., 4000.],
        [0., 3000.],
        [-600., 600.],
    ];
    let labels = [
        if calibration.is_some() {
            r"$\log_{10} N_e$ (m$^{-3}$)"
        } else {
            r"Relative $N_e$ ($\log_{10}$)"
        },
        r"$T_e$ (K)",
        r"$T_i$ (K)",
        r"$v_i$ (m/s)",
    ];
    for (i, values) in grid.into_iter().enumerate() {
        let [lo, hi] = limits[i];
        let scale = figure.scale(Scale::new(
            [lo, hi],
            Normalization::Linear,
            if i == 3 {
                ColorMap::diverging()
            } else {
                ColorMap::storm()
            },
        )?);
        let left = 22.;
        let up = 17. + i as f64 * 46.;
        let mut axes = Axes::new([x[0], x[bins]], [80., top], "", "Slant range (km)");
        axes.yticks = [80., 200., 400., 600., 1000., 1500., 2000.]
            .into_iter()
            .filter(|r| *r <= top)
            .collect();
        axes.xticks.clear();
        let mut panel = Panel::new(Rect::new(left, up, 164., 40.), axes);
        panel.pcolormesh(x.clone(), y.clone(), values, scale)?;
        figure.panels.push(panel);
        figure.colorbars.push(Colorbar::new(
            Rect::new(left + 168., up, 2., 40.),
            scale,
            labels[i],
            vec![lo, (lo + hi) / 2., hi],
        ));
    }
    let diagnostic = args.get(4).map(File::open).transpose()?;
    add_diagnostics(
        &mut figure,
        diagnostic.as_ref(),
        date_origin,
        [x[0], x[bins]],
    )?;
    figure.save(Path::new(&args[1]))?;
    println!("{n} retained fits in {} time windows", paths.len());
    Ok(())
}

fn add_diagnostics(
    figure: &mut Figure,
    source: Option<&File>,
    midnight: f64,
    xlim: [f64; 2],
) -> Result<()> {
    let assumed = source.filter(|f| {
        f.attr_names().is_ok_and(|names| {
            names
                .iter()
                .any(|n| n == "assumed_median_system_temperature_k")
        })
    });
    let assumed = assumed
        .map(|f| {
            f.attr("assumed_median_system_temperature_k")?
                .read_scalar::<f64>()
        })
        .transpose()?;
    let mut estimated = false;
    let mut traces = [vec![], vec![], vec![]];
    if let Some(source) = source {
        for batch in source
            .member_names()?
            .into_iter()
            .filter(|x| x.starts_with("batch_"))
        {
            let g = source.group(&batch)?;
            let times = g.dataset("end_unix_s")?.read_raw::<f64>()?;
            let temperature = if g.link_exists("system_temperature_k") {
                g.dataset("system_temperature_k")?.read_raw::<f64>()?
            } else if assumed.is_some() && g.link_exists("estimated_system_temperature_k") {
                estimated = true;
                g.dataset("estimated_system_temperature_k")?
                    .read_raw::<f64>()?
            } else {
                vec![f64::NAN; times.len()]
            };
            let read_angle = |name| -> Result<Vec<f64>> {
                if g.link_exists(name) {
                    Ok(g.dataset(name)?.read_raw::<f64>()?)
                } else {
                    Ok(vec![f64::NAN; times.len()])
                }
            };
            let angles = [read_angle("azimuth_deg")?, read_angle("elevation_deg")?];
            for (i, time) in times.into_iter().enumerate() {
                let x = (time - midnight) / 3600.;
                if x < xlim[0] || x > xlim[1] {
                    continue;
                }
                for (trace, y) in
                    traces
                        .iter_mut()
                        .zip([temperature[i], angles[0][i], angles[1][i]])
                {
                    if y.is_finite() {
                        trace.push([x, y]);
                    }
                }
            }
        }
    }
    let pointing = [
        stable_angle(&traces[1], true),
        stable_angle(&traces[2], false),
    ];
    let calibrated = !traces[0].is_empty();
    let max = 1000.;
    let angle_max = if traces[1].iter().any(|point| point[1] > 100.) {
        360.
    } else {
        100.
    };
    let mut axes = Axes::new(xlim, [0., max], "Time (UTC)", r"$T_{sys}$ (K)");
    axes.yticks = vec![0., max / 2., max];
    if (0..2).any(|i| pointing[i].is_none() && !traces[i + 1].is_empty()) {
        axes.secondary_y = Some(SecondaryAxis::new(
            "Az / El (deg)",
            vec![0., angle_max / 2., angle_max],
            |v| v / angle_max * max,
        )?);
    }
    let interval = if xlim[1] - xlim[0] >= 4. { 180 } else { 5 };
    axes.xticks = (0..=2880)
        .step_by(interval)
        .map(|m| f64::from(m) / 60.)
        .filter(|t| *t >= xlim[0] && *t <= xlim[1])
        .collect();
    axes.xticklabels = Some(
        axes.xticks
            .iter()
            .map(|t| {
                let m = (t * 60.).round() as usize;
                format!("{:02}:{:02}", m / 60 % 24, m % 60)
            })
            .collect(),
    );
    let mut panel = Panel::new(Rect::new(22., 207., 164., 24.), axes);
    let estimated_label =
        assumed.map(|k| format!(r"$T_{{sys}}$ estimate (median {:.0} K assumed)", k));
    let names = [
        if estimated {
            estimated_label.as_deref().unwrap()
        } else if calibrated {
            r"$T_{sys}$"
        } else if source.is_some() {
            r"$T_{sys}$ unavailable"
        } else {
            "Radar diagnostics unavailable"
        },
        "Az",
        "El",
    ];
    for (i, (trace, color)) in traces
        .into_iter()
        .zip(["#047488", "#315cb0", "#b4502c"])
        .enumerate()
    {
        if i > 0 {
            if let Some((center, span)) = pointing[i - 1] {
                let value = format!("{} {:.2}° (span {:.2}°)", names[i], center, span);
                let mut label = Label::new(value, [0., 116., 168.][i], 202.);
                label.color = color.into();
                figure.labels.push(label);
                continue;
            }
            if trace.is_empty() {
                continue;
            }
        }
        let mut start = 0;
        for end in 1..=trace.len() {
            if end != trace.len() && trace[end][0] - trace[end - 1][0] < 1. / 60. {
                continue;
            }
            let points = trace[start..end]
                .iter()
                .map(|&[x, y]| [x, if i == 0 { y } else { y / angle_max * max }])
                .collect();
            panel.push(Layer::Line(Line::new(points, color)));
            start = end;
        }
        if i == 0 || source.is_some() {
            let mut label = Label::new(names[i], [66., 137., 166.][i], 202.);
            label.color = color.into();
            figure.labels.push(label);
        }
    }
    figure.panels.push(panel);
    Ok(())
}

fn stable_angle(trace: &[[f64; 2]], circular: bool) -> Option<(f64, f64)> {
    let reference = trace.first()?[1];
    let mut values: Vec<_> = trace
        .iter()
        .map(|p| {
            if circular {
                reference + (p[1] - reference + 180.).rem_euclid(360.) - 180.
            } else {
                p[1]
            }
        })
        .collect();
    values.sort_by(f64::total_cmp);
    let span = values.last()? - values[0];
    if span > 0.25 {
        return None;
    }
    let median = values[values.len() / 2];
    Some((
        if circular {
            median.rem_euclid(360.)
        } else {
            median
        },
        span,
    ))
}
