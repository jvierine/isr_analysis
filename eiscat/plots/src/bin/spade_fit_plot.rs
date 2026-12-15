//! Render the four standard gated ion-line fit products.
use anyhow::{ensure, Result};
use hdf5::File;
use rustplotlib::*;
use std::{fs, path::Path};

const KEYS: [&str; 4] = ["relative_density", "te_k", "ti_k", "vi_m_s"];

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        (3..=5).contains(&args.len()),
        "spade_fit_plot WINDOW_DIR OUTPUT.png UTC_LABEL [MAX_RANGE_KM] [DECODED.h5]"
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
    let limits = [[-2.8, -1.0], [0., 4000.], [0., 3000.], [-600., 600.]];
    let labels = [
        r"Relative $N_e$ ($\log_{10}$)",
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
    let mut traces = [vec![], vec![], vec![]];
    let mut calibrated = false;
    let mut nominal = false;
    if let Some(source) = source {
        for batch in source
            .member_names()?
            .into_iter()
            .filter(|x| x.starts_with("batch_"))
        {
            let g = source.group(&batch)?;
            let times = g.dataset("end_unix_s")?.read_raw::<f64>()?;
            calibrated = g.link_exists("system_temperature_k");
            let noise = g
                .dataset(if calibrated {
                    "system_temperature_k"
                } else {
                    "receiver_power"
                })?
                .read_raw::<f64>()?;
            nominal = !g.link_exists("azimuth_deg") || !g.link_exists("elevation_deg");
            let angles = if nominal {
                [vec![74.97; times.len()], vec![89.93; times.len()]]
            } else {
                [
                    g.dataset("azimuth_deg")?.read_raw::<f64>()?,
                    g.dataset("elevation_deg")?.read_raw::<f64>()?,
                ]
            };
            for (i, time) in times.into_iter().enumerate() {
                let x = (time - midnight) / 3600.;
                if x < xlim[0] || x > xlim[1] || !(noise[i] > 0. && noise[i].is_finite()) {
                    continue;
                }
                for (trace, y) in traces
                    .iter_mut()
                    .zip([noise[i], angles[0][i], angles[1][i]])
                {
                    if y.is_finite() {
                        trace.push([x, y]);
                    }
                }
            }
        }
    }
    let mut levels: Vec<f64> = traces[0].iter().map(|p| p[1]).collect();
    levels.sort_by(f64::total_cmp);
    let max = if calibrated {
        1000.
    } else if levels.is_empty() {
        1.
    } else {
        let ceiling = levels[(levels.len() - 1) * 98 / 100];
        let decade = 10_f64.powf(ceiling.log10().floor());
        (ceiling / decade).ceil() * decade
    };
    let angle_max = if traces[1].iter().any(|point| point[1] > 100.) {
        360.
    } else {
        100.
    };
    let mut axes = Axes::new(
        xlim,
        [0., max],
        "Time (UTC)",
        if calibrated {
            r"$T_{sys}$ (K)"
        } else if source.is_some() {
            r"Noise (ADU$^2$)"
        } else {
            ""
        },
    );
    axes.yticks = vec![0., max / 2., max];
    axes.secondary_y = Some(SecondaryAxis::new(
        "Az / El (deg)",
        vec![0., angle_max / 2., angle_max],
        |v| v / angle_max * max,
    )?);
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
    let names = [
        if calibrated {
            r"$T_{sys}$"
        } else if source.is_some() {
            r"Receiver noise ($T_{sys}$ unavailable)"
        } else {
            "Radar diagnostics unavailable"
        },
        if nominal { "Az (nominal)" } else { "Az" },
        if nominal { "El (nominal)" } else { "El" },
    ];
    for (i, (trace, color)) in traces
        .into_iter()
        .zip(["#047488", "#315cb0", "#b4502c"])
        .enumerate()
    {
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
