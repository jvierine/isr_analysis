//! Render the four standard gated ion-line fit products.
use anyhow::{ensure, Result};
use hdf5::File;
use rustplotlib::*;
use std::{fs, path::Path};

const KEYS: [&str; 4] = ["relative_density", "te_k", "ti_k", "vi_m_s"];

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        (3..=4).contains(&args.len()),
        "spade_fit_plot WINDOW_DIR OUTPUT.png UTC_LABEL [MAX_RANGE_KM]"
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
        width_mm: 246.,
        font_pt: 9.,
    });
    figure.height_mm = 155.;
    figure.labels.push(Label::new(&args[2], 123., 7.));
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
        let left = 18. + i.rem_euclid(2) as f64 * 118.;
        let up = 19. + (i / 2) as f64 * 65.;
        let mut axes = Axes::new(
            [x[0], x[bins]],
            [80., top],
            if i >= 2 { "Time (UTC)" } else { "" },
            if i % 2 == 0 { "Slant range (km)" } else { "" },
        );
        axes.yticks = [80., 200., 400., 600., 1000., 1500., 2000.]
            .into_iter()
            .filter(|r| *r <= top)
            .collect();
        if i >= 2 {
            let interval = if x[bins] - x[0] >= 4. { 180 } else { 5 };
            axes.xticks = (0..=2880)
                .step_by(interval)
                .map(|v| v as f64 / 60.)
                .filter(|v| *v >= x[0] && *v <= x[bins])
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
        } else {
            axes.xticks = vec![];
        }
        let mut panel = Panel::new(Rect::new(left, up, 85., 51.), axes);
        panel.pcolormesh(x.clone(), y.clone(), values, scale)?;
        figure.panels.push(panel);
        figure.colorbars.push(Colorbar::new(
            Rect::new(left + 87., up, 2., 51.),
            scale,
            labels[i],
            vec![lo, (lo + hi) / 2., hi],
        ));
    }
    figure.save(Path::new(&args[1]))?;
    println!("{n} retained fits in {} time windows", paths.len());
    Ok(())
}
