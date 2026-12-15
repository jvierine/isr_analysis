//! Compare fixed-range returns before and after two independent receiver tests.
use anyhow::{ensure, Result};
use hdf5::File;
use rustplotlib::*;
use std::{collections::BTreeMap, path::Path};

fn read(path: &str) -> Result<(Vec<f64>, BTreeMap<u64, Vec<f64>>)> {
    let file = File::open(path)?;
    let ranges = file.dataset("slant_range_km")?.read_raw::<f64>()?;
    let mut out = BTreeMap::new();
    for key in file
        .member_names()?
        .into_iter()
        .filter(|s| s.starts_with("batch_"))
    {
        let g = file.group(&key)?;
        let time = g.dataset("end_unix_s")?.read_raw::<f64>()?;
        let noise = g.dataset("receiver_power")?.read_raw::<f64>()?;
        let lag = g.dataset("lag_real")?;
        let lags = lag.shape()[2];
        let v = lag.read_raw::<f32>()?;
        for (i, &t) in time.iter().enumerate() {
            if noise[i].is_finite() && noise[i] > 0. {
                out.insert(
                    t.to_bits(),
                    (0..ranges.len())
                        .map(|j| 1e4 * f64::from(v[(i * ranges.len() + j) * lags]) / noise[i])
                        .collect(),
                );
            }
        }
    }
    Ok((ranges, out))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() == 4,
        "spade_ghost_plot BASE.h5 REPEAT.h5 BLANKED.h5 OUTPUT.png"
    );
    let (ranges, base) = read(&args[0])?;
    let (second_ranges, repeat) = read(&args[1])?;
    let (third_ranges, blank) = read(&args[2])?;
    ensure!(ranges == second_ranges && ranges == third_ranges);
    let rows: Vec<_> = repeat
        .iter()
        .filter_map(|(time, r)| Some([base.get(time)?, r, blank.get(time)?]))
        .collect();
    ensure!(!rows.is_empty());
    let mut paths = vec![vec![]; 3];
    for (j, &r) in ranges
        .iter()
        .enumerate()
        .filter(|(_, r)| (550. ..1650.).contains(*r))
    {
        for (k, path) in paths.iter_mut().enumerate() {
            let mut values: Vec<_> = rows
                .iter()
                .map(|row| row[k][j])
                .filter(|v| v.is_finite())
                .collect();
            if values.is_empty() {
                continue;
            }
            values.sort_unstable_by(f64::total_cmp);
            let n = values.len();
            path.push([r, (values[(n - 1) / 2] + values[n / 2]) / 2.]);
        }
    }
    let mut figure = Figure::new(IntendedUse::Custom {
        width_mm: 220.,
        font_pt: 10.,
    });
    figure.height_mm = 112.;
    figure.labels.push(Label::new(
        format!(
            "EISCAT UHF · Fixed-range echo tests · {} paired records",
            rows.len()
        ),
        110.,
        7.,
    ));
    let mut panel = Panel::new(
        Rect::new(23., 25., 176., 66.),
        Axes::new(
            [550., 1650.],
            [-10., 20.],
            "Slant range (km)",
            r"Median 10 µs lag / receiver power ($	imes 10^4$)",
        ),
    );
    for (i, (points, (title, color))) in paths
        .into_iter()
        .zip([
            ("Standard", "#245b9c"),
            ("Code-repeat mean removed", "#ab402f"),
            ("Receiver bursts blanked", "#18866b"),
        ])
        .enumerate()
    {
        let mut label = Label::new(title, [42., 103., 168.][i], 17.);
        label.color = color.into();
        figure.labels.push(label);
        panel.push(Layer::Line(Line::new(points, color)));
    }
    figure.panels.push(panel);
    figure.save(Path::new(&args[3]))?;
    Ok(())
}
