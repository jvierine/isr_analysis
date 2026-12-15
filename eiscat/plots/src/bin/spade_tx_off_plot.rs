//! Show the signed coherent lag measured during each transmitter shutdown.
use anyhow::{ensure, Result};
use hdf5::File;
use rustplotlib::*;

fn profiles(path: &str) -> Result<(Vec<f64>, [Vec<f64>; 2], usize)> {
    let file = File::open(path)?;
    let range = file.dataset("slant_range_km")?.read_raw::<f64>()?;
    let nr = range.len();
    let mut samples = vec![[Vec::new(), Vec::new()]; nr];
    let mut count = 0;
    for name in file
        .member_names()?
        .into_iter()
        .filter(|n| n.starts_with("batch_"))
    {
        let group = file.group(&name)?;
        let tx = group.dataset("tx_power_w")?.read_raw::<f64>()?;
        let noise = group.dataset("receiver_power")?.read_raw::<f64>()?;
        let lag = [
            group.dataset("hybrid_30us_lag_real")?.read_raw::<f32>()?,
            group.dataset("hybrid_60us_lag_real")?.read_raw::<f32>()?,
        ];
        for (i, (&tx, &noise)) in tx.iter().zip(&noise).enumerate() {
            if tx != 0. || !noise.is_finite() || noise <= 0. {
                continue;
            }
            count += 1;
            for (j, values) in samples.iter_mut().enumerate() {
                for (k, series) in values.iter_mut().enumerate() {
                    let value = f64::from(lag[k][i * nr + j]) / noise * 100.;
                    if value.is_finite() {
                        series.push(value);
                    }
                }
            }
        }
    }
    ensure!(count > 0, "No usable transmitter-off records in {path}");
    let mut medians = [Vec::with_capacity(nr), Vec::with_capacity(nr)];
    for values in &mut samples {
        for (series, output) in values.iter_mut().zip(&mut medians) {
            series.sort_unstable_by(f64::total_cmp);
            let n = series.len();
            output.push(if n == 0 {
                f64::NAN
            } else {
                (series[(n - 1) / 2] + series[n / 2]) / 2.
            });
        }
    }
    Ok((range, medians, count))
}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        a.len() == 3,
        "spade_tx_off_plot EARLY_CONTROL.h5 LATE_CONTROL.h5 OUTPUT.png"
    );
    let (ranges, early, n_early) = profiles(&a[0])?;
    let (other, late, n_late) = profiles(&a[1])?;
    ensure!(ranges == other);
    let mut fig = Figure::new(IntendedUse::Custom {
        width_mm: 215.,
        font_pt: 10.,
    });
    fig.height_mm = 134.;
    fig.labels.push(Label::new(
        "EISCAT UHF · Coherent contamination with transmitter off",
        107.,
        7.,
    ));
    for (x, label, color) in [
        (
            67.,
            format!("17 Sep · 14:19–14:22 UTC ({n_early} records)"),
            "#245b9c",
        ),
        (
            156.,
            format!("18 Sep · 13:15–13:18 UTC ({n_late} records)"),
            "#ab402f",
        ),
    ] {
        let mut label = Label::new(label, x, 16.);
        label.color = color.into();
        fig.labels.push(label);
    }
    let domain = [200., 2000.];
    let limit = early
        .iter()
        .chain(&late)
        .flat_map(|v| ranges.iter().zip(v))
        .filter(|(r, v)| **r >= domain[0] && **r <= domain[1] && v.is_finite())
        .map(|(_, v)| v.abs())
        .fold(0., f64::max);
    let bound = (limit * 2.2).ceil() / 2.;
    for (k, title) in ["30 µs coherent window", "60 µs coherent window"]
        .into_iter()
        .enumerate()
    {
        let top = 28. + 48. * k as f64;
        fig.labels.push(Label::new(title, 108., top - 3.));
        let mut axes = Axes::new(
            domain,
            [-bound, bound],
            if k == 1 { "Slant range (km)" } else { "" },
            r"Normalized lag (\%)",
        );
        axes.xticks = if k == 1 {
            vec![200., 500., 1000., 1500., 2000.]
        } else {
            vec![]
        };
        let mut panel = Panel::new(Rect::new(28., top, 174., 39.), axes);
        panel.push(Layer::Line(Line::new(
            vec![[domain[0], 0.], [domain[1], 0.]],
            "#a1a9af",
        )));
        for (v, color) in [(&early[k], "#245b9c"), (&late[k], "#ab402f")] {
            let points: Vec<_> = ranges
                .iter()
                .zip(v)
                .filter(|(_, v)| v.is_finite())
                .map(|(&r, &v)| [r, v])
                .collect();
            panel.push(Layer::Line(Line::new(points, color)));
        }
        fig.panels.push(panel);
    }
    fig.save(&a[2])?;
    Ok(())
}
