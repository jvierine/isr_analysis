//! Display the conventional 10 µs lag as a range-corrected echo-strength map.
use anyhow::{ensure, Result};
use hdf5::File;
use rustplotlib::*;
use std::path::Path;

const BIN: f64 = 120.;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() == 3,
        "spade_ac_plot DECODED.h5 OUTPUT.png UTC_DATE_LABEL"
    );
    let src = File::open(&args[0])?;
    let ranges = src.dataset("slant_range_km")?.read_raw::<f64>()?;
    let widths = src.dataset("gate_width_km")?.read_raw::<f64>()?;
    let lags = src.dataset("lag_s")?.read_raw::<f64>()?;
    let gates = ranges.len();
    let mut times = Vec::new();
    let mut signal = Vec::new();
    for batch in src
        .member_names()?
        .into_iter()
        .filter(|s| s.starts_with("batch_"))
    {
        let group = src.group(&batch)?;
        let time = group.dataset("end_unix_s")?.read_raw::<f64>()?;
        let tx = group.dataset("tx_power_w")?.read_raw::<f64>()?;
        let noise = group.dataset("receiver_power")?.read_raw::<f64>()?;
        let real = group.dataset("lag_real")?.read_raw::<f32>()?;
        for (i, &t) in time.iter().enumerate() {
            if !(noise[i] > 0. && tx[i] > 0.) {
                continue;
            }
            times.push(t);
            for (g, &r) in ranges.iter().enumerate() {
                let a = f64::from(real[(i * gates + g) * lags.len()]);
                signal.push(a / (noise[i] * tx[i] / 1e6) * (r / 300.).powi(2));
            }
        }
    }
    ensure!(!times.is_empty());
    let start = (times[0] / BIN).floor() * BIN;
    let count = ((times[times.len() - 1] - start) / BIN) as usize + 1;
    let mut samples = vec![Vec::new(); gates * count];
    for (i, &t) in times.iter().enumerate() {
        let b = ((t - start) / BIN) as usize;
        for g in 0..gates {
            let value = signal[i * gates + g];
            if value.is_finite() {
                samples[g * count + b].push(value);
            }
        }
    }
    let image: Vec<_> = samples
        .iter_mut()
        .map(|v| {
            if v.len() < 4 {
                return f64::NAN;
            }
            let mid = v.len() / 2;
            let m = *v.select_nth_unstable_by(mid, f64::total_cmp).1;
            if m > 0. {
                m.log10()
            } else {
                f64::NAN
            }
        })
        .collect();
    let midnight = (start / 86400.).floor() * 86400.;
    let x: Vec<_> = (0..=count)
        .map(|i| (start - midnight + i as f64 * BIN) / 3600.)
        .collect();
    let mut y: Vec<_> = ranges
        .iter()
        .zip(&widths)
        .map(|(r, w)| r - w / 2.)
        .collect();
    y.push(ranges[gates - 1] + widths[gates - 1] / 2.);
    let mut figure = Figure::new(IntendedUse::Custom {
        width_mm: 206.,
        font_pt: 10.,
    });
    figure.height_mm = 155.;
    figure.labels.push(Label::new(&args[2], 103., 7.));
    figure.labels.push(Label::new(
        "Conventional alternating-code decoding · 10 µs lag",
        103.,
        14.,
    ));
    let color = figure.scale(Scale::new(
        [-3.2, -1.4],
        Normalization::Linear,
        ColorMap::inferno(),
    )?);
    for (i, ylim) in [[80., 650.], [650., 2000.]].into_iter().enumerate() {
        let top = 22. + i as f64 * 59.;
        let mut axes = Axes::new(
            [x[0], x[count]],
            ylim,
            if i == 0 { "" } else { "Time (UTC)" },
            "Slant range (km)",
        );
        axes.yticks = if i == 0 {
            vec![80., 200., 300., 400., 500., 650.]
        } else {
            vec![650., 1000., 1500., 2000.]
        };
        let interval = if x[count] - x[0] >= 4. { 180 } else { 5 };
        axes.xticks = (0..=2880)
            .step_by(interval)
            .map(|v| v as f64 / 60.)
            .filter(|v| *v >= x[0] && *v <= x[count])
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
        let mut panel = Panel::new(Rect::new(22., top, 157., 47.), axes);
        panel.pcolormesh(x.clone(), y.clone(), image.clone(), color)?;
        figure.panels.push(panel);
    }
    figure.colorbars.push(Colorbar::new(
        Rect::new(184., 22., 3., 106.),
        color,
        "Log10 range-corrected lag strength",
        vec![-3., -2.5, -2., -1.5],
    ));
    figure.save(Path::new(&args[1]))?;
    Ok(())
}
