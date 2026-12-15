//! Range and Doppler views of a measured-waveform hard-target candidate.
use anyhow::{ensure, Result};
use hdf5::File;
use rustplotlib::*;
use std::path::Path;

fn edges(x: &[f64]) -> Vec<f64> {
    let step = x[1] - x[0];
    (0..=x.len())
        .map(|i| x[0] + (i as f64 - 0.5) * step)
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() == 3,
        "spade_target_plot TARGET.h5 OUTPUT.png UTC_LABEL"
    );
    let file = File::open(&args[0])?;
    let ranges = file.dataset("slant_range_km")?.read_raw::<f64>()?;
    let frequency: Vec<_> = file
        .dataset("baseband_frequency_hz")?
        .read_raw::<f64>()?
        .into_iter()
        .map(|f| f / 1000.)
        .collect();
    let power = file.dataset("record_000/matched_power")?;
    let times = power.shape()[0];
    let power = power.read_raw::<f32>()?;
    let stride = ranges.len() * frequency.len();
    let mut reference = Vec::new();
    for j in 0..frequency.len() {
        let mut values = power
            .iter()
            .skip(j)
            .step_by(frequency.len())
            .copied()
            .collect::<Vec<_>>();
        let mid = values.len() / 2;
        reference.push(f64::from(
            *values.select_nth_unstable_by(mid, f32::total_cmp).1,
        ));
    }
    let mut at_range: Vec<f64> = vec![0.; times * ranges.len()];
    let mut at_frequency: Vec<f64> = vec![0.; times * frequency.len()];
    for (t, frame) in power.chunks_exact(stride).enumerate() {
        for (r, spectrum) in frame.chunks_exact(frequency.len()).enumerate() {
            for (f, &value) in spectrum.iter().enumerate() {
                let db = 10. * (f64::from(value) / reference[f]).log10();
                at_range[r * times + t] = at_range[r * times + t].max(db);
                at_frequency[f * times + t] = at_frequency[f * times + t].max(db);
            }
        }
    }
    let x: Vec<_> = (0..=times).map(|i| i as f64 * 0.1).collect();
    let mut figure = Figure::new(IntendedUse::Custom {
        width_mm: 206.,
        font_pt: 10.,
    });
    figure.height_mm = 144.;
    figure.labels.push(Label::new(&args[2], 103., 7.));
    let scale = figure.scale(Scale::new(
        [0., 32.],
        Normalization::Linear,
        ColorMap::inferno(),
    )?);
    for (i, (y, z, ylabel)) in [
        (&ranges, at_range, "Slant range (km)"),
        (&frequency, at_frequency, "Baseband Doppler (kHz)"),
    ]
    .into_iter()
    .enumerate()
    {
        let y = edges(y);
        let top = 16. + i as f64 * 60.;
        let mut axes = Axes::new(
            [x[0], x[times]],
            [y[0], *y.last().unwrap()],
            if i == 0 {
                ""
            } else {
                "Seconds from start of record"
            },
            ylabel,
        );
        if i == 0 {
            axes.xticks = vec![];
        }
        let mut panel = Panel::new(Rect::new(23., top, 157., 48.), axes);
        panel.pcolormesh(x.clone(), y, z, scale)?;
        figure.panels.push(panel);
    }
    figure.colorbars.push(Colorbar::new(
        Rect::new(184., 16., 3., 108.),
        scale,
        "Matched power above median background (dB)",
        vec![0., 8., 16., 24., 32.],
    ));
    figure.save(Path::new(&args[1]))?;
    Ok(())
}
