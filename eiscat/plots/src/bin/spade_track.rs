//! Plot a pulse-resolved candidate from the measured-waveform beam-park decoder.
use anyhow::{ensure, Result};
use hdf5::File;
use rustplotlib::*;
use std::path::Path;

const PULSE_PERIOD_S: f64 = 0.020;
const PULSES_PER_FRAME: usize = 10;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() == 3, "spade_track TRACK.h5 OUTPUT.png UTC_LABEL");
    let src = File::open(&args[0])?;
    let group = src.group("batch_0000")?;
    let time = group.dataset("end_unix_s")?.read_raw::<f64>()?;
    let noise = group.dataset("auto_power_reference")?.read_raw::<f64>()?;
    let range = src.dataset("slant_range_km")?.read_raw::<f64>()?;
    let lag = src.attr("lag_s")?.read_scalar::<f64>()?;
    let count = range.len();
    let n_pulses = group.dataset("pulse_detail_0")?.shape()[0];
    let duration = PULSE_PERIOD_S * n_pulses as f64;
    let origin = time[0] - duration;
    let cadence = PULSE_PERIOD_S * PULSES_PER_FRAME as f64;
    let frames = ((time[time.len() - 1] - origin) / cadence).round() as usize;
    let mut power = vec![f64::NAN; count * frames];
    let mut doppler = power.clone();
    for (k, end) in time.iter().enumerate() {
        let values = group
            .dataset(&format!("pulse_detail_{k}"))?
            .read_raw::<f32>()?;
        let start = ((end - duration - origin) / cadence).round() as usize;
        for (j, block) in values
            .chunks_exact(count * 3 * PULSES_PER_FRAME)
            .enumerate()
        {
            for r in 0..count {
                let mut mean = [0.; 3];
                for p in 0..PULSES_PER_FRAME {
                    for (c, value) in mean.iter_mut().enumerate() {
                        *value += f64::from(block[(p * count + r) * 3 + c]);
                    }
                }
                let relative_power = mean[0] / (PULSES_PER_FRAME as f64 * noise[k]);
                let i = r * frames + start + j;
                power[i] = (1. + relative_power.max(0.)).log10() * 10.;
                if relative_power > 1. && mean[1].hypot(mean[2]) > 0.5 * mean[0] {
                    doppler[i] = mean[2].atan2(mean[1]) / (std::f64::consts::TAU * lag) / 1e3;
                }
            }
        }
    }
    let dr = range[1] - range[0];
    let range_edges: Vec<_> = (0..=count)
        .map(|i| range[0] + (i as f64 - 0.5) * dr)
        .collect();
    let time_edges: Vec<_> = (0..=frames).map(|i| i as f64 * cadence).collect();
    let mut figure = Figure::new(IntendedUse::Custom {
        width_mm: 218.,
        font_pt: 10.,
    });
    figure.height_mm = 150.;
    figure.labels.push(Label::new(&args[2], 109., 7.));
    let scales = [
        figure.scale(Scale::new(
            [0., 20.],
            Normalization::Linear,
            ColorMap::inferno(),
        )?),
        figure.scale(Scale::new(
            [-50., 50.],
            Normalization::Linear,
            ColorMap::diverging(),
        )?),
    ];
    for (i, (z, title, ticks)) in [
        (power, "Power above reference (dB)", vec![0., 10., 20.]),
        (doppler, "Baseband Doppler (kHz)", vec![-50., 0., 50.]),
    ]
    .into_iter()
    .enumerate()
    {
        let y = 16. + i as f64 * 61.;
        let axes = Axes::new(
            [0., frames as f64 * cadence],
            [range_edges[0], range_edges[count]],
            if i == 0 {
                ""
            } else {
                "Seconds from start of excerpt"
            },
            "Slant range (km)",
        );
        let mut panel = Panel::new(Rect::new(22., y, 171., 48.), axes);
        panel.pcolormesh(time_edges.clone(), range_edges.clone(), z, scales[i])?;
        figure.panels.push(panel);
        figure.colorbars.push(Colorbar::new(
            Rect::new(197., y, 3., 48.),
            scales[i],
            title,
            ticks,
        ));
    }
    figure.save(Path::new(&args[1]))?;
    Ok(())
}
