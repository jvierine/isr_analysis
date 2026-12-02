//! ionline_tsys_plot NOISE_TEMPERATURE.h5 SUN_ANGLE_DEG OUT_PREFIX
//!
//! System temperature over time from an `ionline_noise fit` product: P/g with
//! the night gain, the fit T_rx + T_sky and T_sky (GSM2016). Markers along the
//! top flag samples where the Sun is within SUN_ANGLE_DEG of the vertical beam
//! axis (zenith angle = 90 deg - solar elevation; vertical-beam products only).
//! Lines break across gaps longer than 30 min. The temperature axis is capped
//! at 1000 K x 1.15; larger short spikes run off the top.
include!("../glibc217.rs");
use anyhow::{ensure, Result};
use rustplotlib::*;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 4, "ionline_tsys_plot NOISE_TEMPERATURE.h5 SUN_ANGLE_DEG OUT_PREFIX");
    let f = hdf5::File::open(&a[1])?;
    let t: Vec<f64> = f.dataset("utc_unix_s")?.read_raw()?;
    let tsys: Vec<f64> = f.dataset("system_temperature_k")?.read_raw()?;
    let tsky: Vec<f64> = f.dataset("sky_temperature_k")?.read_raw()?;
    let sun: Vec<f64> = f.dataset("sun_elevation_deg")?.read_raw()?;
    let trx: f64 = f.group("night")?.attr("receiver_temperature_k")?.read_scalar()?;
    let limit: f64 = a[2].parse()?;
    ensure!(!t.is_empty(), "empty product");
    // Day axis from the UTC midnight nearest the first sample.
    let t0 = (t[0] / 86400.).round() * 86400.;
    let x: Vec<f64> = t.iter().map(|v| (v - t0) / 86400.).collect();
    let x1 = (x[x.len() - 1]).ceil();
    let ymax = tsys.iter().cloned().fold(0., f64::max).min(1000.) * 1.15;
    let ticks: Vec<f64> = (0..=x1 as i64).map(|d| d as f64).collect();
    let labels: Vec<String> = ticks
        .iter()
        .map(|d| {
            let tt = chrono::DateTime::from_timestamp((t0 + d * 86400.) as i64, 0).unwrap();
            format!(r"$\text{{{}}}$", tt.format("%d %b"))
        })
        .collect();
    let mut ax = Axes::new([x[0].min(0.), x1], [0., ymax.max(400.)], r"$\text{UTC}$", r"$T\;[\mathrm{K}]$");
    ax.xticks = ticks;
    ax.xticklabels = Some(labels);
    let mut fig = Figure::new(IntendedUse::ArticleWide);
    fig.height_mm = 84.;
    let mut p = Panel::new(Rect::new(20., 4., 150., 64.), ax);
    let segs = |y: &dyn Fn(usize) -> f64| -> Vec<Vec<[f64; 2]>> {
        let mut out: Vec<Vec<[f64; 2]>> = vec![vec![]];
        for i in 0..t.len() {
            if i > 0 && t[i] - t[i - 1] > 1800. {
                out.push(vec![]);
            }
            out.last_mut().unwrap().push([x[i], y(i)]);
        }
        out
    };
    let curves: [(Box<dyn Fn(usize) -> f64>, String); 3] = [
        (Box::new(|i| tsys[i]), r"$T_\mathrm{sys}=P/g$".to_string()),
        (Box::new(|i| trx + tsky[i]), format!(r"$T_\mathrm{{rx}}+T_\mathrm{{sky}}$, $T_\mathrm{{rx}}={trx:.0}$\,K")),
        (Box::new(|i| tsky[i]), r"$T_\mathrm{sky}$ (GSM2016)".to_string()),
    ];
    let mut legend = Legend::new(vec![]);
    for (k, (y, label)) in curves.iter().enumerate() {
        for (j, seg) in segs(y.as_ref()).into_iter().enumerate() {
            if seg.is_empty() {
                continue;
            }
            let line = Line::series(seg, k);
            if j == 0 {
                legend.entries.push(line.legend(label.as_str()));
            }
            p.push(Layer::Line(line));
        }
    }
    // Discrete Sun indicator: one marker per sample with the Sun near the beam.
    let near: Vec<[f64; 2]> = (0..t.len())
        .filter(|&i| 90. - sun[i] <= limit)
        .map(|i| [x[i], 0.95 * ymax.max(400.)])
        .collect();
    let sun_label = format!(r"$\text{{Sun within }}{limit:.0}^\circ\text{{ of the beam}}$");
    let groups = [MarkerGroup {
        label: sun_label.as_str(),
        points: &near,
        style: MarkerStyle { shape: MarkerShape::Triangle, size_pt: 3.0, color: [0.80, 0.47, 0.65] },
    }];
    let mut sunlegend = p.marker_groups(&groups)?;
    if let Some(e) = sunlegend.entries.pop() {
        legend.entries.push(e);
    }
    p.legend = Some(legend);
    fig.panels.push(p);
    for ext in ["png", "pdf", "svg"] {
        fig.save(format!("{}.{ext}", a[3]))?;
    }
    println!("{} samples with the Sun within {limit} deg of the beam", near.len());
    Ok(())
}
