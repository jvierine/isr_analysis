//! Measured counterpart of HPLA Memo 73 Figure 3: one panel per fixed beam,
//! 80-500 km altitude, +-40 kHz, the same article layout as the prediction.
//!
//!   memo073_measured BEAM_DIR OUTPUT_PREFIX [--window N] [--prediction PREDICTION.h5]
//!
//! BEAM_DIR holds beam-<target>km.h5 products of prepare_beam_movies.py.
//! With --prediction, the Memo 73 beam-averaged prediction (panel a) is
//! stacked above the measurement (panel b). Each row has its own colour scale
//! spanning the same number of decades below that row's maximum, so the two
//! rows show equal dynamic range. Values below the floor, including
//! non-positive signed estimates, are drawn at the floor; stored values are
//! not modified.
use anyhow::{bail, ensure, Result};
use rustplotlib::*;
use std::{env, path::Path};

fn edges(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    (0..=n)
        .map(|i| {
            if i == 0 {
                x[0] - (x[1] - x[0]) / 2.
            } else if i == n {
                x[n - 1] + (x[n - 1] - x[n - 2]) / 2.
            } else {
                (x[i - 1] + x[i]) / 2.
            }
        })
        .collect()
}

/// Colour-scale span in decades below each row's maximum.
const DECADES: f64 = 3.;

/// One beam field restricted to the plotted altitudes and +-40 kHz.
struct Beam {
    x_khz: Vec<f64>,
    z_km: Vec<f64>,
    values: Vec<f64>,
}

fn crop(z: &[f64], freq: &[f64], v: &[f64]) -> Beam {
    let rows: Vec<_> = (0..z.len()).filter(|&k| z[k] >= 76. && z[k] <= 504.).collect();
    let cols: Vec<_> = (0..freq.len()).filter(|&i| freq[i].abs() <= 40000.).collect();
    let mut values = Vec::with_capacity(rows.len() * cols.len());
    for &k in &rows {
        for &i in &cols {
            let s = v[k * freq.len() + i];
            values.push(if s.is_finite() { s } else { 0. });
        }
    }
    Beam {
        x_khz: cols.iter().map(|&i| freq[i] / 1000.).collect(),
        z_km: rows.iter().map(|&k| z[k]).collect(),
        values,
    }
}

/// Colour range [max / 10^DECADES, max] over all beams of a row.
fn range(beams: &[Beam]) -> [f64; 2] {
    let top = beams.iter().flat_map(|b| b.values.iter()).fold(0f64, |m, &v| m.max(v));
    [top * 10f64.powf(-DECADES), top]
}

/// Decade ticks inside a colour range.
fn ticks(r: [f64; 2]) -> Vec<f64> {
    (r[0].log10().ceil() as i32..=r[1].log10().floor() as i32).map(|e| 10f64.powi(e)).collect()
}

fn row(fig: &mut Figure, beams: Vec<Beam>, scale: usize, floor: f64, top: f64, beam_labels: bool) -> Result<()> {
    for (j, b) in beams.into_iter().enumerate() {
        let values = b.values.iter().map(|&v| v.max(floor)).collect();
        let left = 17. + j as f64 * 33.;
        let mut ax = Axes::new([-40., 40.], [80., 500.], "", if j == 0 { "Altitude (km)" } else { "" });
        ax.xticks = vec![-20., 0., 20.];
        ax.yticks = if j == 0 { vec![100., 300., 500.] } else { vec![] };
        let mut p = Panel::new(Rect::new(left, top, 27., 32.), ax);
        p.push(Layer::Pcolormesh(Field::new(edges(&b.x_khz), edges(&b.z_km), values, scale)?));
        fig.panels.push(p);
        if beam_labels {
            fig.labels.push(Label::new(format!("{} km", 150 + 50 * j), left + 13.5, top - 5.));
        }
    }
    Ok(())
}

fn measured(dir: &Path, window: usize) -> Result<Vec<Beam>> {
    (0..5)
        .map(|j| {
            let h = hdf5::File::open(dir.join(format!("beam-{}km.h5", 150 + 50 * j)))?;
            let z = h.dataset("altitude_km")?.read_raw::<f64>()?;
            let freq = h.dataset("frequency_hz")?.read_raw::<f64>()?;
            let v = h.dataset("normalized_psd_1e4_per_hz")?.read_raw::<f64>()?;
            let n = z.len() * freq.len();
            ensure!(v.len() % n == 0 && window < v.len() / n, "window out of range");
            Ok(crop(&z, &freq, &v[window * n..(window + 1) * n]))
        })
        .collect()
}

fn predicted(path: &str) -> Result<Vec<Beam>> {
    let h = hdf5::File::open(path)?;
    let z = h.dataset("altitude_km")?.read_raw::<f64>()?;
    let freq = h.dataset("frequency_hz")?.read_raw::<f64>()?;
    let v = h.dataset("beam_averaged_ne_See_m3_per_hz")?.read_raw::<f64>()?;
    let n = z.len() * freq.len();
    ensure!(v.len() == 5 * n, "prediction shape");
    Ok((0..5).map(|j| crop(&z, &freq, &v[j * n..(j + 1) * n])).collect())
}

fn main() -> Result<()> {
    let a: Vec<_> = env::args().collect();
    ensure!(a.len() >= 3, "memo073_measured BEAM_DIR OUTPUT_PREFIX [--window N] [--prediction PREDICTION.h5]");
    let (mut window, mut prediction) = (0usize, None);
    let mut i = 3;
    while i < a.len() {
        match a[i].as_str() {
            "--window" => window = a.get(i + 1).ok_or_else(|| anyhow::anyhow!("--window N"))?.parse()?,
            "--prediction" => prediction = Some(a.get(i + 1).ok_or_else(|| anyhow::anyhow!("--prediction FILE"))?.clone()),
            other => bail!("unknown option {other}"),
        }
        i += 2;
    }
    let layout = ArticleLayout::new(179.324, 11.)?;
    let measured_label = r"Normalized PSD ($10^{-4}$ Hz$^{-1}$)";
    let meas = measured(Path::new(&a[1]), window)?;
    let rm = range(&meas);
    let mut fig;
    if let Some(path) = prediction {
        let pred = predicted(&path)?;
        let rp = range(&pred);
        fig = layout.figure(1., 146.)?;
        let sp = fig.scale(Scale::new(rp, Normalization::Log, ColorMap::inferno())?);
        let sm = fig.scale(Scale::new(rm, Normalization::Log, ColorMap::inferno())?);
        row(&mut fig, pred, sp, rp[0], 8., true)?;
        row(&mut fig, meas, sm, rm[0], 80., false)?;
        for (y, scale, label, r) in [
            (56., sp, r"$n_e S_{ee}$ (m$^{-3}$ Hz$^{-1}$)", rp),
            (128., sm, measured_label, rm),
        ] {
            let mut cb = Colorbar::new(Rect::new(30., y, 135., 2.), scale, label, ticks(r));
            cb.horizontal = true;
            fig.colorbars.push(cb);
        }
        fig.labels.push(Label::new("Doppler frequency (kHz)", 96., 50.5));
        fig.labels.push(Label::new("Doppler frequency (kHz)", 96., 122.5));
        fig.labels.push(Label::new("a", 3., 4.));
        fig.labels.push(Label::new("b", 3., 76.));
    } else {
        fig = layout.figure(1., 75.)?;
        let sm = fig.scale(Scale::new(rm, Normalization::Log, ColorMap::inferno())?);
        row(&mut fig, meas, sm, rm[0], 8., true)?;
        fig.labels.push(Label::new("Doppler frequency (kHz)", 96., 52.));
        let mut cb = Colorbar::new(Rect::new(30., 59., 135., 2.), sm, measured_label, ticks(rm));
        cb.horizontal = true;
        fig.colorbars.push(cb);
    }
    fig.save(&format!("{}.pdf", a[2]))?;
    fig.save(&format!("{}.png", a[2]))?;
    Ok(())
}
