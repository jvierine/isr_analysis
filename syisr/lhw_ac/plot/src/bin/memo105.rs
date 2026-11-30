//! Figures for the HPLA memo on the 30 November 2026 lower-hybrid sessions.
//!
//!   memo105 OUT_DIR PREDICTION.h5 WIDTH.h5 LABEL BEAM_DIR [LABEL BEAM_DIR ...]
//!
//! spectra.{pdf,png}: Memo 73 beam-averaged prediction (row a) above the
//! measured normalized PSD of each session (rows b...), 80-500 km, +-40 kHz.
//! The prediction and the sessions have separate colour scales, each spanning
//! DECADES below its maximum; the sessions share one scale.
//! width.{pdf,png}: equivalent width versus altitude from width_profile.py,
//! one panel per beam, with the IGRF perpendicular altitude marked.
use anyhow::{ensure, Result};
use rustplotlib::*;
use std::{env, path::Path};

const DECADES: f64 = 3.;
const TARGETS: [u32; 5] = [150, 200, 250, 300, 350];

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

fn maximum(rows: &[&Vec<Beam>]) -> f64 {
    rows.iter()
        .flat_map(|r| r.iter().flat_map(|b| b.values.iter()))
        .fold(0f64, |m, &v| m.max(v))
}

fn ticks(r: [f64; 2]) -> Vec<f64> {
    (r[0].log10().ceil() as i32..=r[1].log10().floor() as i32).map(|e| 10f64.powi(e)).collect()
}

const PANEL_W: f64 = 29.;
fn left(j: usize) -> f64 {
    17. + j as f64 * 32.
}

fn row(fig: &mut Figure, beams: &[Beam], scale: usize, floor: f64, top: f64, height: f64) -> Result<()> {
    for (j, b) in beams.iter().enumerate() {
        let mut ax = Axes::new([-40., 40.], [80., 500.], "", if j == 0 { "Altitude (km)" } else { "" });
        ax.xticks = vec![-20., 0., 20.];
        ax.yticks = if j == 0 { vec![100., 300., 500.] } else { vec![] };
        let mut p = Panel::new(Rect::new(left(j), top, PANEL_W, height), ax);
        let values = b.values.iter().map(|&v| v.max(floor)).collect();
        p.push(Layer::Pcolormesh(Field::new(edges(&b.x_khz), edges(&b.z_km), values, scale)?));
        fig.panels.push(p);
    }
    Ok(())
}

fn measured(dir: &Path) -> Result<Vec<Beam>> {
    TARGETS
        .iter()
        .map(|t| {
            let h = hdf5::File::open(dir.join(format!("beam-{t}km.h5")))?;
            let z = h.dataset("altitude_km")?.read_raw::<f64>()?;
            let freq = h.dataset("frequency_hz")?.read_raw::<f64>()?;
            let v = h.dataset("normalized_psd_1e4_per_hz")?.read_raw::<f64>()?;
            ensure!(v.len() == z.len() * freq.len(), "expected one whole-session window");
            Ok(crop(&z, &freq, &v))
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

fn letter(i: usize) -> String {
    ((b'a' + i as u8) as char).to_string()
}

fn spectra(out: &Path, prediction: &str, sessions: &[(String, String)]) -> Result<()> {
    let layout = ArticleLayout::new(179.324, 11.)?;
    let (h, step) = (30., 44.);
    let pred = predicted(prediction)?;
    let meas: Vec<Vec<Beam>> = sessions.iter().map(|(_, d)| measured(Path::new(d))).collect::<Result<_>>()?;
    let pmax = maximum(&[&pred]);
    let mmax = maximum(&meas.iter().collect::<Vec<_>>());
    let rp = [pmax * 10f64.powf(-DECADES), pmax];
    let rm = [mmax * 10f64.powf(-DECADES), mmax];
    let first = 66.;
    let last_bottom = first + step * (sessions.len() as f64 - 1.) + h;
    let mut fig = layout.figure(1., last_bottom + 29.)?;
    let sp = fig.scale(Scale::new(rp, Normalization::Log, ColorMap::inferno())?);
    let sm = fig.scale(Scale::new(rm, Normalization::Log, ColorMap::inferno())?);
    row(&mut fig, &pred, sp, rp[0], 8., h)?;
    for j in 0..5 {
        fig.labels.push(Label::new(format!("{} km", TARGETS[j]), left(j) + PANEL_W / 2., 3.));
    }
    fig.labels.push(Label::new("a", 3., 4.));
    let mut cb = Colorbar::new(Rect::new(30., 45., 135., 2.), sp, r"Predicted $n_e S_{ee}$ (m$^{-3}$ Hz$^{-1}$)", ticks(rp));
    cb.horizontal = true;
    fig.colorbars.push(cb);
    for (i, ((label, _), beams)) in sessions.iter().zip(&meas).enumerate() {
        let top = first + step * i as f64;
        row(&mut fig, beams, sm, rm[0], top, h)?;
        fig.labels.push(Label::new(letter(i + 1), 3., top - 3.));
        fig.labels.push(Label::new(label.clone(), 96., top - 3.));
    }
    fig.labels.push(Label::new("Doppler frequency (kHz)", 96., last_bottom + 9.));
    let mut cb = Colorbar::new(Rect::new(30., last_bottom + 13., 135., 2.), sm, r"Measured normalized PSD ($10^{-4}$ Hz$^{-1}$)", ticks(rm));
    cb.horizontal = true;
    fig.colorbars.push(cb);
    for ext in ["pdf", "png"] {
        fig.save(out.join(format!("spectra.{ext}")).to_str().unwrap())?;
    }
    Ok(())
}

fn width(out: &Path, width_h5: &str) -> Result<()> {
    let h = hdf5::File::open(width_h5)?;
    let layout = ArticleLayout::new(179.324, 11.)?;
    let mut fig = layout.figure(1., 96.)?;
    let mut keys = vec![];
    let mut groups = vec![("prediction".to_string(), "Prediction (Memo 73)".to_string())];
    let mut k = 0;
    while let Ok(g) = h.group(&format!("session{k}")) {
        groups.push((format!("session{k}"), g.attr("label")?.read_scalar::<hdf5::types::VarLenUnicode>()?.to_string()));
        k += 1;
    }
    let perp = h.dataset("session0/perpendicular_altitude_km")?.read_raw::<f64>()?;
    for j in 0..5 {
        let mut ax = Axes::new([0., 14.], [80., 500.], "", if j == 0 { "Altitude (km)" } else { "" });
        ax.xticks = vec![0., 5., 10.];
        ax.yticks = if j == 0 { vec![100., 300., 500.] } else { vec![] };
        let mut p = Panel::new(Rect::new(left(j), 8., PANEL_W, 46.), ax);
        let mut guide = Line::new(vec![[0., perp[j]], [14., perp[j]]], "#999999");
        guide.width_pt = 0.6;
        guide.protect_from_legend = false;
        p.push(Layer::Line(guide));
        let mut entries = vec![];
        for (s, (name, label)) in groups.iter().enumerate() {
            let z = h.dataset(&format!("{name}/altitude_km"))?.read_raw::<f64>()?;
            let w = h.dataset(&format!("{name}/equivalent_width_hz"))?.read_raw::<f64>()?;
            let n = z.len();
            let pts: Vec<[f64; 2]> = (0..n)
                .filter(|&i| w[j * n + i].is_finite() && z[i] >= 80. && z[i] <= 500.)
                .map(|i| [(w[j * n + i] / 1000.).clamp(0., 14.), z[i]])
                .collect();
            let line = Line::series(pts, s);
            entries.push(line.legend(label.clone()));
            p.push(Layer::Line(line));
        }
        if j == 0 {
            keys = entries;
        }
        fig.panels.push(p);
        fig.labels.push(Label::new(format!("{} km", TARGETS[j]), left(j) + PANEL_W / 2., 3.));
    }
    fig.labels.push(Label::new("Equivalent width (kHz)", 96., 65.));
    let ncol = keys.len();
    let mut key = Panel::new(Rect::new(17., 70., 157., 24.), Axes::new([0., 1.], [0., 1.], "", ""));
    key.axes_visible = false;
    let mut lg = Legend::new(keys);
    lg.columns = ncol.min(2);
    lg.position = LegendPosition::UpperLeft;
    lg.avoid_data = false;
    key.legend = Some(lg);
    fig.panels.push(key);
    for ext in ["pdf", "png"] {
        fig.save(out.join(format!("width.{ext}")).to_str().unwrap())?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<_> = env::args().collect();
    ensure!(a.len() >= 6 && (a.len() - 4) % 2 == 0, "memo105 OUT_DIR PREDICTION.h5 WIDTH.h5 LABEL BEAM_DIR [LABEL BEAM_DIR ...]");
    let out = Path::new(&a[1]);
    std::fs::create_dir_all(out)?;
    let sessions: Vec<(String, String)> = a[4..].chunks(2).map(|c| (c[0].clone(), c[1].clone())).collect();
    spectra(out, &a[2], &sessions)?;
    width(out, &a[3])
}
