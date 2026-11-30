//! Range-time power (one panel per beam) from a syisr-dregion product.
//!
//!   plot-power IN.h5 OUT_PREFIX [--rmin KM] [--rmax KM] [--noise-from KM]
//!              [--noise-to KM] [--vmin DB] [--vmax DB]
//!
//! Shown is 10 log10(P / N) where N is the per-window median power over gates
//! in [--noise-from, --noise-to] (default 30-50 km, between tropospheric and
//! mesospheric echoes; far gates can contain daytime ionospheric scatter).
//! Missing windows are left blank.
use anyhow::{ensure, Result};
use rustplotlib::*;
use std::env;

fn edges(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 1 {
        return vec![x[0] - 0.5, x[0] + 0.5];
    }
    (0..=n)
        .map(|i| match i {
            0 => x[0] - (x[1] - x[0]) / 2.,
            i if i == n => x[n - 1] + (x[n - 1] - x[n - 2]) / 2.,
            i => (x[i - 1] + x[i]) / 2.,
        })
        .collect()
}

fn pct(v: &mut Vec<f64>, q: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q) as usize]
}

fn main() -> Result<()> {
    let a: Vec<String> = env::args().collect();
    ensure!(a.len() >= 3, "plot-power IN.h5 OUT_PREFIX [--rmin KM] [--rmax KM] [--noise-from KM]");
    let (mut rmin, mut rmax, mut noise_from, mut noise_to) = (f64::NEG_INFINITY, f64::INFINITY, 30., 50.);
    let (mut vmin, mut vmax) = (f64::NAN, f64::NAN);
    let mut i = 3;
    while i + 1 < a.len() {
        let v: f64 = a[i + 1].parse()?;
        match a[i].as_str() {
            "--rmin" => rmin = v,
            "--rmax" => rmax = v,
            "--noise-from" => noise_from = v,
            "--noise-to" => noise_to = v,
            "--vmin" => vmin = v,
            "--vmax" => vmax = v,
            o => anyhow::bail!("unknown option {o}"),
        }
        i += 2;
    }
    let h = hdf5::File::open(&a[1])?;
    let p = h.dataset("power")?.read_raw::<f32>()?;
    let t = h.dataset("time_unix_s")?.read_raw::<f64>()?;
    let beam = h.dataset("beam")?.read_raw::<u8>()?;
    let az = h.dataset("azimuth_deg")?.read_raw::<f64>()?;
    let el = h.dataset("elevation_deg")?.read_raw::<f64>()?;
    let r = h.dataset("range_km")?.read_raw::<f64>()?;
    let avg: f64 = h.attr("average_s")?.read_scalar()?;
    let ng = r.len();
    let rows: Vec<usize> = (0..ng).filter(|&k| r[k] >= rmin && r[k] <= rmax).collect();
    ensure!(!rows.is_empty(), "no gates in range");
    let noise_gates: Vec<usize> = (0..ng).filter(|&k| r[k] >= noise_from && r[k] <= noise_to).collect();
    ensure!(!noise_gates.is_empty(), "no gates in noise window");
    let mut beams: Vec<u8> = beam.clone();
    beams.sort();
    beams.dedup();
    let day0 = (t[0] / 86400.).floor() * 86400.;
    let w0 = (t.iter().cloned().fold(f64::INFINITY, f64::min) / avg).floor() as i64;
    let w1 = (t.iter().cloned().fold(f64::NEG_INFINITY, f64::max) / avg).floor() as i64;
    let nt = (w1 - w0 + 1) as usize;
    let th: Vec<f64> = (0..nt).map(|j| ((w0 + j as i64) as f64 + 0.5) * avg / 3600. - (day0 / 3600.)).collect();
    let rr: Vec<f64> = rows.iter().map(|&k| r[k]).collect();
    let mut fields = vec![];
    let mut all = vec![];
    for &b in &beams {
        let mut v = vec![f64::NAN; rows.len() * nt];
        let (mut paz, mut pel) = (0., 0.);
        for w in (0..t.len()).filter(|&w| beam[w] == b) {
            let j = ((t[w] / avg).floor() as i64 - w0) as usize;
            let row = &p[w * ng..(w + 1) * ng];
            let mut nz: Vec<f64> = noise_gates.iter().map(|&k| row[k] as f64).collect();
            let n = pct(&mut nz, 0.5);
            for (ri, &k) in rows.iter().enumerate() {
                let s = 10. * (row[k] as f64 / n).log10();
                v[ri * nt + j] = s;
                if s.is_finite() {
                    all.push(s);
                }
            }
            paz = az[w];
            pel = el[w];
        }
        fields.push((b, paz, pel, v));
    }
    let lo = pct(&mut all.clone(), 0.02).max(-3.);
    let hi = pct(&mut all, 0.998);
    let lo = if vmin.is_nan() { lo.floor() } else { vmin };
    let hi = if vmax.is_nan() { hi.ceil() } else { vmax };
    let rng = [lo, hi.max(lo + 1.)];

    let rowh = 30.;
    let top0 = 4.;
    let layout = ArticleLayout::new(179.324, 11.)?;
    let mut fig = layout.figure(1., top0 + rowh * fields.len() as f64 + 14.)?;
    let sc = fig.scale(Scale::new(rng, Normalization::Linear, ColorMap::sequential())?);
    let x0 = th[0] - avg / 7200.;
    let x1 = th[nt - 1] + avg / 7200.;
    let step = if x1 - x0 > 8. { 2. } else if x1 - x0 > 3. { 1. } else { 0.25 };
    let xt: Vec<f64> = ((x0 / step).ceil() as i64..=(x1 / step).floor() as i64).map(|k| k as f64 * step).collect();
    let nf = fields.len();
    for (j, (b, paz, pel, v)) in fields.into_iter().enumerate() {
        let last = j + 1 == nf;
        let mut ax = Axes::new([x0, x1], [rr[0], rr[rr.len() - 1]], if last { "Time (UTC h)" } else { "" }, "Range (km)");
        ax.xticks = if last { xt.clone() } else { vec![] };
        let top = top0 + j as f64 * rowh;
        let mut pn = Panel::new(Rect::new(19., top, 133., rowh - 5.), ax);
        pn.push(Layer::Pcolormesh(Field::new(edges(&th), edges(&rr), v, sc)?));
        fig.panels.push(pn);
        fig.labels.push(Label::new(format!(r"beam {b}: az {paz:.0}$^\circ$ el {pel:.0}$^\circ$"), 84., top + 3.));
    }
    let cb = Colorbar::new(Rect::new(156., top0, 3., rowh * nf as f64 - 5.), sc, "SNR (dB)", {
        let st = if rng[1] - rng[0] > 20. { 10. } else if rng[1] - rng[0] > 8. { 2. } else { 1. };
        ((rng[0] / st).ceil() as i64..=(rng[1] / st).floor() as i64).map(|k| k as f64 * st).collect()
    });
    fig.colorbars.push(cb);
    fig.save(&format!("{}.png", a[2]))?;
    fig.save(&format!("{}.pdf", a[2]))?;
    Ok(())
}
