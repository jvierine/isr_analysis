//! tristatic_acf_panels OUT_PREFIX DWELL.h5...
//!
//! One row per `tristatic fit` dwell dump (TRISTATIC_DUMP): the lag 1-3 power
//! profile of each site over noise against range (Sanya slant range, remote
//! half bistatic path) with the averaged common-volume gates marked, and the
//! measured Sanya, Danzhou and Wenchang lag products (real and imaginary,
//! one-sigma cycle-scatter errors) with the joint-fit model. Lag products are
//! scaled by the model's lag-1 real part of each site.
use anyhow::{ensure, Result};
use chrono::DateTime;
use rustplotlib::*;

fn rgb(h: &str) -> [f64; 3] {
    let v = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).unwrap() as f64 / 255.;
    [v(1), v(3), v(5)]
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 3, "tristatic_acf_panels OUT_PREFIX DWELL.h5...");
    let n = a.len() - 2;
    let mut fig = Figure::new(IntendedUse::ArticleWide);
    fig.width_mm = 210.;
    let (top, h, gap) = (16., 30., 14.);
    fig.height_mm = top + n as f64 * (h + gap) + 4.;
    let sites = [("sanya", "Sanya", "#D55E00"), ("dz", "Danzhou", "#0072B2"), ("wc", "Wenchang", "#009E73")];
    for (row, path) in a[2..].iter().enumerate() {
        let f = hdf5::File::open(path)?;
        let at = |k: &str| -> Result<f64> { Ok(f.attr(k)?.read_scalar::<f64>()?) };
        let y = top + row as f64 * (h + gap);
        let last = row + 1 == n;
        let t = DateTime::from_timestamp(at("utc_unix_s")? as i64 + 8 * 3600, 0).unwrap();
        fig.labels.push(Label::new(
            format!(
                r"$\text{{{} LT, beam az {:.0}, el {:.0}; common volume {:.0} km; Sanya fit }}N_e={:.1}\times10^{{{}}}\,\mathrm{{m^{{-3}}}}$",
                t.format("%d %b %H:%M"), at("tx_azimuth_deg")?, at("tx_elevation_deg")?, at("cv_altitude_km")?,
                at("ne_m3_sanya")? / 10f64.powf(at("ne_m3_sanya")?.log10().floor()), at("ne_m3_sanya")?.log10().floor()
            ),
            95.,
            y - 8.,
        ));
        // Power profiles.
        let mut ax = Axes::new([-0.2, 2.], [250., 700.], if last { r"$\text{lag 1--3 power / noise}$" } else { "" }, r"$\text{range [km]}$");
        ax.yticks = vec![300., 400., 500., 600., 700.];
        ax.xticks = vec![0., 1., 2.];
        ax.show_x_axis = last;
        let mut p = Panel::new(Rect::new(20., y, 34., h), ax);
        for (i, (k, _, c)) in sites.iter().enumerate() {
            let Ok(g) = f.group(k) else { continue };
            let Ok(r) = g.dataset("profile_range_km") else { continue };
            let r: Vec<f64> = r.read_raw()?;
            let pw: Vec<f64> = g.dataset("profile_lag_power_over_noise")?.read_raw()?;
            let w: Vec<f64> = g.dataset("window_range_km")?.read_raw()?;
            let pts: Vec<[f64; 2]> = r.iter().zip(&pw).filter(|(z, _)| (240. ..=710.).contains(*z)).map(|(z, v)| [v.clamp(-0.2, 2.), *z]).collect();
            let mut l = Line::series(pts, i);
            l.color = c.to_string();
            p.push(Layer::Line(l));
            for z in [w[0], w[1]] {
                let mut m = Line::new(vec![[-0.2, z], [2., z]], c.to_string());
                m.width_pt = 0.6;
                p.push(Layer::Line(m));
            }
        }
        fig.panels.push(p);
        // ACFs.
        for (i, (k, name, c)) in sites.iter().enumerate() {
            let g = f.group(k)?;
            let r = |n: &str| -> Result<Vec<f64>> { Ok(g.dataset(n)?.read_raw()?) };
            let (lag, dr, di, sr, si, mr, mi) = (r("lag_us")?, r("data_re")?, r("data_im")?, r("se_re")?, r("se_im")?, r("model_re")?, r("model_im")?);
            let s = if mr[0].abs() > 0. { mr[0] } else { dr[0] };
            let snr = dr[0] / sr[0];
            let mut ax = Axes::new([0., 410.], [-0.8, 1.6], if last { r"$\text{lag }[\mu\mathrm{s}]$" } else { "" }, if i == 0 { r"$\text{ACF / model lag 1}$" } else { "" });
            ax.xticks = vec![0., 200., 400.];
            ax.show_x_axis = last;
            ax.yticks = vec![-0.5, 0., 0.5, 1., 1.5];
            let mut p = Panel::new(Rect::new(78. + i as f64 * 44., y, 32., h), ax);
            p.push(Layer::Line(Line::new(vec![[0., 0.], [410., 0.]], "#999999")));
            let model_re: Vec<[f64; 2]> = lag.iter().zip(&mr).map(|(x, v)| [*x, v / s]).collect();
            let model_im: Vec<[f64; 2]> = lag.iter().zip(&mi).map(|(x, v)| [*x, v / s]).collect();
            let mut l = Line::new(model_re, c.to_string());
            l.width_pt = 1.0;
            p.push(Layer::Line(l));
            let mut l = Line::new(model_im, c.to_string());
            l.width_pt = 0.8;
            l.dash = Some("1.2 0.8".into());
            p.push(Layer::Line(l));
            for (d, e, shape, gray) in [(&dr, &sr, MarkerShape::Circle, false), (&di, &si, MarkerShape::Diamond, true)] {
                let mut pts = vec![];
                let mut b = vec![];
                for j in 0..lag.len() {
                    let v = d[j] / s;
                    if (-0.8..=1.6).contains(&v) {
                        pts.push([lag[j], v]);
                        b.push([(v - e[j] / s.abs()).max(-0.8), (v + e[j] / s.abs()).min(1.6)]);
                    }
                }
                let col = if gray { "#777777" } else { "#000000" };
                p.errorbars(&pts, None, Some(&b), col, 0.35, 0., 0.6)?;
                p.markers(&mut fig, &pts, &MarkerStyle { shape, size_pt: 1.3, color: rgb(col) })?;
            }
            fig.panels.push(p);
            fig.labels.push(Label::new(format!(r"$\text{{{name}, lag-1 SNR {snr:.1}}}$"), 94. + i as f64 * 44., y - 2.));
        }
    }
    for ext in ["png", "svg"] {
        fig.save(format!("{}.{ext}", a[1]))?;
    }
    Ok(())
}
