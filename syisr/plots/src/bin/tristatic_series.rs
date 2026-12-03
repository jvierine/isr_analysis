//! tristatic_series OUT_PREFIX SPAN_START SPAN_DAYS BIN_S FIT.h5...
//!
//! Time series of the Sanya-Danzhou-Wenchang joint fits (`tristatic fit`
//! products). Converged dwells with reduced chi-square below 3 are combined
//! over all beams in BIN_S bins: inverse-variance weighted means of Ti, Te and
//! the ion velocity components, with the formal error of the mean inflated by
//! sqrt(chi2/dof) of the bin scatter when it exceeds one. The common volumes of
//! the different beams lie within about 150 km of each other near 350 km, so a
//! bin mean is a regional average. Writes OUT_PREFIX.h5 and OUT_PREFIX.png/svg
//! (Ti and Te with the Sanya-only fit, v perpendicular east, v perpendicular
//! north and v parallel to B). The span starts at local midnight (UTC+8).
use anyhow::{ensure, Result};
use chrono::{DateTime, NaiveDate};
use rustplotlib::*;

const LOCAL_S: i64 = 8 * 3600;
const Q: [&str; 10] = [
    "ti_k", "te_k", "v_perp_east_m_s", "v_perp_north_m_s", "v_parallel_m_s",
    "v_east_m_s", "v_north_m_s", "v_up_m_s", "ti_sanya_fit_k", "te_sanya_fit_k",
];

fn sigma_name(q: &str) -> String {
    if q.ends_with("_k") { q.replace("_k", "_sigma_k") } else { q.replace("_m_s", "_sigma_m_s") }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 6, "tristatic_series OUT_PREFIX SPAN_START SPAN_DAYS BIN_S FIT.h5...");
    let out = &a[1];
    let t0 = NaiveDate::parse_from_str(&a[2], "%Y%m%d")?.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp() - LOCAL_S;
    let ndays: i64 = a[3].parse()?;
    let bin: f64 = a[4].parse()?;
    let nb = (ndays as f64 * 86400. / bin).ceil() as usize;
    // Per bin and quantity: sum w, sum w x, sum w x^2, count.
    let mut acc = vec![[[0f64; 4]; 10]; nb];
    for p in &a[5..] {
        let f = hdf5::File::open(p)?;
        let r = |n: &str| -> Result<Vec<f64>> { Ok(f.dataset(n)?.read_raw()?) };
        let t = r("utc_unix_s")?;
        let conv = r("converged")?;
        let rc = r("reduced_chi_square")?;
        for (k, q) in Q.iter().enumerate() {
            let v = r(q)?;
            let s = if k < 8 { r(&sigma_name(q))? } else { vec![f64::NAN; v.len()] };
            for i in 0..t.len() {
                let b = ((t[i] - t0 as f64) / bin).floor();
                if conv[i] <= 0. || !(rc[i] < 3.) || b < 0. || b >= nb as f64 || !v[i].is_finite() {
                    continue;
                }
                // Sanya-only temperatures: plain means.
                let w = if k < 8 { if s[i] > 0. && s[i].is_finite() { 1. / (s[i] * s[i]) } else { continue } } else { 1. };
                let c = &mut acc[b as usize][k];
                c[0] += w;
                c[1] += w * v[i];
                c[2] += w * v[i] * v[i];
                c[3] += 1.;
            }
        }
    }
    let centre: Vec<f64> = (0..nb).map(|b| t0 as f64 + (b as f64 + 0.5) * bin).collect();
    let mut mean = vec![vec![f64::NAN; nb]; 10];
    let mut err = vec![vec![f64::NAN; nb]; 10];
    let mut count = vec![0f64; nb];
    for b in 0..nb {
        count[b] = acc[b][0][3];
        for k in 0..10 {
            let [w, wx, wxx, n] = acc[b][k];
            if n < 3. {
                continue;
            }
            let m = wx / w;
            mean[k][b] = m;
            if k < 8 {
                let chi2 = (wxx - w * m * m).max(0.);
                err[k][b] = (1. / w).sqrt() * (chi2 / (n - 1.)).sqrt().max(1.);
            }
        }
    }
    // HDF5 product.
    let f = hdf5::File::create(format!("{out}.h5"))?;
    f.new_dataset_builder().with_data(&centre).create("bin_centre_utc_unix_s")?;
    f.new_dataset_builder().with_data(&count).create("dwell_count")?;
    for (k, q) in Q.iter().enumerate() {
        f.new_dataset_builder().with_data(&mean[k]).create(*q)?;
        if k < 8 {
            f.new_dataset_builder().with_data(&err[k]).create(sigma_name(q).as_str())?;
        }
    }
    let desc = format!(
        "Tri-static (Sanya, Danzhou, Wenchang) joint fits combined over all beams in {bin} s bins: inverse-variance weighted means of converged dwells with reduced chi-square below 3; one-sigma error of the mean inflated by sqrt(chi2/dof) of the bin scatter when above one. Velocity in local geographic east/north/up and magnetic perpendicular-east/perpendicular-north/parallel axes; Sanya-only Ti/Te are unweighted bin means of the full-profile fit at the common volume. Bins with fewer than 3 dwells are NaN."
    );
    f.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("description")?.write_scalar(&desc.parse::<hdf5::types::VarLenUnicode>()?)?;

    // Figure.
    let ticks: Vec<f64> = (0..=2 * ndays).map(|i| i as f64 * 0.5).collect();
    let labels: Vec<String> = ticks.iter().map(|d| {
        let t = DateTime::from_timestamp(t0 + LOCAL_S + (d * 86400.) as i64, 0).unwrap();
        if d.fract() == 0. { format!(r"$\text{{{}}}$", t.format("%d %b")) } else { r"$\text{12:00}$".to_string() }
    }).collect();
    let xd = |t: f64| (t - t0 as f64) / 86400.;
    let panels: [(usize, Option<usize>, &str, [f64; 2], Vec<f64>); 5] = [
        (0, Some(8), r"$T_i\;[\mathrm{K}]$", [600., 2200.], vec![1000., 1500., 2000.]),
        (1, Some(9), r"$T_e\;[\mathrm{K}]$", [600., 3200.], vec![1000., 2000., 3000.]),
        (2, None, r"$v_{\perp E}\;[\mathrm{m\,s^{-1}}]$", [-150., 150.], vec![-100., 0., 100.]),
        (3, None, r"$v_{\perp N}\;[\mathrm{m\,s^{-1}}]$", [-150., 150.], vec![-100., 0., 100.]),
        (4, None, r"$v_{\parallel}\;[\mathrm{m\,s^{-1}}]$", [-150., 150.], vec![-100., 0., 100.]),
    ];
    let mut fig = Figure::new(IntendedUse::ArticleWide);
    let (top, h, gap) = (4., 24., 4.);
    fig.height_mm = top + 5. * (h + gap) + 8.;
    for (row, (k, sanya, label, lim, yt)) in panels.into_iter().enumerate() {
        let last = row == 4;
        let mut ax = Axes::new([0., ndays as f64], lim, if last { r"$\text{China local time (UTC+8)}$" } else { "" }, label);
        ax.xticks = ticks.clone();
        ax.xminor_ticks = vec![];
        ax.xticklabels = Some(labels.clone());
        ax.show_x_axis = last;
        ax.yticks = yt;
        let mut p = Panel::new(Rect::new(22., top + row as f64 * (h + gap), 150., h), ax);
        if let Some(s) = sanya {
            let pts: Vec<[f64; 2]> = (0..nb).map(|b| [xd(centre[b]), mean[s][b]]).collect();
            let l = Line::series(pts, 1);
            if row == 0 {
                p.legend = Some(Legend::new(vec![l.legend(r"$\text{Sanya only}$")]));
            }
            p.push(Layer::Line(l));
        } else {
            p.push(Layer::Line(Line::new(vec![[0., 0.], [ndays as f64, 0.]], "#999999")));
        }
        let mut pts = vec![];
        let mut bounds = vec![];
        for b in 0..nb {
            let (m, e) = (mean[k][b], err[k][b]);
            if m.is_finite() && e.is_finite() {
                pts.push([xd(centre[b]), m.clamp(lim[0], lim[1])]);
                bounds.push([(m - e).max(lim[0]), (m + e).min(lim[1])]);
            }
        }
        p.errorbars(&pts, None, Some(&bounds), "black", 0.4, 0., 0.6)?;
        p.markers(&mut fig, &pts, &MarkerStyle { shape: MarkerShape::Circle, size_pt: 1.6, color: [0., 0., 0.] })?;
        fig.panels.push(p);
    }
    for ext in ["png", "svg"] {
        fig.save(format!("{out}.{ext}"))?;
    }
    println!("{} bins with data", count.iter().filter(|c| **c >= 3.).count());
    Ok(())
}
