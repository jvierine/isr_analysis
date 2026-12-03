//! tristatic_series OUT_PREFIX SPAN_START SPAN_DAYS BIN_S SANYA_EXPORT.h5|none FIT.h5...
//!
//! Time series of the Sanya-Danzhou-Wenchang joint fits (`tristatic fit`
//! products) beside Sanya-only estimates. Dwells with lag-1 SNR of at least 3
//! at all three sites (detectable signal) are combined
//! over all beams in BIN_S bins (axis ranges expand to show every bin):
//! inverse-variance weighted means, with the error of the mean inflated by
//! sqrt(chi2/dof) of the bin scatter when it exceeds one. The common volumes
//! of the different beams lie within about 150 km of each other near 350 km,
//! so a bin value is a regional average.
//!
//! Bistatic density: each remote site's fitted amplitude summed over its echo
//! window is A = C Ne sigma (sigma the per-electron cross-section at the fitted
//! Ti, Te and Bragg wavenumber). C is calibrated per site and transmit beam as
//! the median of A / (Ne_Sanya sigma) over all dwells, with Ne_Sanya from the
//! Sanya full-profile fit at the common volume; Ne_site = A / (C sigma).
//!
//! Sanya-only velocity (SANYA_EXPORT from export_joint_beams): per bin, one
//! uniform 3-D velocity fitted by weighted least squares to the line-of-sight
//! velocities (toward the radar positive) of all beams' gates at 320-380 km,
//! using each gate's local line-of-sight direction (gates with Ne below
//! 1e10 m^-3, without detectable signal, are not used); projected on the magnetic
//! axes at 350 km above Sanya. Gate errors within a profile are correlated
//! through the spline, so the formal errors are optimistic; the chi-square
//! inflation absorbs part of that. Sanya gates with velocity error above
//! 100 m/s are not used, and velocity bins (either method) whose error of the
//! mean exceeds 100 m/s are left empty.
//!
//! Writes OUT_PREFIX.h5 and OUT_PREFIX.png/svg. The span starts at local
//! midnight (UTC+8).
use anyhow::{ensure, Result};
use chrono::{DateTime, NaiveDate};
use nalgebra::{Matrix3, Vector3};
use rustplotlib::*;
use std::collections::HashMap;
use syisr_ac::tristatic as tri;

const LOCAL_S: i64 = 8 * 3600;
const Q: [&str; 8] = ["ti_k", "te_k", "v_perp_east_m_s", "v_perp_north_m_s", "v_parallel_m_s", "v_east_m_s", "v_north_m_s", "v_up_m_s"];
const ZWIN: [f64; 2] = [320., 380.];
/// Sanya-only gates below this density carry no detectable signal [m^-3].
const NE_DETECT: f64 = 1e10;
/// Tri-static dwells need this lag-1 SNR at every site.
const MIN_SNR: f64 = 3.;
/// Velocity gates and bin means with a larger one-sigma error are not used [m/s].
const MAX_V_SIGMA: f64 = 100.;
const C_TRI: &str = "#000000";
const C_SY: &str = "#D55E00";
const C_DZ: &str = "#0072B2";
const C_WC: &str = "#009E73";

fn sigma_name(q: &str) -> String {
    if q.ends_with("_k") { q.replace("_k", "_sigma_k") } else { q.replace("_m_s", "_sigma_m_s") }
}
fn rgb(h: &str) -> [f64; 3] {
    let v = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).unwrap() as f64 / 255.;
    [v(1), v(3), v(5)]
}

/// Weighted-mean accumulator: sum w, sum w x, sum w x^2, n.
#[derive(Clone, Copy, Default)]
struct Acc([f64; 4]);
impl Acc {
    fn add(&mut self, x: f64, s: f64) {
        if x.is_finite() && s > 0. && s.is_finite() {
            let w = 1. / (s * s);
            self.0[0] += w;
            self.0[1] += w * x;
            self.0[2] += w * x * x;
            self.0[3] += 1.;
        }
    }
    fn get(&self) -> (f64, f64) {
        let [w, wx, wxx, n] = self.0;
        if n < 3. {
            return (f64::NAN, f64::NAN);
        }
        let m = wx / w;
        let chi2 = (wxx - w * m * m).max(0.);
        (m, (1. / w).sqrt() * (chi2 / (n - 1.)).sqrt().max(1.))
    }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 7, "tristatic_series OUT_PREFIX SPAN_START SPAN_DAYS BIN_S SANYA_EXPORT.h5|none FIT.h5...");
    let out = &a[1];
    let t0 = NaiveDate::parse_from_str(&a[2], "%Y%m%d")?.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp() - LOCAL_S;
    let ndays: i64 = a[3].parse()?;
    let bin: f64 = a[4].parse()?;
    let nb = (ndays as f64 * 86400. / bin).ceil() as usize;
    let bin_of = |t: f64| -> Option<usize> {
        let b = ((t - t0 as f64) / bin).floor();
        (b >= 0. && b < nb as f64).then_some(b as usize)
    };

    // Tri-static dwells.
    struct Dw { t: f64, beam: (i64, i64), v: Vec<f64>, s: Vec<f64>, ne: f64, amp: [f64; 2], amp_s: [f64; 2], xs: [f64; 2] }
    let mut dw: Vec<Dw> = vec![];
    for p in &a[6..] {
        let f = hdf5::File::open(p)?;
        let r = |n: &str| -> Result<Vec<f64>> { Ok(f.dataset(n)?.read_raw()?) };
        let t = r("utc_unix_s")?;
        let (conv, rc, az, el, ne) = (r("converged")?, r("reduced_chi_square")?, r("tx_azimuth_deg")?, r("tx_elevation_deg")?, r("ne_m3_sanya")?);
        let vals: Vec<Vec<f64>> = Q.iter().map(|q| r(q)).collect::<Result<_>>()?;
        let sigs: Vec<Vec<f64>> = Q.iter().map(|q| r(&sigma_name(q))).collect::<Result<_>>()?;
        let site = |s: &str| -> Result<[Vec<f64>; 3]> {
            let n = r(&format!("{s}_gate_count"))?;
            let amp = r(&format!("amplitude_{s}"))?;
            let ampe = r(&format!("amplitude_sigma_{s}"))?;
            // Echo energy over the window: mean amplitude times gate count.
            Ok([amp.iter().zip(&n).map(|(a, n)| a * n).collect(), ampe.iter().zip(&n).map(|(a, n)| a * n).collect(), r(&format!("cross_section_{s}"))?])
        };
        let (dz, wc) = (site("dz")?, site("wc")?);
        let snr = [r("lag1_snr_sanya")?, r("lag1_snr_dz")?, r("lag1_snr_wc")?];
        for i in 0..t.len() {
            // Every fitted dwell is kept; the inverse-variance weights carry
            // the quality. Convergence and chi-square are stored, not used to cut.
            let _ = (&conv, &rc);
            // No detectable signal at some site (lag-1 SNR below 3): no estimate.
            if !snr.iter().all(|x| x[i] >= MIN_SNR) {
                continue;
            }
            dw.push(Dw {
                t: t[i],
                beam: ((az[i] * 10.).round() as i64, (el[i] * 10.).round() as i64),
                v: vals.iter().map(|v| v[i]).collect(),
                s: sigs.iter().map(|v| v[i]).collect(),
                ne: ne[i],
                amp: [dz[0][i], wc[0][i]],
                amp_s: [dz[1][i], wc[1][i]],
                xs: [dz[2][i], wc[2][i]],
            });
        }
    }
    ensure!(!dw.is_empty(), "no converged tri-static dwells");
    // Remote density calibration per site and transmit beam.
    let mut cal: HashMap<(usize, (i64, i64)), f64> = HashMap::new();
    for s in 0..2 {
        let mut by: HashMap<(i64, i64), Vec<f64>> = HashMap::new();
        for d in &dw {
            let c = d.amp[s] / (d.ne * d.xs[s]);
            if c.is_finite() && c > 0. {
                by.entry(d.beam).or_default().push(c);
            }
        }
        for (b, mut v) in by {
            v.sort_by(f64::total_cmp);
            cal.insert((s, b), v[v.len() / 2]);
        }
    }
    let mut tri_acc = vec![[Acc::default(); 8]; nb];
    let mut ne_acc = vec![[Acc::default(); 3]; nb]; // Sanya, DZ, WC
    for d in &dw {
        let Some(b) = bin_of(d.t) else { continue };
        for k in 0..8 {
            tri_acc[b][k].add(d.v[k], d.s[k]);
        }
        // Sanya Ne: plain mean (no per-dwell error in the product).
        ne_acc[b][0].add(d.ne, d.ne);
        for s in 0..2 {
            if let Some(c) = cal.get(&(s, d.beam)) {
                let n = d.amp[s] / (c * d.xs[s]);
                ne_acc[b][1 + s].add(n, n * d.amp_s[s] / d.amp[s]);
            }
        }
    }

    // Sanya-only multi-beam velocity.
    let mut sy_v = vec![[f64::NAN; 6]; nb]; // v_perp_e, v_perp_n, v_par, sigmas
    let mut sy_t = vec![[Acc::default(); 2]; nb]; // Ti, Te at 320-380 km
    if a[5] != "none" {
        let f = hdf5::File::open(&a[5])?;
        let mut rows: Vec<Vec<(Vector3<f64>, f64, f64)>> = vec![vec![]; nb];
        for name in f.member_names()? {
            if !name.starts_with("beam_") {
                continue;
            }
            let g = f.group(&name)?;
            let az: f64 = g.attr("azimuth_deg")?.read_scalar()?;
            let el: f64 = g.attr("elevation_deg")?.read_scalar()?;
            let r = |n: &str| -> Result<Vec<f64>> { Ok(g.dataset(n)?.read_raw()?) };
            let (start, alt, rng, conv) = (r("profile_start_utc_unix_s")?, r("altitude_km")?, r("slant_range_km")?, r("converged")?);
            let (v, vs, ti, tis, te, tes) = (r("velocity_m_s")?, r("velocity_sigma_m_s")?, r("ti_k")?, r("ti_sigma_k")?, r("te_k")?, r("te_sigma_k")?);
            let ne = r("ne_m3")?;
            let np = start.len();
            let d = tri::ray(&tri::SANYA, az, el, 1.);
            for (gi, &z) in alt.iter().enumerate() {
                if z < ZWIN[0] || z > ZWIN[1] {
                    continue;
                }
                let p = tri::position(&tri::SANYA) + d * rng[gi];
                let (la, lo) = tri::lat_lon_deg(&p);
                let [e, n, u] = tri::enu(la, lo);
                let los = Vector3::new(d.dot(&e), d.dot(&n), d.dot(&u));
                for i in 0..np {
                    let Some(b) = bin_of(start[i]) else { continue };
                    if conv[i] <= 0. {
                        continue;
                    }
                    let k = gi * np + i;
                    // Gates without detectable signal are not used.
                    if !(ne[k] >= NE_DETECT) || !(vs[k] <= MAX_V_SIGMA) {
                        continue;
                    }
                    // Toward the radar positive: v_los = -los . v.
                    if v[k].is_finite() && vs[k] > 0. {
                        rows[b].push((-los, v[k], vs[k]));
                    }
                    sy_t[b][0].add(ti[k], tis[k]);
                    sy_t[b][1].add(te[k], tes[k]);
                }
            }
        }
        let pz = tri::position(&tri::SANYA) + tri::ray(&tri::SANYA, 0., 90., 1.) * 350.;
        let (la, lo) = tri::lat_lon_deg(&pz);
        let bned = syisr_ac::geomagnetic::igrf14(2025.42, la, lo, 350.)?;
        let bn = bned.iter().map(|x| x * x).sum::<f64>().sqrt();
        let ax = tri::magnetic_axes([bned[1] / bn, bned[0] / bn, -bned[2] / bn]);
        let m = Matrix3::from_fn(|i, j| ax[i][j]);
        for b in 0..nb {
            let rs = &rows[b];
            if rs.len() < 6 {
                continue;
            }
            let mut nm = Matrix3::zeros();
            let mut rhs = Vector3::zeros();
            for (h, y, s) in rs {
                let w = 1. / (s * s);
                nm += h * h.transpose() * w;
                rhs += h * (y * w);
            }
            let Some(cov) = nm.try_inverse() else { continue };
            let x = cov * rhs;
            let chi2: f64 = rs.iter().map(|(h, y, s)| ((y - h.dot(&x)) / s).powi(2)).sum();
            let cov = cov * (chi2 / (rs.len() - 3) as f64).max(1.);
            let vm = m * x;
            let cm = m * cov * m.transpose();
            let se = [cm[(0, 0)].sqrt(), cm[(1, 1)].sqrt(), cm[(2, 2)].sqrt()];
            if se.iter().all(|e| *e <= MAX_V_SIGMA) {
                sy_v[b] = [vm[0], vm[1], vm[2], se[0], se[1], se[2]];
            }
        }
    }

    // HDF5 product.
    let centre: Vec<f64> = (0..nb).map(|b| t0 as f64 + (b as f64 + 0.5) * bin).collect();
    let f = hdf5::File::create(format!("{out}.h5"))?;
    let w = |n: &str, v: Vec<f64>| -> Result<()> {
        f.new_dataset_builder().with_data(&v).create(n)?;
        Ok(())
    };
    w("bin_centre_utc_unix_s", centre.clone())?;
    w("tristatic_dwell_count", tri_acc.iter().map(|x| x[0].0[3]).collect())?;
    for (k, q) in Q.iter().enumerate() {
        // Same velocity precision cut as the figure.
        let (m, e): (Vec<f64>, Vec<f64>) = tri_acc.iter().map(|x| {
            let (m, e) = x[k].get();
            if k >= 2 && !(e <= MAX_V_SIGMA) { (f64::NAN, f64::NAN) } else { (m, e) }
        }).unzip();
        w(&format!("tristatic_{q}"), m)?;
        w(&format!("tristatic_{}", sigma_name(q)), e)?;
    }
    for (s, n) in ["sanya", "dz", "wc"].iter().enumerate() {
        w(&format!("ne_m3_{n}"), ne_acc.iter().map(|x| x[s].get().0).collect())?;
        if s > 0 {
            w(&format!("ne_sigma_m3_{n}"), ne_acc.iter().map(|x| x[s].get().1).collect())?;
        }
    }
    for (k, q) in ["v_perp_east_m_s", "v_perp_north_m_s", "v_parallel_m_s"].iter().enumerate() {
        w(&format!("sanya_{q}"), sy_v.iter().map(|x| x[k]).collect())?;
        w(&format!("sanya_{}", sigma_name(q)), sy_v.iter().map(|x| x[3 + k]).collect())?;
    }
    w("sanya_ti_k", sy_t.iter().map(|x| x[0].get().0).collect())?;
    w("sanya_te_k", sy_t.iter().map(|x| x[1].get().0).collect())?;
    let desc = format!("Tri-static (Sanya, Danzhou, Wenchang) joint fits and Sanya-only estimates in {bin} s bins over all beams near the 350 km common volume. Tri-static: inverse-variance means of dwells with lag-1 SNR of at least 3 at all sites (velocity bins with error of the mean above 100 m/s are NaN), error of the mean inflated by sqrt(chi2/dof) when above one. Bistatic Ne: remote echo energy over the window divided by the per-electron cross-section, calibrated per site and transmit beam to the median Sanya full-profile Ne at the common volume over the interval. Sanya-only velocity: uniform 3-D velocity fitted to all beams' line-of-sight velocities at {}-{} km (gates with Ne of at least 1e10 m^-3 and velocity error at most 100 m/s; bins with velocity error above 100 m/s are NaN), chi-square inflated; Sanya-only Ti/Te: inverse-variance means over the same gates. Magnetic axes: perpendicular east (horizontal), perpendicular north (up and northward), parallel to B. Bins with fewer than 3 samples are NaN.", ZWIN[0], ZWIN[1]);
    f.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("description")?.write_scalar(&desc.parse::<hdf5::types::VarLenUnicode>()?)?;

    // Figure.
    let ticks: Vec<f64> = (0..=2 * ndays).map(|i| i as f64 * 0.5).collect();
    let labels: Vec<String> = ticks.iter().map(|d| {
        let t = DateTime::from_timestamp(t0 + LOCAL_S + (d * 86400.) as i64, 0).unwrap();
        if d.fract() == 0. { format!(r"$\text{{{}}}$", t.format("%d %b")) } else { r"$\text{12:00}$".to_string() }
    }).collect();
    let xd = |t: f64| (t - t0 as f64) / 86400.;
    let dx = 0.2 * bin / 86400.;
    // (label, limits, ticks, series: (color, shape, legend, x offset, values, sigmas))
    type S = (&'static str, MarkerShape, &'static str, f64, Vec<f64>, Vec<f64>);
    // Velocity bins whose error of the mean exceeds MAX_V_SIGMA are not usable estimates.
    let vcut = |k: usize, m: f64, e: f64| -> (f64, f64) { if k >= 2 && !(e <= MAX_V_SIGMA) { (f64::NAN, f64::NAN) } else { (m, e) } };
    let tri_s = |k: usize| -> (Vec<f64>, Vec<f64>) { tri_acc.iter().map(|x| { let (m, e) = x[k].get(); vcut(k, m, e) }).unzip() };
    let col = |v: &Vec<[f64; 6]>, k: usize| -> Vec<f64> { v.iter().map(|x| x[k]).collect() };
    let lg = |v: Vec<f64>| -> Vec<f64> { v.iter().map(|x| x.log10()).collect() };
    let ne_s = |s: usize| -> (Vec<f64>, Vec<f64>) {
        let (m, e): (Vec<f64>, Vec<f64>) = ne_acc.iter().map(|x| x[s].get()).unzip();
        let e = m.iter().zip(&e).map(|(m, e)| if s == 0 { f64::NAN } else { e / (m * std::f64::consts::LN_10) }).collect();
        (lg(m), e)
    };
    let nan = vec![f64::NAN; nb];
    let (sy_ti, sy_te): (Vec<f64>, Vec<f64>) = sy_t.iter().map(|x| (x[0].get().0, x[1].get().0)).unzip();
    let mut rows: Vec<(&str, [f64; 2], Vec<f64>, Vec<S>)> = vec![];
    {
        let (a0, e0) = ne_s(0);
        let (a1, e1) = ne_s(1);
        let (a2, e2) = ne_s(2);
        rows.push((r"$\log_{10} N_e\;[\mathrm{m^{-3}}]$", [10.5, 12.5], vec![11., 12.], vec![
            (C_SY, MarkerShape::Square, r"$\text{Sanya}$", -dx, a0, e0),
            (C_DZ, MarkerShape::Circle, r"$\text{Danzhou}$", 0., a1, e1),
            (C_WC, MarkerShape::Diamond, r"$\text{Wenchang}$", dx, a2, e2),
        ]));
    }
    let (m, e) = tri_s(0);
    rows.push((r"$T_i\;[\mathrm{K}]$", [600., 2200.], vec![1000., 1500., 2000.], vec![
        (C_SY, MarkerShape::Square, r"$\text{Sanya only}$", -dx, sy_ti, nan.clone()),
        (C_TRI, MarkerShape::Triangle, r"$\text{Tri-static}$", dx, m, e),
    ]));
    let (m, e) = tri_s(1);
    rows.push((r"$T_e\;[\mathrm{K}]$", [600., 3200.], vec![1000., 2000., 3000.], vec![
        (C_SY, MarkerShape::Square, r"$\text{Sanya only}$", -dx, sy_te, nan.clone()),
        (C_TRI, MarkerShape::Triangle, r"$\text{Tri-static}$", dx, m, e),
    ]));
    for (k, lab) in [r"$v_{\perp E}\;[\mathrm{m\,s^{-1}}]$", r"$v_{\perp N}\;[\mathrm{m\,s^{-1}}]$", r"$v_{\parallel}\;[\mathrm{m\,s^{-1}}]$"].into_iter().enumerate() {
        let (m, e) = tri_s(2 + k);
        rows.push((lab, [-150., 150.], vec![-100., 0., 100.], vec![
            (C_SY, MarkerShape::Square, r"$\text{Sanya only}$", -dx, col(&sy_v, k), col(&sy_v, 3 + k)),
            (C_TRI, MarkerShape::Triangle, r"$\text{Tri-static}$", dx, m, e),
        ]));
    }
    let nr = rows.len();
    let mut fig = Figure::new(IntendedUse::ArticleWide);
    let (top, h, gap) = (12., 26., 7.);
    fig.height_mm = top + nr as f64 * (h + gap) + 6.;
    for (row, (label0, lim0, yt0, mut series)) in rows.into_iter().enumerate() {
        // Velocity panels reaching beyond +-1000 m/s are drawn in km/s.
        let big = label0.contains(r"m\,s") && series.iter().flat_map(|x| x.4.iter()).any(|v| v.abs() >= 1000.);
        let owned;
        let (label, lim0, yt0): (&str, [f64; 2], Vec<f64>) = if big {
            for x in series.iter_mut() {
                x.4.iter_mut().for_each(|v| *v /= 1000.);
                x.5.iter_mut().for_each(|v| *v /= 1000.);
            }
            owned = label0.replace(r"\mathrm{m\,s^{-1}}", r"\mathrm{km\,s^{-1}}");
            (owned.as_str(), [lim0[0] / 1000., lim0[1] / 1000.], vec![0.])
        } else { (label0, lim0, yt0) };
        // Axis range grows to include every plotted value; nothing is dropped.
        let (mut lo, mut hi) = (lim0[0], lim0[1]);
        for (_, _, _, _, m, _) in &series {
            for v in m.iter().filter(|v| v.is_finite()) {
                lo = lo.min(*v);
                hi = hi.max(*v);
            }
        }
        let pad = 0.04 * (hi - lo);
        let lim = if lo < lim0[0] || hi > lim0[1] { [lo - pad, hi + pad] } else { lim0 };
        let yt: Vec<f64> = if lim == lim0 { yt0 } else {
            let raw = (lim[1] - lim[0]) / 4.;
            let mag = 10f64.powf(raw.log10().floor());
            let step = [1., 2., 5., 10.].iter().map(|m| m * mag).find(|s| *s >= raw).unwrap();
            let mut v = vec![];
            let mut x = (lim[0] / step).ceil() * step;
            while x <= lim[1] { v.push(if x.abs() < 1e-9 * step { 0. } else { x }); x += step; }
            v
        };
        let last = row + 1 == nr;
        let mut ax = Axes::new([0., ndays as f64], lim, if last { r"$\text{China local time (UTC+8)}$" } else { "" }, label);
        ax.xticks = ticks.clone();
        ax.xminor_ticks = vec![];
        ax.xticklabels = Some(labels.clone());
        ax.show_x_axis = last;
        ax.yticks = yt;
        let mut p = Panel::new(Rect::new(32., top + row as f64 * (h + gap), 136., h), ax);
        if lim[0] < 0. {
            p.push(Layer::Line(Line::new(vec![[0., 0.], [ndays as f64, 0.]], "#999999")));
        }
        let mut legend = vec![];
        for (color, shape, name, off, m, e) in series {
            let mut pts = vec![];
            let mut bounds = vec![];
            for b in 0..nb {
                // Values outside the axis range are left out rather than pinned to it.
                if m[b].is_finite() && m[b] >= lim[0] && m[b] <= lim[1] {
                    pts.push([xd(centre[b]) + off, m[b]]);
                    bounds.push(if e[b].is_finite() { [(m[b] - e[b]).max(lim[0]), (m[b] + e[b]).min(lim[1])] } else { [m[b], m[b]] });
                }
            }
            p.errorbars(&pts, None, Some(&bounds), color, 0.4, 0., 0.7)?;
            p.markers(&mut fig, &pts, &MarkerStyle { shape, size_pt: 1.8, color: rgb(color) })?;
            legend.push(LegendEntry { label: name.into(), symbol: LegendSymbol::Marker { shape, color: color.into(), size_pt: 2.4 } });
        }
        if row == 0 {
            // One shared key for all panels, above the top panel.
            legend.push(LegendEntry { label: r"$\text{Tri-static}$".into(), symbol: LegendSymbol::Marker { shape: MarkerShape::Triangle, color: C_TRI.into(), size_pt: 2.4 } });
            let mut l = Legend::new(legend);
            l.columns = l.entries.len();
            l.position = LegendPosition::OutsideAboveCenter;
            p.legend = Some(l);
        }
        fig.panels.push(p);
    }
    for ext in ["png", "svg"] {
        fig.save(format!("{out}.{ext}"))?;
    }
    println!("{} tri-static dwells; calibration constants:", dw.len());
    let mut keys: Vec<_> = cal.iter().collect();
    keys.sort_by_key(|x| *x.0);
    for ((s, (az, el)), c) in keys {
        println!("  {} az {:.1} el {:.1}: {c:.3e}", ["DZ", "WC"][*s], *az as f64 / 10., *el as f64 / 10.);
    }
    Ok(())
}
