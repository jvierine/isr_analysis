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
/// Sanya-only Ti/Te gates with a larger one-sigma error are not used [K].
const MAX_T_SIGMA: f64 = 200.;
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
    // SPAN_DAYS may be fractional (e.g. 6.34 to end at 08 LT, 00 UTC).
    let ndays: f64 = a[3].parse()?;
    let bin: f64 = a[4].parse()?;
    let nb = (ndays * 86400. / bin).ceil() as usize;
    let bin_of = |t: f64| -> Option<usize> {
        let b = ((t - t0 as f64) / bin).floor();
        (b >= 0. && b < nb as f64).then_some(b as usize)
    };

    // Tri-static dwells.
    struct Dw { t: f64, beam: (i64, i64), v: Vec<f64>, s: Vec<f64>, ne: f64, amp: [f64; 2], amp_s: [f64; 2], xs: [f64; 2] }
    let mut dw: Vec<Dw> = vec![];
    // Every column of the reported dwells, in the same order as `dw`.
    let mut table: Vec<(String, Vec<f64>)> = vec![];
    for p in &a[6..] {
        let f = hdf5::File::open(p)?;
        let r = |n: &str| -> Result<Vec<f64>> { Ok(f.dataset(n)?.read_raw()?) };
        let names = f.member_names()?;
        let cols: Vec<Vec<f64>> = names.iter().map(|n| r(n)).collect::<Result<_>>()?;
        if table.is_empty() {
            table = names.iter().map(|n| (n.clone(), vec![])).collect();
        }
        ensure!(table.len() == names.len() && table.iter().zip(&names).all(|(t, n)| &t.0 == n), "fit files differ in columns");
        let t = r("utc_unix_s")?;
        let (conv, rc, az, el, ne) = (r("converged")?, r("reduced_chi_square")?, r("tx_azimuth_deg")?, r("tx_elevation_deg")?, r("ne_m3_sanya")?);
        let vals: Vec<Vec<f64>> = Q.iter().map(|q| r(q)).collect::<Result<_>>()?;
        let sigs: Vec<Vec<f64>> = Q.iter().map(|q| r(&sigma_name(q))).collect::<Result<_>>()?;
        let weighted = names.iter().any(|n| n == "remote_gates_power_weighted");
        let site = |s: &str| -> Result<[Vec<f64>; 3]> {
            let n = r(&format!("{s}_gate_count"))?;
            let amp = r(&format!("amplitude_{s}"))?;
            let ampe = r(&format!("amplitude_sigma_{s}"))?;
            // Echo measure: the power-weighted gate average's amplitude (fits
            // with remote_gates_power_weighted), else the uniform mean amplitude
            // times the gate count.
            let n: Vec<f64> = if weighted { vec![1.; n.len()] } else { n };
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
            for (c, col) in table.iter_mut().zip(&cols) {
                c.1.push(col[i]);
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
    // Fractional standard error of each constant (1.4826 MAD / median / sqrt n)
    // and the number of dwells it rests on.
    let mut cal_err: HashMap<(usize, (i64, i64)), (f64, usize)> = HashMap::new();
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
            let med = v[v.len() / 2];
            let mut dev: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
            dev.sort_by(f64::total_cmp);
            cal.insert((s, b), med);
            cal_err.insert((s, b), (1.4826 * dev[dev.len() / 2] / med / (v.len() as f64).sqrt(), v.len()));
        }
    }
    let mut tri_acc = vec![[Acc::default(); 8]; nb];
    let mut ne_acc = vec![[Acc::default(); 3]; nb]; // Sanya (from the export), DZ, WC
    let mut cal_frac = vec![[0f64; 2]; nb]; // mean calibration fractional error per bin
    // Per-dwell bistatic density: value, statistical sigma, calibration fraction.
    let mut dne = vec![[[f64::NAN; 3]; 2]; dw.len()];
    for (j, d) in dw.iter().enumerate() {
        for s in 0..2 {
            if let (Some(c), Some((e, _))) = (cal.get(&(s, d.beam)), cal_err.get(&(s, d.beam))) {
                let n = d.amp[s] / (c * d.xs[s]);
                dne[j][s] = [n, n * d.amp_s[s] / d.amp[s], *e];
            }
        }
        let Some(b) = bin_of(d.t) else { continue };
        for k in 0..8 {
            tri_acc[b][k].add(d.v[k], d.s[k]);
        }
        for s in 0..2 {
            let [n, e, c] = dne[j][s];
            if n.is_finite() && e > 0. {
                ne_acc[b][1 + s].add(n, e);
                cal_frac[b][s] += c;
            }
        }
    }
    for b in 0..nb {
        for s in 0..2 {
            let k = ne_acc[b][1 + s].0[3];
            if k > 0. {
                cal_frac[b][s] /= k;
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
            let nes = r("ne_sigma_m3")?;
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
                    // Temperature gates with a larger error are not usable.
                    if tis[k] <= MAX_T_SIGMA && tes[k] <= MAX_T_SIGMA {
                        sy_t[b][0].add(ti[k], tis[k]);
                        sy_t[b][1].add(te[k], tes[k]);
                    }
                    ne_acc[b][0].add(ne[k], nes[k]);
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

    // HDF5 event product.
    let centre: Vec<f64> = (0..nb).map(|b| t0 as f64 + (b as f64 + 0.5) * bin).collect();
    let f = hdf5::File::create(format!("{out}.h5"))?;
    let text = |g: &hdf5::Location, n: &str, v: &str| -> Result<()> {
        g.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create(n)?.write_scalar(&v.parse::<hdf5::types::VarLenUnicode>()?)?;
        Ok(())
    };
    let num = |g: &hdf5::Location, n: &str, v: f64| -> Result<()> {
        g.new_attr::<f64>().shape(()).create(n)?.write_scalar(&v)?;
        Ok(())
    };
    let units = |n: &str| -> &str {
        if n.contains("utc_unix_s") { "s since 1970-01-01 UTC" }
        else if n.ends_with("_m_s") { "m s^-1" }
        else if n.contains("_m3") { "m^-3" }
        else if n.ends_with("_km") { "km" }
        else if n.ends_with("_deg") { "deg" }
        else if n.ends_with("_k") { "K" }
        else if n.ends_with("_rad_m") { "rad m^-1" }
        else if n.starts_with("amplitude") { "raw receiver lag-product units" }
        else { "1" }
    };
    let put = |g: &hdf5::Group, n: &str, v: &[f64], desc: &str| -> Result<()> {
        let d = g.new_dataset_builder().with_data(v).create(n)?;
        text(&d, "units", units(n))?;
        if !desc.is_empty() { text(&d, "description", desc)?; }
        Ok(())
    };
    text(&f, "title", "SYISR tri-static (Sanya, Danzhou, Wenchang) ionospheric parameters, 30 May - 3 June 2025 storm")?;
    text(&f, "description", &format!("Common-volume plasma parameters from joint fits of the Sanya monostatic and the Danzhou and Wenchang bistatic alternating-code autocorrelation functions (isotropic Ti and Te, 3-D ion velocity, Ne and H+ fixed from the Sanya full-profile fit), with Sanya-only multi-beam estimates near the same altitude and bistatic densities calibrated against Sanya. Every value has a one-sigma uncertainty (_sigma_). Estimates are reported only where the signal is detectable: tri-static dwells need lag-1 SNR of at least {MIN_SNR} at every site, Sanya-only gates need Ne of at least {NE_DETECT:e} m^-3 and line-of-sight velocity sigma at most {MAX_V_SIGMA} m/s (and Ti/Te sigma at most {MAX_T_SIGMA} K for their temperatures), and velocity bins with sigma above {MAX_V_SIGMA} m/s are NaN. Magnetic axes: perpendicular east (horizontal, normal to B), perpendicular north (perpendicular-east x B-hat, upward and northward), parallel to B-hat. Velocities in local geographic east/north/up are also given. Time is UTC."))?;
    num(&f, "radar_frequency_hz", 430.2e6)?;
    num(&f, "remote_receiver_delay_us", 171.)?;
    num(&f, "phase_table_steering_scale", 1.)?;
    num(&f, "common_volume_altitude_km", 350.)?;
    text(&f, "common_volume_echo_window_km", "329-367 (zenith beam, median)")?;
    text(&f, "sites", &format!("Sanya {:.4}N {:.4}E (transmit/receive); Danzhou {:.1}N {:.1}E (receive); Wenchang {:.1}N {:.1}E (receive)", tri::SANYA.lat_deg, tri::SANYA.lon_deg, tri::DANZHOU.lat_deg, tri::DANZHOU.lon_deg, tri::WENCHANG.lat_deg, tri::WENCHANG.lon_deg))?;
    text(&f, "geomagnetic_field", "IGRF-14 at epoch 2025.42")?;
    text(&f, "time_zone_note", "All times UTC; China local time is UTC+8.")?;

    // Binned.
    let g = f.create_group(&format!("binned_{}s", bin as i64))?;
    text(&g, "description", &format!("{bin} s bins over all beams. Tri-static: inverse-variance means of the reported dwells; sigma is the error of the mean, inflated by sqrt(chi2/dof) of the bin scatter when above one. Sanya-only: velocity is one uniform 3-D velocity fitted by weighted least squares to all beams' line-of-sight velocities at {}-{} km (chi-square inflated; gate errors within one profile are correlated, so the sigma is a lower bound); Ti, Te and Ne are inverse-variance means over the same gates. Bistatic Ne: per-dwell echo energy / (C sigma_xs), C calibrated per site and transmit beam (group calibration); ne_sigma_m3 combines the statistical error of the mean with the mean calibration fractional error. Bins with fewer than 3 samples are NaN.", ZWIN[0], ZWIN[1]))?;
    put(&g, "bin_centre_utc_unix_s", &centre, "")?;
    num(&g, "bin_width_s", bin)?;
    put(&g, "tristatic_dwell_count", &tri_acc.iter().map(|x| x[0].0[3]).collect::<Vec<_>>(), "Reported tri-static dwells per bin")?;
    for (k, q) in Q.iter().enumerate() {
        let (m, e): (Vec<f64>, Vec<f64>) = tri_acc.iter().map(|x| {
            let (m, e) = x[k].get();
            if k >= 2 && !(e <= MAX_V_SIGMA) { (f64::NAN, f64::NAN) } else { (m, e) }
        }).unzip();
        put(&g, &format!("tristatic_{q}"), &m, "")?;
        put(&g, &format!("tristatic_{}", sigma_name(q)), &e, "")?;
    }
    for (k, q) in ["v_perp_east_m_s", "v_perp_north_m_s", "v_parallel_m_s"].iter().enumerate() {
        put(&g, &format!("sanya_{q}"), &sy_v.iter().map(|x| x[k]).collect::<Vec<_>>(), "")?;
        put(&g, &format!("sanya_{}", sigma_name(q)), &sy_v.iter().map(|x| x[3 + k]).collect::<Vec<_>>(), "")?;
    }
    for (k, q) in ["ti_k", "te_k"].iter().enumerate() {
        let (m, e): (Vec<f64>, Vec<f64>) = sy_t.iter().map(|x| x[k].get()).unzip();
        put(&g, &format!("sanya_{q}"), &m, "")?;
        put(&g, &format!("sanya_{}", sigma_name(q)), &e, "")?;
    }
    let (m, e): (Vec<f64>, Vec<f64>) = ne_acc.iter().map(|x| x[0].get()).unzip();
    put(&g, "sanya_ne_m3", &m, "")?;
    put(&g, "sanya_ne_sigma_m3", &e, "")?;
    for (s, n) in ["danzhou", "wenchang"].iter().enumerate() {
        let (m, e): (Vec<f64>, Vec<f64>) = (0..nb).map(|b| {
            let (m, e) = ne_acc[b][1 + s].get();
            (m, (e * e + (m * cal_frac[b][s]).powi(2)).sqrt())
        }).unzip();
        put(&g, &format!("{n}_ne_m3"), &m, "")?;
        put(&g, &format!("{n}_ne_sigma_m3"), &e, "")?;
    }

    // Dwells.
    let g = f.create_group("dwells")?;
    text(&g, "description", &format!("Reported tri-static dwells (one per Sanya 60 s dwell with simultaneous remote dwells and lag-1 SNR of at least {MIN_SNR} at every site): all columns of the joint fit. Formal one-sigma errors from the Gauss-Newton curvature of a likelihood in which each site's lag products enter with their full covariance (all lags, real and imaginary; correlation pooled per site, beam and UTC hour from the cycle scatter with shrinkage, scaled by the dwell's own standard deviations; sites independent), not scaled by the reduced chi-square (stored). ne_m3_sanya is the Sanya full-profile density at the common volume (its uncertainty is in the binned group, sanya_ne_sigma_m3); bistatic densities ne_m3_danzhou/wenchang carry a statistical sigma and a calibration fractional error."))?;
    for (n, v) in &table {
        put(&g, n, v, "")?;
    }
    for (s, n) in ["danzhou", "wenchang"].iter().enumerate() {
        put(&g, &format!("ne_m3_{n}"), &dne.iter().map(|x| x[s][0]).collect::<Vec<_>>(), "")?;
        put(&g, &format!("ne_sigma_m3_{n}"), &dne.iter().map(|x| x[s][1]).collect::<Vec<_>>(), "Statistical (amplitude) one-sigma")?;
        put(&g, &format!("ne_calibration_fractional_error_{n}"), &dne.iter().map(|x| x[s][2]).collect::<Vec<_>>(), "Fractional standard error of the site/beam calibration constant")?;
    }

    // Calibration.
    let g = f.create_group("calibration")?;
    text(&g, "description", "Bistatic density calibration: echo energy (amplitude x gate count) = C Ne sigma_xs. C per site and transmit beam is the median of energy / (Ne_Sanya sigma_xs) over all reported dwells, with Ne_Sanya the Sanya full-profile fit at the common volume; fractional_error = 1.4826 MAD / median / sqrt(count).")?;
    let mut keys: Vec<_> = cal.keys().copied().collect();
    keys.sort();
    put(&g, "station_danzhou0_wenchang1", &keys.iter().map(|k| k.0 as f64).collect::<Vec<_>>(), "")?;
    put(&g, "tx_azimuth_deg", &keys.iter().map(|k| k.1 .0 as f64 / 10.).collect::<Vec<_>>(), "")?;
    put(&g, "tx_elevation_deg", &keys.iter().map(|k| k.1 .1 as f64 / 10.).collect::<Vec<_>>(), "")?;
    put(&g, "constant", &keys.iter().map(|k| cal[k]).collect::<Vec<_>>(), "C in raw receiver units per (m^-3 x cross-section)")?;
    put(&g, "fractional_error", &keys.iter().map(|k| cal_err[k].0).collect::<Vec<_>>(), "")?;
    put(&g, "dwell_count", &keys.iter().map(|k| cal_err[k].1 as f64).collect::<Vec<_>>(), "")?;

    // Figure.
    // Noon ticks are labelled up to five days; longer spans show them as minor ticks.
    let half_day = ndays <= 5.;
    let ticks: Vec<f64> = (0..=(2. * ndays).floor() as i64).map(|i| i as f64 * 0.5).filter(|d| half_day || d.fract() == 0.).collect();
    let noon: Vec<f64> = if half_day { vec![] } else { (0..ndays.ceil() as i64).map(|i| i as f64 + 0.5).filter(|d| *d <= ndays).collect() };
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
        let e = m.iter().zip(&e).map(|(m, e)| e / (m * std::f64::consts::LN_10)).collect();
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
        let mut ax = Axes::new([0., ndays], lim, if last { r"$\text{China local time (UTC+8)}$" } else { "" }, label);
        ax.xticks = ticks.clone();
        ax.xminor_ticks = noon.clone();
        ax.xticklabels = Some(labels.clone());
        ax.show_x_axis = last;
        ax.yticks = yt;
        let mut p = Panel::new(Rect::new(32., top + row as f64 * (h + gap), 136., h), ax);
        if lim[0] < 0. {
            p.push(Layer::Line(Line::new(vec![[0., 0.], [ndays, 0.]], "#999999")));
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
