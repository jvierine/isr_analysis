//! memo115 INPUT.h5 OUT_DIR [NOPRIOR.h5]
//!
//! Figures for HPLA Memo 115: line-of-sight ion velocity of the 480 us uncoded
//! long pulse (LP480) on 13 January 2024 against the alternating code (AC) on
//! 25 January 2025, with the AC profiles brought to the LP480 range resolution.
//! INPUT.h5 is written by syisr/operations/memo115_extract.py.
//!
//! LP480 velocity range kernel. A lag-l product of gate (index i, nu samples) is
//! summed over samples k = i-l .. i+nu-1 (lp480::weight), so every lag covers the
//! same union of source delays. Its unnormalized range weighting S_l(s) is the
//! sum over k of the overlap of [t_k + l dt - T, t_k] with the source delay s,
//! T = 480 us, dt = 10 us. With the ion-line ACF rho(tau) of a representative
//! F-region plasma (theory::Theory, O+), the Doppler information of lag l at low
//! SNR is I_l = (l dt)^2 rho(l dt)^2 (int S_l)^2 / (l + nu): the phase slope is
//! 4 pi tau / lambda, signal amplitude grows with int S_l and noise variance with
//! the number of summed products. The velocity kernel is
//! K(dr) = sum_l I_l S_l(dr)/int S_l / sum_l I_l, dr = c (s - s_c)/2 relative to
//! the common support centre s_c (all lags share it). Day: Ti 1100 K, Te 2000 K;
//! night: Ti = Te = 900 K; gates below 400 km have nu = 3.
//!
//! AC matched velocity at slant range r0 of a beam: sum_g K(r_g - r0) P_g v_g /
//! sum_g K(r_g - r0) P_g over the native AC gates, P_g = Ne_g / r_g^2 (echo power),
//! accepted only when the gates cover at least 90 % of the kernel. The day kernel
//! applies 06-18 h solar local time, the night kernel otherwise.
//!
//! Products on a 10 km altitude grid, 150-700 km:
//!  kernel.{png,svg}    lag range weightings, lag information, effective kernels;
//!  zenith.{png,svg}    vertical-beam LOS velocity: LP480, AC native, AC matched;
//!  oblique.{png,svg}   same for the 45 deg south beam;
//!  scatter.{png,svg}   robust window-to-window LOS scatter versus altitude, day
//!                      and night, with the median electron density;
//!  drifts.{png,svg}    E x B perpendicular east and upward drift, 250-400 km.
//! Usable LOS samples: accepted fit, |v| < 1900 m/s, Ne > 1e10 m^-3. Scatter is
//! 1.4826 MAD(v(t+1) - v(t)) / sqrt 2 over all beams of the class (day 08-17 h,
//! night 20-05 h solar local time); it includes real 30-minute changes. Drifts
//! follow lp480_year_summary: robust regional inversion (syisr_ac::drift) per
//! altitude with at least five beams, median over consistent altitudes, at least
//! four required. memo115.h5 holds every plotted array.
//!
//! NOPRIOR.h5 (optional) is the same extraction with the LP480 day refitted
//! without the altitude-curvature prior on velocity. Its LP velocity is shown
//! as fitted (native) and averaged with the LP480 velocity kernel exactly as
//! the AC matched product (kernel-averaged), against INPUT's LP480 and AC
//! matched:
//!  prior.{png,svg}     scatter versus altitude, day and night.
use anyhow::{ensure, Context, Result};
use rustplotlib::*;
use std::path::Path;

const DT_US: f64 = 10.;
const PW_US: f64 = 480.;
const NU: i64 = 3;
const NL: usize = 47;
const C_KM_PER_US: f64 = 0.299792458 / 2.; // one-way km per microsecond of delay
const SLT_OFFSET_H: f64 = 109.6222 / 15.;
const LO: f64 = 150.;
const HI: f64 = 700.;
const DZ: f64 = 10.;

#[derive(Clone)]
struct Mode {
    t0: i64,
    az: Vec<f64>,
    el: Vec<f64>,
    nb: usize,
    ng: usize,
    range: Vec<f64>,
    alt: Vec<f64>,
    v: Vec<f64>,
    ne: Vec<f64>,
    ok: Vec<u8>,
    exposure: Vec<f64>,
}

fn read(f: &hdf5::File, g: &str) -> Result<Mode> {
    let d = |n: &str| -> Result<Vec<f64>> { Ok(f.dataset(&format!("{g}/{n}"))?.read_raw::<f64>()?) };
    let shape = f.dataset(&format!("{g}/los_velocity_m_s"))?.shape();
    ensure!(shape[0] == 48, "48 windows expected");
    let t: Vec<i64> = f.dataset(&format!("{g}/window_start_utc_s"))?.read_raw()?;
    Ok(Mode {
        t0: t[0],
        az: d("azimuth_deg")?,
        el: d("elevation_deg")?,
        nb: shape[1],
        ng: shape[2],
        range: d("range_km")?,
        alt: d("altitude_km")?,
        v: d("los_velocity_m_s")?,
        ne: d("ne_m3")?,
        ok: f.dataset(&format!("{g}/ok"))?.read_raw()?,
        exposure: d("exposure_s")?,
    })
}

fn spherical_range(z: f64, el: f64) -> f64 {
    let s = el.to_radians().sin();
    let re = 6371.;
    -re * s + ((re * s).powi(2) + z * z + 2. * re * z).sqrt()
}

/// Linear interpolation of y(x) at x0 over finite samples, no extrapolation.
fn interp(x: &[f64], y: &[f64], x0: f64) -> f64 {
    let p: Vec<(f64, f64)> = x.iter().zip(y).filter(|(a, b)| a.is_finite() && b.is_finite()).map(|(a, b)| (*a, *b)).collect();
    for w in p.windows(2) {
        let ((xa, ya), (xb, yb)) = (w[0], w[1]);
        if (xa <= x0 && x0 <= xb) || (xb <= x0 && x0 <= xa) {
            return if xb == xa { ya } else { ya + (yb - ya) * (x0 - xa) / (xb - xa) };
        }
    }
    f64::NAN
}

fn median(mut x: Vec<f64>) -> f64 {
    x.retain(|v| v.is_finite());
    if x.is_empty() {
        return f64::NAN;
    }
    x.sort_by(f64::total_cmp);
    let n = x.len();
    if n % 2 == 1 { x[n / 2] } else { 0.5 * (x[n / 2 - 1] + x[n / 2]) }
}

fn robust_sigma_of_differences(d: Vec<f64>) -> f64 {
    if d.len() < 10 {
        return f64::NAN;
    }
    let m = median(d.clone());
    1.4826 * median(d.iter().map(|x| (x - m).abs()).collect()) / 2f64.sqrt()
}

/// Ion-line ACF rho(tau) for lags 1..NL (10 us steps), normalized at zero lag.
fn acf(ti: f64, te: f64) -> Result<Vec<f64>> {
    let t = syisr_ac::theory::Theory::new(300., 50.)?;
    let s = t.spectrum(ti, te, 0., 0., 0., 1e11);
    let s0: f64 = s.iter().sum();
    Ok((1..=NL)
        .map(|l| {
            let tau = l as f64 * DT_US * 1e-6;
            t.f.iter().zip(&s).map(|(f, p)| p * (2. * std::f64::consts::PI * f * tau).cos()).sum::<f64>() / s0
        })
        .collect())
}

/// Unnormalized lag-l source-delay weighting on a grid of delays s (us).
fn lag_weight(l: usize, s: &[f64], ds: f64) -> Vec<f64> {
    let l = l as i64;
    s.iter()
        .map(|&x| {
            let (a, b) = (x - 0.5 * ds, x + 0.5 * ds);
            (-l..NU)
                .map(|k| {
                    let t = k as f64 * DT_US;
                    let (lo, hi) = (t + l as f64 * DT_US - PW_US, t);
                    (hi.min(b) - lo.max(a)).max(0.)
                })
                .sum::<f64>()
                / ds
        })
        .collect()
}

struct Kernel {
    dr: Vec<f64>,
    k: Vec<f64>,
    info: Vec<f64>,
    rho: Vec<f64>,
    equivalent_width_km: f64,
    fwhm_km: f64,
}

fn kernel(ti: f64, te: f64, s: &[f64], ds: f64, sc: f64) -> Result<Kernel> {
    let rho = acf(ti, te)?;
    let mut k = vec![0.; s.len()];
    let mut info = vec![0.; NL];
    for l in 1..=NL {
        let w = lag_weight(l, s, ds);
        let area: f64 = w.iter().sum::<f64>() * ds;
        let tau = l as f64 * DT_US;
        info[l - 1] = tau * tau * rho[l - 1].powi(2) * area * area / (l as f64 + NU as f64);
        for (kk, ww) in k.iter_mut().zip(&w) {
            *kk += info[l - 1] * ww / area;
        }
    }
    let total: f64 = info.iter().sum();
    let dr: Vec<f64> = s.iter().map(|x| (x - sc) * C_KM_PER_US).collect();
    let drs = ds * C_KM_PER_US;
    // Normalize to unit area in range (km).
    let area: f64 = k.iter().sum::<f64>() * drs;
    for v in &mut k {
        *v /= area;
    }
    let peak = k.iter().cloned().fold(0., f64::max);
    let above: Vec<f64> = dr.iter().zip(&k).filter(|(_, v)| **v >= 0.5 * peak).map(|(r, _)| *r).collect();
    let fwhm_km = above.last().unwrap() - above.first().unwrap();
    Ok(Kernel { dr, k, info: info.iter().map(|v| v / total).collect(), rho, equivalent_width_km: 1. / peak, fwhm_km })
}

fn kernel_at(kr: &Kernel, d: f64) -> f64 {
    let step = kr.dr[1] - kr.dr[0];
    let x = (d - kr.dr[0]) / step;
    if x < 0. || x >= (kr.dr.len() - 1) as f64 {
        return 0.;
    }
    let i = x.floor() as usize;
    let u = x - i as f64;
    kr.k[i] * (1. - u) + kr.k[i + 1] * u
}

fn slt(t0: i64, w: usize) -> f64 {
    let utc_h = ((t0 % 86400) as f64 + 1800. * w as f64 + 900.) / 3600.;
    utc_h + SLT_OFFSET_H
}
fn is_day(h: f64) -> bool {
    let x = h.rem_euclid(24.);
    (6. ..18.).contains(&x)
}

/// [window, beam, level] LOS velocity and Ne on the altitude grid.
struct Gridded {
    v: Vec<f64>,
    ne: Vec<f64>,
}

fn grid_levels() -> Vec<f64> {
    let n = ((HI - LO) / DZ).round() as usize + 1;
    (0..n).map(|i| LO + DZ * i as f64).collect()
}

fn sample_native(m: &Mode, levels: &[f64]) -> Gridded {
    let nz = levels.len();
    let (mut v, mut ne) = (vec![f64::NAN; 48 * m.nb * nz], vec![f64::NAN; 48 * m.nb * nz]);
    for w in 0..48 {
        for b in 0..m.nb {
            if m.ok[w * m.nb + b] == 0 {
                continue;
            }
            let o = (w * m.nb + b) * m.ng;
            let (z, vv, nn) = (&m.alt[o..o + m.ng], &m.v[o..o + m.ng], &m.ne[o..o + m.ng]);
            for (k, &z0) in levels.iter().enumerate() {
                v[(w * m.nb + b) * nz + k] = interp(z, vv, z0);
                ne[(w * m.nb + b) * nz + k] = interp(z, nn, z0);
            }
        }
    }
    Gridded { v, ne }
}

fn sample_matched(m: &Mode, levels: &[f64], day: &Kernel, night: &Kernel) -> Gridded {
    let nz = levels.len();
    let mut out = sample_native(m, levels);
    for w in 0..48 {
        let kr = if is_day(slt(m.t0, w)) { day } else { night };
        for b in 0..m.nb {
            let i0 = (w * m.nb + b) * nz;
            if m.ok[w * m.nb + b] == 0 {
                continue;
            }
            let o = (w * m.nb + b) * m.ng;
            let gates: Vec<usize> = (0..m.ng).filter(|g| m.range[o + g].is_finite() && m.v[o + g].is_finite() && m.ne[o + g] > 0.).collect();
            for (k, &z0) in levels.iter().enumerate() {
                let r0 = spherical_range(z0, m.el[b]);
                let (mut num, mut den, mut cover) = (0., 0., 0.);
                for (j, &g) in gates.iter().enumerate() {
                    let r = m.range[o + g];
                    let kk = kernel_at(kr, r - r0);
                    if kk == 0. {
                        continue;
                    }
                    // Gate extent: half the spacing to each neighbour.
                    let lo = if j > 0 { m.range[o + gates[j - 1]] } else { r - 1.5 };
                    let hi = if j + 1 < gates.len() { m.range[o + gates[j + 1]] } else { r + 1.5 };
                    let width = 0.5 * (hi - lo);
                    let p = m.ne[o + g] / (r * r);
                    num += kk * width * p * m.v[o + g];
                    den += kk * width * p;
                    cover += kk * width;
                }
                out.v[i0 + k] = if cover >= 0.9 && den > 0. { num / den } else { f64::NAN };
            }
        }
    }
    out
}

fn usable(g: &Gridded, i: usize) -> bool {
    g.v[i].is_finite() && g.v[i].abs() < 1900. && g.ne[i] > 1e10
}

fn scatter(m: &Mode, g: &Gridded, nz: usize, day: bool) -> (Vec<f64>, Vec<f64>) {
    let mut sigma = vec![f64::NAN; nz];
    let mut pairs = vec![0.; nz];
    for k in 0..nz {
        let mut d = vec![];
        for w in 0..47 {
            let h = (slt(m.t0, w) + slt(m.t0, w + 1)) / 2.;
            let x = h.rem_euclid(24.);
            let class = if (8. ..17.).contains(&x) { Some(true) } else if !(5. ..20.).contains(&x) { Some(false) } else { None };
            if class != Some(day) {
                continue;
            }
            for b in 0..m.nb {
                let (i, j) = ((w * m.nb + b) * nz + k, ((w + 1) * m.nb + b) * nz + k);
                if usable(g, i) && usable(g, j) {
                    d.push(g.v[j] - g.v[i]);
                }
            }
        }
        pairs[k] = d.len() as f64;
        sigma[k] = robust_sigma_of_differences(d);
    }
    (sigma, pairs)
}

fn median_ne(m: &Mode, g: &Gridded, nz: usize, day: bool) -> Vec<f64> {
    (0..nz)
        .map(|k| {
            let mut x = vec![];
            for w in 0..48 {
                let h = slt(m.t0, w).rem_euclid(24.);
                let class = if (8. ..17.).contains(&h) { Some(true) } else if !(5. ..20.).contains(&h) { Some(false) } else { None };
                if class == Some(day) {
                    for b in 0..m.nb {
                        x.push(g.ne[(w * m.nb + b) * nz + k]);
                    }
                }
            }
            median(x)
        })
        .collect()
}

/// E x B east and up per window, median over consistent 250-400 km levels.
fn drifts(m: &Mode, g: &Gridded, levels: &[f64], epoch: f64) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let nz = levels.len();
    let (mut east, mut up, mut good) = (vec![f64::NAN; 48], vec![f64::NAN; 48], vec![0.; 48]);
    let ks: Vec<usize> = (0..nz).filter(|&k| (250. ..=400.).contains(&levels[k])).collect();
    let mut geom = vec![[0.; 3]; m.nb * nz];
    for b in 0..m.nb {
        for &k in &ks {
            geom[b * nz + k] = syisr_ac::drift::geometry_at_epoch(epoch, levels[k], m.az[b], m.el[b])?.magnetic_row;
        }
    }
    for w in 0..48 {
        let (mut e, mut u) = (vec![], vec![]);
        for &k in &ks {
            let (mut rows, mut y) = (vec![], vec![]);
            for b in 0..m.nb {
                let i = (w * m.nb + b) * nz + k;
                if usable(g, i) {
                    rows.push(geom[b * nz + k]);
                    y.push(g.v[i]);
                }
            }
            if y.len() < 5 {
                continue;
            }
            let Ok(fit) = syisr_ac::drift::invert(&rows, &y) else { continue };
            if fit.consistency_ok {
                e.push(fit.velocity_m_s[0]);
                u.push(fit.velocity_m_s[1]);
            }
        }
        good[w] = e.len() as f64;
        if e.len() >= 4 {
            east[w] = median(e);
            up[w] = median(u);
        }
    }
    Ok((east, up, good))
}

fn successive_sigma(x: &[f64]) -> f64 {
    let d: Vec<f64> = x.windows(2).filter(|p| p[0].is_finite() && p[1].is_finite()).map(|p| p[1] - p[0]).collect();
    if d.len() < 5 {
        return f64::NAN;
    }
    let m = median(d.clone());
    1.4826 * median(d.iter().map(|v| (v - m).abs()).collect()) / 2f64.sqrt()
}

fn segments(x: &[f64], y: &[f64]) -> Vec<Vec<[f64; 2]>> {
    let mut out = vec![];
    let mut cur: Vec<[f64; 2]> = vec![];
    for (a, b) in x.iter().zip(y) {
        if b.is_finite() {
            cur.push([*a, *b]);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn time_axis() -> (Vec<f64>, Vec<String>) {
    let ticks: Vec<f64> = (0..7).map(|i| 8. + 4. * i as f64).collect();
    let labels = ticks.iter().map(|t| format!("{:02}", (*t as i64).rem_euclid(24))).collect();
    (ticks, labels)
}

fn beam_index(m: &Mode, az: f64, el: f64) -> Result<usize> {
    (0..m.nb)
        .find(|&b| (m.az[b] - az).abs() < 1. && (m.el[b] - el).abs() < 1.)
        .ok_or_else(|| anyhow::anyhow!("beam az {az} el {el} missing"))
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 3 || a.len() == 4, "memo115 INPUT.h5 OUT_DIR [NOPRIOR.h5]");
    let out = Path::new(&a[2]);
    std::fs::create_dir_all(out)?;
    let f = hdf5::File::open(&a[1])?;
    let lp = read(&f, "lp")?;
    let ac = read(&f, "ac")?;
    ensure!(lp.nb == ac.nb, "beam sets differ");
    for b in 0..lp.nb {
        ensure!((lp.az[b] - ac.az[b]).abs() < 0.5 && (lp.el[b] - ac.el[b]).abs() < 0.5, "beam {b} differs");
    }

    // ------------------------------------------------------------------ kernel
    let ds = 0.5;
    let s: Vec<f64> = (0..((PW_US + 60.) / ds) as usize).map(|i| -PW_US - 10. + ds * (i as f64 + 0.5)).collect();
    let sc = ((NU - 1) as f64 * DT_US - PW_US) / 2.;
    let kd = kernel(1100., 2000., &s, ds, sc)?;
    let kn = kernel(900., 900., &s, ds, sc)?;
    println!(
        "kernel day: equivalent width {:.1} km FWHM {:.1} km; night: {:.1} km FWHM {:.1} km (slant range)",
        kd.equivalent_width_km, kd.fwhm_km, kn.equivalent_width_km, kn.fwhm_km
    );
    let levels = grid_levels();
    let nz = levels.len();
    let lpg = sample_native(&lp, &levels);
    let acn = sample_native(&ac, &levels);
    let acm = sample_matched(&ac, &levels, &kd, &kn);

    let h5 = hdf5::File::create(out.join("memo115.h5"))?;
    let put = |name: &str, v: &[f64], shape: &[usize]| -> Result<()> {
        h5.new_dataset::<f64>().shape(shape.to_vec()).create(name)?.write_raw(v)?;
        Ok(())
    };
    h5.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("description")?.write_scalar(
        &"HPLA Memo 115 figure data, written by isr_analysis/syisr/plots/src/bin/memo115.rs from memo115_extract.py output. LP480 13 Jan 2024 and AC 25 Jan 2025 30-minute beam fits; LOS velocity positive toward the radar; [window, beam, level] on altitude_km; AC matched = AC native gates weighted by the LP480 velocity range kernel and echo power."
            .parse::<hdf5::types::VarLenUnicode>()?,
    )?;
    put("altitude_km", &levels, &[nz])?;
    put("beam_azimuth_deg", &lp.az, &[lp.nb])?;
    put("beam_elevation_deg", &lp.el, &[lp.nb])?;
    for (name, g) in [("lp480", &lpg), ("ac_native", &acn), ("ac_matched", &acm)] {
        put(&format!("{name}_los_velocity_m_s"), &g.v, &[48, lp.nb, nz])?;
        put(&format!("{name}_ne_m3"), &g.ne, &[48, lp.nb, nz])?;
    }
    put("lp480_exposure_s", &lp.exposure, &[48, lp.nb])?;
    put("ac_exposure_s", &ac.exposure, &[48, ac.nb])?;
    put("kernel_slant_range_offset_km", &kd.dr, &[kd.dr.len()])?;
    put("kernel_day_per_km", &kd.k, &[kd.k.len()])?;
    put("kernel_night_per_km", &kn.k, &[kn.k.len()])?;
    put("lag_information_day", &kd.info, &[NL])?;
    put("lag_information_night", &kn.info, &[NL])?;
    put("acf_day", &kd.rho, &[NL])?;
    put("acf_night", &kn.rho, &[NL])?;
    let med_exp = |m: &Mode| median(m.exposure.iter().zip(&m.ok).filter(|(_, o)| **o == 1).map(|(e, _)| *e).collect());
    println!("median exposure per beam window: LP {:.0} s, AC {:.0} s", med_exp(&lp), med_exp(&ac));
    println!(
        "beam windows: LP {} converged; AC {} converged, {} at the iteration limit",
        lp.ok.iter().filter(|o| **o == 1).count(),
        ac.ok.iter().filter(|o| **o == 1).count(),
        ac.ok.iter().filter(|o| **o == 2).count()
    );
    // Check: AC statistics from converged fits only (iteration-limited windows removed).
    {
        let mut conv = ac.clone();
        for o in &mut conv.ok {
            if *o != 1 {
                *o = 0;
            }
        }
        let g = sample_matched(&conv, &levels, &kd, &kn);
        for day in [true, false] {
            let (sig, _) = scatter(&conv, &g, nz, day);
            let band = |lo: f64, hi: f64| median(levels.iter().zip(&sig).filter(|(z, _)| (lo..=hi).contains(*z)).map(|(_, s)| *s).collect());
            println!("converged-only AC matched {}: 250-400 km {:.1} 400-600 km {:.1} m/s", if day { "day" } else { "night" }, band(250., 400.), band(400., 600.));
        }
        let (e, u, _) = drifts(&conv, &g, &levels, 2025.07)?;
        println!("converged-only AC matched drift: east {:.1} up {:.1} m/s", successive_sigma(&e), successive_sigma(&u));
    }

    {
        let mut fig = Figure::new(IntendedUse::ArticleWide);
        fig.height_mm = 70.;
        // a) single-lag range weightings
        let mut ax = Axes::new([-45., 45.], [0., 1.1], r"Slant range offset (km)", r"$S_\ell/\max S_\ell$");
        ax.ylim = [0., 1.75];
        ax.xticks = vec![-40., -20., 0., 20., 40.];
        ax.yticks = vec![0., 0.5, 1.];
        let mut p = Panel::new(Rect::new(16., 6., 40., 52.), ax);
        let mut keys = vec![];
        for (i, l) in [1usize, 15, 35].iter().enumerate() {
            let w = lag_weight(*l, &s, ds);
            let mx = w.iter().cloned().fold(0., f64::max);
            let pts: Vec<_> = s.iter().zip(&w).map(|(x, y)| [(x - sc) * C_KM_PER_US, y / mx]).collect();
            let mut line = Line::series(pts, i);
            line.width_pt = 0.9;
            keys.push(line.legend(format!(r"{} $\mu$s", l * 10)));
            p.push(Layer::Line(line));
        }
        let mut legend = Legend::new(keys);
        legend.columns = 1;
        legend.position = LegendPosition::UpperRight;
        p.legend = Some(legend);
        fig.panels.push(p);
        fig.labels.push(Label::new(r"$a)$", 6., 4.));
        // b) lag information
        let lags: Vec<f64> = (1..=NL).map(|l| l as f64 * DT_US).collect();
        let mx = kd.info.iter().chain(&kn.info).cloned().fold(0., f64::max);
        let mut ax = Axes::new([0., 480.], [0., 1.1], r"Lag ($\mu$s)", r"$I_\ell/\max I_\ell$");
        ax.ylim = [0., 1.75];
        ax.xticks = vec![0., 160., 320., 480.];
        ax.yticks = vec![0., 0.5, 1.];
        let mut p = Panel::new(Rect::new(76., 6., 40., 52.), ax);
        let ld = Line::series(lags.iter().zip(&kd.info).map(|(x, y)| [*x, y / mx]).collect(), 0);
        let mut ln = Line::series(lags.iter().zip(&kn.info).map(|(x, y)| [*x, y / mx]).collect(), 1);
        ln.dash = Some("1.6 1.0".into());
        let mut legend = Legend::new(vec![ld.legend("Day"), ln.legend("Night")]);
        legend.columns = 1;
        legend.position = LegendPosition::UpperRight;
        p.legend = Some(legend);
        p.push(Layer::Line(ld));
        p.push(Layer::Line(ln));
        fig.panels.push(p);
        fig.labels.push(Label::new(r"$b)$", 66., 4.));
        // c) effective kernels
        let mx = kd.k.iter().chain(&kn.k).cloned().fold(0., f64::max);
        let mut ax = Axes::new([-45., 45.], [0., 1.1], r"Slant range offset (km)", r"$K/\max K$");
        ax.ylim = [0., 1.3];
        ax.xticks = vec![-40., -20., 0., 20., 40.];
        ax.yticks = vec![0., 0.5, 1.];
        let mut p = Panel::new(Rect::new(136., 6., 40., 52.), ax);
        let ld = Line::series(kd.dr.iter().zip(&kd.k).map(|(x, y)| [*x, y / mx]).collect(), 0);
        let mut ln = Line::series(kn.dr.iter().zip(&kn.k).map(|(x, y)| [*x, y / mx]).collect(), 1);
        ln.dash = Some("1.6 1.0".into());
        let mut gate = Line::new(vec![[-1.5, 1.2], [1.5, 1.2]], "#777777");
        gate.width_pt = 2.0;
        
        p.push(Layer::Line(ld));
        p.push(Layer::Line(ln));
        p.push(Layer::Line(gate));
        fig.panels.push(p);
        fig.labels.push(Label::new(r"$c)$", 126., 4.));
        for ext in ["png", "svg"] {
            fig.save(out.join(format!("kernel.{ext}"))).context("kernel")?;
        }
    }

    // ------------------------------------------------------------ velocity maps
    let (ticks, labels) = time_axis();
    let map = |name: &str, az: f64, el: f64| -> Result<()> {
        let b = beam_index(&lp, az, el)?;
        let mut fig = Figure::new(IntendedUse::ArticleWide);
        fig.height_mm = 128.;
        let scale = fig.scale(Scale::new([-100., 100.], Normalization::Linear, ColorMap::diverging())?);
        let ye: Vec<f64> = (0..=nz).map(|k| LO - DZ / 2. + DZ * k as f64).collect();
        let (hgt, gap, top) = (30., 9., 6.);
        let rows = [(&lp, &lpg, "LP480, 13 January 2024"), (&ac, &acn, "AC native, 25 January 2025"), (&ac, &acm, "AC at LP480 resolution, 25 January 2025")];
        for (row, (m, g, title)) in rows.iter().enumerate() {
            let xe: Vec<f64> = (0..=48).map(|w| slt(m.t0, 0) - 0.25 + 0.5 * w as f64).collect();
            let mut cells = vec![f64::NAN; nz * 48];
            for w in 0..48 {
                for k in 0..nz {
                    let i = (w * m.nb + b) * nz + k;
                    if usable(g, i) {
                        cells[k * 48 + w] = g.v[i].clamp(-100., 100.);
                    }
                }
            }
            let y = top + row as f64 * (hgt + gap);
            let mut ax = Axes::new([xe[0], xe[48]], [LO, HI], if row == 2 { r"Solar local time (h)" } else { "" }, r"$h$ (km)");
            ax.xticks = ticks.iter().cloned().filter(|t| *t >= xe[0] && *t <= xe[48]).collect();
            ax.xticklabels = Some(ticks.iter().zip(&labels).filter(|(t, _)| **t >= xe[0] && **t <= xe[48]).map(|(_, l)| l.clone()).collect());
            ax.yticks = vec![200., 400., 600.];
            let mut p = Panel::new(Rect::new(18., y, 132., hgt), ax);
            p.push(Layer::Pcolormesh(Field::new(xe, ye.clone(), cells, scale)?));
            fig.panels.push(p);
            fig.labels.push(Label::new(format!(r"${})$ {}", ["a", "b", "c"][row], title), 84., y - 2.));
        }
        let mut bar = Colorbar::new(Rect::new(154., top, 2.5, 3. * hgt + 2. * gap), scale, r"$v_{\mathrm{LOS}}$ (m\,s$^{-1}$), toward radar positive", vec![-100., -50., 0., 50., 100.]);
        bar.horizontal = false;
        fig.colorbars.push(bar);
        for ext in ["png", "svg"] {
            fig.save(out.join(format!("{name}.{ext}"))).context(name.to_string())?;
        }
        Ok(())
    };
    map("zenith", 358., 90.)?;
    map("oblique", 178., 45.)?;

    // ----------------------------------------------------------------- scatter
    let mut table = vec![];
    {
        let mut fig = Figure::new(IntendedUse::ArticleWide);
        fig.height_mm = 80.;
        let series = [(&lp, &lpg, "LP480"), (&ac, &acn, "AC native"), (&ac, &acm, "AC matched")];
        for (col, day) in [true, false].iter().enumerate() {
            let mut ax = Axes::new([0., 60.], [LO, HI], r"$\sigma_v$ (m\,s$^{-1}$)", if col == 0 { r"$h$ (km)" } else { "" });
            ax.xticks = vec![0., 20., 40., 60.];
            ax.yticks = vec![200., 400., 600.];
            let x0 = 16. + 56. * col as f64;
            let mut p = Panel::new(Rect::new(x0, 22., 46., 46.), ax);
            let mut keys = vec![];
            for (i, (m, g, name)) in series.iter().enumerate() {
                let (sig, pairs) = scatter(m, g, nz, *day);
                put(&format!("scatter_{}_{}", if *day { "day" } else { "night" }, name.replace(' ', "_").to_lowercase()), &sig, &[nz])?;
                put(&format!("pairs_{}_{}", if *day { "day" } else { "night" }, name.replace(' ', "_").to_lowercase()), &pairs, &[nz])?;
                let band = |lo: f64, hi: f64| median(levels.iter().zip(&sig).filter(|(z, _)| (lo..=hi).contains(*z)).map(|(_, s)| *s).collect());
                table.push((if *day { "day" } else { "night" }, *name, band(250., 400.), band(400., 600.)));
                let mut line = Line::series(sig.iter().zip(&levels).filter(|(s, _)| s.is_finite()).map(|(s, z)| [s.min(60.), *z]).collect(), i);
                line.width_pt = 0.9;
                if i == 1 {
                    line.dash = Some("1.6 1.0".into());
                }
                keys.push(line.legend(*name));
                p.push(Layer::Line(line));
            }
            if col == 1 {
                let mut legend = Legend::new(keys);
                legend.columns = 3;
                legend.position = LegendPosition::OutsideAboveCenter;
                p.legend = Some(legend);
            }
            fig.panels.push(p);
            fig.labels.push(Label::new(format!(r"${})$ {}", ["a", "b"][col], if *day { "Day" } else { "Night" }), x0 + 2., 16.));
        }
        let mut ax = Axes::new([10., 12.5], [LO, HI], r"$\log_{10} N_e$ (m$^{-3}$)", "");
        ax.xticks = vec![10., 11., 12.];
        ax.yticks = vec![200., 400., 600.];
        let x0 = 16. + 56. * 2.;
        let mut p = Panel::new(Rect::new(x0, 22., 46., 46.), ax);
        let mut keys = vec![];
        for (i, (m, g, name, day)) in [(&lp, &lpg, "LP480 day", true), (&ac, &acn, "AC day", true), (&lp, &lpg, "LP480 night", false), (&ac, &acn, "AC night", false)].iter().enumerate() {
            let ne = median_ne(m, g, nz, *day);
            put(&format!("median_ne_{}", name.replace(' ', "_").to_lowercase()), &ne, &[nz])?;
            let mut line = Line::series(ne.iter().zip(&levels).filter(|(n, _)| **n > 0.).map(|(n, z)| [n.log10(), *z]).collect(), if i % 2 == 0 { 0 } else { 2 });
            line.width_pt = 0.9;
            line.dash = if i >= 2 { Some("1.6 1.0".into()) } else { None };
            keys.push(line.legend(*name));
            p.push(Layer::Line(line));
        }
        let _ = keys;
        fig.panels.push(p);
        fig.labels.push(Label::new(r"$c)$ Median $N_e$", x0 + 8., 16.));
        for ext in ["png", "svg"] {
            fig.save(out.join(format!("scatter.{ext}"))).context("scatter")?;
        }
    }
    for (c, n, a1, a2) in &table {
        println!("scatter {c:5} {n:10} 250-400 km {a1:6.1} m/s  400-600 km {a2:6.1} m/s");
    }

    // ------------------------------------------------------------------ drifts
    {
        let (le, lu, lg) = drifts(&lp, &lpg, &levels, 2024.04)?;
        let (ne_, nu_, ng_) = drifts(&ac, &acn, &levels, 2025.07)?;
        let (me, mu, mg) = drifts(&ac, &acm, &levels, 2025.07)?;
        for (n, v) in [("lp480", [&le, &lu, &lg]), ("ac_native", [&ne_, &nu_, &ng_]), ("ac_matched", [&me, &mu, &mg])] {
            put(&format!("drift_{n}_east_m_s"), v[0], &[48])?;
            put(&format!("drift_{n}_up_m_s"), v[1], &[48])?;
            put(&format!("drift_{n}_consistent_levels"), v[2], &[48])?;
        }
        let count = |x: &[f64]| x.iter().filter(|v| v.is_finite()).count();
        for (n, e, u) in [("LP480", &le, &lu), ("AC native", &ne_, &nu_), ("AC matched", &me, &mu)] {
            println!(
                "drift {n:10}: {} of 48 windows; successive-difference sigma east {:.1} up {:.1} m/s",
                count(e),
                successive_sigma(e),
                successive_sigma(u)
            );
        }
        let mut fig = Figure::new(IntendedUse::ArticleWide);
        fig.height_mm = 104.;
        let xl = slt(lp.t0, 0);
        let xa = slt(ac.t0, 0);
        for (row, (label, series)) in [
            (r"$V_{E\times B}$ east (m\,s$^{-1}$)", [(&le, xl), (&ne_, xa), (&me, xa)]),
            (r"$V_{E\times B}$ up (m\,s$^{-1}$)", [(&lu, xl), (&nu_, xa), (&mu, xa)]),
        ]
        .iter()
        .enumerate()
        {
            let y = 14. + row as f64 * 44.;
            let lim = if row == 0 { [-200., 200.] } else { [-100., 100.] };
            let mut ax = Axes::new([7., 32.], lim, if row == 1 { r"Solar local time (h)" } else { "" }, *label);
            ax.xticks = ticks.clone();
            ax.xticklabels = Some(labels.clone());
            ax.yticks = if row == 0 { vec![-200., -100., 0., 100., 200.] } else { vec![-100., -50., 0., 50., 100.] };
            let mut p = Panel::new(Rect::new(20., y, 140., 34.), ax);
            let zero = Line::new(vec![[7., 0.], [32., 0.]], "#999999");
            p.push(Layer::Line(zero));
            let mut keys = vec![];
            for (i, (v, x0)) in series.iter().enumerate() {
                let x: Vec<f64> = (0..48).map(|w| x0 + 0.5 * w as f64).collect();
                let color = [[0.0, 0.447, 0.698], [0.835, 0.369, 0.0], [0.0, 0.620, 0.451]][i];
                let mut first = None;
                for seg in segments(&x, v) {
                    let mut line = Line::series(seg.clone(), i);
                    line.width_pt = 0.8;
                    if i == 1 {
                        line.dash = Some("1.6 1.0".into());
                    }
                    if first.is_none() {
                        first = Some(line.legend(["LP480, 13 Jan 2024", "AC native, 25 Jan 2025", "AC matched, 25 Jan 2025"][i]));
                    }
                    p.push(Layer::Line(line));
                    p.markers(&mut fig, &seg, &MarkerStyle { shape: MarkerShape::Circle, size_pt: 2.0, color })?;
                }
                if let Some(k) = first {
                    keys.push(k);
                }
            }
            if row == 0 {
                let mut legend = Legend::new(keys);
                legend.columns = 3;
                legend.position = LegendPosition::OutsideAboveCenter;
                p.legend = Some(legend);
            }
            fig.panels.push(p);
            fig.labels.push(Label::new(format!(r"${})$", ["a", "b"][row]), 6., y - 1.));
        }
        for ext in ["png", "svg"] {
            fig.save(out.join(format!("drifts.{ext}"))).context("drifts")?;
        }
    }

    // ------------------------------------------- LP480 without velocity prior
    if let Some(path) = a.get(3) {
        let np = read(&hdf5::File::open(path)?, "lp")?;
        ensure!(np.t0 == lp.t0 && np.nb == lp.nb && np.ng == lp.ng, "no-prior LP differs in day, beams or gates");
        let npn = sample_native(&np, &levels);
        let npk = sample_matched(&np, &levels, &kd, &kn);
        put("lp480_noprior_los_velocity_m_s", &npn.v, &[48, lp.nb, nz])?;
        put("lp480_noprior_kernel_averaged_los_velocity_m_s", &npk.v, &[48, lp.nb, nz])?;
        let series = [
            (&lp, &lpg, "LP480", 0usize),
            (&np, &npn, "LP480 no prior", 3),
            (&np, &npk, "LP480 no prior, kernel-averaged", 4),
            (&ac, &acm, "AC matched", 2),
        ];
        let mut fig = Figure::new(IntendedUse::ArticleWide);
        fig.height_mm = 86.;
        let mut rows = vec![];
        for (col, day) in [true, false].iter().enumerate() {
            let mut ax = Axes::new([0., 60.], [LO, HI], r"$\sigma_v$ (m\,s$^{-1}$)", if col == 0 { r"$h$ (km)" } else { "" });
            ax.xticks = vec![0., 20., 40., 60.];
            ax.yticks = vec![200., 400., 600.];
            let x0 = 30. + 70. * col as f64;
            let mut p = Panel::new(Rect::new(x0, 24., 56., 46.), ax);
            let mut keys = vec![];
            for (m, g, name, color) in &series {
                let (sig, _) = scatter(m, g, nz, *day);
                let tag = name.replace([' ', ','], "_").replace("__", "_").to_lowercase();
                put(&format!("prior_scatter_{}_{tag}", if *day { "day" } else { "night" }), &sig, &[nz])?;
                let band = |lo: f64, hi: f64| median(levels.iter().zip(&sig).filter(|(z, _)| (lo..=hi).contains(*z)).map(|(_, s)| *s).collect());
                rows.push((if *day { "day" } else { "night" }, *name, band(250., 400.), band(400., 600.)));
                let mut line = Line::series(sig.iter().zip(&levels).filter(|(s, _)| s.is_finite()).map(|(s, z)| [s.min(60.), *z]).collect(), *color);
                line.width_pt = 0.9;
                if *color == 3 {
                    line.dash = Some("1.6 1.0".into());
                }
                keys.push(line.legend(*name));
                p.push(Layer::Line(line));
            }
            if col == 0 {
                let mut legend = Legend::new(keys);
                legend.columns = 2;
                legend.position = LegendPosition::OutsideAboveCenter;
                p.legend = Some(legend);
            }
            fig.panels.push(p);
            fig.labels.push(Label::new(format!(r"${})$ {}", ["a", "b"][col], if *day { "Day" } else { "Night" }), x0 + 2., 20.));
        }
        for ext in ["png", "svg"] {
            fig.save(out.join(format!("prior.{ext}"))).context("prior")?;
        }
        for (c, n, a1, a2) in &rows {
            println!("prior scatter {c:5} {n:32} 250-400 km {a1:6.1} m/s  400-600 km {a2:6.1} m/s");
        }
        for (n, g) in [("LP480 no prior", &npn), ("LP480 no prior, kernel-averaged", &npk)] {
            let (e, u, _) = drifts(&np, g, &levels, 2024.04)?;
            let count = e.iter().filter(|v| v.is_finite()).count();
            println!("drift {n}: {count} of 48 windows; successive-difference sigma east {:.1} up {:.1} m/s", successive_sigma(&e), successive_sigma(&u));
        }
    }
    Ok(())
}
