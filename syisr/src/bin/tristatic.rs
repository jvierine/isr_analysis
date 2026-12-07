//! tristatic calibrate OUT.h5 STEER REMOTE_ROOT...
//! tristatic fit OUT.h5 STEER DELAYS SANYA_ROOT JOINT_ROOT DZ_ROOT WC_ROOT [SEARCH_KM] [MAX_LAG] [FRAC]
//!
//! Sanya-Danzhou-Wenchang analysis of the alternating-code storm data.
//! Remote roots are `syisr_ac` index/decode products of Danzhou or Wenchang
//! raw data decoded on native 20 us gates with no delay correction, so a
//! remote gate label r is c*t/2 from the nominal 667 us gate front and the
//! bistatic path is 2r - c*D for a remote receiver delay D. STEER is the
//! phase-table steering scale applied to all three arrays (1, or 440/430.2
//! for a 440 MHz table used at 430.2 MHz). The common volume of a remote site
//! is the closest approach of its receive beam to the Sanya beam.
//!
//! calibrate: per remote dwell, the transmit beam (raw header), the predicted
//! common-volume path, the observed echo peak (lag 1-3 power, 9 km smoothed,
//! half-path 250-800 km) and D = (2 r_peak - path)/c.
//!
//! fit: per Sanya dwell with both remote dwells at the same time, the decoded
//! lag products of the three sites over the full common-volume echo, averaged
//! over gates; their full covariance (all lags, real and imaginary) from the
//! complete-cycle scatter: correlations pooled per site, beam and UTC hour
//! (shrunk), scaled by the dwell's own standard deviations; used to whiten each
//! site's residuals; sites independent. A remote
//! site's window holds every gate with information about the common-volume
//! scatter: the contiguous run around the echo peak (searched within SEARCH_KM,
//! default 40, of the delay-corrected predicted half-path) whose 3-gate
//! smoothed lag 1-3 power is above the profile's noise + 3 sigma (and at least
//! FRAC, default 0, of the peak); its lag products are averaged with weights
//! proportional to the excess echo power (matched weighting). Each window maps to a transmit-range interval on the Sanya
//! beam (bistatic path 2r - cD); Sanya uses its gates over the union of the
//! two intervals. The scattering geometry of a site is evaluated at the
//! power-weighted transmit-range centroid of its window. The remote raw
//! delay equals Sanya's (HPLA memo 93: 0 us relative delay at both sites). One Maxwellian
//! O+/H+ plasma is fitted to all three ACFs (lags 1..MAX_LAG, default 40):
//! isotropic Ti and Te, a 3-D ion velocity, and one free amplitude per site.
//! Ne and the H+ fraction are fixed from the Sanya full-profile fit at the
//! common-volume altitude (Ne only enters through the Debye length, floored at
//! 1e10 m^-3). A dwell is not reported when the lag-1 SNR at the common volume
//! is below 3 at any site (TRISTATIC_MIN_SNR): no detectable signal. Each
//! site's model is A_s sum_f S_s(f) |H(f)|^2 exp(-2 pi i f tau) df with its own
//! Bragg wavenumber and aspect angle, S_s evaluated at v . k_s-hat, and H the
//! measured 100 kHz receiver FIR (assumed identical at all sites). DELAYS is
//! "D_DZ,D_WC" in microseconds.
include!("../glibc217.rs");
use anyhow::{anyhow, ensure, Context, Result};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex64 as C;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use syisr_ac::campaign::{self, Campaign, Dwell};
use syisr_ac::decode::{ProductDwell, NL};
use syisr_ac::theory::Theory;
use syisr_ac::tristatic::{self as tri, Site, DANZHOU, SANYA, WENCHANG};

const CKM_US: f64 = 0.299792458; // km per microsecond
/// Lower bound on the Ne used for the Debye length [m^-3].
const NE_FLOOR: f64 = 1e10;

fn station(root: &str) -> Result<Site> {
    let n = Path::new(root).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    if n.starts_with("DZ") { Ok(DANZHOU) } else if n.starts_with("WC") { Ok(WENCHANG) } else { Err(anyhow!("unknown remote site for {root}")) }
}
/// Transmit beam (az, el) from the first raw header of a dwell.
fn tx_beam(d: &Dwell) -> Result<(f64, f64)> {
    let s = d.spans.first().ok_or_else(|| anyhow!("dwell without spans"))?;
    let mut f = File::open(&s.file)?;
    f.seek(SeekFrom::Start(s.offset))?;
    let mut h = [0u8; 1024];
    f.read_exact(&mut h)?;
    let u = |o: usize| u16::from_le_bytes([h[o], h[o + 1]]) as f64 * 360. / 65536.;
    Ok((u(868), u(870)))
}
/// Mean lag products over cycles for gates `gates`, lags 1..=nl, and the
/// standard error of the mean from the per-cycle gate sums.
/// Gate-averaged lag products of one dwell and their full covariance.
pub struct Lags {
    pub mean: Vec<C>,
    /// One-sigma errors of the mean (real, imaginary) per lag.
    pub se: Vec<[f64; 2]>,
    /// Inverse Cholesky factor of the covariance of the mean of the 2 nl real
    /// components ordered (Re lag 1, Im lag 1, Re lag 2, ...): whitening matrix.
    pub whiten: DMatrix<f64>,
    /// Schaefer-Strimmer shrinkage intensity of the correlations toward zero.
    pub shrinkage: f64,
    /// Mean sample correlation between real parts of adjacent lags.
    pub adjacent_correlation: f64,
    /// Sample standard deviation of each of the 2 nl components over cycles.
    pub sd: Vec<f64>,
    /// Standardized cycle vectors (cycles x 2 nl) for pooling correlations.
    pub standardized: DMatrix<f64>,
}
/// Correlation statistics of standardized cycle vectors pooled over dwells:
/// sum of w w^T, sum of (w_i w_j)^2 and the number of cycle vectors.
#[derive(Clone)]
pub struct Pool {
    s1: DMatrix<f64>,
    s2: DMatrix<f64>,
    n: usize,
}
impl Pool {
    fn add(&mut self, w: &DMatrix<f64>) {
        self.s1 += w.transpose() * w;
        let w2 = w.map(|v| v * v);
        self.s2 += w2.transpose() * &w2;
        self.n += w.nrows();
    }
    fn new(m: usize) -> Self {
        Pool { s1: DMatrix::zeros(m, m), s2: DMatrix::zeros(m, m), n: 0 }
    }
}
/// Whitening matrix for one dwell from a pooled correlation matrix (shrunk
/// toward the identity with the Schaefer-Strimmer intensity of the pooled
/// sample) and the dwell's own standard deviations over its `n` cycles.
fn pooled_whiten(pool: &Pool, sd: &[f64], n: usize) -> Option<(DMatrix<f64>, f64, f64)> {
    let m = sd.len();
    let nn = pool.n as f64;
    if pool.n < 2 * m {
        return None;
    }
    let r = &pool.s1 / (nn - 1.);
    let (mut num, mut den) = (0., 0.);
    for i in 0..m {
        for j in 0..m {
            if i != j {
                let wbar = pool.s1[(i, j)] / nn;
                num += nn / (nn - 1.).powi(3) * (pool.s2[(i, j)] - nn * wbar * wbar).max(0.);
                den += r[(i, j)].powi(2);
            }
        }
    }
    let lam = if den > 0. { (num / den).clamp(0., 1.) } else { 1. };
    let cov = DMatrix::from_fn(m, m, |i, j| {
        let rho = if i == j { 1. } else { (1. - lam) * r[(i, j)] };
        rho * sd[i] * sd[j] / n as f64
    });
    let w = cov.cholesky()?.l().try_inverse()?;
    let adj = (0..m / 2 - 1).map(|q| r[(2 * q, 2 * q + 2)]).sum::<f64>() / (m / 2 - 1).max(1) as f64;
    Some((w, lam, adj))
}
/// Lag products averaged over `gates` with the covariance of their mean from
/// the scatter of complete code cycles. The sample correlation matrix of the
/// 2 nl real components is shrunk toward the identity with the
/// Schaefer-Strimmer (2005) optimal intensity (few cycles per dwell compared
/// with 2 nl), then rescaled by the sample standard deviations and divided by
/// the number of cycles.
fn lag_products(p: &ProductDwell, gates: &[usize], weights: Option<&[f64]>, nl: usize) -> Option<Lags> {
    let ng = p.ranges.len();
    let nc = p.cycles;
    if nc < 4 || gates.is_empty() {
        return None;
    }
    let mut per = vec![vec![C::default(); nl]; nc];
    let mut okc = vec![true; nc];
    // Gate weights (uniform, or proportional to the expected echo power).
    let wts: Vec<f64> = match weights {
        Some(w) => w.to_vec(),
        None => vec![1.; gates.len()],
    };
    let wsum: f64 = wts.iter().sum();
    if !(wsum > 0.) || wts.len() != gates.len() {
        return None;
    }
    for c in 0..nc {
        for l in 0..nl {
            let mut s = C::default();
            for (&g, &w) in gates.iter().zip(&wts) {
                let i = c * ng * NL + g * NL + l;
                if !p.valid[i] {
                    okc[c] = false;
                }
                s += C::new(p.values[i][0], p.values[i][1]) * w;
            }
            per[c][l] = s / wsum;
        }
    }
    let rows: Vec<&Vec<C>> = per.iter().zip(&okc).filter(|(_, o)| **o).map(|(r, _)| r).collect();
    let n = rows.len();
    if n < 4 {
        return None;
    }
    let mut mean = vec![C::default(); nl];
    for r in &rows {
        for l in 0..nl {
            mean[l] += r[l] / n as f64;
        }
    }
    let m = 2 * nl;
    // Standardized cycle vectors.
    let comp = |r: &Vec<C>, k: usize| if k % 2 == 0 { r[k / 2].re } else { r[k / 2].im };
    let mu: Vec<f64> = (0..m).map(|k| if k % 2 == 0 { mean[k / 2].re } else { mean[k / 2].im }).collect();
    let sd: Vec<f64> = (0..m).map(|k| (rows.iter().map(|r| (comp(r, k) - mu[k]).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt()).collect();
    if sd.iter().any(|v| !(v.is_finite() && *v > 0.)) {
        return None;
    }
    let w = DMatrix::from_fn(n, m, |c, k| (comp(rows[c], k) - mu[k]) / sd[k]);
    let r = w.transpose() * &w / (n - 1) as f64;
    // Variance of each sample correlation for the shrinkage intensity.
    let (mut num, mut den) = (0., 0.);
    for i in 0..m {
        for j in 0..m {
            if i == j {
                continue;
            }
            let wbar = (0..n).map(|c| w[(c, i)] * w[(c, j)]).sum::<f64>() / n as f64;
            let v = (0..n).map(|c| (w[(c, i)] * w[(c, j)] - wbar).powi(2)).sum::<f64>() * n as f64 / ((n - 1) as f64).powi(3);
            num += v;
            den += r[(i, j)].powi(2);
        }
    }
    let shrinkage = if den > 0. { (num / den).clamp(0., 1.) } else { 1. };
    let cov = DMatrix::from_fn(m, m, |i, j| {
        let rho = if i == j { 1. } else { (1. - shrinkage) * r[(i, j)] };
        rho * sd[i] * sd[j] / n as f64
    });
    let l = cov.clone().cholesky()?.l();
    let whiten = l.try_inverse()?;
    let se = (0..nl).map(|q| [cov[(2 * q, 2 * q)].sqrt(), cov[(2 * q + 1, 2 * q + 1)].sqrt()]).collect();
    let adjacent_correlation = (0..nl - 1).map(|q| r[(2 * q, 2 * q + 2)]).sum::<f64>() / (nl - 1).max(1) as f64;
    Some(Lags { mean, se, whiten, shrinkage, adjacent_correlation, sd, standardized: w })
}
/// Echo window around the peak of the 3-gate smoothed lag 1-3 power within
/// `search` km of `centre`: every contiguous gate whose smoothed power is above
/// the profile's noise level + 3 sigma (median and 1.4826 MAD of gates more
/// than 150 km from the peak; single-gate dips bridged) and at least `frac` of
/// the peak. Returns (gates, power-weighted range, peak power over noise,
/// smoothed profile, noise level, gate weights = smoothed excess power).
/// Lag 1-3 power profile (raw, 3-gate smoothed) and the noise level.
fn power_profile(p: &ProductDwell) -> Option<(Vec<f64>, Vec<f64>, f64)> {
    let (ng, nc) = (p.ranges.len(), p.cycles);
    if nc < 4 { return None; }
    let mut pw = vec![0.; ng];
    for g in 0..ng {
        for c in 0..nc {
            for l in 0..3 {
                let i = c * ng * NL + g * NL + l;
                if p.valid[i] { pw[g] += p.values[i][0]; }
            }
        }
    }
    let noise = p.noise.get(1).map(|v| v[0]).unwrap_or(1.).abs() * (3 * nc) as f64;
    let sm: Vec<f64> = (0..ng).map(|g| {
        let (a, b) = (g.saturating_sub(1), (g + 2).min(ng));
        pw[a..b].iter().sum::<f64>() / (b - a) as f64
    }).collect();
    Some((pw, sm, noise))
}
fn signal_window(p: &ProductDwell, centre: f64, search: f64, frac: f64) -> Option<(Vec<usize>, f64, f64, Vec<f64>, f64, Vec<f64>)> {
    let ng = p.ranges.len();
    let (_, sm, noise) = power_profile(p)?;
    let pk = (0..ng).filter(|&g| (p.ranges[g] - centre).abs() <= search).max_by(|&a, &b| sm[a].total_cmp(&sm[b]))?;
    let mut far: Vec<f64> = (0..ng).filter(|&g| (p.ranges[g] - p.ranges[pk]).abs() > 150.).map(|g| sm[g]).collect();
    far.sort_by(f64::total_cmp);
    let (base, thr) = if far.len() >= 10 {
        let med = far[far.len() / 2];
        let mut dev: Vec<f64> = far.iter().map(|x| (x - med).abs()).collect();
        dev.sort_by(f64::total_cmp);
        (med, med + 3. * 1.4826 * dev[dev.len() / 2])
    } else {
        (0., 0.)
    };
    if sm[pk] <= thr { return None; }
    let keep = |g: usize| sm[g] > thr && sm[g] >= frac * sm[pk];
    let (mut lo, mut hi) = (pk, pk);
    while lo > 0 && (keep(lo - 1) || (lo > 1 && keep(lo - 2))) { lo -= 1; }
    while hi + 1 < ng && (keep(hi + 1) || (hi + 2 < ng && keep(hi + 2))) { hi += 1; }
    let gates: Vec<usize> = (lo..=hi).collect();
    let weights: Vec<f64> = gates.iter().map(|&g| (sm[g] - base).max(0.)).collect();
    let w: f64 = weights.iter().sum();
    let r = gates.iter().zip(&weights).map(|(&g, w)| w * p.ranges[g]).sum::<f64>() / w.max(1e-300);
    Some((gates, r, sm[pk] / noise, sm, noise, weights))
}
fn load_remote(root: &str) -> Result<(Campaign, Site)> {
    Ok((campaign::load(&Path::new(root).join("campaign.h5"))?, station(root)?))
}
fn decoded(root: &str, id: usize) -> PathBuf {
    Path::new(root).join("decoded").join(format!("{id:06}.h5"))
}
fn write_columns(path: &str, cols: &[(&str, Vec<f64>)], desc: &str) -> Result<()> {
    let f = hdf5::File::create(path)?;
    syisr_ac::sanya::config::write_recipe(&f)?;
    if let Some(model)=syisr_ac::sanya::config::configured_model()? {
        f.new_dataset_builder().with_data(serde_json::to_string(&model)?.as_bytes()).create("brownian_config_json_utf8")?;
    }
    for (n, v) in cols {
        f.new_dataset_builder().with_data(v.as_slice()).create(*n)?;
    }
    f.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("description")?
        .write_scalar(&desc.parse::<hdf5::types::VarLenUnicode>()?)?;
    Ok(())
}

fn calibrate(out: &str, steer: f64, roots: &[String]) -> Result<()> {
    let mut rows: Vec<[f64; 10]> = vec![];
    for root in roots {
        let (c, site) = load_remote(root)?;
        let sid = if site.name == "Danzhou" { 0. } else { 1. };
        let found: Vec<[f64; 10]> = c.dwells.par_iter().filter_map(|d| {
            let path = decoded(root, d.id);
            if !path.exists() { return None; }
            let (taz, tel) = tx_beam(d).ok()?;
            let (t, _, miss) = tri::crossing((&SANYA, taz, tel), (&site, d.az, d.el), steer).ok()?;
            let pred = tri::path_km(&SANYA, taz, tel, steer, t, &site);
            let p: ProductDwell = campaign::load(&path).ok()?;
            let ng = p.ranges.len();
            let nc = p.cycles;
            if nc < 4 { return None; }
            let mut pw = vec![0.; ng];
            for g in 0..ng {
                for c in 0..nc {
                    for l in 0..3 {
                        let i = c * ng * NL + g * NL + l;
                        if p.valid[i] { pw[g] += p.values[i][0]; }
                    }
                }
            }
            let noise = p.noise.get(1).map(|v| v[0]).unwrap_or(1.).abs() * (3 * nc) as f64;
            let sm: Vec<f64> = (0..ng).map(|g| {
                let (a, b) = (g.saturating_sub(1), (g + 2).min(ng));
                pw[a..b].iter().sum::<f64>() / (b - a) as f64
            }).collect();
            let (mut best, mut gi) = (f64::MIN, 0);
            for g in 0..ng {
                if (250. ..=800.).contains(&p.ranges[g]) && sm[g] > best { best = sm[g]; gi = g; }
            }
            let r = p.ranges[gi];
            Some([d.start, sid, taz, tel, t, pred, r, (2. * r - pred) / CKM_US, best / noise, miss])
        }).collect();
        eprintln!("{root}: {} dwells", found.len());
        rows.extend(found);
    }
    rows.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let col = |k: usize| rows.iter().map(|r| r[k]).collect::<Vec<_>>();
    write_columns(out, &[
        ("utc_unix_s", col(0)), ("station_dz0_wc1", col(1)), ("tx_azimuth_deg", col(2)), ("tx_elevation_deg", col(3)),
        ("cv_tx_range_km", col(4)), ("cv_path_km", col(5)), ("peak_half_path_km", col(6)), ("delay_us", col(7)),
        ("peak_lag_power_over_noise", col(8)), ("beam_miss_km", col(9)),
    ], &format!("Remote echo-peak delay calibration; steering scale {steer}; delay = (2 r_peak - predicted common-volume path)/c."))?;
    for s in [0., 1.] {
        let mut by: HashMap<(i64, i64), Vec<f64>> = HashMap::new();
        for r in rows.iter().filter(|r| r[1] == s && r[8] > 0.05) {
            by.entry(((r[2] * 10.).round() as i64, (r[3] * 10.).round() as i64)).or_default().push(r[7]);
        }
        let mut keys: Vec<_> = by.keys().copied().collect();
        keys.sort();
        let mut all = vec![];
        for k in keys {
            let mut v = by[&k].clone();
            v.sort_by(|a, b| a.total_cmp(b));
            all.extend(v.iter().copied());
            println!("{} tx az {:5.1} el {:4.1}: {:4} dwells, median delay {:7.1} us", if s == 0. { "DZ" } else { "WC" }, k.0 as f64 / 10., k.1 as f64 / 10., v.len(), v[v.len() / 2]);
        }
        if !all.is_empty() {
            all.sort_by(|a, b| a.total_cmp(b));
            println!("{} all beams: median delay {:.1} us", if s == 0. { "DZ" } else { "WC" }, all[all.len() / 2]);
        }
    }
    Ok(())
}

struct Site3 {
    theory: Theory,
    k_enu: [f64; 3],
    h2: Vec<f64>,
    lag_phases: Vec<C>,
    data: Vec<C>,
    se: Vec<[f64; 2]>,
    whiten: DMatrix<f64>,
}
fn model(s: &Site3, x: &[f64], h: f64, ne: f64, nl: usize, amp: f64) -> Vec<C> {
    let v = x[2] * s.k_enu[0] + x[3] * s.k_enu[1] + x[4] * s.k_enu[2];
    let spec = s.theory.spectrum(x[0].exp(), x[1].exp(), v, h, 0., ne);
    let df = s.theory.f[1] - s.theory.f[0];
    let nf = spec.len();
    s.lag_phases.chunks_exact(nf).take(nl).map(|row| {
        let mut z = C::default();
        for (j, phase) in row.iter().enumerate() {
            let power = spec[j] * s.h2[j] * df;
            z += C::new(power * phase.re, power * phase.im);
        }
        z * amp
    }).collect()
}
/// Whitened residuals (full per-site lag-product covariance) for x = [ln Ti,
/// ln Te, vE, vN, vU, ln A_1..A_3].
fn residuals(sites: &[Site3], x: &[f64], h: f64, ne: f64, nl: usize) -> Vec<f64> {
    let mut r = vec![];
    for (i, s) in sites.iter().enumerate() {
        let m = model(s, x, h, ne, nl, x[5 + i].exp());
        // Whitened with the site's full lag-product covariance.
        let e = DVector::from_iterator(2 * nl, (0..nl).flat_map(|l| [s.data[l].re - m[l].re, s.data[l].im - m[l].im]));
        r.extend((&s.whiten * e).iter());
    }
    r
}
/// Levenberg-Marquardt with forward-difference Jacobian; returns (x, chi2,
/// dof, covariance, converged).
fn lm(sites: &[Site3], mut x: Vec<f64>, h: f64, ne: f64, nl: usize) -> (Vec<f64>, f64, usize, Option<DMatrix<f64>>, bool) {
    let n = x.len();
    let lower = [(200f64).ln(), (200f64).ln(), -3000., -3000., -3000., -60., -60., -60.];
    let upper = [(6000f64).ln(), (10000f64).ln(), 3000., 3000., 3000., 60., 60., 60.];
    let mut r = DVector::from_vec(residuals(sites, &x, h, ne, nl));
    let mut cost = r.norm_squared();
    let mut lambda = 1e-2;
    let mut converged = false;
    let step = [1e-4, 1e-4, 0.5, 0.5, 0.5, 1e-4, 1e-4, 1e-4];
    let jac = |x: &[f64], r0: &DVector<f64>| -> DMatrix<f64> {
        let mut j = DMatrix::zeros(r0.len(), n);
        for k in 0..n {
            let mut y = x.to_vec();
            y[k] += step[k];
            let rk = DVector::from_vec(residuals(sites, &y, h, ne, nl));
            j.set_column(k, &((rk - r0) / step[k]));
        }
        j
    };
    for _ in 0..60 {
        let j = jac(&x, &r);
        let jt = j.transpose();
        let a = &jt * &j;
        let g = &jt * &r;
        let mut improved = false;
        for _ in 0..12 {
            let mut aa = a.clone();
            for i in 0..n { aa[(i, i)] *= 1. + lambda; aa[(i, i)] += 1e-12; }
            let Some(dx) = aa.lu().solve(&(-&g)) else { lambda *= 10.; continue };
            let y: Vec<f64> = (0..n).map(|i| (x[i] + dx[i]).clamp(lower[i], upper[i])).collect();
            let ry = DVector::from_vec(residuals(sites, &y, h, ne, nl));
            let c = ry.norm_squared();
            if c < cost {
                let rel = (cost - c) / cost.max(1e-30);
                x = y; r = ry; cost = c; lambda = (lambda / 3.).max(1e-6); improved = true;
                if rel < 1e-7 { converged = true; }
                break;
            }
            lambda *= 10.;
        }
        if !improved || converged { converged = true; break; }
    }
    let j = jac(&x, &r);
    let cov = (j.transpose() * &j).try_inverse();
    let dof = r.len().saturating_sub(n);
    (x, cost, dof, cov, converged)
}

#[allow(clippy::too_many_arguments)]
fn fit(out: &str, steer: f64, delays: [f64; 2], sanya_root: &str, joint_root: &str, remotes: [&str; 2], search: f64, nl: usize, frac: f64) -> Result<()> {
    let sc: Campaign = campaign::load(&Path::new(sanya_root).join("campaign.h5"))?;
    let rem: Vec<(Campaign, Site)> = remotes.iter().map(|r| load_remote(r)).collect::<Result<_>>()?;
    // Remote dwells with transmit beams.
    let rdw: Vec<Vec<(Dwell, (f64, f64))>> = rem.iter().zip(remotes).map(|((c, _), root)| {
        c.dwells.par_iter().filter(|d| decoded(root, d.id).exists()).filter_map(|d| tx_beam(d).ok().map(|b| (d.clone(), b))).collect()
    }).collect();
    // Visit job id of each Sanya dwell (Ne and H+ from the full-profile fit).
    let mut job_of: HashMap<usize, String> = HashMap::new();
    for j in &sc.jobs {
        for &d in &j.dwells { job_of.insert(d, j.id.clone()); }
    }
    let fir = syisr_ac::receiver_filter::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("calibration/receiver_100khz.h5"), 1e-6, 131e-6)?;
    let theory_cache: std::sync::Mutex<HashMap<(u8, u64, u64, u64), Theory>> = std::sync::Mutex::new(HashMap::new());
    // Optional diagnostics: TRISTATIC_TIME_RANGE="t0,t1" (UTC unix s) limits
    // the dwells; TRISTATIC_DUMP=DIR writes each fitted dwell's measured lag
    // products, standard errors, fitted model and power profiles to DIR.
    let trange: Option<(f64, f64)> = std::env::var("TRISTATIC_TIME_RANGE").ok().and_then(|v| {
        let p: Vec<f64> = v.split(',').filter_map(|x| x.parse().ok()).collect();
        (p.len() == 2).then(|| (p[0], p[1]))
    });
    let dump = std::env::var("TRISTATIC_DUMP").ok();
    // Minimum lag-1 SNR (real part over its cycle-scatter error) required at
    // every site; TRISTATIC_MIN_SNR overrides the default 3.
    let min_snr: f64 = std::env::var("TRISTATIC_MIN_SNR").ok().and_then(|v| v.parse().ok()).unwrap_or(3.);
    if let Some(d) = &dump { std::fs::create_dir_all(d)?; }
    // Two passes: the first pools each site's standardized cycle vectors per
    // transmit beam and UTC hour; the second fits every dwell with the pooled
    // correlation matrix scaled by the dwell's own standard deviations.
    type Key = (u8, i64, i64, i64);
    let pools: std::sync::Mutex<HashMap<Key, Pool>> = std::sync::Mutex::new(HashMap::new());
    let run = |d: &Dwell, pooled: Option<&HashMap<Key, Pool>>| -> Result<Vec<f64>> {
        {
            let mid = 0.5 * (d.start + d.end);
            let mut sites = vec![];
            let mut span = (f64::INFINITY, f64::NEG_INFINITY);
            let mut cv = vec![];
            let mut extra = vec![];
            let mut profs = vec![];
            for (s, (list, (_, site))) in rdw.iter().zip(&rem).enumerate() {
                let (rd, (taz, tel)) = list.iter().filter(|(r, _)| r.start < d.end && r.end > d.start)
                    .max_by(|a, b| a.0.pulses.cmp(&b.0.pulses)).ok_or_else(|| anyhow!("no remote dwell"))?;
                ensure!((taz - d.az).abs() < 0.1 && (tel - d.el).abs() < 0.1, "remote beam mismatch");
                let (t_x, _, miss) = tri::crossing((&SANYA, *taz, *tel), (site, rd.az, rd.el), steer)?;
                let path = tri::path_km(&SANYA, *taz, *tel, steer, t_x, site);
                let half = 0.5 * (path + CKM_US * delays[s]);
                let prod: ProductDwell = campaign::load(&decoded(remotes[s], rd.id))?;
                let (gates, r_c, peak_snr, prof, pnoise, gw) = signal_window(&prod, half, search, frac).ok_or_else(|| anyhow!("no remote echo"))?;
                profs.push((prod.ranges.clone(), prof.iter().map(|x| x / pnoise).collect::<Vec<f64>>(), [prod.ranges[gates[0]], prod.ranges[*gates.last().unwrap()], half]));
                let tx_of = |r: f64| tri::range_for_path(&SANYA, *taz, *tel, steer, 2. * r - CKM_US * delays[s], site);
                let (t_lo, t_hi) = (tx_of(prod.ranges[gates[0]])?, tx_of(prod.ranges[*gates.last().unwrap()])?);
                span = (span.0.min(t_lo), span.1.max(t_hi));
                let t = tx_of(r_c)?;
                let p = tri::point(&SANYA, *taz, *tel, steer, t);
                let lags = lag_products(&prod, &gates, Some(&gw), nl).ok_or_else(|| anyhow!("remote lag products"))?;
                let sct = tri::scatter(&p, &SANYA, site, syisr_ac::theory::radar_frequency_hz(), syisr_ac::lp480::decimal_year(d.start as i64)?)?;
                cv.push(t);
                extra.extend([t, tri::altitude_km(&p), miss, sct.k, sct.aspect_deg, sct.bistatic_angle_deg, sct.k_enu[0], sct.k_enu[1], sct.k_enu[2],
                    t_x, t_lo, t_hi, gates.len() as f64, peak_snr]);
                sites.push((s as u8, sct, lags));
            }
            let t_cv = cv.iter().sum::<f64>() / cv.len() as f64;
            let p = tri::point(&SANYA, d.az, d.el, steer, t_cv);
            let z_cv = tri::altitude_km(&p);
            // Sanya gate and lag products at the common volume.
            let sp: ProductDwell = campaign::load(&Path::new(sanya_root).join("decoded").join(format!("{:06}.h5", d.id)))?;
            let mut sg: Vec<usize> = (0..sp.ranges.len()).filter(|&g| sp.ranges[g] >= span.0 && sp.ranges[g] <= span.1).collect();
            if sg.is_empty() {
                sg.push((0..sp.ranges.len()).min_by(|&a, &b| (sp.ranges[a] - t_cv).abs().total_cmp(&(sp.ranges[b] - t_cv).abs())).unwrap());
            }
            let mut slags = lag_products(&sp, &sg, None, nl).ok_or_else(|| anyhow!("Sanya lag products"))?;
            let key = |site: u8| -> Key { (site, (d.az * 10.).round() as i64, (d.el * 10.).round() as i64, (mid / 3600.).floor() as i64) };
            match pooled {
                None => {
                    let mut p = pools.lock().unwrap();
                    p.entry(key(2)).or_insert_with(|| Pool::new(2 * nl)).add(&slags.standardized);
                    for (sid, _, l) in &sites {
                        p.entry(key(*sid)).or_insert_with(|| Pool::new(2 * nl)).add(&l.standardized);
                    }
                    return Err(anyhow!("pooling pass"));
                }
                Some(pm) => {
                    let mut apply = |site: u8, l: &mut Lags| {
                        if let Some((w, lam, adj)) = pm.get(&key(site)).and_then(|p| pooled_whiten(p, &l.sd, l.standardized.nrows())) {
                            l.whiten = w;
                            l.shrinkage = lam;
                            l.adjacent_correlation = adj;
                        }
                    };
                    apply(2, &mut slags);
                    for (sid, _, l) in sites.iter_mut() {
                        apply(*sid, l);
                    }
                }
            }
            // Sanya diagnostic profile (always inserted first, so site order holds).
            let sprof = power_profile(&sp).map_or(vec![f64::NAN; sp.ranges.len()], |(_, prof, pnoise)| prof.iter().map(|x| x / pnoise).collect());
            profs.insert(0, (sp.ranges.clone(), sprof, [sp.ranges[sg[0]], sp.ranges[*sg.last().unwrap()], t_cv]));
            let ssct = tri::scatter(&p, &SANYA, &SANYA, syisr_ac::theory::radar_frequency_hz(), syisr_ac::lp480::decimal_year(d.start as i64)?)?;
            // Ne and H+ from the Sanya full-profile fit at the common volume.
            let job = job_of.get(&d.id).ok_or_else(|| anyhow!("no visit job"))?;
            let jf: serde_json::Value = campaign::load(&Path::new(joint_root).join("joint-fits").join(format!("{job}.h5")))?;
            let gates = jf["gates"].as_array().ok_or_else(|| anyhow!("joint gates"))?;
            let jg = gates.iter().min_by(|a, b| {
                (a["altitude_km"].as_f64().unwrap_or(1e9) - z_cv).abs().total_cmp(&(b["altitude_km"].as_f64().unwrap_or(1e9) - z_cv).abs())
            }).ok_or_else(|| anyhow!("joint gate"))?;
            let ne_sanya = jg["ne_m3"].as_f64().ok_or_else(|| anyhow!("joint Ne"))?;
            // Ne enters the model only through the Debye length; a floor keeps a
            // poorly constrained Sanya density from switching the model to the
            // non-collective (k lambda_D >> 1) regime.
            let ne = ne_sanya.max(NE_FLOOR);
            let hfrac = if z_cv <= 500. { 0. } else { jg["node"]["h_fraction"].as_f64().unwrap_or(0.) };
            let ti0 = jg["node"]["ti_k"].as_f64().unwrap_or(1000.);
            let te0 = jg["node"]["te_k"].as_f64().unwrap_or(1500.);
            let mut s3 = vec![];
            let mut lagdiag = vec![];
            for (sid, sct, lags) in std::iter::once((2u8, ssct.clone(), slags)).chain(sites.into_iter()) {
                lagdiag.extend([lags.shrinkage, lags.adjacent_correlation]);
                let Lags { mean: data, se, whiten, .. } = lags;
                // The power-weighted common volume moves between dwells. Only
                // identical geometry can share the dielectric-response tables.
                let key = (sid, sct.k.to_bits(), sct.b_nt.to_bits(), sct.aspect_deg.to_bits());
                let cached = theory_cache.lock().unwrap().get(&key).cloned();
                let theory = if let Some(theory) = cached {
                    theory
                } else {
                    // Building the table uses Rayon. Release the mutex first so
                    // a worker waiting on another dwell cannot block the pool.
                    let theory = Theory::at_field_with_k(sct.b_nt, sct.aspect_deg, sct.k, 100.)?;
                    let mut cache = theory_cache.lock().unwrap();
                    if cache.len() >= 6 { cache.clear(); }
                    cache.insert(key, theory.clone());
                    theory
                };
                let h2: Vec<f64> = theory.f.iter().map(|&f| {
                    let z: C = fir.iter().map(|(t, v)| *v * C::from_polar(1., -std::f64::consts::TAU * f * t)).sum();
                    z.norm_sqr()
                }).collect();
                // Lag and frequency do not change during the temperature and velocity fit.
                let mut lag_phases = Vec::with_capacity(nl * theory.f.len());
                for lag in 1..=nl {
                    let tau = lag as f64 * 1e-5;
                    lag_phases.extend(theory.f.iter().map(|&f|
                        C::from_polar(1., -std::f64::consts::TAU * f * tau)));
                }
                s3.push(Site3 { theory, k_enu: sct.k_enu, h2, lag_phases, data, se, whiten });
            }
            // No detectable ionospheric signal at any site: nothing is reported.
            let lag1: Vec<f64> = s3.iter().map(|s| s.data[0].re / s.se[0][0]).collect();
            ensure!(lag1.iter().all(|x| *x >= min_snr), "no detectable signal (lag-1 SNR {lag1:.1?})");
            // Initial amplitudes from lag 1 against a unit-amplitude model.
            let mut x = vec![ti0.ln(), te0.ln(), 0., 0., 0., 0., 0., 0.];
            for (i, s) in s3.iter().enumerate() {
                let m = model(s, &x, hfrac, ne, nl, 1.);
                x[5 + i] = (s.data[0].re / m[0].re).abs().max(1e-30).ln();
            }
            let (x, chi2, dof, cov, conv) = lm(&s3, x, hfrac, ne, nl);
            if let Some(dir) = &dump {
                let f = hdf5::File::create(Path::new(dir).join(format!("dwell_{:06}.h5", d.id)))?;
                let a = |n: &str, v: f64| -> Result<()> { f.new_attr::<f64>().shape(()).create(n)?.write_scalar(&v)?; Ok(()) };
                a("utc_unix_s", mid)?; a("tx_azimuth_deg", d.az)?; a("tx_elevation_deg", d.el)?; a("cv_altitude_km", z_cv)?;
                a("ne_m3_sanya", ne_sanya)?; a("h_fraction", hfrac)?; a("ti_k", x[0].exp())?; a("te_k", x[1].exp())?;
                a("v_east_m_s", x[2])?; a("v_north_m_s", x[3])?; a("v_up_m_s", x[4])?;
                a("reduced_chi_square", chi2 / dof.max(1) as f64)?; a("converged", f64::from(u8::from(conv)))?;
                for (i, (st, name)) in s3.iter().zip(["sanya", "dz", "wc"]).enumerate() {
                    let g = f.create_group(name)?;
                    let m = model(st, &x, hfrac, ne, nl, x[5 + i].exp());
                    let w = |n: &str, v: Vec<f64>| -> Result<()> { g.new_dataset_builder().with_data(&v).create(n)?; Ok(()) };
                    w("lag_us", (1..=nl).map(|l| l as f64 * 10.).collect())?;
                    w("data_re", st.data.iter().map(|z| z.re).collect())?;
                    w("data_im", st.data.iter().map(|z| z.im).collect())?;
                    w("se_re", st.se.iter().map(|z| z[0]).collect())?;
                    w("se_im", st.se.iter().map(|z| z[1]).collect())?;
                    w("model_re", m.iter().map(|z| z.re).collect())?;
                    w("model_im", m.iter().map(|z| z.im).collect())?;
                    if let Some((r, pr, win)) = profs.get(i) {
                        w("profile_range_km", r.clone())?;
                        w("profile_lag_power_over_noise", pr.clone())?;
                        w("window_range_km", win.to_vec())?;
                    }
                }
            }
            let se = |k: usize| cov.as_ref().map_or(f64::NAN, |c| c[(k, k)].max(0.).sqrt());
            let snr: Vec<f64> = s3.iter().map(|s| s.data[0].re / s.se[0][0]).collect();
            let ax = tri::magnetic_axes(ssct.b_enu);
            let vm: Vec<f64> = ax.iter().map(|r| r[0] * x[2] + r[1] * x[3] + r[2] * x[4]).collect();
            let vm_se: Vec<f64> = ax.iter().map(|r| cov.as_ref().map_or(f64::NAN, |c| {
                let mut s = 0.;
                for a in 0..3 { for b in 0..3 { s += r[a] * r[b] * c[(2 + a, 2 + b)]; } }
                s.max(0.).sqrt()
            })).collect();
            let mut row = vec![mid, d.az, d.el, z_cv, ne_sanya, hfrac,
                x[0].exp(), x[0].exp() * se(0), x[1].exp(), x[1].exp() * se(1),
                x[2], se(2), x[3], se(3), x[4], se(4), vm[0], vm_se[0], vm[1], vm_se[1], vm[2], vm_se[2],
                chi2 / dof.max(1) as f64, f64::from(u8::from(conv)), snr[0], snr[1], snr[2], ti0, te0, span.0, span.1, sg.len() as f64];
            row.extend(extra);
            // Fitted amplitude (mean lag-product scale over the averaged gates)
            // and per-electron cross-section of each site's normalized
            // spectrum: A = C * Ne * cross-section, C a receiver/geometry constant.
            for (i, st) in s3.iter().enumerate() {
                let v = x[2] * st.k_enu[0] + x[3] * st.k_enu[1] + x[4] * st.k_enu[2];
                let xs = st.theory.spectrum_with_mass(x[0].exp(), x[1].exp(), v, hfrac, 0., ne).1;
                row.extend([x[5 + i].exp(), x[5 + i].exp() * se(5 + i), xs]);
            }
            row.extend(lagdiag.iter().copied());
            row.push(1.); // remote gates power-weighted
            Ok(row)
        }
    };
    let selected: Vec<&Dwell> = sc.dwells.iter().filter(|d| trange.is_none_or(|(a, b)| d.end > a && d.start < b)).collect();
    selected.par_iter().for_each(|d| {
        let _ = run(d, None);
    });
    let pooled: HashMap<Key, Pool> = pools.lock().unwrap().clone();
    eprintln!("pooled correlation groups: {}", pooled.len());
    let rows: Vec<Vec<f64>> = selected.par_iter().filter_map(|d| match run(d, Some(&pooled)) {
        Ok(r) => Some(r),
        Err(e) => { if std::env::var_os("TRISTATIC_VERBOSE").is_some() { eprintln!("dwell {}: {e:#}", d.id); } None }
    }).collect();
    ensure!(!rows.is_empty(), "no tri-static dwells fitted");
    let mut rows = rows;
    rows.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let names = ["utc_unix_s", "tx_azimuth_deg", "tx_elevation_deg", "cv_altitude_km", "ne_m3_sanya", "h_fraction",
        "ti_k", "ti_sigma_k", "te_k", "te_sigma_k", "v_east_m_s", "v_east_sigma_m_s", "v_north_m_s", "v_north_sigma_m_s",
        "v_up_m_s", "v_up_sigma_m_s", "v_perp_east_m_s", "v_perp_east_sigma_m_s", "v_perp_north_m_s", "v_perp_north_sigma_m_s",
        "v_parallel_m_s", "v_parallel_sigma_m_s", "reduced_chi_square", "converged", "lag1_snr_sanya", "lag1_snr_dz", "lag1_snr_wc",
        "ti_sanya_fit_k", "te_sanya_fit_k", "sanya_tx_range_min_km", "sanya_tx_range_max_km", "sanya_gate_count",
        "dz_cv_tx_range_km", "dz_cv_altitude_km", "dz_beam_miss_km", "dz_k_rad_m", "dz_aspect_deg", "dz_bistatic_angle_deg", "dz_k_east", "dz_k_north", "dz_k_up",
        "dz_beam_crossing_tx_range_km", "dz_window_tx_range_min_km", "dz_window_tx_range_max_km", "dz_gate_count", "dz_peak_lag_power_over_noise",
        "wc_cv_tx_range_km", "wc_cv_altitude_km", "wc_beam_miss_km", "wc_k_rad_m", "wc_aspect_deg", "wc_bistatic_angle_deg", "wc_k_east", "wc_k_north", "wc_k_up",
        "wc_beam_crossing_tx_range_km", "wc_window_tx_range_min_km", "wc_window_tx_range_max_km", "wc_gate_count", "wc_peak_lag_power_over_noise",
        "amplitude_sanya", "amplitude_sigma_sanya", "cross_section_sanya",
        "amplitude_dz", "amplitude_sigma_dz", "cross_section_dz",
        "amplitude_wc", "amplitude_sigma_wc", "cross_section_wc",
        "lag_covariance_shrinkage_sanya", "adjacent_lag_correlation_sanya",
        "lag_covariance_shrinkage_dz", "adjacent_lag_correlation_dz",
        "lag_covariance_shrinkage_wc", "adjacent_lag_correlation_wc", "remote_gates_power_weighted"];
    let cols: Vec<(&str, Vec<f64>)> = names.iter().enumerate().map(|(k, n)| (*n, rows.iter().map(|r| r[k]).collect())).collect();
    write_columns(out, &cols, &format!("Tri-static (Sanya, Danzhou, Wenchang) joint ACF fit per Sanya dwell at the common volume. Isotropic Ti and Te, 3-D ion velocity in local geographic east/north/up and magnetic perpendicular-east/perpendicular-north/parallel axes (parallel along B-hat), one free amplitude per site; Ne and H+ fixed from the Sanya full-profile fit (Ne floored at 1e10 m^-3 for the Debye length). Dwells whose lag-1 SNR at the common volume is below {min_snr} at any site have no detectable signal and are not reported. Steering scale {steer}; remote delays {delays:?} us; remote gates over the whole significant common-volume echo (contiguous gates with smoothed lag 1-3 power above noise + 3 sigma of the profile, at least {frac} of the peak, peak searched within {search} km half-path of the predicted common volume), averaged with weights proportional to the excess echo power; Sanya gates uniformly over the matching transmit-range interval; geometry at each window's power-weighted transmit-range centroid; lags 1..{nl} x 10 us. Amplitudes are the fitted lag-product scale of each site's (weighted) gate average (raw receiver units); cross_section is the per-electron scattering cross-section (integral of the unnormalized spectrum) at the solution, so amplitude = C * Ne * cross_section. Likelihood: residuals of each site whitened with its full covariance of the gate-averaged lag products (real and imaginary parts of all lags), its correlation matrix pooled per site, transmit beam and UTC hour from the standardized complete-cycle scatter of all dwells (shrunk toward the identity with the Schaefer-Strimmer intensity, stored with the mean adjacent-lag correlation) and scaled by each dwell's own standard deviations; sites independent. Formal 1-sigma from the Gauss-Newton curvature of that likelihood, not scaled by the reduced chi-square."))?;
    let file = hdf5::File::open_rw(out)?;
    for (name, value) in [
        ("carrier_frequency_hz", syisr_ac::theory::radar_frequency_hz()),
        ("steering_scale", steer),
        ("dz_receiver_delay_us", delays[0]),
        ("wc_receiver_delay_us", delays[1]),
    ] {
        file.new_attr::<f64>().shape(()).create(name)?.write_scalar(&value)?;
    }
    let text = |name: &str, value: &str| -> Result<()> {
        file.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create(name)?
            .write_scalar(&value.parse::<hdf5::types::VarLenUnicode>()?)?;
        Ok(())
    };
    text("magnetic_field_epoch", "IGRF-14 at the UTC start of each Sanya dwell")?;
    if let Ok(status) = std::env::var("TRI_TIMING_STATUS") {
        text("timing_status", &status)?;
    }
    println!("{} dwells fitted", rows.len());
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let usage = "tristatic calibrate OUT.h5 STEER REMOTE_ROOT... | fit OUT.h5 STEER D_DZ,D_WC SANYA_ROOT JOINT_ROOT DZ_ROOT WC_ROOT [SEARCH_KM] [MAX_LAG] [FRAC]";
    ensure!(a.len() >= 5, "{usage}");
    let steer: f64 = a[3].parse().context("steering scale")?;
    match a[1].as_str() {
        "calibrate" => calibrate(&a[2], steer, &a[4..]),
        "fit" => {
            ensure!(a.len() >= 9, "{usage}");
            let d: Vec<f64> = a[4].split(',').map(|s| s.parse()).collect::<std::result::Result<_, _>>()?;
            ensure!(d.len() == 2, "two delays");
            let search = a.get(9).map(|s| s.parse()).transpose()?.unwrap_or(40.);
            let nl = a.get(10).map(|s| s.parse()).transpose()?.unwrap_or(40usize).min(NL);
            let frac = a.get(11).map(|s| s.parse()).transpose()?.unwrap_or(0.);
            fit(&a[2], steer, [d[0], d[1]], &a[5], &a[6], [&a[7], &a[8]], search, nl, frac)
        }
        _ => Err(anyhow!("{usage}")),
    }
}
