//! ionline_noise series OUT_ROOT NOISE.h5
//! ionline_noise fit NOISE.h5 SKY.h5 OUT.h5 FIGURE_PREFIX
//! ionline_noise raw NOISE.h5 TAIL_SAMPLES RAW_FILE...
//!
//! `raw`: far-range noise of a narrowband SYISR raw recording (e.g. the
//! standard 100 kHz receiver). The raw samples carry a receiver DC offset
//! comparable to the noise power, so each pulse's last TAIL_SAMPLES declared
//! samples have their complex mean removed first (scaled by N/(N-1)). Two
//! per-minute estimates: time domain, the median over pulses of
//! median(|x - mean|^2)/ln 2; spectral (primary), the per-bin median over pulses
//! of the periodogram divided by ln 2, then the median over non-DC bins, which
//! rejects narrowband spurs. The spectral estimate carries a constant factor from
//! the receiver passband shape; it cancels in P = g (T_rx + T_sky). Frames are
//! located by header sentinels, so truncated frames are skipped rather than
//! misaligning the rest of the file. A per-minute mean power profile over the
//! whole receive window is stored for checking where the echo ends.
//!
//! `series`: per 60 s unit, robust far-range noise power of the 200 kHz
//! ion-line channel. Each pulse's estimate is median(|y|^2)/ln 2 over the last
//! 400 samples of its receive window (complex Gaussian noise: |y|^2 is
//! exponential, so the median/ln 2 is the mean and resists satellite echoes);
//! the unit value is the median over pulses.
//!
//! `fit`: P = g (T_rx + T_sky) with T_sky the beam-weighted PyGDSM brightness
//! temperature. Robust (Huber) least squares for the intercept a = g T_rx and
//! slope g; T_rx = a / g. The primary fit uses night minutes (Sun below -18 deg)
//! to limit topside ion-line echo in the far-range window; an all-minute fit is
//! kept for comparison. Uncertainties: 30 min moving-block bootstrap.
include!("../glibc217.rs");
use anyhow::{ensure, Context, Result};
use rustplotlib::*;
use std::path::PathBuf;
use syisr_ionline_drf::raw;

fn read_f64(f: &hdf5::File, n: &str) -> Result<Vec<f64>> {
    Ok(f.dataset(n)?.read_raw::<f64>()?)
}
fn write(f: &hdf5::File, n: &str, v: &[f64]) -> Result<()> {
    f.new_dataset_builder().with_data(v).create(n)?;
    Ok(())
}
fn write_in(g: &hdf5::Group, n: &str, v: &[f64]) -> Result<()> {
    g.new_dataset_builder().with_data(v).create(n)?;
    Ok(())
}
fn attr(f: &hdf5::Location, n: &str, v: f64) -> Result<()> {
    f.new_attr::<f64>().shape(()).create(n)?.write_scalar(&v)?;
    Ok(())
}
fn text(f: &hdf5::Location, n: &str, v: &str) -> Result<()> {
    f.new_attr::<hdf5::types::VarLenUnicode>()
        .shape(())
        .create(n)?
        .write_scalar(&v.parse::<hdf5::types::VarLenUnicode>()?)?;
    Ok(())
}
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn series(root: &PathBuf, out: &str) -> Result<()> {
    let mut units: Vec<PathBuf> = std::fs::read_dir(root.join("units"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "h5"))
        .collect();
    units.sort();
    let (mut t, mut p, mut pq1, mut pq3, mut mean, mut wide, mut n) =
        (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for u in &units {
        let f = hdf5::File::open(u)?;
        let ticks = f.dataset("utc_ticks_25us")?.read_raw::<i64>()?;
        if ticks.len() < 200 {
            continue; // partial minutes at recording edges
        }
        let mut est: Vec<f64> = read_f64(&f, "tail_median_power")?
            .iter()
            .map(|m| m / std::f64::consts::LN_2)
            .collect();
        let mut tt: Vec<f64> = ticks.iter().map(|&k| k as f64 / 40_000.).collect();
        t.push(median(&mut tt));
        let m = median(&mut est);
        pq1.push(est[est.len() / 4]);
        pq3.push(est[3 * est.len() / 4]);
        p.push(m);
        let mut tm = read_f64(&f, "tail_mean_power")?;
        mean.push(median(&mut tm));
        let mut w = read_f64(&f, "wideband_mean_power_adu2")?;
        wide.push(median(&mut w));
        n.push(ticks.len() as f64);
    }
    ensure!(!t.is_empty(), "no complete units");
    let order: Vec<usize> = {
        let mut o: Vec<usize> = (0..t.len()).collect();
        o.sort_by(|&a, &b| t[a].total_cmp(&t[b]));
        o
    };
    let pick = |v: &[f64]| order.iter().map(|&i| v[i]).collect::<Vec<_>>();
    // Beam direction from the first metadata record.
    let meta = root.join("ionline-430").join("metadata");
    let mut dirs: Vec<_> = std::fs::read_dir(&meta)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    let mut files: Vec<_> = std::fs::read_dir(&dirs[0])?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("pulse@")
        })
        .collect();
    files.sort();
    let mf = hdf5::File::open(&files[0])?;
    let g = mf.group(&mf.member_names()?[0])?;
    let az = g.dataset("azimuth_deg")?.read_scalar::<f64>()?;
    let el = g.dataset("elevation_deg")?.read_scalar::<f64>()?;
    let f = hdf5::File::create(out)?;
    write(&f, "utc_unix_s", &pick(&t))?;
    write(&f, "noise_power_adu2", &pick(&p))?;
    write(&f, "noise_power_q1_adu2", &pick(&pq1))?;
    write(&f, "noise_power_q3_adu2", &pick(&pq3))?;
    write(&f, "tail_mean_power_median_adu2", &pick(&mean))?;
    write(&f, "wideband_mean_power_median_adu2", &pick(&wide))?;
    write(&f, "pulses", &pick(&n))?;
    attr(&f, "azimuth_deg", az)?;
    attr(&f, "elevation_deg", el)?;
    text(&f, "estimator", "Per 60 s unit: median over pulses of median(|y|^2)/ln2 over the last 400 samples (2 ms, far range) of each 200 kHz receive window. ADU^2 after unit-DC-gain FIR; equivalent noise bandwidth is in processing.h5.")?;
    println!("{} minutes", t.len());
    Ok(())
}

/// Huber IRLS for y = a + b x. Returns (a, b).
fn huber(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len();
    let mut w = vec![1.; n];
    let (mut a, mut b) = (0., 0.);
    for _ in 0..50 {
        let sw: f64 = w.iter().sum();
        let mx = x.iter().zip(&w).map(|(x, w)| x * w).sum::<f64>() / sw;
        let my = y.iter().zip(&w).map(|(y, w)| y * w).sum::<f64>() / sw;
        let sxy: f64 = (0..n).map(|i| w[i] * (x[i] - mx) * (y[i] - my)).sum();
        let sxx: f64 = (0..n).map(|i| w[i] * (x[i] - mx).powi(2)).sum();
        b = sxy / sxx;
        a = my - b * mx;
        let mut r: Vec<f64> = (0..n).map(|i| (y[i] - a - b * x[i]).abs()).collect();
        let s = 1.4826 * median(&mut r.clone()).max(1e-300);
        let k = 1.345 * s;
        for i in 0..n {
            r[i] = (y[i] - a - b * x[i]).abs();
            w[i] = if r[i] <= k { 1. } else { k / r[i] };
        }
    }
    (a, b)
}

struct Fit {
    a: f64,
    g: f64,
    trx: f64,
    g_sd: f64,
    trx_sd: f64,
    n: usize,
}
fn fit_with_bootstrap(t: &[f64], x: &[f64], y: &[f64]) -> Fit {
    let (a, g) = huber(x, y);
    // Moving-block bootstrap, 30 one-minute values per block.
    let n = x.len();
    let block = 30.min(n);
    let mut state = 0x9E3779B97F4A7C15u64;
    let mut rnd = |m: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % m as u64) as usize
    };
    let (mut gs, mut ts) = (vec![], vec![]);
    for _ in 0..500 {
        let (mut bx, mut by) = (vec![], vec![]);
        while bx.len() < n {
            let s = rnd(n - block + 1);
            bx.extend_from_slice(&x[s..s + block]);
            by.extend_from_slice(&y[s..s + block]);
        }
        let (ba, bg) = huber(&bx, &by);
        if bg > 0. {
            gs.push(bg);
            ts.push(ba / bg);
        }
    }
    let sd = |v: &[f64]| {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
    };
    let _ = t;
    Fit {
        a,
        g,
        trx: a / g,
        g_sd: sd(&gs),
        trx_sd: sd(&ts),
        n,
    }
}

struct DayFit {
    trx: f64,
    trx_sd: f64,
    /// UTC day number -> gain [ADU^2/K]
    gains: std::collections::BTreeMap<i64, f64>,
    n: usize,
}

/// P_i = g_d(i) (T_rx + T_sky,i) with one gain per UTC day and a common T_rx.
/// Profile Huber fit: for a trial T_rx each day's gain is the Huber (IRLS)
/// regression through the origin of P on T_rx + T_sky; T_rx minimises the summed
/// Huber loss (golden section, +-300 K around the previous estimate). The Huber
/// scale starts from the constant-gain residuals and is re-estimated from the
/// per-day model residuals over four passes. Days with fewer than 20 samples
/// are dropped.
fn per_day_core(
    day: &[i64],
    x: &[f64],
    y: &[f64],
) -> Option<(f64, std::collections::BTreeMap<i64, f64>)> {
    let mut groups: std::collections::BTreeMap<i64, Vec<usize>> = Default::default();
    for (i, d) in day.iter().enumerate() {
        groups.entry(*d).or_default().push(i);
    }
    groups.retain(|_, v| v.len() >= 20);
    if groups.len() < 2 {
        return None;
    }
    let (a, g) = huber(x, y);
    let mut r: Vec<f64> = (0..x.len()).map(|i| (y[i] - a - g * x[i]).abs()).collect();
    let mut k = 1.345 * 1.4826 * median(&mut r).max(1e-300);
    let mut c = a / g;
    // Scale re-estimated from the per-day model residuals, then T_rx refitted.
    for _ in 0..4 {
        let rho = |r: f64| {
            let r = r.abs();
            if r <= k {
                0.5 * r * r
            } else {
                k * (r - 0.5 * k)
            }
        };
        let solve = |trx: f64| -> (f64, std::collections::BTreeMap<i64, f64>) {
            let mut loss = 0.;
            let mut gains = std::collections::BTreeMap::new();
            for (d, idx) in &groups {
                let mut gd = g;
                for _ in 0..20 {
                    let (mut num, mut den) = (0., 0.);
                    for &i in idx {
                        let u = trx + x[i];
                        let r = (y[i] - gd * u).abs();
                        let w = if r <= k { 1. } else { k / r };
                        num += w * y[i] * u;
                        den += w * u * u;
                    }
                    let new = num / den;
                    let done = (new - gd).abs() < 1e-12 * gd.abs();
                    gd = new;
                    if done {
                        break;
                    }
                }
                loss += idx
                    .iter()
                    .map(|&i| rho(y[i] - gd * (trx + x[i])))
                    .sum::<f64>();
                gains.insert(*d, gd);
            }
            (loss, gains)
        };
        let (mut lo, mut hi) = (c - 300., c + 300.);
        let phi = 0.5 * (5f64.sqrt() - 1.);
        let (mut m1, mut m2) = (hi - phi * (hi - lo), lo + phi * (hi - lo));
        let (mut f1, mut f2) = (solve(m1).0, solve(m2).0);
        while hi - lo > 0.005 {
            if f1 < f2 {
                hi = m2;
                m2 = m1;
                f2 = f1;
                m1 = hi - phi * (hi - lo);
                f1 = solve(m1).0;
            } else {
                lo = m1;
                m1 = m2;
                f1 = f2;
                m2 = lo + phi * (hi - lo);
                f2 = solve(m2).0;
            }
        }
        c = 0.5 * (lo + hi);
        let gains = solve(c).1;
        let mut r: Vec<f64> = groups
            .iter()
            .flat_map(|(d, idx)| {
                idx.iter()
                    .map(|&i| (y[i] - gains[d] * (c + x[i])).abs())
                    .collect::<Vec<_>>()
            })
            .collect();
        k = 1.345 * 1.4826 * median(&mut r).max(1e-300);
    }
    let gains = {
        let mut out = std::collections::BTreeMap::new();
        for (d, idx) in &groups {
            let mut gd = g;
            for _ in 0..50 {
                let (mut num, mut den) = (0., 0.);
                for &i in idx {
                    let u = c + x[i];
                    let r = (y[i] - gd * u).abs();
                    let w = if r <= k { 1. } else { k / r };
                    num += w * y[i] * u;
                    den += w * u * u;
                }
                gd = num / den;
            }
            out.insert(*d, gd);
        }
        out
    };
    Some((c, gains))
}

/// Per-day-gain fit with a day bootstrap (500 replicates resampling whole UTC days).
fn per_day_fit(day: &[i64], x: &[f64], y: &[f64]) -> Option<DayFit> {
    let (trx, gains) = per_day_core(day, x, y)?;
    let days: Vec<i64> = gains.keys().cloned().collect();
    let mut by: std::collections::BTreeMap<i64, Vec<usize>> = Default::default();
    for (i, d) in day.iter().enumerate() {
        by.entry(*d).or_default().push(i);
    }
    let mut state = 0x9E3779B97F4A7C15u64;
    let mut rnd = |m: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % m as u64) as usize
    };
    let mut ts = vec![];
    for _ in 0..500 {
        let (mut bd, mut bx, mut by_) = (vec![], vec![], vec![]);
        for k in 0..days.len() {
            let d = days[rnd(days.len())];
            for &i in &by[&d] {
                // Relabel so that a day drawn twice gets two gains.
                bd.push(k as i64);
                bx.push(x[i]);
                by_.push(y[i]);
            }
        }
        if let Some((t, _)) = per_day_core(&bd, &bx, &by_) {
            ts.push(t);
        }
    }
    let m = ts.iter().sum::<f64>() / ts.len() as f64;
    let sd = (ts.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (ts.len() - 1) as f64).sqrt();
    let n = days.iter().map(|d| by[d].len()).sum();
    Some(DayFit {
        trx,
        trx_sd: sd,
        gains,
        n,
    })
}

fn color(i: usize) -> [f64; 3] {
    let c = LineStyle::for_series(i).color;
    let h = |k: usize| u8::from_str_radix(&c[1 + 2 * k..3 + 2 * k], 16).unwrap() as f64 / 255.;
    [h(0), h(1), h(2)]
}

/// `all_gain`: the figure, system temperature and model use the all-data fit
/// instead of the night fit (for days whose night sky range is too narrow).
fn fit(noise: &str, sky: &str, out: &str, fig: &str, per_day: bool, all_gain: bool) -> Result<()> {
    let nf = hdf5::File::open(noise)?;
    let sf = hdf5::File::open(sky)?;
    let t = read_f64(&nf, "utc_unix_s")?;
    let p = read_f64(&nf, "noise_power_adu2")?;
    let ts = read_f64(&sf, "utc_unix_s")?;
    ensure!(ts == t, "sky and noise times differ");
    let tsky = read_f64(&sf, "sky_temperature_k")?;
    let tsky_wide = read_f64(&sf, "sky_temperature_doubled_beam_k")?;
    let sun = read_f64(&sf, "sun_elevation_deg")?;
    let night: Vec<usize> = (0..t.len()).filter(|&i| sun[i] < -18.).collect();
    ensure!(night.len() >= 30, "fewer than 30 night samples");
    let sel = |v: &[f64], idx: &[usize]| idx.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let sel_i = |v: &[i64], idx: &[usize]| idx.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let fn_ = fit_with_bootstrap(&sel(&t, &night), &sel(&tsky, &night), &sel(&p, &night));
    let fa = fit_with_bootstrap(&t, &tsky, &p);
    let fw = fit_with_bootstrap(&sel(&t, &night), &sel(&tsky_wide, &night), &sel(&p, &night));
    let sky_range = {
        let v = sel(&tsky, &night);
        (
            v.iter().cloned().fold(f64::INFINITY, f64::min),
            v.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        )
    };
    let day: Vec<i64> = t.iter().map(|v| (v / 86400.).floor() as i64).collect();
    let (dn, da) = if per_day {
        (
            per_day_fit(&sel_i(&day, &night), &sel(&tsky, &night), &sel(&p, &night)),
            per_day_fit(&day, &tsky, &p),
        )
    } else {
        (None, None)
    };
    if per_day {
        ensure!(
            dn.is_some() && da.is_some(),
            "per-day gain fit needs at least two days"
        );
    }
    // Gain per sample: per-day night gains when fitted, else the constant night gain.
    let gi: Vec<f64> = day
        .iter()
        .map(|d| {
            dn.as_ref()
                .and_then(|f| f.gains.get(d).copied())
                .unwrap_or(if all_gain { fa.g } else { fn_.g })
        })
        .collect();
    let (trx_p, g_p) = match &dn {
        Some(f) => (
            f.trx,
            median(&mut f.gains.values().cloned().collect::<Vec<_>>()),
        ),
        None if all_gain => (fa.trx, fa.g),
        None => (fn_.trx, fn_.g),
    };
    // Plotted power: per-day gain variations scaled out to the median gain.
    let pp: Vec<f64> = p.iter().zip(&gi).map(|(v, g)| v * g_p / g).collect();
    let tsys: Vec<f64> = p.iter().zip(&gi).map(|(p, g)| p / g).collect();
    let trx_t: Vec<f64> = tsys.iter().zip(&tsky).map(|(s, k)| s - k).collect();
    let f = hdf5::File::create(out)?;
    write(&f, "utc_unix_s", &t)?;
    write(&f, "noise_power_adu2", &p)?;
    write(&f, "sky_temperature_k", &tsky)?;
    write(&f, "sun_elevation_deg", &sun)?;
    if let Ok(v) = read_f64(&sf, "sun_beam_angle_deg") {
        write(&f, "sun_beam_angle_deg", &v)?;
    }
    write(&f, "system_temperature_k", &tsys)?;
    write(&f, "receiver_temperature_per_minute_k", &trx_t)?;
    let model: Vec<f64> = tsky.iter().zip(&gi).map(|(k, g)| g * (trx_p + k)).collect();
    write(&f, "model_noise_power_adu2", &model)?;
    let night_mask: Vec<u8> = (0..t.len()).map(|i| u8::from(sun[i] < -18.)).collect();
    f.new_dataset_builder()
        .with_data(&night_mask)
        .create("night_fit_sample")?;
    for (name, r) in [("night", &fn_), ("all", &fa), ("night_doubled_beam", &fw)] {
        let g = f.create_group(name)?;
        attr(&g, "receiver_temperature_k", r.trx)?;
        attr(&g, "receiver_temperature_bootstrap_sd_k", r.trx_sd)?;
        attr(&g, "gain_adu2_per_k", r.g)?;
        attr(&g, "gain_bootstrap_sd_adu2_per_k", r.g_sd)?;
        attr(&g, "intercept_adu2", r.a)?;
        attr(&g, "minutes", r.n as f64)?;
    }
    for (name, r) in [("night_per_day_gain", &dn), ("all_per_day_gain", &da)] {
        let Some(r) = r else { continue };
        let g = f.create_group(name)?;
        attr(&g, "receiver_temperature_k", r.trx)?;
        attr(&g, "receiver_temperature_day_bootstrap_sd_k", r.trx_sd)?;
        attr(&g, "samples", r.n as f64)?;
        attr(&g, "days", r.gains.len() as f64)?;
        let d: Vec<f64> = r.gains.keys().map(|d| *d as f64 * 86400.).collect();
        let v: Vec<f64> = r.gains.values().cloned().collect();
        write_in(&g, "day_start_utc_unix_s", &d)?;
        write_in(&g, "gain_adu2_per_k", &v)?;
    }
    write(&f, "sample_gain_adu2_per_k", &gi)?;
    attr(&f, "night_sky_temperature_min_k", sky_range.0)?;
    attr(&f, "night_sky_temperature_max_k", sky_range.1)?;
    text(&f, "model", "P = g (T_rx + T_sky); Huber IRLS; T_rx = intercept / g. Primary: night minutes (Sun < -18 deg). T_rx is referred to the antenna terminals assuming unit sky coupling: it absorbs sidelobe/ground pickup, losses and any far-range ISR echo. system_temperature_k = P / g_night; receiver_temperature_per_minute_k = P / g_night - T_sky. Uncertainties: 500 moving-block (30 consecutive samples) bootstrap replicates; gain drift is not modelled in these fits. Groups *_per_day_gain (when present): P = g_d (T_rx + T_sky) with one gain per UTC day and a common T_rx (profile Huber fit), uncertainty from 500 replicates resampling whole days; system_temperature_k, model_noise_power_adu2 and receiver_temperature_per_minute_k then use the per-day night gains (sample_gain_adu2_per_k).")?;
    text(
        &f,
        "displayed_gain",
        if all_gain && !per_day {
            "system_temperature_k, model_noise_power_adu2, receiver_temperature_per_minute_k and the figure use the all-data fit gain and T_rx (g_all), not g_night"
        } else if per_day {
            "per-day night gains"
        } else {
            "night fit gain and T_rx (g_night)"
        },
    )?;
    text(&f, "noise_source", noise)?;
    text(&f, "sky_source", sky)?;
    println!(
        "night: T_rx = {:.1} +- {:.1} K, g = {:.4e} +- {:.1e} ADU^2/K ({} min, T_sky {:.0}-{:.0} K); all: T_rx = {:.1} +- {:.1} K; doubled beam (night): T_rx = {:.1} K",
        fn_.trx, fn_.trx_sd, fn_.g, fn_.g_sd, fn_.n, sky_range.0, sky_range.1, fa.trx, fa.trx_sd, fw.trx
    );
    if let (Some(n), Some(a)) = (&dn, &da) {
        let gv: Vec<f64> = n.gains.values().cloned().collect();
        let (lo, hi) = gv
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
                (l.min(*v), h.max(*v))
            });
        println!(
            "per-day gain: night T_rx = {:.1} +- {:.1} K ({} samples, {} days, gain {:.4e}-{:.4e}); all T_rx = {:.1} +- {:.1} K ({} days)",
            n.trx, n.trx_sd, n.n, n.gains.len(), lo, hi, a.trx, a.trx_sd, a.gains.len()
        );
    }

    // Figure: a) temperatures over time; b) noise power against sky temperature.
    let t0 = (t[0] / 86400.).floor() * 86400.;
    let long = t[t.len() - 1] - t[0] > 2. * 86400.;
    let unit = if long { 86400. } else { 3600. };
    let hours: Vec<f64> = t.iter().map(|x| (x - t0) / unit).collect();
    let gap = {
        let mut d: Vec<f64> = t.windows(2).map(|w| w[1] - w[0]).collect();
        if d.is_empty() {
            300.
        } else {
            (4. * median(&mut d)).max(300.)
        }
    };
    let hmax = hours.iter().cloned().fold(0., f64::max).ceil();
    let hmin = hours.iter().cloned().fold(f64::INFINITY, f64::min).floor();
    // `head`: panel a top headroom factor; `foot`: extra panel b bottom margin
    // (fraction of its range), both widened only if the legends find no room.
    let render = |head: f64, foot: f64| -> Result<()> {
        let ymax = tsys
            .iter()
            .cloned()
            .fold(0., f64::max)
            .max(trx_p + sky_range.1)
            * head;
        let mut figure = ArticleLayout::new(177., 10.)?.figure(1., 72.)?;
        let ids = figure.grid(1, 2)?;
        // Lines break across recording gaps longer than five minutes.
        let segments = |y: &[f64]| -> Vec<Vec<[f64; 2]>> {
            let mut out: Vec<Vec<[f64; 2]>> = vec![vec![]];
            for i in 0..t.len() {
                if i > 0 && t[i] - t[i - 1] > gap {
                    out.push(vec![]);
                }
                out.last_mut().unwrap().push([hours[i], y[i]]);
            }
            out
        };
        let date = chrono::DateTime::from_timestamp(t0 as i64, 0)
            .context("date")?
            .format("%Y-%m-%d")
            .to_string();
        {
            let pa = &mut figure.panels[ids[0]];
            pa.axes = Some(Axes::new(
                [hmin, hmax],
                [0., ymax],
                if long {
                    format!(r"$\text{{UTC days from {date}}}$")
                } else {
                    format!(r"$\text{{UTC hours from {date}}}$")
                },
                r"$T\;[\mathrm{K}]$",
            ));
            let model_sys: Vec<f64> = tsky.iter().map(|k| trx_p + k).collect();
            let curves: [(&[f64], &str); 3] = [
                (&tsys, r"$P/g$"),
                (&model_sys, r"$T_\mathrm{rx}+T_\mathrm{sky}$"),
                (&tsky, r"$T_\mathrm{sky}$ (GSM2016)"),
            ];
            for (i, (y, label)) in curves.iter().enumerate() {
                let segs = segments(y);
                for (j, s) in segs.into_iter().enumerate() {
                    if s.is_empty() {
                        continue;
                    }
                    let line = Line::series(s, i);
                    if j == 0 {
                        let key = line.legend(*label);
                        match &mut pa.legend {
                            Some(l) => l.entries.push(key),
                            None => pa.legend = Some(Legend::new(vec![key])),
                        }
                    }
                    pa.push(Layer::Line(line));
                }
            }
        }
        {
            let xmax = tsky.iter().cloned().fold(0., f64::max) * 1.05;
            // Plotted in 10^3 ADU^2.
            let kp: Vec<f64> = pp.iter().map(|v| v / 1e3).collect();
            let pmax = kp.iter().cloned().fold(0., f64::max);
            let pmin = kp
                .iter()
                .cloned()
                .fold(f64::INFINITY, f64::min)
                .min(g_p * trx_p / 1e3);
            let pmax = pmax + 0.45 * (pmax - pmin);
            let pb = &mut figure.panels[ids[1]];
            pb.axes = Some(Axes::new(
                [0., xmax],
                [pmin - (0.05 + foot) * (pmax - pmin), pmax],
                r"$T_\mathrm{sky}\;[\mathrm{K}]$",
                if per_day {
                    r"$P\,\bar g/g_d\;[10^3\,\mathrm{ADU^2}]$"
                } else {
                    r"$P\;[10^3\,\mathrm{ADU^2}]$"
                },
            ));
            let day: Vec<[f64; 2]> = (0..t.len())
                .filter(|&i| sun[i] >= -18.)
                .map(|i| [tsky[i], kp[i]])
                .collect();
            let nightp: Vec<[f64; 2]> = night.iter().map(|&i| [tsky[i], kp[i]]).collect();
            let mut groups = vec![MarkerGroup {
                label: "night",
                points: &nightp,
                style: MarkerStyle {
                    shape: MarkerShape::Circle,
                    size_pt: 2.2,
                    color: color(0),
                },
            }];
            if !day.is_empty() {
                groups.push(MarkerGroup {
                    label: "day",
                    points: &day,
                    style: MarkerStyle {
                        shape: MarkerShape::Triangle,
                        size_pt: 2.2,
                        color: color(1),
                    },
                });
            }
            let legend = pb.marker_groups(&groups)?;
            let fitline = Line::series(
                vec![[0., g_p * trx_p / 1e3], [xmax, g_p * (trx_p + xmax) / 1e3]],
                4,
            );
            let mut legend = legend;
            legend.entries.push(fitline.legend("fit"));
            pb.push(Layer::Line(fitline));
            pb.legend = Some(legend);
        }
        for (k, &i) in ids.iter().enumerate() {
            if let Some(l) = figure.panels[i].legend.as_mut() {
                // Scatter rises to the upper right; its lower right stays empty.
                l.position = if k == 0 {
                    LegendPosition::UpperLeft
                } else {
                    LegendPosition::LowerRight
                };
            }
        }
        figure.labels.push(Label::new(r"$a)$", 12., 4.));
        figure.labels.push(Label::new(r"$b)$", 100., 4.));
        for ext in ["png", "svg"] {
            figure.save(format!("{fig}.{ext}"))?;
        }
        Ok(())
    };
    let mut last = None;
    for (head, foot) in [(1.08, 0.), (1.6, 0.4), (2.0, 0.6), (2.4, 0.8)] {
        match render(head, foot) {
            Ok(()) => return Ok(()),
            Err(e) => last = Some(e),
        }
    }
    Err(last.unwrap())
}

struct RawFile {
    /// (UTC pulse time [25 us ticks], per-pulse DC-removed tail estimate,
    /// raw tail mean power, tail DC power |mean|^2), selected pulses only
    pulses: Vec<(i64, f64, f64, f64)>,
    /// Per-pulse DC-removed tail periodograms, TAIL bins each, pulse order.
    spectra: Vec<f32>,
    /// UTC second -> (sum of |x|^2 per stored sample, pulses), selected pulses
    profiles: std::collections::BTreeMap<i64, (Vec<f64>, u64)>,
    first: raw::Header,
    /// First header of a selected pulse.
    selected: Option<raw::Header>,
    stride: usize,
    /// Bytes before the first frame followed by a valid header (broken start).
    leading_bytes: usize,
    skipped_bytes: usize,
    frames: usize,
    other_beam_frames: usize,
}

fn valid_header(b: &[u8], o: usize) -> Option<raw::Header> {
    if o + raw::HEADER_BYTES > b.len() {
        return None;
    }
    raw::Header::parse(&b[o..o + raw::HEADER_BYTES]).ok()
}

/// Read one raw file. `elevation_raw`: keep only frames with this header
/// elevation code (other beams are skipped, never mixed in).
fn raw_file(path: &std::path::Path, tail: usize, elevation_raw: Option<u16>) -> Result<RawFile> {
    let b = std::fs::read(path)?;
    // Stored pairs per frame may exceed the declared count (2023-09-02: +1).
    // The first frame is the first valid header followed by another one, so a
    // corrupt leading header does not reject the whole file.
    let find = |o: usize| -> Option<(raw::Header, usize)> {
        let h = valid_header(&b, o)?;
        (0..=8)
            .map(|e| raw::HEADER_BYTES + 8 * (h.samples + e))
            .find(|&s| valid_header(&b, o + s).is_some())
            .map(|s| (h, s))
    };
    let mut start = 0usize;
    let (first, stride) = loop {
        ensure!(start + raw::HEADER_BYTES <= b.len(), "no valid frame pair");
        if let Some(x) = find(start) {
            break x;
        }
        start += 4;
    };
    let ns = first.samples;
    ensure!(tail <= ns, "tail longer than receive window");
    let npairs = (stride - raw::HEADER_BYTES) / 8;
    let mut out = RawFile {
        pulses: vec![],
        spectra: vec![],
        profiles: Default::default(),
        first: first.clone(),
        selected: None,
        stride,
        leading_bytes: start,
        skipped_bytes: 0,
        frames: 0,
        other_beam_frames: 0,
    };
    let mut o = start;
    let mut pw = vec![0f64; npairs];
    let mut tailp = vec![0f64; tail];
    let fft = rustfft::FftPlanner::<f64>::new().plan_fft_forward(tail);
    let mut xs = vec![num_complex::Complex64::new(0., 0.); tail];
    let mut xt = vec![num_complex::Complex64::new(0., 0.); tail];
    while let Some(h) = valid_header(&b, o) {
        let next = o + stride;
        let complete = next == b.len() || (next < b.len() && valid_header(&b, next).is_some());
        if complete && h.layout_key() == first.layout_key() {
            if elevation_raw.is_some_and(|e| e != h.elevation_raw) {
                out.other_beam_frames += 1;
                o = next;
                continue;
            }
            if out.selected.is_none() {
                out.selected = Some(h.clone());
            }
            let pay = &b[o + raw::HEADER_BYTES..next];
            for (k, p) in pw.iter_mut().enumerate() {
                let q = i32::from_le_bytes(pay[8 * k..8 * k + 4].try_into().unwrap()) as f64;
                let i = i32::from_le_bytes(pay[8 * k + 4..8 * k + 8].try_into().unwrap()) as f64;
                *p = i * i + q * q;
                if k >= ns - tail && k < ns {
                    xt[k + tail - ns] = num_complex::Complex64::new(i, q);
                }
            }
            let mean = pw[ns - tail..ns].iter().sum::<f64>() / tail as f64;
            let dc = xt.iter().sum::<num_complex::Complex64>() / tail as f64;
            let unbias = tail as f64 / (tail - 1) as f64;
            for (k, x) in xt.iter().enumerate() {
                xs[k] = x - dc;
                tailp[k] = xs[k].norm_sqr() * unbias;
            }
            let est = median(&mut tailp) / std::f64::consts::LN_2;
            fft.process(&mut xs);
            // Periodogram normalised so that white noise of variance s2 gives s2 per bin.
            out.spectra
                .extend(xs.iter().map(|c| (c.norm_sqr() / tail as f64) as f32));
            out.pulses.push((h.utc_ticks, est, mean, dc.norm_sqr()));
            let e = out
                .profiles
                .entry(h.utc_ticks.div_euclid(raw::TICKS_PER_SECOND))
                .or_insert_with(|| (vec![0.; npairs], 0));
            for (a, p) in e.0.iter_mut().zip(&pw) {
                *a += p;
            }
            e.1 += 1;
            out.frames += 1;
            o = next;
            continue;
        }
        // Truncated or foreign frame: resynchronise on the next valid header.
        let mut s = o + 4;
        while s + raw::HEADER_BYTES <= b.len() && valid_header(&b, s).is_none() {
            s += 4;
        }
        out.skipped_bytes += s - o;
        o = s;
    }
    out.skipped_bytes += b.len() - o.min(b.len());
    Ok(out)
}

struct RawOptions {
    /// Keep only frames with this header elevation code.
    elevation_raw: Option<u16>,
    /// Bin contiguous runs of selected pulses (beam dwells) instead of UTC minutes.
    dwell: bool,
    /// Longest dwell bin in seconds (dwell mode; default 60).
    bin_seconds: f64,
}

fn raw_series(out: &str, tail: usize, files: &[String], opt: &RawOptions) -> Result<()> {
    use rayon::prelude::*;
    let results: Vec<Result<RawFile>> = files
        .par_iter()
        .map(|f| raw_file(std::path::Path::new(f), tail, opt.elevation_raw))
        .collect();
    let mut parts: Vec<RawFile> = vec![];
    let mut used: Vec<&String> = vec![];
    let mut excluded = String::new();
    for (r, f) in results.into_iter().zip(files) {
        match r {
            Err(e) => {
                println!("{f}: excluded: {e:#}");
                excluded.push_str(&format!("{f}: {e:#}\n"));
            }
            Ok(p) => {
                if let Some(q) = parts.first() {
                    if p.first.layout_key() != q.first.layout_key() {
                        println!("{f}: excluded: layout differs");
                        excluded.push_str(&format!("{f}: layout differs\n"));
                        continue;
                    }
                }
                println!(
                    "{f}: {} selected frames, {} other-beam frames, stride {} B, leading {} B, skipped {} B",
                    p.frames, p.other_beam_frames, p.stride, p.leading_bytes, p.skipped_bytes
                );
                if p.leading_bytes > 0 {
                    excluded.push_str(&format!(
                        "{f}: first {} bytes skipped (no valid frame pair)\n",
                        p.leading_bytes
                    ));
                }
                parts.push(p);
                used.push(f);
            }
        }
    }
    ensure!(!parts.is_empty(), "no readable files");
    let first = parts[0].first.clone();
    let sel = parts
        .iter()
        .find_map(|p| p.selected.clone())
        .context("no selected pulses")?;
    let npairs = (parts[0].stride - raw::HEADER_BYTES) / 8;
    // All selected pulses in time order: (ticks, part, index in part).
    let mut idx: Vec<(i64, usize, usize)> = parts
        .iter()
        .enumerate()
        .flat_map(|(k, p)| p.pulses.iter().enumerate().map(move |(j, x)| (x.0, k, j)))
        .collect();
    idx.sort();
    idx.dedup_by_key(|x| x.0);
    // Bins: UTC minutes, or dwells (runs with gaps < 3 IPP, at most 60 s).
    let ipp_ticks = (first.ipp_us as f64 / 25.).round() as i64;
    let mut bins: Vec<std::ops::Range<usize>> = vec![];
    let mut s = 0;
    for i in 1..=idx.len() {
        let split = i == idx.len()
            || if opt.dwell {
                idx[i].0 - idx[i - 1].0 > 3 * ipp_ticks
                    || (idx[i].0 - idx[s].0) as f64 >= opt.bin_seconds * raw::TICKS_PER_SECOND as f64
            } else {
                idx[i].0.div_euclid(60 * raw::TICKS_PER_SECOND)
                    != idx[s].0.div_euclid(60 * raw::TICKS_PER_SECOND)
            };
        if split {
            bins.push(s..i);
            s = i;
        }
    }
    let expected = if opt.dwell {
        let mut l: Vec<f64> = bins.iter().map(|b| b.len() as f64).collect();
        median(&mut l)
    } else {
        60. * 1e6 / first.ipp_us as f64
    };
    let mut prof: std::collections::BTreeMap<i64, (Vec<f64>, u64)> = Default::default();
    for p in parts.iter_mut() {
        for (sec, (v, n)) in std::mem::take(&mut p.profiles) {
            let e = prof.entry(sec).or_insert_with(|| (vec![0.; npairs], 0));
            for (a, b) in e.0.iter_mut().zip(&v) {
                *a += b;
            }
            e.1 += n;
        }
    }
    let (mut t, mut p, mut q1, mut q3, mut mean, mut n, mut profile) =
        (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    let (mut ptime, mut dcp, mut spectrum, mut t0s, mut t1s) =
        (vec![], vec![], vec![], vec![], vec![]);
    let tps = raw::TICKS_PER_SECOND as f64;
    for bin in &bins {
        let v = &idx[bin.clone()];
        if (v.len() as f64) < 0.9 * expected {
            continue; // partial bins at recording edges, gaps and beam switches
        }
        let get = |&(_, k, j): &(i64, usize, usize)| parts[k].pulses[j];
        let mut tt: Vec<f64> = v.iter().map(|x| x.0 as f64 / tps).collect();
        let mut e: Vec<f64> = v.iter().map(|x| get(x).1).collect();
        let mut mm: Vec<f64> = v.iter().map(|x| get(x).2).collect();
        let mut dd: Vec<f64> = v.iter().map(|x| get(x).3).collect();
        // Per-bin median over pulses (chi-square 2 dof: median/ln2 = mean).
        let np = v.len();
        let mut col = vec![0f64; np];
        let mut fbins = vec![0f64; tail];
        for (k, b) in fbins.iter_mut().enumerate() {
            for (c, &(_, pk, j)) in col.iter_mut().zip(v) {
                *c = parts[pk].spectra[j * tail + k] as f64;
            }
            *b = median(&mut col) / std::f64::consts::LN_2;
        }
        spectrum.extend_from_slice(&fbins);
        let mut nondc = fbins[1..].to_vec();
        p.push(median(&mut nondc));
        t0s.push(v[0].0 as f64 / tps);
        t1s.push(v[np - 1].0 as f64 / tps);
        t.push(median(&mut tt));
        dcp.push(median(&mut dd));
        ptime.push(median(&mut e));
        q1.push(e[e.len() / 4]);
        q3.push(e[3 * e.len() / 4]);
        mean.push(median(&mut mm));
        n.push(np as f64);
        // Profile over the seconds this bin's pulses occupy (selected pulses only).
        let mut secs: Vec<i64> = v
            .iter()
            .map(|x| x.0.div_euclid(raw::TICKS_PER_SECOND))
            .collect();
        secs.dedup();
        let mut acc = vec![0f64; npairs];
        let mut k = 0u64;
        for sec in secs {
            let (s, c) = &prof[&sec];
            for (a, b) in acc.iter_mut().zip(s) {
                *a += b;
            }
            k += c;
        }
        profile.extend(acc.iter().map(|x| x / k as f64));
    }
    ensure!(!t.is_empty(), "no complete bins");
    let f = hdf5::File::create(out)?;
    write(&f, "utc_unix_s", &t)?;
    write(&f, "bin_start_utc_unix_s", &t0s)?;
    write(&f, "bin_end_utc_unix_s", &t1s)?;
    write(&f, "noise_power_adu2", &p)?;
    write(&f, "noise_power_time_median_adu2", &ptime)?;
    write(&f, "noise_power_time_q1_adu2", &q1)?;
    write(&f, "noise_power_time_q3_adu2", &q3)?;
    write(&f, "tail_raw_mean_power_median_adu2", &mean)?;
    write(&f, "tail_dc_power_median_adu2", &dcp)?;
    write(&f, "pulses", &n)?;
    f.new_dataset::<f64>()
        .shape((t.len(), tail))
        .create("tail_spectrum_adu2")?
        .write_raw(&spectrum)?;
    let freq: Vec<f64> = (0..tail)
        .map(|k| {
            let k = if k < tail.div_ceil(2) {
                k as f64
            } else {
                k as f64 - tail as f64
            };
            k * first.sample_rate_hz as f64 / tail as f64
        })
        .collect();
    write(&f, "tail_spectrum_frequency_hz", &freq)?;
    f.new_dataset::<f64>()
        .shape((t.len(), npairs))
        .create("mean_power_profile_adu2")?
        .write_raw(&profile)?;
    let delay: Vec<f64> = (0..npairs)
        .map(|k| first.gate_front_us as f64 * 1e-6 + k as f64 / first.sample_rate_hz as f64)
        .collect();
    write(&f, "profile_delay_s", &delay)?;
    attr(&f, "azimuth_deg", sel.azimuth_deg())?;
    attr(&f, "elevation_deg", sel.elevation_deg())?;
    attr(&f, "azimuth_raw", sel.azimuth_raw as f64)?;
    attr(&f, "elevation_raw", sel.elevation_raw as f64)?;
    attr(&f, "sample_rate_hz", first.sample_rate_hz as f64)?;
    attr(&f, "ipp_us", first.ipp_us as f64)?;
    attr(&f, "pulse_width_us", first.pulse_width_us as f64)?;
    attr(&f, "gate_front_us", first.gate_front_us as f64)?;
    attr(&f, "declared_samples", first.samples as f64)?;
    attr(&f, "stored_samples", npairs as f64)?;
    attr(&f, "tail_samples", tail as f64)?;
    attr(&f, "tx_frequency_hz", first.tx_frequency_hz)?;
    attr(&f, "expected_pulses_per_bin", expected)?;
    attr(&f, "bin_seconds", opt.bin_seconds)?;
    let binning = if opt.dwell {
        "dwell: contiguous runs of selected pulses (gaps < 3 IPP), split into bins of at most bin_seconds; bins with >= 90% of the median bin length"
    } else {
        "UTC minute; bins with >= 90% of a full minute of pulses"
    };
    text(&f, "binning", binning)?;
    let beam = match opt.elevation_raw {
        Some(e) => format!(
            "only frames with header elevation code {e} ({:.3} deg); other beams excluded",
            e as f64 * 360. / 65536.
        ),
        None => "all frames".into(),
    };
    text(&f, "beam_selection", &beam)?;
    text(&f, "estimator", &format!("Raw receiver samples (int32 I, Q), no filtering; last {tail} declared samples of each receive window, complex mean (receiver DC offset) removed per pulse. Binning: {binning}. Beam: {beam}. noise_power_adu2 (primary): median over non-DC bins of tail_spectrum_adu2, the per-bin median over pulses of |FFT|^2/N divided by ln2 (rejects narrowband spurs; a constant passband-shape factor cancels in the T_rx fit). noise_power_time_median_adu2: median over pulses of median(|x-mean|^2 N/(N-1))/ln2. tail_dc_power_median_adu2: median over pulses of |mean|^2. mean_power_profile_adu2: per-bin mean raw |x|^2 per stored sample (DC included) over the selected pulses of the UTC seconds the bin occupies; profile_delay_s: gate front + sample index / sample rate."))?;
    let mut src = String::new();
    for f in &used {
        src.push_str(f);
        src.push('\n');
    }
    text(&f, "raw_files", &src)?;
    text(&f, "excluded_files", &excluded)?;
    println!("{} bins (expected {expected:.0} pulses per bin)", t.len());
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("series") if a.len() == 4 => series(&PathBuf::from(&a[2]), &a[3]),
        Some("fit")
            if a.len() >= 6
                && a[6..]
                    .iter()
                    .all(|x| x == "--per-day-gain" || x == "--all-gain") =>
        {
            let has = |f: &str| a[6..].iter().any(|x| x == f);
            fit(&a[2], &a[3], &a[4], &a[5], has("--per-day-gain"), has("--all-gain"))
        }
        Some("raw") if a.len() >= 5 => {
            let mut opt = RawOptions {
                elevation_raw: None,
                dwell: false,
                bin_seconds: 60.,
            };
            let mut files = vec![];
            let mut it = a[4..].iter();
            while let Some(x) = it.next() {
                match x.as_str() {
                    "--elevation-raw" => {
                        opt.elevation_raw = Some(it.next().context("elevation code")?.parse()?)
                    }
                    "--dwell" => opt.dwell = true,
                    "--bin-seconds" => {
                        opt.bin_seconds = it.next().context("bin seconds")?.parse()?;
                        ensure!(opt.bin_seconds > 0., "positive bin length");
                    }
                    _ => files.push(x.clone()),
                }
            }
            raw_series(&a[2], a[3].parse()?, &files, &opt)
        }
        _ => anyhow::bail!(
            "ionline_noise series OUT_ROOT NOISE.h5 | fit NOISE.h5 SKY.h5 OUT.h5 FIGURE_PREFIX [--per-day-gain] [--all-gain] | raw NOISE.h5 TAIL_SAMPLES [--elevation-raw CODE] [--dwell [--bin-seconds S]] RAW_FILE..."
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn huber_recovers_receiver_temperature_with_outliers() {
        // P = g (T_rx + T_sky), g = 3, T_rx = 120 K, plus 5% strong interference.
        let x: Vec<f64> = (0..400)
            .map(|i| 40. + 200. * ((i as f64) * 0.05).sin().abs())
            .collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, k)| {
                3. * (120. + k)
                    + if i % 20 == 0 {
                        5000.
                    } else {
                        ((i * 7919) % 13) as f64 - 6.
                    }
            })
            .collect();
        let t: Vec<f64> = (0..400).map(|i| i as f64 * 60.).collect();
        let f = fit_with_bootstrap(&t, &x, &y);
        assert!(
            (f.g - 3.).abs() < 0.02 && (f.trx - 120.).abs() < 1.5,
            "{} {}",
            f.g,
            f.trx
        );
        assert!(f.trx_sd > 0. && f.trx_sd < 5.);
    }

    #[test]
    fn per_day_gain_recovers_common_receiver_temperature() {
        // Three days with gains 2.0, 2.3, 1.8; T_rx = 260 K; 4% outliers.
        let (mut d, mut x, mut y) = (vec![], vec![], vec![]);
        for (k, g) in [2.0, 2.3, 1.8].iter().enumerate() {
            for i in 0..200 {
                let tsky = 20. + 100. * ((i as f64) * 0.031 + k as f64).sin().abs();
                d.push(k as i64);
                x.push(tsky);
                y.push(
                    g * (260. + tsky)
                        + if i % 25 == 0 {
                            400.
                        } else {
                            ((i * 7919) % 11) as f64 - 5.
                        },
                );
            }
        }
        let (trx, gains) = per_day_core(&d, &x, &y).unwrap();
        assert!((trx - 260.).abs() < 1.5, "{trx}");
        assert!((gains[&1] - 2.3).abs() < 0.01, "{:?}", gains);
    }
}
