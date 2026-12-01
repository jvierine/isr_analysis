//! ionline_noise series OUT_ROOT NOISE.h5
//! ionline_noise fit NOISE.h5 SKY.h5 OUT.h5 FIGURE_PREFIX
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

fn read_f64(f: &hdf5::File, n: &str) -> Result<Vec<f64>> {
    Ok(f.dataset(n)?.read_raw::<f64>()?)
}
fn write(f: &hdf5::File, n: &str, v: &[f64]) -> Result<()> {
    f.new_dataset_builder().with_data(v).create(n)?;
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

fn color(i: usize) -> [f64; 3] {
    let c = LineStyle::for_series(i).color;
    let h = |k: usize| u8::from_str_radix(&c[1 + 2 * k..3 + 2 * k], 16).unwrap() as f64 / 255.;
    [h(0), h(1), h(2)]
}

fn fit(noise: &str, sky: &str, out: &str, fig: &str) -> Result<()> {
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
    ensure!(night.len() > 60, "fewer than 60 night minutes");
    let sel = |v: &[f64], idx: &[usize]| idx.iter().map(|&i| v[i]).collect::<Vec<_>>();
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
    let tsys: Vec<f64> = p.iter().map(|p| p / fn_.g).collect();
    let trx_t: Vec<f64> = tsys.iter().zip(&tsky).map(|(s, k)| s - k).collect();
    let f = hdf5::File::create(out)?;
    write(&f, "utc_unix_s", &t)?;
    write(&f, "noise_power_adu2", &p)?;
    write(&f, "sky_temperature_k", &tsky)?;
    write(&f, "sun_elevation_deg", &sun)?;
    write(&f, "system_temperature_k", &tsys)?;
    write(&f, "receiver_temperature_per_minute_k", &trx_t)?;
    let model: Vec<f64> = tsky.iter().map(|k| fn_.g * (fn_.trx + k)).collect();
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
    attr(&f, "night_sky_temperature_min_k", sky_range.0)?;
    attr(&f, "night_sky_temperature_max_k", sky_range.1)?;
    text(&f, "model", "P = g (T_rx + T_sky); Huber IRLS; T_rx = intercept / g. Primary: night minutes (Sun < -18 deg). T_rx is referred to the antenna terminals assuming unit sky coupling: it absorbs sidelobe/ground pickup, losses and any far-range ISR echo. system_temperature_k = P / g_night; receiver_temperature_per_minute_k = P / g_night - T_sky. Uncertainties: 500 moving-block (30 min) bootstrap replicates; gain drift is not modelled.")?;
    text(&f, "noise_source", noise)?;
    text(&f, "sky_source", sky)?;
    println!(
        "night: T_rx = {:.1} +- {:.1} K, g = {:.4e} +- {:.1e} ADU^2/K ({} min, T_sky {:.0}-{:.0} K); all: T_rx = {:.1} +- {:.1} K; doubled beam (night): T_rx = {:.1} K",
        fn_.trx, fn_.trx_sd, fn_.g, fn_.g_sd, fn_.n, sky_range.0, sky_range.1, fa.trx, fa.trx_sd, fw.trx
    );

    // Figure: a) temperatures over time; b) noise power against sky temperature.
    let t0 = (t[0] / 86400.).floor() * 86400.;
    let hours: Vec<f64> = t.iter().map(|x| (x - t0) / 3600.).collect();
    let hmax = hours.iter().cloned().fold(0., f64::max).ceil();
    let hmin = hours.iter().cloned().fold(f64::INFINITY, f64::min).floor();
    let ymax = tsys
        .iter()
        .cloned()
        .fold(0., f64::max)
        .max(fn_.trx + sky_range.1)
        * 1.08;
    let mut figure = ArticleLayout::new(177., 10.)?.figure(1., 72.)?;
    let ids = figure.grid(1, 2)?;
    // Lines break across recording gaps longer than five minutes.
    let segments = |y: &[f64]| -> Vec<Vec<[f64; 2]>> {
        let mut out: Vec<Vec<[f64; 2]>> = vec![vec![]];
        for i in 0..t.len() {
            if i > 0 && t[i] - t[i - 1] > 300. {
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
            format!(r"$\text{{UTC hours from {date}}}$"),
            r"$T\;[\mathrm{K}]$",
        ));
        let model_sys: Vec<f64> = tsky.iter().map(|k| fn_.trx + k).collect();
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
        let kp: Vec<f64> = p.iter().map(|v| v / 1e3).collect();
        let pmax = kp.iter().cloned().fold(0., f64::max);
        let pmin = kp
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min)
            .min(fn_.a / 1e3);
        let pmax = pmax + 0.45 * (pmax - pmin);
        let pb = &mut figure.panels[ids[1]];
        pb.axes = Some(Axes::new(
            [0., xmax],
            [pmin - 0.05 * (pmax - pmin), pmax],
            r"$T_\mathrm{sky}\;[\mathrm{K}]$",
            r"$P\;[10^3\,\mathrm{ADU^2}]$",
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
            vec![[0., fn_.a / 1e3], [xmax, (fn_.a + fn_.g * xmax) / 1e3]],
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
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("series") if a.len() == 4 => series(&PathBuf::from(&a[2]), &a[3]),
        Some("fit") if a.len() == 6 => fit(&a[2], &a[3], &a[4], &a[5]),
        _ => anyhow::bail!(
            "ionline_noise series OUT_ROOT NOISE.h5 | fit NOISE.h5 SKY.h5 OUT.h5 FIGURE_PREFIX"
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
}
