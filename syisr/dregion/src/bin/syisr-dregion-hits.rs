//! Hard-target (satellite, space debris, meteor) detections in SYISR D-region
//! recordings, for range calibration against orbital predictions.
//!
//!   syisr-dregion-hits OUT.h5 --pw US [--snr X] [--fmax HZ] FILE...
//!
//! Pass 1: each frame (K pulses of one beam) is matched filtered with the
//! header's Barker code and the pulse powers are summed incoherently. The
//! background at every lag is the median over the file's frames of the same
//! beam. A frame/lag is a candidate when (P - B) / (B / sqrt K) exceeds --snr
//! (default 12); candidates closer than one code length to a stronger one in
//! the same frame are dropped.
//!
//! Pass 2: for each candidate the intra-pulse Doppler shift is searched over
//! +-fmax (default 25 kHz; 250 Hz grid, then 10 Hz) with a Doppler-compensated
//! matched filter at the candidate lag, and the range is then refined from the
//! compensated power at neighbouring lags by a parabolic peak fit.
//!
//! Range convention is the same as the other tools: c/2 (gate front + lag/fs),
//! with lag the sample where the code starts. No hardware delay is applied, so
//! the calibration against predictions measures that offset. Echoes from
//! beyond c*IPP/2 appear range aliased; the alias order is resolved later.
use anyhow::{bail, ensure, Result};
use num_complex::Complex32;
use rayon::prelude::*;
use std::{env, f64::consts::PI, fs::File};
use syisr_dregion::*;

const C: f64 = 299_792_458.;

struct Hit {
    t: f64,
    az: f64,
    el: f64,
    lag: f64,
    range_km: f64,
    snr: f64,
    doppler_hz: f64,
    snr_comp: f64,
    file: usize,
}

fn mf_power(pulses: &[Vec<Complex32>], h: &[f32], out: &mut Vec<f32>, y: &mut Vec<Complex32>) {
    out.clear();
    for p in pulses {
        matched_filter(p, h, y);
        if out.is_empty() {
            out.resize(y.len(), 0.);
        }
        for (o, v) in out.iter_mut().zip(y.iter()) {
            *o += v.norm_sqr();
        }
    }
}

/// Incoherently summed power of a Doppler-compensated matched filter at one lag.
fn comp_power(pulses: &[Vec<Complex32>], h: &[f32], lag: usize, f: f64, fs: f64) -> f64 {
    let w = 2. * PI * f / fs;
    let mut tot = 0.;
    for p in pulses {
        if lag + h.len() > p.len() {
            continue;
        }
        let mut acc = Complex32::new(0., 0.);
        for (k, &hk) in h.iter().enumerate() {
            let ph = -(w * k as f64) as f32;
            acc += p[lag + k] * Complex32::new(ph.cos(), ph.sin()) * hk;
        }
        tot += acc.norm_sqr() as f64;
    }
    tot
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn beam_key(h: &Header) -> (i32, i32) {
    if h.elevation_deg > 89. {
        (0, 900)
    } else {
        ((h.azimuth_deg * 10.).round() as i32, (h.elevation_deg * 10.).round() as i32)
    }
}

fn process(path: &str, fi: usize, pw: f64, snr_min: f64, fmax: f64) -> Result<(Vec<Hit>, u64)> {
    // Pass 1: per-frame incoherent matched-filter power.
    let mut w = FrameWalker::new(File::open(path)?);
    let (mut pulses, mut y, mut p) = (vec![], vec![], vec![]);
    let mut frames: Vec<(Header, Vec<f32>)> = vec![];
    let mut h_taps: Option<Vec<f32>> = None;
    while let Some((h, _)) = w.next(&mut pulses)? {
        if (h.pulse_width_us - pw).abs() > 0.5 {
            continue;
        }
        let taps = h_taps.get_or_insert_with(|| taps(&phase_code(h.chips()).unwrap(), h.samples_per_baud()));
        mf_power(&pulses, taps, &mut p, &mut y);
        frames.push((h, p.clone()));
    }
    let nframes = frames.len() as u64;
    let Some(taps) = h_taps else { return Ok((vec![], 0)) };
    let nlag = frames.iter().map(|f| f.1.len()).min().unwrap_or(0);
    // Per-beam background.
    let mut keys: Vec<(i32, i32)> = frames.iter().map(|f| beam_key(&f.0)).collect();
    keys.sort();
    keys.dedup();
    let mut bg = std::collections::HashMap::new();
    for k in &keys {
        let idx: Vec<usize> = (0..frames.len()).filter(|&i| beam_key(&frames[i].0) == *k).collect();
        let b: Vec<f32> = (0..nlag)
            .map(|l| {
                let mut v: Vec<f32> = idx.iter().map(|&i| frames[i].1[l]).collect();
                median(&mut v)
            })
            .collect();
        bg.insert(*k, b);
    }
    // Candidates per frame.
    let code = taps.len();
    let mut cand: Vec<(usize, usize, f64)> = vec![]; // frame, lag, snr
    for (i, (h, p)) in frames.iter().enumerate() {
        let b = &bg[&beam_key(h)];
        let kp = h.pulses_per_frame.max(1) as f64;
        let mut c: Vec<(usize, f64)> = (0..nlag)
            .filter_map(|l| {
                let s = (p[l] - b[l]) as f64 / (b[l] as f64 / kp.sqrt()).max(1e-30);
                (s > snr_min).then_some((l, s))
            })
            .collect();
        c.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let mut kept: Vec<(usize, f64)> = vec![];
        for (l, s) in c {
            if kept.iter().all(|&(k, _)| (k as i64 - l as i64).unsigned_abs() as usize > code) {
                kept.push((l, s));
            }
        }
        cand.extend(kept.into_iter().map(|(l, s)| (i, l, s)));
    }
    drop(frames);
    if cand.is_empty() {
        return Ok((vec![], nframes));
    }
    // Pass 2: Doppler search and range refinement on candidate frames.
    let mut want: std::collections::BTreeMap<usize, Vec<(usize, f64)>> = Default::default();
    for (i, l, s) in cand {
        want.entry(i).or_default().push((l, s));
    }
    let mut w = FrameWalker::new(File::open(path)?);
    let mut i = 0usize;
    let mut hits = vec![];
    while let Some((h, _)) = w.next(&mut pulses)? {
        if (h.pulse_width_us - pw).abs() > 0.5 {
            continue;
        }
        if let Some(list) = want.get(&i) {
            let fs = h.sample_rate_hz;
            for &(lag, snr) in list {
                let mut best = (0., f64::MIN);
                let mut f = -fmax;
                while f <= fmax {
                    let v = comp_power(&pulses, &taps, lag, f, fs);
                    if v > best.1 {
                        best = (f, v);
                    }
                    f += 250.;
                }
                let f0 = best.0;
                let mut f = f0 - 250.;
                while f <= f0 + 250. {
                    let v = comp_power(&pulses, &taps, lag, f, fs);
                    if v > best.1 {
                        best = (f, v);
                    }
                    f += 10.;
                }
                // Range refinement with the compensated filter.
                let lo = lag.saturating_sub(8);
                let hi = (lag + 8).min(nlag - 1);
                let pw_l: Vec<f64> = (lo..=hi).map(|l| comp_power(&pulses, &taps, l, best.0, fs)).collect();
                let (im, _) = pw_l.iter().enumerate().fold((0, f64::MIN), |a, (j, &v)| if v > a.1 { (j, v) } else { a });
                let mut fl = (lo + im) as f64;
                if im > 0 && im + 1 < pw_l.len() {
                    let (a, b, c) = (pw_l[im - 1], pw_l[im], pw_l[im + 1]);
                    let d = a - 2. * b + c;
                    if d < 0. {
                        fl += 0.5 * (a - c) / d;
                    }
                }
                let kp = pulses.len() as f64;
                let t_mid = h.time_unix_s + 0.5 * (kp - 1.) * h.ipp_us * 1e-6;
                hits.push(Hit {
                    t: t_mid,
                    az: h.azimuth_deg,
                    el: h.elevation_deg,
                    lag: fl,
                    range_km: C / 2. * (h.gate_front_us * 1e-6 + fl / fs) / 1e3,
                    snr,
                    doppler_hz: best.0,
                    snr_comp: best.1,
                    file: fi,
                });
            }
        }
        i += 1;
    }
    ensure!(i as u64 == nframes, "{path}: frame count changed between passes");
    Ok((hits, nframes))
}

fn main() -> Result<()> {
    let a: Vec<String> = env::args().collect();
    ensure!(a.len() >= 4, "syisr-dregion-hits OUT.h5 --pw US [--snr X] [--fmax HZ] FILE...");
    let (mut pw, mut snr, mut fmax) = (f64::NAN, 12., 25e3);
    let mut files = vec![];
    let mut i = 2;
    while i < a.len() {
        match a[i].as_str() {
            "--pw" | "--snr" | "--fmax" => {
                let v: f64 = a.get(i + 1).ok_or_else(|| anyhow::anyhow!("missing value"))?.parse()?;
                match a[i].as_str() {
                    "--pw" => pw = v,
                    "--snr" => snr = v,
                    _ => fmax = v,
                }
                i += 1;
            }
            s if s.starts_with("--") => bail!("unknown option {s}"),
            s => files.push(s.to_string()),
        }
        i += 1;
    }
    ensure!(pw.is_finite(), "--pw is required");
    let res: Vec<(Vec<Hit>, u64)> = files
        .par_iter()
        .enumerate()
        .map(|(fi, f)| {
            let r = process(f, fi, pw, snr, fmax);
            match &r {
                Ok((h, n)) => eprintln!("{f}: {n} frames, {} detections", h.len()),
                Err(e) => eprintln!("{f}: ERROR {e:#}"),
            }
            r
        })
        .collect::<Result<_>>()?;
    let mut hits: Vec<Hit> = res.into_iter().flat_map(|r| r.0).collect();
    hits.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap());
    let n = hits.len();
    let o = hdf5::File::create(&a[1])?;
    let col = |f: &dyn Fn(&Hit) -> f64| hits.iter().map(f).collect::<Vec<f64>>();
    for (name, v) in [
        ("time_unix_s", col(&|h| h.t)),
        ("azimuth_deg", col(&|h| h.az)),
        ("elevation_deg", col(&|h| h.el)),
        ("lag_samples", col(&|h| h.lag)),
        ("range_km", col(&|h| h.range_km)),
        ("snr", col(&|h| h.snr)),
        ("doppler_hz", col(&|h| h.doppler_hz)),
        ("compensated_power", col(&|h| h.snr_comp)),
        ("file_index", col(&|h| h.file as f64)),
    ] {
        o.new_dataset::<f64>().shape([n]).create(name)?.write_raw(&v)?;
    }
    let names: Vec<hdf5::types::VarLenUnicode> = files.iter().map(|f| f.parse().unwrap()).collect();
    o.new_dataset::<hdf5::types::VarLenUnicode>().shape([files.len()]).create("files")?.write_raw(&names)?;
    for (k, v) in [("pulse_width_us", pw), ("snr_threshold", snr), ("doppler_search_hz", fmax)] {
        o.new_attr::<f64>().create(k)?.write_scalar(&v)?;
    }
    eprintln!("wrote {n} detections to {}", a[1]);
    Ok(())
}
