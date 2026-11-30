//! Coherent matched-filter power profiles from SYISR raw D-region recordings.
//!
//!   syisr-dregion OUT.h5 [--avg SECONDS] [--coh N] FILE...
//!
//! Each pulse is correlated with the Barker (or uncoded) transmit code implied
//! by the header baud and pulse width. With --coh N, N consecutive matched
//! filter outputs of the same beam are summed coherently before squaring
//! (power normalised by N, so noise keeps its per-pulse level). Powers are
//! averaged per beam in absolute time windows of --avg seconds.
//! Range is c/2 times (gate front + lag), relative to the transmit leading
//! edge; no hardware delay correction is applied. Power is in raw receiver
//! units squared; no noise subtraction or calibration.
use anyhow::{bail, ensure, Context, Result};
use hdf5::types::VarLenUnicode;
use num_complex::Complex32;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::{env, fs::File, io::BufReader, str::FromStr};
use syisr_dregion::*;

const C: f64 = 299_792_458.;

#[derive(Clone)]
struct Win {
    sum: Vec<f64>,
    n: u64,
    az: f64,
    el: f64,
}

struct FileOut {
    windows: BTreeMap<(i64, u8), Win>,
    first: Header,
    t0: f64,
    t1: f64,
    frames: u64,
    resyncs: usize,
    stride: usize,
    median_dt_us: f64,
}

fn process(path: &str, avg: f64, coh: usize) -> Result<FileOut> {
    let mut f = RawFile::open(BufReader::with_capacity(16 << 20, File::open(path)?))
        .with_context(|| path.to_string())?;
    let h0 = f.first.clone();
    let h = taps(&phase_code(h0.chips())?, h0.samples_per_baud());
    let ngate = h0.samples + 1 - h.len();
    let mut windows: BTreeMap<(i64, u8), Win> = BTreeMap::new();
    let mut acc: BTreeMap<u8, (Vec<Complex32>, usize, f64)> = BTreeMap::new();
    let (mut pulses, mut y) = (vec![], vec![]);
    let (mut t0, mut t1, mut frames, mut last) = (f64::NAN, f64::NAN, 0u64, f64::NAN);
    let mut dts = vec![];
    while let Some(hd) = f.next(&mut pulses)? {
        if t0.is_nan() {
            t0 = hd.time_unix_s;
        }
        t1 = hd.time_unix_s;
        if last.is_finite() && dts.len() < 20000 {
            dts.push((hd.time_unix_s - last) * 1e6);
        }
        last = hd.time_unix_s;
        frames += 1;
        for (k, p) in pulses.iter().enumerate() {
            let t = hd.time_unix_s + k as f64 * hd.ipp_us * 1e-6;
            matched_filter(p, &h, &mut y);
            let a = acc.entry(hd.beam).or_insert_with(|| (vec![Complex32::new(0., 0.); ngate], 0, t));
            if a.1 == 0 {
                a.2 = t;
            }
            for (s, v) in a.0.iter_mut().zip(&y) {
                *s += v;
            }
            a.1 += 1;
            if a.1 == coh {
                let key = ((a.2 / avg).floor() as i64, hd.beam);
                let w = windows.entry(key).or_insert_with(|| Win {
                    sum: vec![0.; ngate],
                    n: 0,
                    az: hd.azimuth_deg,
                    el: hd.elevation_deg,
                });
                for (s, v) in w.sum.iter_mut().zip(a.0.iter_mut()) {
                    *s += v.norm_sqr() as f64 / coh as f64;
                    *v = Complex32::new(0., 0.);
                }
                w.n += 1;
                a.1 = 0;
            }
        }
    }
    dts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(FileOut {
        windows,
        first: h0,
        t0,
        t1,
        frames,
        resyncs: f.resyncs,
        stride: f.stride,
        median_dt_us: dts.get(dts.len() / 2).copied().unwrap_or(f64::NAN),
    })
}

fn main() -> Result<()> {
    let a: Vec<String> = env::args().collect();
    ensure!(a.len() >= 3, "syisr-dregion OUT.h5 [--avg S] [--coh N] FILE...");
    let (mut avg, mut coh, mut files) = (1.0f64, 1usize, vec![]);
    let mut i = 2;
    while i < a.len() {
        match a[i].as_str() {
            "--avg" => {
                avg = a[i + 1].parse()?;
                i += 1
            }
            "--coh" => {
                coh = a[i + 1].parse()?;
                i += 1
            }
            s if s.starts_with("--") => bail!("unknown option {s}"),
            s => files.push(s.to_string()),
        }
        i += 1;
    }
    ensure!(!files.is_empty() && avg > 0. && coh >= 1, "bad arguments");
    let outs: Vec<FileOut> = files
        .par_iter()
        .map(|p| {
            let r = process(p, avg, coh);
            match &r {
                Ok(o) => eprintln!("{p}: {} frames, {} resyncs, dt {:.1} us", o.frames, o.resyncs, o.median_dt_us),
                Err(e) => eprintln!("{p}: ERROR {e:#}"),
            }
            r
        })
        .collect::<Result<_>>()?;
    let h0 = outs[0].first.clone();
    for o in &outs {
        ensure!(
            o.first.samples == h0.samples
                && o.first.sample_rate_hz == h0.sample_rate_hz
                && o.first.pulse_width_us == h0.pulse_width_us
                && o.first.baud_us == h0.baud_us
                && o.first.gate_front_us == h0.gate_front_us,
            "files mix experiment configurations; process each configuration separately"
        );
    }
    let mut merged: BTreeMap<(i64, u8), Win> = BTreeMap::new();
    for o in &outs {
        for (k, w) in &o.windows {
            let m = merged.entry(*k).or_insert_with(|| Win { sum: vec![0.; w.sum.len()], n: 0, az: w.az, el: w.el });
            for (s, v) in m.sum.iter_mut().zip(&w.sum) {
                *s += v;
            }
            m.n += w.n;
        }
    }
    let ngate = merged.values().next().map(|w| w.sum.len()).unwrap_or(0);
    let nw = merged.len();
    let mut power = Vec::with_capacity(nw * ngate);
    let (mut t, mut beam, mut az, mut el, mut n) = (vec![], vec![], vec![], vec![], vec![]);
    for ((k, b), w) in &merged {
        power.extend(w.sum.iter().map(|v| (v / w.n as f64) as f32));
        t.push((*k as f64 + 0.5) * avg);
        beam.push(*b);
        az.push(w.az);
        el.push(w.el);
        n.push(w.n);
    }
    let dt = 1. / h0.sample_rate_hz;
    let range_km: Vec<f64> = (0..ngate).map(|r| C / 2. * (h0.gate_front_us * 1e-6 + r as f64 * dt) / 1e3).collect();

    let o = hdf5::File::create(&a[1])?;
    o.new_dataset::<f32>().shape([nw, ngate]).create("power")?.write_raw(&power)?;
    o.new_dataset::<f64>().shape([nw]).create("time_unix_s")?.write_raw(&t)?;
    o.new_dataset::<u8>().shape([nw]).create("beam")?.write_raw(&beam)?;
    o.new_dataset::<f64>().shape([nw]).create("azimuth_deg")?.write_raw(&az)?;
    o.new_dataset::<f64>().shape([nw]).create("elevation_deg")?.write_raw(&el)?;
    o.new_dataset::<u64>().shape([nw]).create("n_estimates")?.write_raw(&n)?;
    o.new_dataset::<f64>().shape([ngate]).create("range_km")?.write_raw(&range_km)?;
    let code = phase_code(h0.chips())?;
    o.new_dataset::<f32>().shape([code.len()]).create("code")?.write_raw(&code)?;
    let names: Vec<VarLenUnicode> = files.iter().map(|s| VarLenUnicode::from_str(s).unwrap()).collect();
    o.new_dataset::<VarLenUnicode>().shape([files.len()]).create("files")?.write_raw(&names)?;
    let per = |f: &dyn Fn(&FileOut) -> f64| outs.iter().map(f).collect::<Vec<f64>>();
    for (name, v) in [
        ("file_t0_unix_s", per(&|o| o.t0)),
        ("file_t1_unix_s", per(&|o| o.t1)),
        ("file_frames", per(&|o| o.frames as f64)),
        ("file_resyncs", per(&|o| o.resyncs as f64)),
        ("file_median_frame_dt_us", per(&|o| o.median_dt_us)),
    ] {
        o.new_dataset::<f64>().shape([v.len()]).create(name)?.write_raw(&v)?;
    }
    for (name, v) in [
        ("average_s", avg),
        ("coherent_pulses", coh as f64),
        ("sample_rate_hz", h0.sample_rate_hz),
        ("baud_us", h0.baud_us),
        ("pulse_width_us", h0.pulse_width_us),
        ("ipp_us", h0.ipp_us),
        ("gate_front_us", h0.gate_front_us),
        ("samples_per_pulse", h0.samples as f64),
        ("frame_stride_bytes", outs[0].stride as f64),
        ("radar_frequency_hz", h0.radar_frequency_hz),
        ("waveform_code", h0.waveform as f64),
        ("bandwidth_code", h0.bandwidth_code as f64),
    ] {
        o.new_attr::<f64>().create(name)?.write_scalar(&v)?;
    }
    eprintln!("wrote {} windows x {} gates to {}", nw, ngate, a[1]);
    Ok(())
}
