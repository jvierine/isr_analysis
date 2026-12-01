//! ionline_spectrum OUT_ROOT START_UNIX SECONDS OUT.h5 FIGURE_PREFIX
//!
//! Reads the ionline-430 Digital RF channel back and averages Hann-windowed
//! periodograms over two receive-window segments: slant ranges 200-600 km
//! (ion-line echo of the coded pulse) and the last 512 samples (far range,
//! noise). The far-range spectrum is compared with the noise shape predicted
//! from the stored FIR: sum_m |H(f + m * 200 kHz)|^2 for white input.
include!("../glibc217.rs");
use anyhow::{ensure, Result};
use num_complex::Complex32;
use rustfft::FftPlanner;
use rustplotlib::*;
use std::path::PathBuf;
use syisr_ionline_drf::convert::{CHANNEL, OUTPUT_RATE};
use syisr_ionline_drf::pulses;

const NFFT: usize = 512;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(
        a.len() == 6,
        "OUT_ROOT START_UNIX SECONDS OUT.h5 FIGURE_PREFIX"
    );
    let root = PathBuf::from(&a[1]);
    let t0: f64 = a[2].parse()?;
    let dur: f64 = a[3].parse()?;
    let rate = OUTPUT_RATE as f64;
    let ch = root.join(CHANNEL);
    let start = (t0 * rate) as u64;
    let recs = pulses::read(&ch, start, start + (dur * rate) as u64)?;
    let mut reader = rdigital_rf::Reader::open([&ch])?;
    let window: Vec<f32> = (0..NFFT)
        .map(|i| {
            (std::f64::consts::PI * (i as f64 + 0.5) / NFFT as f64)
                .sin()
                .powi(2) as f32
        })
        .collect();
    let wpow: f64 = window.iter().map(|w| (*w as f64).powi(2)).sum();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(NFFT);
    let mut echo = vec![0f64; NFFT];
    let mut noise = vec![0f64; NFFT];
    let (mut ne, mut nn) = (0usize, 0usize);
    let mut buf = vec![Complex32::default(); NFFT];
    let mut accumulate = |x: &[Complex32], acc: &mut Vec<f64>| {
        for (b, (v, w)) in buf.iter_mut().zip(x.iter().zip(&window)) {
            *b = v * *w;
        }
        fft.process(&mut buf);
        for (s, b) in acc.iter_mut().zip(&buf) {
            *s += b.norm_sqr() as f64 / (wpow * rate); // ADU^2 / Hz
        }
    };
    for r in &recs {
        let x = reader
            .read_as::<Complex32>(CHANNEL, r.first_output..r.first_output + r.outputs, 0)?
            .into_contiguous()?;
        let delay = (r.first_output - r.pulse_sample) as f64 / rate;
        // Slant range of output i: c/2 * (delay + i / rate).
        let index = |km: f64| ((km / 149896.229 - delay) * rate).round().max(0.) as usize;
        let (a, b) = (index(200.), index(600.));
        let mut i = a;
        while i + NFFT <= b.min(x.len()) {
            accumulate(&x[i..i + NFFT], &mut echo);
            ne += 1;
            i += NFFT;
        }
        if x.len() >= NFFT {
            accumulate(&x[x.len() - NFFT..], &mut noise);
            nn += 1;
        }
    }
    ensure!(ne > 0 && nn > 0, "no complete segments");
    echo.iter_mut().for_each(|v| *v /= ne as f64);
    noise.iter_mut().for_each(|v| *v /= nn as f64);
    // Frequency order -100..100 kHz.
    let shift = |v: &[f64]| -> Vec<f64> { (0..NFFT).map(|i| v[(i + NFFT / 2) % NFFT]).collect() };
    let freq: Vec<f64> = (0..NFFT)
        .map(|i| (i as f64 - (NFFT / 2) as f64) * rate / NFFT as f64)
        .collect();
    let (echo, noise) = (shift(&echo), shift(&noise));
    // Predicted white-noise shape after filtering and decimation.
    let p = hdf5::File::open(root.join("processing.h5"))?;
    let taps = p.dataset("fir_taps")?.read_raw::<f64>()?;
    let fin: f64 = p.attr("input_sample_rate_hz")?.read_scalar()?;
    let h = taps.len() / 2;
    let resp = |f: f64| -> f64 {
        let w = 2. * std::f64::consts::PI * f / fin;
        taps.iter()
            .enumerate()
            .map(|(i, t)| t * (w * (i as f64 - h as f64)).cos())
            .sum()
    };
    let shape: Vec<f64> = freq
        .iter()
        .map(|&f| (-40..=40).map(|m| resp(f + m as f64 * rate).powi(2)).sum())
        .collect();
    let response_db: Vec<f64> = freq
        .iter()
        .map(|&f| 20. * resp(f).abs().max(1e-12).log10())
        .collect();
    // Noise level in the alias-free passband sets the predicted curve's scale.
    let band: Vec<usize> = (0..NFFT).filter(|&i| freq[i].abs() <= 60e3).collect();
    let mut ratio: Vec<f64> = band.iter().map(|&i| noise[i] / shape[i]).collect();
    ratio.sort_by(|a, b| a.total_cmp(b));
    let level = ratio[ratio.len() / 2];
    let out = hdf5::File::create(&a[4])?;
    out.new_dataset_builder()
        .with_data(&freq)
        .create("frequency_hz")?;
    out.new_dataset_builder()
        .with_data(&echo)
        .create("echo_psd_adu2_per_hz")?;
    out.new_dataset_builder()
        .with_data(&noise)
        .create("far_range_psd_adu2_per_hz")?;
    let pred: Vec<f64> = shape.iter().map(|s| s * level).collect();
    out.new_dataset_builder()
        .with_data(&pred)
        .create("predicted_white_noise_psd_adu2_per_hz")?;
    out.new_dataset_builder()
        .with_data(&response_db)
        .create("fir_amplitude_response_db")?;
    for (n, v) in [
        ("start_unix_s", t0),
        ("seconds", dur),
        ("pulses", recs.len() as f64),
        ("echo_segments", ne as f64),
        ("far_range_segments", nn as f64),
        ("fft_length", NFFT as f64),
        ("echo_min_slant_range_km", 200.),
        ("echo_max_slant_range_km", 600.),
    ] {
        out.new_attr::<f64>()
            .shape(())
            .create(n)?
            .write_scalar(&v)?;
    }
    out.new_attr::<hdf5::types::VarLenUnicode>()
        .shape(())
        .create("description")?
        .write_scalar(&"Averaged Hann periodograms of the 200 kHz ion-line channel (frequency relative to 430 MHz). Far range is the last 512 samples of each receive window. Predicted noise: FIR power response aliased by decimation, scaled to the median far-range level within +-60 kHz.".parse::<hdf5::types::VarLenUnicode>()?)?;

    let db = |v: &[f64]| -> Vec<f64> { v.iter().map(|x| 10. * x.max(1e-30).log10()).collect() };
    let khz: Vec<f64> = freq.iter().map(|f| f / 1e3).collect();
    let (edb, ndb, pdb) = (db(&echo), db(&noise), db(&pred));
    let lo = ndb.iter().cloned().fold(f64::INFINITY, f64::min).floor() - 2.;
    let hi = edb.iter().cloned().fold(f64::NEG_INFINITY, f64::max).ceil() + 2.;
    let mut f = ArticleLayout::new(177., 10.)?.figure(1., 70.)?;
    let ids = f.grid(1, 2)?;
    let pts = |y: &[f64]| khz.iter().zip(y).map(|(x, y)| [*x, *y]).collect::<Vec<_>>();
    f.panels[ids[0]].axes = Some(Axes::new(
        [-100., 100.],
        [lo, hi],
        r"$f-430\,\mathrm{MHz}\;[\mathrm{kHz}]$",
        r"$\mathrm{PSD}\;[\mathrm{dB\,ADU^2/Hz}]$",
    ));
    f.panels[ids[0]].plot(pts(&edb), "200--600 km");
    f.panels[ids[0]].plot(pts(&ndb), "far range");
    let rel: Vec<f64> = ndb.iter().map(|v| v - 10. * level.log10()).collect();
    let prel: Vec<f64> = pdb.iter().map(|v| v - 10. * level.log10()).collect();
    f.panels[ids[1]].axes = Some(Axes::new(
        [-100., 100.],
        [-30., 3.],
        r"$f-430\,\mathrm{MHz}\;[\mathrm{kHz}]$",
        r"$\mathrm{relative\ PSD}\;[\mathrm{dB}]$",
    ));
    f.panels[ids[1]].plot(pts(&rel), "far range");
    f.panels[ids[1]].plot(pts(&prel), "predicted, aliased FIR");
    f.labels.push(Label::new(r"$a)$", 12., 4.));
    f.labels.push(Label::new(r"$b)$", 100., 4.));
    for ext in ["png", "svg"] {
        f.save(format!("{}.{ext}", a[5]))?;
    }
    println!(
        "{} pulses, {ne} echo and {nn} far-range segments; far-range level {level:.4e} ADU^2/Hz",
        recs.len()
    );
    Ok(())
}
