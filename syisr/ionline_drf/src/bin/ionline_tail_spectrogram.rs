//! ionline_tail_spectrogram OUT_ROOT START_UNIX END_UNIX STEP_S SAMPLE_S OUT_PREFIX
//!
//! End-of-IPP spectrum of the 200 kHz ion-line channel. For every STEP_S
//! interval, pulses in its first SAMPLE_S seconds contribute a Hann-windowed
//! 512-point periodogram of the last 512 samples of the receive window (the
//! far-range end of the IPP, about 1.2-1.45 Mm slant range). Outputs: a) the
//! spectrum against time, in dB relative to each interval's median over
//! +-60 kHz; b) the average over all intervals with the decimated FIR noise
//! shape predicted from processing.h5. Frequencies are relative to the channel
//! centre (the transmitter frequency).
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
        a.len() == 7,
        "OUT_ROOT START_UNIX END_UNIX STEP_S SAMPLE_S OUT_PREFIX"
    );
    let root = PathBuf::from(&a[1]);
    let (t0, t1, step, dur): (f64, f64, f64, f64) =
        (a[2].parse()?, a[3].parse()?, a[4].parse()?, a[5].parse()?);
    let rate = OUTPUT_RATE as f64;
    let ch = root.join(CHANNEL);
    let window: Vec<f32> = (0..NFFT)
        .map(|i| {
            (std::f64::consts::PI * (i as f64 + 0.5) / NFFT as f64)
                .sin()
                .powi(2) as f32
        })
        .collect();
    let wpow: f64 = window.iter().map(|w| (*w as f64).powi(2)).sum();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(NFFT);
    let freq: Vec<f64> = (0..NFFT)
        .map(|i| (i as f64 - (NFFT / 2) as f64) * rate / NFFT as f64)
        .collect();
    let band: Vec<usize> = (0..NFFT).filter(|&i| freq[i].abs() <= 60e3).collect();
    let saved = PathBuf::from(format!("{}.h5", a[6]));
    let mut means: Vec<Vec<f64>> = vec![];
    let (times, rows, counts) = if saved.exists() {
        // Re-render from a previous run's spectra.
        let h = hdf5::File::open(&saved)?;
        let times: Vec<f64> = h.dataset("utc_unix_s")?.read_raw()?;
        let counts: Vec<f64> = h.dataset("pulses")?.read_raw()?;
        let flat: Vec<f64> = h.dataset("psd_adu2_per_hz")?.read_raw()?;
        let rows: Vec<Vec<f64>> = flat.chunks(NFFT).map(|c| c.to_vec()).collect();
        (times, rows, counts)
    } else {
        let mut reader = rdigital_rf::Reader::open([&ch])?;
        let (mut times, mut rows, mut counts) = (vec![], vec![], vec![]);
        let mut buf = vec![Complex32::default(); NFFT];
        let mut s = t0;
        while s < t1 {
            let start = (s * rate) as u64;
            let recs = match pulses::read(&ch, start, start + (dur * rate) as u64) {
                Ok(r) => r,
                Err(_) => {
                    s += step;
                    continue;
                }
            };
            // Per-bin periodograms of every pulse; the robust spectrum is the
            // per-bin median / ln 2 (exponential statistics), so occasional
            // strong pulses (interference, satellites) do not dominate.
            let mut per: Vec<Vec<f64>> = vec![vec![]; NFFT];
            let mut sum = vec![0f64; NFFT];
            let mut n = 0usize;
            for r in &recs {
                if r.outputs < NFFT as u64 {
                    continue;
                }
                let lo = r.first_output + r.outputs - NFFT as u64;
                let x = reader
                    .read_as::<Complex32>(CHANNEL, lo..lo + NFFT as u64, 0)?
                    .into_contiguous()?;
                for (b, (v, w)) in buf.iter_mut().zip(x.iter().zip(&window)) {
                    *b = v * *w;
                }
                fft.process(&mut buf);
                for (i, b) in buf.iter().enumerate() {
                    let v = b.norm_sqr() as f64 / (wpow * rate);
                    per[(i + NFFT / 2) % NFFT].push(v);
                    sum[(i + NFFT / 2) % NFFT] += v;
                }
                n += 1;
            }
            if n > 0 {
                let acc: Vec<f64> = per
                    .iter_mut()
                    .map(|v| {
                        v.sort_by(|a, b| a.total_cmp(b));
                        v[v.len() / 2] / std::f64::consts::LN_2
                    })
                    .collect();
                times.push(s + 0.5 * dur);
                rows.push(acc);
                means.push(sum.iter().map(|v| v / n as f64).collect::<Vec<f64>>());
                counts.push(n as f64);
            }
            s += step;
        }
        (times, rows, counts)
    };
    ensure!(!rows.is_empty(), "no pulses");
    let nt = rows.len();
    // Predicted white-noise shape after filtering and decimation.
    let p = hdf5::File::open(root.join("processing.h5"))?;
    let taps = p.dataset("fir_taps")?.read_raw::<f64>()?;
    let fin: f64 = p.attr("input_sample_rate_hz")?.read_scalar()?;
    let centre_mhz: f64 = p.attr("target_frequency_hz")?.read_scalar::<f64>()? / 1e6;
    let flabel = format!(r"$f-{centre_mhz:.0}\,\mathrm{{MHz}}\;[\mathrm{{kHz}}]$");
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
    let median = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let mean: Vec<f64> = (0..NFFT)
        .map(|j| rows.iter().map(|r| r[j]).sum::<f64>() / nt as f64)
        .collect();
    let level = median(&mut band.iter().map(|&i| mean[i] / shape[i]).collect());
    let rel: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| {
            let m = median(&mut band.iter().map(|&i| r[i]).collect());
            r.iter().map(|v| 10. * (v / m).log10()).collect()
        })
        .collect();

    let pred: Vec<f64> = shape.iter().map(|v| v * level).collect();
    if !saved.exists() {
        let out = hdf5::File::create(&saved)?;
        out.new_dataset_builder()
            .with_data(&freq)
            .create("frequency_hz")?;
        out.new_dataset_builder()
            .with_data(&times)
            .create("utc_unix_s")?;
        out.new_dataset_builder()
            .with_data(&counts)
            .create("pulses")?;
        let flat: Vec<f64> = rows.iter().flatten().copied().collect();
        out.new_dataset::<f64>()
            .shape((nt, NFFT))
            .create("psd_adu2_per_hz")?
            .write_raw(&flat)?;
        let flat_mean: Vec<f64> = means.iter().flatten().copied().collect();
        out.new_dataset::<f64>()
            .shape((nt, NFFT))
            .create("mean_periodogram_adu2_per_hz")?
            .write_raw(&flat_mean)?;
        out.new_dataset_builder()
            .with_data(&mean)
            .create("mean_psd_adu2_per_hz")?;
        out.new_dataset_builder()
            .with_data(&pred)
            .create("predicted_white_noise_psd_adu2_per_hz")?;
        out.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("description")?.write_scalar(
        &"End-of-IPP Hann periodograms (last 512 samples of each 200 kHz receive window). psd_adu2_per_hz is the per-bin median over pulses / ln 2 (robust); mean_periodogram_adu2_per_hz is the plain mean; frequency relative to the channel centre (target_frequency_hz in processing.h5). Predicted: decimated FIR power response for white input, scaled to the mean within +-60 kHz."
            .parse::<hdf5::types::VarLenUnicode>()?,
    )?;
    }

    // Figure.
    let tday = (times[0] / 86400.).floor() * 86400.;
    let hours: Vec<f64> = times.iter().map(|t| (t - tday) / 3600.).collect();
    let mut xe: Vec<f64> = hours.iter().map(|h| h - 0.5 * step / 3600.).collect();
    xe.push(hours[nt - 1] + 0.5 * step / 3600.);
    let df = rate / NFFT as f64 / 1e3;
    let fe: Vec<f64> = (0..=NFFT)
        .map(|i| (i as f64 - (NFFT / 2) as f64 - 0.5) * df)
        .collect();
    // Field values: rows are frequency (y), columns are time (x).
    let mut cells = vec![f64::NAN; NFFT * nt];
    for (c, r) in rel.iter().enumerate() {
        for j in 0..NFFT {
            cells[j * nt + c] = r[j].clamp(-3., 6.);
        }
    }
    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.height_mm = 128.;
    let scale = f.scale(Scale::new(
        [-3., 6.],
        Normalization::Linear,
        ColorMap::storm(),
    )?);
    let first = (xe[0] / 3.).ceil() as i64 * 3;
    let ticks: Vec<f64> = (0..)
        .map(|i| (first + 3 * i) as f64)
        .take_while(|h| *h <= xe[nt])
        .collect();
    let labels: Vec<String> = ticks
        .iter()
        .map(|h| {
            let t = chrono::DateTime::from_timestamp((tday + h * 3600.) as i64, 0).unwrap();
            if t.format("%H").to_string() == "00" {
                format!(r"$\text{{{}}}$", t.format("%d %b"))
            } else {
                format!(r"$\text{{{}}}$", t.format("%H:%M"))
            }
        })
        .collect();
    let mut ax = Axes::new(
        [xe[0], xe[nt]],
        [-100., 100.],
        r"$\text{UTC}$",
        &flabel,
    );
    ax.xticks = ticks;
    ax.xminor_ticks = vec![];
    ax.xticklabels = Some(labels);
    let mut pa = Panel::new(Rect::new(20., 8., 130., 50.), ax);
    pa.push(Layer::Pcolormesh(Field::new(
        xe.clone(),
        fe.clone(),
        cells,
        scale,
    )?));
    f.panels.push(pa);
    let mut bar = Colorbar::new(
        Rect::new(154., 8., 2.5, 50.),
        scale,
        r"$\mathrm{PSD}/\mathrm{median}\;[\mathrm{dB}]$",
        vec![-3., 0., 3., 6.],
    );
    bar.horizontal = false;
    f.colorbars.push(bar);
    let db = |v: &[f64]| -> Vec<[f64; 2]> {
        freq.iter()
            .zip(v)
            .map(|(x, y)| [x / 1e3, 10. * (y / level).log10()])
            .collect()
    };
    let mut pb = Panel::new(
        Rect::new(20., 74., 130., 36.),
        Axes::new(
            [-100., 100.],
            [-4., 6.],
            &flabel,
            r"$\mathrm{relative\ PSD}\;[\mathrm{dB}]$",
        ),
    );
    pb.plot(db(&mean), "measured, robust average");
    pb.plot(db(&pred), "predicted FIR noise shape");
    f.panels.push(pb);
    f.labels.push(Label::new(r"$a)$", 6., 4.));
    f.labels.push(Label::new(r"$b)$", 6., 70.));
    for ext in ["png", "svg"] {
        f.save(format!("{}.{ext}", a[6]))?;
    }
    println!("{nt} intervals, {} pulses", counts.iter().sum::<f64>());
    Ok(())
}
