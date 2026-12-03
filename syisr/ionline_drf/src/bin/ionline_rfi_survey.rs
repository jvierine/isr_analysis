//! ionline_rfi_survey RAW_DIR PREFIX OUT_PREFIX [SPECTRA [FRAME_PAIRS]]
//!
//! Sparse interference survey of a 16 MHz wideband SYISR raw recording whose
//! receiver centre alternates pulse by pulse (2026-11-25: 436 and 444 MHz,
//! together 428-452 MHz).
//!
//! SPECTRA (default 1024) sample times are spread evenly over the recording
//! files. At each, FRAME_PAIRS (default 8) consecutive pulse pairs are read and
//! the end of every inter-pulse period (delays >= 7 ms, ranges beyond ~1000 km,
//! so no transmitter leakage and negligible ionospheric echo) is cut into
//! non-overlapping 8000-sample Hann windows: 2 kHz bin spacing at 16 MHz, Hann
//! equivalent noise bandwidth 3 kHz. Periodograms are averaged per receiver
//! centre (M = pairs x windows per band).
//!
//! Interference is power above a local noise floor: for each spectrum the
//! floor is a running median over +-500 kHz, and a bin is flagged when its
//! average exceeds the floor by 6 standard deviations of an M-periodogram
//! average (factor 1 + 6/sqrt(M)). The receiver DC bins (+-10 kHz) and the
//! outer 200 kHz of each band are not used; where the two bands overlap
//! (436-444 MHz) a bin is taken from the band where it lies nearer the centre.
//! Occupancy is the fraction of sample times a bin is flagged; per 200 kHz
//! transmitter-grid channel (430 + 0.2 n MHz, +-100 kHz) it is the fraction
//! of times any bin in the channel is flagged.
include!("../glibc217.rs");
use anyhow::{ensure, Result};
use num_complex::Complex64 as C;
use rayon::prelude::*;
use rustfft::FftPlanner;
use rustplotlib::*;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use syisr_ionline_drf::raw::{self, Header, HEADER_BYTES, TICKS_PER_SECOND};

const NFFT: usize = 8000;
const MIN_DELAY_US: f64 = 7000.;
const DC_GUARD_HZ: f64 = 10e3;
const EDGE_GUARD_HZ: f64 = 200e3;
const FLOOR_HALF_HZ: f64 = 500e3;
const SIGMAS: f64 = 6.;
const CHANNEL_HZ: f64 = 200e3;
/// Display floor for occupancy on log axes: one sample in 1024 is ~0.1 %.
const OCC_FLOOR: f64 = 0.05;

/// Averaged periodograms of one sample time, one entry per receiver centre.
struct Sample {
    utc_s: f64,
    bands: Vec<(f64, Vec<f64>, usize)>, // (centre Hz, PSD adu^2/Hz fftshifted, M)
}

fn read_sample(
    path: &Path,
    frac: f64,
    pairs: usize,
    fft: &std::sync::Arc<dyn rustfft::Fft<f64>>,
    hann: &[f64],
) -> Result<Sample> {
    let lay = raw::layout(path)?;
    let n = lay.payload_samples();
    let nframes = 2 * pairs as u64;
    ensure!(lay.frames > nframes, "short file");
    let j0 = ((frac * (lay.frames - nframes) as f64) as u64).min(lay.frames - nframes);
    let mut f = File::open(path)?;
    let mut bands: Vec<(f64, Vec<f64>, usize)> = Vec::new();
    let mut utc = None;
    let mut prev: Option<Header> = None;
    let mut payload = vec![0u8; 8 * n];
    let fs = lay.first.sample_rate_hz as f64;
    let wnorm = fs * hann.iter().map(|w| w * w).sum::<f64>();
    for j in j0..j0 + nframes {
        let (h, _) = raw::read_header_at(&mut f, j * lay.stride)?;
        ensure!(h.sample_rate_hz == lay.first.sample_rate_hz, "sample rate changed");
        if let Some(p) = &prev {
            ensure!(
                (h.utc_ticks - p.utc_ticks - p.ipp_ticks()).abs() <= raw::CLOCK_TOLERANCE_TICKS,
                "pulse cadence break"
            );
        }
        utc.get_or_insert(h.utc_ticks as f64 / TICKS_PER_SECOND as f64);
        f.seek(SeekFrom::Start(j * lay.stride + HEADER_BYTES as u64))?;
        f.read_exact(&mut payload)?;
        let kmin = ((MIN_DELAY_US - h.gate_front_us as f64) * fs / 1e6).ceil().max(0.) as usize;
        let nwin = n.saturating_sub(kmin) / NFFT;
        ensure!(nwin > 0, "no noise window after {MIN_DELAY_US} us");
        let bi = match bands.iter().position(|b| b.0 == h.rx_center_frequency_hz) {
            Some(i) => i,
            None => {
                bands.push((h.rx_center_frequency_hz, vec![0.; NFFT], 0));
                bands.len() - 1
            }
        };
        for w in 0..nwin {
            let s = n - (w + 1) * NFFT;
            let mut z: Vec<C> = (0..NFFT)
                .map(|k| {
                    let c = &payload[8 * (s + k)..8 * (s + k + 1)];
                    let q = i32::from_le_bytes(c[0..4].try_into().unwrap()) as f64;
                    let i = i32::from_le_bytes(c[4..8].try_into().unwrap()) as f64;
                    C::new(i, q) * hann[k]
                })
                .collect();
            fft.process(&mut z);
            let b = &mut bands[bi];
            for k in 0..NFFT {
                // fftshift: index 0 is -fs/2.
                b.1[(k + NFFT / 2) % NFFT] += z[k].norm_sqr() / wnorm;
            }
            b.2 += 1;
        }
        prev = Some(h);
    }
    for b in &mut bands {
        let m = b.2 as f64;
        b.1.iter_mut().for_each(|v| *v /= m);
    }
    bands.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(Sample { utc_s: utc.unwrap(), bands })
}

/// Running median over +-half bins, evaluated every `step` bins and
/// interpolated linearly; `use_bin` excludes bins from the median.
fn floor(p: &[f64], half: usize, step: usize, use_bin: &[bool]) -> Vec<f64> {
    let n = p.len();
    let nodes: Vec<usize> = (0..n).step_by(step).chain(std::iter::once(n - 1)).collect();
    let vals: Vec<f64> = nodes
        .iter()
        .map(|&c| {
            let mut v: Vec<f64> = (c.saturating_sub(half)..(c + half + 1).min(n))
                .filter(|&k| use_bin[k])
                .map(|k| p[k])
                .collect();
            if v.is_empty() {
                return f64::NAN;
            }
            let m = v.len() / 2;
            *v.select_nth_unstable_by(m, f64::total_cmp).1
        })
        .collect();
    let mut out = vec![0.; n];
    for w in 0..nodes.len() - 1 {
        let (a, b) = (nodes[w], nodes[w + 1]);
        for k in a..=b {
            let t = if b > a { (k - a) as f64 / (b - a) as f64 } else { 0. };
            out[k] = vals[w] * (1. - t) + vals[w + 1] * t;
        }
    }
    out
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(
        (4..=6).contains(&a.len()),
        "RAW_DIR PREFIX OUT_PREFIX [SPECTRA [FRAME_PAIRS]]"
    );
    let ns: usize = a.get(4).map(|s| s.parse()).transpose()?.unwrap_or(1024);
    let pairs: usize = a.get(5).map(|s| s.parse()).transpose()?.unwrap_or(8);
    let files = raw::recording_files(Path::new(&a[1]), &a[2])?;
    ensure!(!files.is_empty(), "no files {}-N in {}", a[2], a[1]);
    let fft = FftPlanner::<f64>::new().plan_fft_forward(NFFT);
    let hann: Vec<f64> = (0..NFFT)
        .map(|k| 0.5 - 0.5 * (std::f64::consts::TAU * k as f64 / NFFT as f64).cos())
        .collect();
    let nf = files.len();
    let results: Vec<(usize, Result<Sample>)> = (0..ns)
        .into_par_iter()
        .map(|i| {
            let x = (i as f64 + 0.5) / ns as f64 * nf as f64;
            let fi = (x as usize).min(nf - 1);
            (i, read_sample(&files[fi], x - fi as f64, pairs, &fft, &hann))
        })
        .collect();
    let mut samples = Vec::new();
    for (i, r) in results {
        match r {
            Ok(s) => samples.push(s),
            Err(e) => eprintln!("sample {i} skipped: {e}"),
        }
    }
    ensure!(!samples.is_empty(), "no usable samples");
    samples.sort_by(|a, b| a.utc_s.total_cmp(&b.utc_s));
    let centres: Vec<f64> = samples[0].bands.iter().map(|b| b.0).collect();
    samples.retain(|s| s.bands.iter().map(|b| b.0).eq(centres.iter().copied()));
    let nt = samples.len();
    let fs = 16e6;
    let df = fs / NFFT as f64;
    let rel_f: Vec<f64> = (0..NFFT).map(|k| (k as f64 - (NFFT / 2) as f64) * df).collect();
    let usable: Vec<bool> = rel_f
        .iter()
        .map(|f| f.abs() >= DC_GUARD_HZ && f.abs() <= fs / 2. - EDGE_GUARD_HZ)
        .collect();
    let nb = centres.len();

    // Excess over the local floor and flags, per band.
    let half = (FLOOR_HALF_HZ / df) as usize;
    let per_band: Vec<Vec<(Vec<f32>, Vec<bool>)>> = samples
        .par_iter()
        .map(|s| {
            s.bands
                .iter()
                .map(|(_, p, m)| {
                    let fl = floor(p, half, 25, &usable);
                    let thr = 1. + SIGMAS / (*m as f64).sqrt();
                    let r: Vec<f64> = p.iter().zip(&fl).map(|(v, f)| v / f).collect();
                    (
                        r.iter().map(|v| (10. * v.log10()) as f32).collect(),
                        r.iter().zip(&usable).map(|(v, u)| *u && *v > thr).collect(),
                    )
                })
                .collect()
        })
        .collect();

    // Joint absolute-frequency grid; each bin from the band where it lies nearest the centre.
    let lo = centres[0] - fs / 2.;
    let hi = centres[nb - 1] + fs / 2.;
    let nj = ((hi - lo) / df).round() as usize;
    let freq: Vec<f64> = (0..nj).map(|k| lo + k as f64 * df).collect();
    let source: Vec<Option<(usize, usize)>> = freq
        .iter()
        .map(|&f| {
            centres
                .iter()
                .enumerate()
                .filter_map(|(b, c)| {
                    let k = ((f - c) / df).round() as i64 + (NFFT / 2) as i64;
                    (0..NFFT as i64)
                        .contains(&k)
                        .then_some((b, k as usize))
                        .filter(|&(_, k)| usable[k])
                })
                .min_by(|x, y| rel_f[x.1].abs().total_cmp(&rel_f[y.1].abs()))
        })
        .collect();
    let excess: Vec<f32> = (0..nt)
        .flat_map(|t| {
            let pb = &per_band[t];
            source
                .iter()
                .map(move |s| s.map_or(f32::NAN, |(b, k)| pb[b].0[k]))
        })
        .collect();
    let flag = |t: usize, j: usize| source[j].is_some_and(|(b, k)| per_band[t][b].1[k]);
    let occupancy: Vec<f64> = (0..nj)
        .map(|j| match source[j] {
            None => f64::NAN,
            Some(_) => (0..nt).filter(|&t| flag(t, j)).count() as f64 / nt as f64,
        })
        .collect();
    let median_excess: Vec<f64> = (0..nj)
        .map(|j| {
            let mut v: Vec<f64> = (0..nt).map(|t| excess[t * nj + j] as f64).collect();
            if v[0].is_nan() {
                return f64::NAN;
            }
            let m = v.len() / 2;
            *v.select_nth_unstable_by(m, f64::total_cmp).1
        })
        .collect();

    // Transmitter-grid channels 430 + 0.2 n MHz, +-100 kHz.
    let n0 = ((lo + CHANNEL_HZ / 2. - 430e6) / CHANNEL_HZ).ceil() as i64;
    let n1 = ((hi - CHANNEL_HZ / 2. - 430e6) / CHANNEL_HZ).floor() as i64;
    let mut ch_f = Vec::new();
    let mut ch_occ = Vec::new();
    let mut ch_cov = Vec::new();
    for n in n0..=n1 {
        let fc = 430e6 + n as f64 * CHANNEL_HZ;
        let bins: Vec<usize> = (0..nj)
            .filter(|&j| (freq[j] - fc).abs() <= CHANNEL_HZ / 2. && source[j].is_some())
            .collect();
        ch_f.push(fc);
        ch_cov.push(bins.len() as f64 * df / CHANNEL_HZ);
        ch_occ.push(if bins.is_empty() {
            f64::NAN
        } else {
            (0..nt).filter(|&t| bins.iter().any(|&j| flag(t, j))).count() as f64 / nt as f64
        });
    }

    // Contiguous interference features (occupancy >= 5 %).
    let mut feats: Vec<(f64, f64, f64, f64)> = Vec::new(); // lo, hi, peak occupancy, peak median excess
    let mut j = 0;
    while j < nj {
        if occupancy[j] >= 0.05 {
            let s = j;
            while j + 1 < nj && (occupancy[j + 1] >= 0.05 || (j + 2 < nj && occupancy[j + 2] >= 0.05)) {
                j += 1;
            }
            let pk = (s..=j).map(|k| occupancy[k]).filter(|v| !v.is_nan()).fold(0., f64::max);
            let ex = (s..=j).map(|k| median_excess[k]).filter(|v| !v.is_nan()).fold(f64::MIN, f64::max);
            feats.push((freq[s], freq[j], pk, ex));
        }
        j += 1;
    }
    feats.sort_by(|a, b| b.2.total_cmp(&a.2).then(b.3.total_cmp(&a.3)));

    let times: Vec<f64> = samples.iter().map(|s| s.utc_s).collect();
    let m_per: Vec<usize> = samples[0].bands.iter().map(|b| b.2).collect();
    println!(
        "{nt} of {ns} spectra, {} to {} UTC; centres {:?} MHz; periodograms per band {:?}",
        chrono::DateTime::from_timestamp(times[0] as i64, 0).unwrap().format("%F %T"),
        chrono::DateTime::from_timestamp(times[nt - 1] as i64, 0).unwrap().format("%F %T"),
        centres.iter().map(|c| c / 1e6).collect::<Vec<_>>(),
        m_per
    );
    let clean = ch_occ.iter().filter(|v| **v < 0.01).count();
    println!(
        "{} transmitter-grid channels ({} kHz); {clean} with occupancy < 1 %",
        ch_f.len(),
        CHANNEL_HZ / 1e3
    );
    println!("worst features (occupancy >= 5 %):");
    println!("  from [MHz]   to [MHz]   occupancy  median excess [dB]");
    for f in feats.iter().take(40) {
        println!("  {:10.3} {:10.3} {:9.1} % {:10.1}", f.0 / 1e6, f.1 / 1e6, 100. * f.2, f.3);
    }

    // HDF5 product.
    let out = hdf5::File::create(format!("{}.h5", a[3]))?;
    let txt = |s: &str| s.parse::<hdf5::types::VarLenUnicode>().unwrap();
    let ds = |name: &str, d: &[f64], unit: &str| -> Result<()> {
        out.new_dataset_builder().with_data(d).create(name)?
            .new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("units")?.write_scalar(&txt(unit))?;
        Ok(())
    };
    ds("utc_unix_s", &times, "s")?;
    ds("frequency_hz", &freq, "Hz")?;
    ds("occupancy", &occupancy, "fraction of sample times")?;
    ds("median_excess_db", &median_excess, "dB")?;
    ds("channel_center_hz", &ch_f, "Hz")?;
    ds("channel_occupancy", &ch_occ, "fraction of sample times")?;
    ds("channel_coverage", &ch_cov, "fraction of channel bins usable")?;
    ds("receiver_center_hz", &centres, "Hz")?;
    let d = out.new_dataset::<f32>().shape((nt, nj)).create("excess_db")?;
    d.write_raw(&excess)?;
    d.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("units")?.write_scalar(&txt("dB above local noise floor"))?;
    for (b, c) in centres.iter().enumerate() {
        let g = out.create_group(&format!("band_{:.0}mhz", c / 1e6))?;
        let psd: Vec<f32> = samples.iter().flat_map(|s| s.bands[b].1.iter().map(|v| *v as f32)).collect();
        g.new_dataset::<f32>().shape((nt, NFFT)).create("psd_adu2_per_hz")?.write_raw(&psd)?;
        g.new_dataset_builder().with_data(&rel_f).create("baseband_frequency_hz")?;
        g.new_attr::<f64>().shape(()).create("receiver_center_hz")?.write_scalar(c)?;
        g.new_attr::<u64>().shape(()).create("periodograms_per_spectrum")?.write_scalar(&(m_per[b] as u64))?;
    }
    let fl: Vec<[f64; 4]> = feats.iter().map(|f| [f.0, f.1, f.2, f.3]).collect();
    let d = out.new_dataset::<f64>().shape((fl.len(), 4)).create("features")?;
    d.write_raw(&fl.concat())?;
    d.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("columns")?
        .write_scalar(&txt("low frequency Hz, high frequency Hz, peak occupancy, peak median excess dB"))?;
    out.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("description")?.write_scalar(&txt(&format!(
        "Sparse interference survey: {nt} sample times, each {pairs} consecutive pulse pairs; end-of-IPP samples (delay >= {MIN_DELAY_US} us) in non-overlapping {NFFT}-point Hann windows at 16 MHz (2 kHz bins, 3 kHz noise bandwidth), periodograms averaged per receiver centre. Excess is relative to a running median over +-{} kHz; flagged when above 1 + {SIGMAS}/sqrt(M). DC +-{} kHz and outer {} kHz of each band unused; overlap bins from the band where they are nearer the centre. Channel occupancy: fraction of times any bin within +-{} kHz of 430 + 0.2 n MHz is flagged.",
        FLOOR_HALF_HZ / 1e3, DC_GUARD_HZ / 1e3, EDGE_GUARD_HZ / 1e3, CHANNEL_HZ / 2e3
    )))?;
    out.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("source")?
        .write_scalar(&txt(&format!("{}/{}-N, {} files", a[1], a[2], nf)))?;

    // Figure: a) excess map, b) occupancy per 2 kHz bin, c) per transmitter-grid channel.
    let fmhz = |f: f64| f / 1e6;
    let xr = [fmhz(lo), fmhz(hi)];
    let tday = (times[0] / 86400.).floor() * 86400.;
    let hours: Vec<f64> = times.iter().map(|t| (t - tday) / 3600.).collect();
    let step = (hours[nt - 1] - hours[0]) / (nt - 1).max(1) as f64;
    let mut ye: Vec<f64> = hours.iter().map(|h| h - 0.5 * step).collect();
    ye.push(hours[nt - 1] + 0.5 * step);
    // Display: maximum over 5 bins (10 kHz) so narrow lines stay visible.
    let dec = 5;
    let nx = nj / dec;
    let xe: Vec<f64> = (0..=nx).map(|i| fmhz(lo + (i * dec) as f64 * df - 0.5 * df)).collect();
    let mut cells = vec![f64::NAN; nx * nt];
    for t in 0..nt {
        for i in 0..nx {
            let v = (i * dec..(i + 1) * dec)
                .map(|j| excess[t * nj + j] as f64)
                .filter(|v| !v.is_nan())
                .fold(f64::NAN, f64::max);
            cells[t * nx + i] = v.clamp(-1., 15.);
        }
    }
    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.height_mm = 238.;
    let scale = f.scale(Scale::new([-1., 15.], Normalization::Linear, ColorMap::storm())?);
    let first = (ye[0] / 3.).ceil() as i64 * 3;
    let yt: Vec<f64> = (0..).map(|i| (first + 3 * i) as f64).take_while(|h| *h <= ye[nt]).collect();
    let yl: Vec<String> = yt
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
    let flabel = r"$f\;[\mathrm{MHz}]$";
    let mut ax = Axes::new(xr, [ye[0], ye[nt]], flabel, r"$\text{UTC}$");
    ax.yticks = yt;
    ax.yminor_ticks = vec![];
    ax.yticklabels = Some(yl);
    let mut pa = Panel::new(Rect::new(20., 8., 130., 80.), ax);
    pa.push(Layer::Pcolormesh(Field::new(xe, ye.clone(), cells, scale)?));
    f.panels.push(pa);
    let mut bar = Colorbar::new(
        Rect::new(154., 8., 2.5, 80.),
        scale,
        r"$\text{power above local noise floor}\;[\mathrm{dB}]$",
        vec![0., 5., 10., 15.],
    );
    bar.horizontal = false;
    f.colorbars.push(bar);
    let segs = |x: &[f64], y: &[f64]| -> Vec<Vec<[f64; 2]>> {
        let mut out: Vec<Vec<[f64; 2]>> = vec![vec![]];
        for (a, b) in x.iter().zip(y) {
            if b.is_nan() {
                if !out.last().unwrap().is_empty() {
                    out.push(vec![]);
                }
            } else {
                out.last_mut().unwrap().push([fmhz(*a), (100. * b).max(OCC_FLOOR)]);
            }
        }
        out.retain(|s| !s.is_empty());
        out
    };
    let mut axb = Axes::new(xr, [OCC_FLOOR, 100.], flabel, r"$\text{occupancy}\;[\%]$");
    axb.set_yscale(AxisScale::Log10)?;
    let mut pb = Panel::new(Rect::new(20., 104., 130., 34.), axb);
    for s in segs(&freq, &occupancy) {
        pb.push(Layer::Line(Line::series(s, 0)));
    }
    f.panels.push(pb);
    let mut axc = Axes::new(xr, [OCC_FLOOR, 100.], flabel, r"$\text{channel occupancy}\;[\%]$");
    axc.set_yscale(AxisScale::Log10)?;
    let mut pc = Panel::new(Rect::new(20., 152., 130., 34.), axc);
    // One step per channel, +-100 kHz wide.
    for s in segs(&ch_f, &ch_occ) {
        let w = CHANNEL_HZ / 2e6;
        let st: Vec<[f64; 2]> = s.iter().flat_map(|p| [[p[0] - w, p[1]], [p[0] + w, p[1]]]).collect();
        pc.push(Layer::Line(Line::series(st, 0)));
    }
    f.panels.push(pc);
    // d) Time-median PSD of each receiver band, relative to its inner-band median.
    let mut pd = Panel::new(
        Rect::new(20., 200., 130., 34.),
        Axes::new(xr, [-12., 12.], flabel, r"$\text{median PSD}\;[\mathrm{dB}]$"),
    );
    for (b, c) in centres.iter().enumerate() {
        let med: Vec<f64> = (0..NFFT)
            .map(|k| {
                let mut v: Vec<f64> = samples.iter().map(|s| s.bands[b].1[k]).collect();
                let m = v.len() / 2;
                *v.select_nth_unstable_by(m, f64::total_cmp).1
            })
            .collect();
        let mut inner: Vec<f64> = (0..NFFT).filter(|&k| usable[k] && rel_f[k].abs() < 4e6).map(|k| med[k]).collect();
        let m = inner.len() / 2;
        let refv = *inner.select_nth_unstable_by(m, f64::total_cmp).1;
        let pts: Vec<[f64; 2]> = (0..NFFT)
            .filter(|&k| rel_f[k].abs() >= DC_GUARD_HZ)
            .map(|k| [fmhz(c + rel_f[k]), (10. * (med[k] / refv).log10()).clamp(-12., 12.)])
            .collect();
        // The two bands are told apart by their frequency extent (no legend).
        pd.push(Layer::Line(Line::series(pts, b)));
    }
    f.panels.push(pd);
    f.labels.push(Label::new(r"$d)$", 6., 196.));
    f.labels.push(Label::new(r"$a)$", 6., 4.));
    f.labels.push(Label::new(r"$b)$", 6., 100.));
    f.labels.push(Label::new(r"$c)$", 6., 148.));
    f.save(format!("{}.png", a[3]))?;
    Ok(())
}
