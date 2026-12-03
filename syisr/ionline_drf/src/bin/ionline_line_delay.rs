//! ionline_line_delay OUT_PREFIX LABEL:RAW_DIR:PREFIX:LINE_MHZ:TX_MHZ [...]
//!
//! Spectra near a chosen RF frequency as a function of delay after the
//! transmitted pulse, for one or more 16 MHz wideband SYISR raw recordings.
//! Each case reads 64 consecutive pulses from each of 48 files spread over the
//! recording, keeps pulses whose receiver centre lies within 7 MHz of the line,
//! cuts the whole inter-pulse period into consecutive 8000-sample Hann windows
//! (0.5 ms, 2 kHz bins) and averages periodograms per window. Only bins within
//! +-40 kHz of the line are kept.
//!
//! Line power is the strongest bin within +-4 kHz over the mean of the bins 6-12 kHz either side,
//! so the broad ionospheric ion-line echo (which fills several kHz around the
//! transmitter frequency at short delays) is not counted as line.
//!
//! Figure: a) spectrum at delays >= 7 ms for every case; b) line power versus
//! delay; c...) delay-offset images of each case, dB over the case's late noise.
include!("../glibc217.rs");
use anyhow::{ensure, Context, Result};
use num_complex::Complex64 as C;
use rayon::prelude::*;
use rustfft::FftPlanner;
use rustplotlib::*;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use syisr_ionline_drf::raw::{self, HEADER_BYTES};

const NFFT: usize = 8000;
const HALF_BINS: usize = 20; // +-40 kHz
const FILES: usize = 48;
const FRAMES: u64 = 64;
const LATE_US: f64 = 7000.;

struct Case {
    label: String,
    line_hz: f64,
    tx_hz: f64,
    delay_us: Vec<f64>,
    offset_hz: Vec<f64>,
    psd: Vec<Vec<f64>>, // [window][bin]
    pulses: usize,
}

fn run_case(spec: &str) -> Result<Case> {
    let p: Vec<&str> = spec.split(':').collect();
    ensure!(p.len() == 5, "case LABEL:RAW_DIR:PREFIX:LINE_MHZ:TX_MHZ");
    let line_hz: f64 = p[3].parse::<f64>()? * 1e6;
    let tx_hz: f64 = p[4].parse::<f64>()? * 1e6;
    let files = raw::recording_files(Path::new(p[1]), p[2])?;
    ensure!(!files.is_empty(), "no files for {spec}");
    let fft = FftPlanner::<f64>::new().plan_fft_forward(NFFT);
    let hann: Vec<f64> = (0..NFFT)
        .map(|k| 0.5 - 0.5 * (std::f64::consts::TAU * k as f64 / NFFT as f64).cos())
        .collect();
    let wsum: f64 = hann.iter().map(|w| w * w).sum();
    let parts: Vec<Result<(Vec<Vec<f64>>, usize, f64, usize)>> = (0..FILES)
        .into_par_iter()
        .map(|i| -> Result<(Vec<Vec<f64>>, usize, f64, usize)> {
            let path = &files[((i as f64 + 0.5) / FILES as f64 * files.len() as f64) as usize];
            let lay = raw::layout(path).with_context(|| format!("{}", path.display()))?;
            let n = lay.payload_samples();
            let nwin = n / NFFT;
            let fs = lay.first.sample_rate_hz as f64;
            let mut acc = vec![vec![0.; 2 * HALF_BINS + 1]; nwin];
            let mut used = 0;
            let mut f = File::open(path)?;
            let mut payload = vec![0u8; 8 * n];
            let j0 = lay.frames / 2;
            for j in j0..(j0 + FRAMES).min(lay.frames) {
                let (h, _) = raw::read_header_at(&mut f, j * lay.stride)?;
                let off = line_hz - h.rx_center_frequency_hz;
                if off.abs() > 7e6 {
                    continue;
                }
                let k0 = (off / (fs / NFFT as f64)).round() as i64;
                f.seek(SeekFrom::Start(j * lay.stride + HEADER_BYTES as u64))?;
                f.read_exact(&mut payload)?;
                for w in 0..nwin {
                    let s = w * NFFT;
                    let mut z: Vec<C> = (0..NFFT)
                        .map(|k| {
                            let c = &payload[8 * (s + k)..8 * (s + k + 1)];
                            let q = i32::from_le_bytes(c[0..4].try_into().unwrap()) as f64;
                            let i = i32::from_le_bytes(c[4..8].try_into().unwrap()) as f64;
                            C::new(i, q) * hann[k]
                        })
                        .collect();
                    fft.process(&mut z);
                    for (b, a) in acc[w].iter_mut().enumerate() {
                        let k = (k0 + b as i64 - HALF_BINS as i64).rem_euclid(NFFT as i64) as usize;
                        *a += z[k].norm_sqr() / (fs * wsum);
                    }
                }
                used += 1;
            }
            Ok((acc, used, lay.first.gate_front_us as f64, nwin))
        })
        .collect();
    let mut sum: Option<Vec<Vec<f64>>> = None;
    let mut pulses = 0;
    let mut gate = 0.;
    for r in parts {
        match r {
            Ok((acc, used, g, _)) if used > 0 => {
                gate = g;
                pulses += used;
                match &mut sum {
                    None => sum = Some(acc),
                    Some(s) => {
                        for (a, b) in s.iter_mut().zip(&acc) {
                            for (x, y) in a.iter_mut().zip(b) {
                                *x += y;
                            }
                        }
                    }
                }
            }
            Ok(_) => {}
            Err(e) => eprintln!("{}: file skipped: {e}", p[0]),
        }
    }
    let mut psd = sum.context("no usable pulses")?;
    psd.iter_mut().flatten().for_each(|v| *v /= pulses as f64);
    let delay_us = (0..psd.len())
        .map(|w| gate + (w * NFFT + NFFT / 2) as f64 / 16.)
        .collect();
    let offset_hz = (0..=2 * HALF_BINS)
        .map(|b| (b as f64 - HALF_BINS as f64) * 2e3)
        .collect();
    Ok(Case { label: p[0].into(), line_hz, tx_hz, delay_us, offset_hz, psd, pulses })
}

/// Strongest bin within +-4 kHz over the mean of bins 6-12 kHz either side, in dB.
fn line_db(s: &[f64]) -> f64 {
    let c = HALF_BINS;
    let peak = s[c - 2..=c + 2].iter().cloned().fold(0., f64::max);
    let side: Vec<f64> = (3..=6).flat_map(|d| [s[c - d], s[c + d]]).collect();
    10. * (peak / (side.iter().sum::<f64>() / side.len() as f64)).log10()
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(
        a.len() >= 3,
        "OUT_PREFIX LABEL:RAW_DIR:PREFIX:LINE_MHZ:TX_MHZ [...]  |  OUT_PREFIX --from PRODUCT.h5"
    );
    if a[2] == "--from" {
        let cases = read_cases(Path::new(&a[3]))?;
        return figure(&cases, &a[1]);
    }
    let cases: Vec<Case> = a[2..].iter().map(|s| run_case(s)).collect::<Result<_>>()?;
    let out = hdf5::File::create(format!("{}.h5", a[1]))?;
    out.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("description")?.write_scalar(
        &"Average 8000-point Hann periodograms (16 MHz, 2 kHz bins) within +-40 kHz of a chosen RF frequency, per consecutive 0.5 ms window of the inter-pulse period; units adu^2/Hz. line_db: strongest bin within +-4 kHz over the mean of bins 6-12 kHz either side.".parse::<hdf5::types::VarLenUnicode>()?,
    )?;
    for (i, c) in cases.iter().enumerate() {
        let g = out.create_group(&c.label)?;
        g.new_attr::<u64>().shape(()).create("index")?.write_scalar(&(i as u64))?;
        g.new_dataset_builder().with_data(&c.delay_us).create("delay_us")?;
        g.new_dataset_builder().with_data(&c.offset_hz).create("offset_hz")?;
        let flat: Vec<f64> = c.psd.concat();
        g.new_dataset::<f64>().shape((c.psd.len(), 2 * HALF_BINS + 1)).create("psd_adu2_per_hz")?.write_raw(&flat)?;
        let ld: Vec<f64> = c.psd.iter().map(|s| line_db(s)).collect();
        g.new_dataset_builder().with_data(&ld).create("line_db")?;
        g.new_attr::<f64>().shape(()).create("line_hz")?.write_scalar(&c.line_hz)?;
        g.new_attr::<f64>().shape(()).create("tx_hz")?.write_scalar(&c.tx_hz)?;
        g.new_attr::<u64>().shape(()).create("pulses")?.write_scalar(&(c.pulses as u64))?;
        let late: Vec<f64> = c.delay_us.iter().zip(&ld).filter(|(d, _)| **d >= LATE_US).map(|(_, v)| *v).collect();
        let early: Vec<f64> = c.delay_us.iter().zip(&ld).filter(|(d, _)| **d < 2000.).map(|(_, v)| *v).collect();
        println!(
            "{}: line {:.3} MHz (tx {:.3}), {} pulses; line over sidebands: delays < 2 ms {:.2} dB, >= 7 ms {:.2} dB",
            c.label, c.line_hz / 1e6, c.tx_hz / 1e6, c.pulses,
            early.iter().sum::<f64>() / early.len() as f64,
            late.iter().sum::<f64>() / late.len() as f64
        );
    }

    figure(&cases, &a[1])
}

fn read_cases(path: &Path) -> Result<Vec<Case>> {
    let h = hdf5::File::open(path)?;
    let mut v: Vec<(u64, Case)> = Vec::new();
    for g in h.groups()? {
        let nb = 2 * HALF_BINS + 1;
        let flat: Vec<f64> = g.dataset("psd_adu2_per_hz")?.read_raw()?;
        v.push((
            g.attr("index").and_then(|a| a.read_scalar()).unwrap_or(0),
            Case {
                label: g.name().trim_start_matches('/').to_string(),
                line_hz: g.attr("line_hz")?.read_scalar()?,
                tx_hz: g.attr("tx_hz")?.read_scalar()?,
                delay_us: g.dataset("delay_us")?.read_raw()?,
                offset_hz: g.dataset("offset_hz")?.read_raw()?,
                psd: flat.chunks(nb).map(|c| c.to_vec()).collect(),
                pulses: g.attr("pulses")?.read_scalar::<u64>()? as usize,
            },
        ));
    }
    v.sort_by_key(|x| x.0);
    Ok(v.into_iter().map(|x| x.1).collect())
}

fn figure(cases: &[Case], prefix: &str) -> Result<()> {
    let nc = cases.len();
    let mut f = Figure::new(IntendedUse::ArticleWide);
    let img_h = 34.;
    f.height_mm = 122. + nc as f64 * (img_h + 18.);
    let xr = [-40., 40.];
    let olabel = r"$f-f_\mathrm{line}\;[\mathrm{kHz}]$";
    // a) late-delay spectra, dB over each case's sidebands.
    let mut pa = Panel::new(
        Rect::new(20., 8., 130., 36.),
        Axes::new(xr, [-2., 10.], olabel, r"$\text{PSD, delay}\geq 7\,\text{ms}\;[\mathrm{dB}]$"),
    );
    for c in cases {
        let late: Vec<&Vec<f64>> = c.psd.iter().zip(&c.delay_us).filter(|(_, d)| **d >= LATE_US).map(|(s, _)| s).collect();
        let m: Vec<f64> = (0..=2 * HALF_BINS).map(|b| late.iter().map(|s| s[b]).sum::<f64>() / late.len() as f64).collect();
        let side: f64 = (3..=6).flat_map(|d| [m[HALF_BINS - d], m[HALF_BINS + d]]).sum::<f64>() / 8.;
        let pts: Vec<[f64; 2]> = c.offset_hz.iter().zip(&m).map(|(o, v)| [o / 1e3, 10. * (v / side).log10()]).collect();
        pa.plot(pts, format!(r"$\text{{{}}}$", c.label));
    }
    f.panels.push(pa);
    // b) line over sidebands versus delay.
    let dmax = cases.iter().map(|c| *c.delay_us.last().unwrap()).fold(0., f64::max) / 1e3 + 0.3;
    let mut pb = Panel::new(
        Rect::new(20., 58., 130., 36.),
        Axes::new([0., dmax], [-2., 10.], r"$\text{delay after pulse start}\;[\mathrm{ms}]$", r"$\text{line over sidebands}\;[\mathrm{dB}]$"),
    );
    for (i, c) in cases.iter().enumerate() {
        let pts: Vec<[f64; 2]> = c.delay_us.iter().zip(&c.psd).map(|(d, s)| [d / 1e3, line_db(s)]).collect();
        // Same colours as a); one legend there is enough.
        pb.push(Layer::Line(Line::series(pts, i)));
    }
    f.panels.push(pb);
    f.labels.push(Label::new(r"$a)$", 6., 4.));
    f.labels.push(Label::new(r"$b)$", 6., 54.));
    // c...) delay-offset images.
    let scale = f.scale(Scale::new([-1., 9.], Normalization::Linear, ColorMap::storm())?);
    let letters = ["c", "d", "e", "f", "g", "h"];
    for (i, c) in cases.iter().enumerate() {
        let y0 = 124. + i as f64 * (img_h + 18.);
        let nw = c.psd.len();
        let late: Vec<&Vec<f64>> = c.psd.iter().zip(&c.delay_us).filter(|(_, d)| **d >= LATE_US).map(|(s, _)| s).collect();
        let noise = {
            let mut v: Vec<f64> = late.iter().flat_map(|s| s.iter().copied()).collect();
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let nb = 2 * HALF_BINS + 1;
        let xe: Vec<f64> = (0..=nb).map(|b| (b as f64 - HALF_BINS as f64 - 0.5) * 2.).collect();
        let ye: Vec<f64> = (0..=nw).map(|w| (c.delay_us[0] - 250. + w as f64 * 500.) / 1e3).collect();
        let cells: Vec<f64> = (0..nw)
            .flat_map(|w| c.psd[w].iter().map(move |v| (10. * (v / noise).log10()).clamp(-1., 9.)))
            .collect();
        let mut ax = Axes::new(xr, [ye[0], ye[nw]], olabel, r"$\text{delay}\;[\mathrm{ms}]$");
        ax.yminor_ticks = vec![];
        let mut pc = Panel::new(Rect::new(20., y0, 130., img_h), ax);
        pc.push(Layer::Pcolormesh(Field::new(xe, ye, cells, scale)?));
        f.panels.push(pc);
        f.labels.push(Label::new(format!(r"${})$", letters[i % 6]), 6., y0 - 4.));
        f.labels.push(Label::new(format!(r"$\text{{{}}}$", c.label), 85., y0 - 4.));
    }
    let mut bar = Colorbar::new(
        Rect::new(154., 124., 2.5, img_h),
        scale,
        r"$\text{PSD over late noise}\;[\mathrm{dB}]$",
        vec![0., 3., 6., 9.],
    );
    bar.horizontal = false;
    f.colorbars.push(bar);
    f.save(format!("{prefix}.png"))?;
    Ok(())
}
