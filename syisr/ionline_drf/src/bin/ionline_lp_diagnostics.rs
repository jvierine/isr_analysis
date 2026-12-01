//! ionline_lp_diagnostics PP_ROOT DRF_ROOT OUTPUT [SAMPLE_S]
//!
//! Production QA in the layout of `plots/src/bin/lp480_diagnostics.rs`, for the
//! alternating-code fits of the 200 kHz ion-line Digital RF channel:
//!  - per fit window, signed data residuals (model - data) / assigned sigma
//!    against altitude and lag, real and imaginary. Sigma is the working
//!    standard error of the cycle mean, from the scatter of complete code-cycle
//!    lag products in the window's decoded dwells (no shrinkage or weighting);
//!  - end-of-record background spectra: the final four 128-sample Hann windows
//!    of every receive window, per 30 min (pulses in the first SAMPLE_S s, those
//!    with tail power above five times the window median excluded), absolute
//!    and relative to the band median.
//! Frequencies are relative to 430 MHz. Residual summaries and spectra are HDF5.
include!("../glibc217.rs");
use anyhow::{ensure, Result};
use chrono::{DateTime, Utc};
use num_complex::Complex32;
use rayon::prelude::*;
use rustfft::FftPlanner;
use rustplotlib::*;
use serde_json::Value;
use std::path::Path;
use syisr_ionline_drf::convert::{CHANNEL, OUTPUT_RATE};
use syisr_ionline_drf::pulses;

const NL: usize = 62;
const NF: usize = 128;

fn load(path: &Path) -> Result<Value> {
    let f = hdf5::File::open(path)?;
    Ok(serde_json::from_slice(
        &f.dataset("json_utf8")?.read_raw::<u8>()?,
    )?)
}
fn figure(out: &Path) -> Figure {
    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.width_mm = 205.;
    f.height_mm = 240.;
    f.font_pt = 9.;
    f.latex.cache = out.join("latex-cache");
    f
}
fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap_or(f64::NAN))
        .collect()
}

struct Residuals {
    start: f64,
    az: f64,
    el: f64,
    edges: Vec<f64>,
    fields: [Vec<f64>; 2],
    sums: Vec<[f64; 2]>,
    squares: Vec<[f64; 2]>,
    count: Vec<usize>,
}

fn residuals(pp: &Path, fit: &Path) -> Result<Option<Residuals>> {
    let p = load(fit)?;
    let job = &p["job"];
    let dwells: Vec<Value> = job["dwells"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| {
            load(
                &pp.join("decoded")
                    .join(format!("{:06}.h5", d.as_u64().unwrap())),
            )
        })
        .collect::<Result<_>>()?;
    let ng = dwells[0]["heights"].as_array().unwrap().len();
    // Working SEM of each complex lag product from cycle scatter.
    let mut sum = vec![[0f64; 2]; ng * NL];
    let mut sq = vec![[0f64; 2]; ng * NL];
    let mut n = vec![0usize; ng * NL];
    for d in &dwells {
        let cycles = d["cycles"].as_u64().unwrap() as usize;
        let values = d["values"].as_array().unwrap();
        let valid = d["valid"].as_array().unwrap();
        for c in 0..cycles {
            for k in 0..ng * NL {
                let i = c * ng * NL + k;
                if valid[i].as_bool().unwrap_or(false) {
                    for part in 0..2 {
                        let v = values[i][part].as_f64().unwrap();
                        sum[k][part] += v;
                        sq[k][part] += v * v;
                    }
                    n[k] += 1;
                }
            }
        }
    }
    let gates = p["gates"].as_array().unwrap();
    ensure!(gates.len() == ng, "fit and decoded gate grids differ");
    let mut fields = [vec![f64::NAN; ng * NL], vec![f64::NAN; ng * NL]];
    let mut sums = vec![[0.; 2]; NL];
    let mut squares = sums.clone();
    let mut count = vec![0usize; NL];
    for (g, gate) in gates.iter().enumerate() {
        let pred = gate["prediction"].as_array().unwrap();
        let obs = gate["observed"].as_array().unwrap();
        if pred.len() != NL || gate["node"].is_null() {
            continue;
        }
        for l in 0..NL {
            let k = g * NL + l;
            if n[k] < 4 {
                continue; // unmeasured or not formed (weak-code half-baud lags)
            }
            count[l] += 1;
            for part in 0..2 {
                let mean = sum[k][part] / n[k] as f64;
                let var = (sq[k][part] / n[k] as f64 - mean * mean).max(0.) * n[k] as f64
                    / (n[k] - 1) as f64;
                let sigma = (var / n[k] as f64).sqrt();
                let y = obs[l][part].as_f64().unwrap();
                let m = pred[l][part].as_f64().unwrap();
                if !(sigma > 0. && y.is_finite() && m.is_finite()) {
                    continue;
                }
                let r = (m - y) / sigma;
                fields[part][k] = r;
                sums[l][part] += r;
                squares[l][part] += r * r;
            }
        }
    }
    Ok(Some(Residuals {
        start: job["start"].as_f64().unwrap(),
        az: job["az"].as_f64().unwrap(),
        el: job["el"].as_f64().unwrap(),
        edges: f64s(&p["altitude_edges_km"]),
        fields,
        sums,
        squares,
        count,
    }))
}

fn residual_figure(r: &Residuals, period_us: f64, out: &Path) -> Result<()> {
    let x: Vec<f64> = (0..=NL).map(|i| (i as f64 + 0.5) * period_us).collect();
    let date = DateTime::<Utc>::from_timestamp(r.start as i64, 0).unwrap();
    let mut f = figure(out);
    f.height_mm = 175.;
    let scale = f.scale(Scale::new(
        [-5., 5.],
        Normalization::Linear,
        ColorMap::diverging(),
    )?);
    f.labels.push(Label::new(
        format!(
            "SYISR; {}; azimuth {:.2}$^\\circ$, elevation {:.2}$^\\circ$",
            date.format("%d %b %Y %H:%M UTC"),
            r.az,
            r.el
        ),
        102.,
        5.,
    ));
    for c in 0..2 {
        let mut ax = Axes::new(
            [x[0], *x.last().unwrap()],
            [r.edges[0], *r.edges.last().unwrap()],
            if c == 1 { "Lag ($\\mu$s)" } else { "" },
            "Altitude (km)",
        );
        ax.show_x_axis = c == 1;
        let rect = Rect::new(23., 22. + c as f64 * 68., 145., 49.);
        let mut p = Panel::new(rect, ax);
        // Field rows follow gates (altitude), columns follow lags.
        p.pcolormesh(x.clone(), r.edges.clone(), r.fields[c].clone(), scale)?;
        f.panels.push(p);
        f.colorbars.push(Colorbar::new(
            Rect::new(174., rect.y, 3., rect.height),
            scale,
            "(Model--data) / assigned $\\sigma$",
            vec![-5., 0., 5.],
        ));
        f.labels.push(Label::new(
            if c == 0 {
                "Real ACF residual"
            } else {
                "Imaginary ACF residual"
            },
            95.,
            rect.y - 4.,
        ));
    }
    f.labels.push(Label::new(
        "Signed data residuals; assigned $\\sigma$: cycle-scatter standard error; blank cells are unmeasured",
        102.,
        160.,
    ));
    let stem = format!(
        "residual-{}-az{}-el{}",
        r.start as i64,
        (r.az * 100.).round() as i64,
        (r.el * 100.).round() as i64
    );
    f.save(out.join(format!("{stem}.png")))?;
    Ok(())
}

/// Final four 128-sample windows' mean Hann periodograms per 30 min window.
fn background(drf: &Path, t0: f64, t1: f64, sample_s: f64) -> Result<Vec<(i64, Vec<Vec<f64>>)>> {
    let rate = OUTPUT_RATE as f64;
    let ch = drf.join(CHANNEL);
    let window: Vec<f32> = (0..NF)
        .map(|i| {
            (std::f64::consts::PI * (i as f64 + 0.5) / NF as f64)
                .sin()
                .powi(2) as f32
        })
        .collect();
    let starts: Vec<i64> = {
        let mut v = vec![];
        let mut s = (t0 / 1800.).floor() as i64 * 1800;
        while (s as f64) < t1 {
            v.push(s);
            s += 1800;
        }
        v
    };
    let rows: Vec<Option<(i64, Vec<Vec<f64>>)>> = starts
        .par_iter()
        .map(|&s| -> Result<Option<(i64, Vec<Vec<f64>>)>> {
            let start = (s.max(t0 as i64) as f64 * rate) as u64;
            let Ok(recs) = pulses::read(&ch, start, start + (sample_s * rate) as u64) else {
                return Ok(None);
            };
            let mut reader = rdigital_rf::Reader::open([&ch])?;
            let fft = FftPlanner::<f32>::new().plan_fft_forward(NF);
            let mut per: Vec<(f64, Vec<Vec<f64>>)> = vec![];
            for r in &recs {
                if r.outputs < 4 * NF as u64 {
                    continue;
                }
                let lo = r.first_output + r.outputs - 4 * NF as u64;
                let x = reader
                    .read_as::<Complex32>(CHANNEL, lo..lo + 4 * NF as u64, 0)?
                    .into_contiguous()?;
                let power: f64 = x.iter().map(|v| v.norm_sqr() as f64).sum();
                let spectra = (0..4)
                    .map(|w| {
                        let mut buf: Vec<Complex32> = x[w * NF..(w + 1) * NF]
                            .iter()
                            .zip(&window)
                            .map(|(v, h)| v * *h)
                            .collect();
                        fft.process(&mut buf);
                        (0..NF)
                            .map(|k| buf[(k + NF / 2) % NF].norm_sqr() as f64)
                            .collect()
                    })
                    .collect();
                per.push((power, spectra));
            }
            if per.is_empty() {
                return Ok(None);
            }
            let mut powers: Vec<f64> = per.iter().map(|p| p.0).collect();
            powers.sort_by(f64::total_cmp);
            let limit = 5. * powers[powers.len() / 2];
            let kept: Vec<&(f64, Vec<Vec<f64>>)> = per.iter().filter(|p| p.0 <= limit).collect();
            let avg = (0..4)
                .map(|w| {
                    (0..NF)
                        .map(|k| kept.iter().map(|p| p.1[w][k]).sum::<f64>() / kept.len() as f64)
                        .collect()
                })
                .collect();
            Ok(Some((s, avg)))
        })
        .collect::<Result<_>>()?;
    Ok(rows.into_iter().flatten().collect())
}

fn background_figure(data: &[(i64, Vec<Vec<f64>>)], az: f64, el: f64, out: &Path) -> Result<()> {
    let start = data[0].0.div_euclid(86400) * 86400;
    let nt = ((data.last().unwrap().0 - start) / 1800 + 1) as usize;
    let first = (data[0].0 - start) as f64 / 3600.;
    let x = (0..=nt).map(|i| i as f64 / 2.).collect::<Vec<_>>();
    let half = OUTPUT_RATE as f64 / 2e3;
    let y = (0..=NF)
        .map(|i| (i as f64 - (NF / 2) as f64 - 0.5) * 2. * half / NF as f64)
        .collect::<Vec<_>>();
    let mut f = figure(out);
    let mut powers = data
        .iter()
        .flat_map(|(_, a)| a.iter().flatten())
        .filter(|v| **v > 0. && v.is_finite())
        .map(|v| 10. * v.log10())
        .collect::<Vec<_>>();
    ensure!(!powers.is_empty(), "no positive noise PSD");
    powers.sort_by(f64::total_cmp);
    let lo = powers[0].floor();
    let hi = powers.last().unwrap().ceil().max(lo + 1.);
    let absolute = f.scale(Scale::new(
        [lo, hi],
        Normalization::Linear,
        ColorMap::storm(),
    )?);
    let relative = f.scale(Scale::new(
        [-3., 6.],
        Normalization::Linear,
        ColorMap::storm(),
    )?);
    let first_date = DateTime::<Utc>::from_timestamp(data[0].0, 0).unwrap();
    let last_date = DateTime::<Utc>::from_timestamp(data.last().unwrap().0, 0).unwrap();
    let dates = if first_date.date_naive() == last_date.date_naive() {
        first_date.format("%d %b %Y").to_string()
    } else {
        format!(
            "{}--{}",
            first_date.format("%d %b %Y"),
            last_date.format("%d %b %Y")
        )
    };
    f.labels.push(Label::new(
        format!("SYISR background; {dates}; azimuth {az:.2}$^\\circ$, elevation {el:.2}$^\\circ$"),
        102.,
        5.,
    ));
    f.labels
        .push(Label::new("Absolute spectral power", 52.5, 13.));
    f.labels
        .push(Label::new("Power relative to band median", 151.5, 13.));
    for win in 0..4 {
        for col in 0..2 {
            let mut values = vec![f64::NAN; NF * nt];
            for (t, a) in data {
                let j = ((*t - start) / 1800) as usize;
                let mut sorted = a[win].clone();
                sorted.sort_by(f64::total_cmp);
                let median = (sorted[NF / 2 - 1] + sorted[NF / 2]) / 2.;
                for k in 0..NF {
                    let v = a[win][k];
                    if v > 0. && v.is_finite() && (col == 0 || median > 0.) {
                        values[k * nt + j] = 10. * (v / if col == 0 { 1. } else { median }).log10();
                    }
                }
            }
            let mut ax = Axes::new(
                [first.floor(), nt as f64 / 2.],
                [-half, half],
                if win == 3 { "UTC hour" } else { "" },
                if col == 0 { "Frequency (kHz)" } else { "" },
            );
            ax.show_x_axis = win == 3;
            let rect = Rect::new(18. + col as f64 * 99., 25. + win as f64 * 48., 69., 32.);
            let mut p = Panel::new(rect, ax);
            let scale = if col == 0 { absolute } else { relative };
            p.pcolormesh(x.clone(), y.clone(), values, scale)?;
            f.panels.push(p);
            f.colorbars.push(Colorbar::new(
                Rect::new(rect.x + 72., rect.y, 2., rect.height),
                scale,
                if col == 0 {
                    "dB ADU$^2$ / FFT bin"
                } else {
                    "dB / band median"
                },
                if col == 0 {
                    vec![lo, (lo + hi) / 2., hi]
                } else {
                    vec![-3., 0., 3., 6.]
                },
            ));
            f.labels.push(Label::new(
                format!("Receive window {}", win + 1),
                rect.x + 34.,
                rect.y - 4.,
            ));
        }
    }
    f.labels.push(Label::new(
        "Final four 128-sample Hann windows; retained pulses; no background subtraction or spectral notch",
        102.,
        228.,
    ));
    let stem = format!(
        "background-az{}-el{}",
        (az * 100.).round() as i64,
        (el * 100.).round() as i64
    );
    f.save(out.join(format!("{stem}.png")))?;
    let h = hdf5::File::create(out.join(format!("{stem}.h5")))?;
    let times: Vec<f64> = data.iter().map(|d| d.0 as f64).collect();
    h.new_dataset_builder()
        .with_data(&times)
        .create("window_start_utc_s")?;
    let flat: Vec<f64> = data
        .iter()
        .flat_map(|d| d.1.iter().flatten())
        .copied()
        .collect();
    h.new_dataset::<f64>()
        .shape((data.len(), 4, NF))
        .create("mean_hann_periodogram_adu2_per_bin")?
        .write_raw(&flat)?;
    let fk: Vec<f64> = (0..NF)
        .map(|i| (i as f64 - (NF / 2) as f64) * 2. * half / NF as f64)
        .collect();
    h.new_dataset_builder()
        .with_data(&fk)
        .create("frequency_khz")?;
    h.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("note")?.write_scalar(
        &"Final four 128-sample Hann windows of each 200 kHz receive window, mean over pulses (tail power <= 5x median); frequency relative to 430 MHz; not a guarantee of plasma-free noise."
            .parse::<hdf5::types::VarLenUnicode>()?,
    )?;
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(
        (4..=5).contains(&a.len()),
        "PP_ROOT DRF_ROOT OUTPUT [SAMPLE_S]"
    );
    let pp = Path::new(&a[1]);
    let drf = Path::new(&a[2]);
    let out = Path::new(&a[3]);
    let sample_s: f64 = a.get(4).map(|v| v.parse()).transpose()?.unwrap_or(60.);
    std::fs::create_dir_all(out)?;
    let mut fits: Vec<_> = std::fs::read_dir(pp.join("fits"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "h5"))
        .collect();
    fits.sort();
    let period_us = 5.;
    let results: Vec<Residuals> = fits
        .par_iter()
        .map(|f| residuals(pp, f))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    ensure!(!results.is_empty(), "no full fitted profiles");
    results
        .par_iter()
        .try_for_each(|r| residual_figure(r, period_us, out))?;
    let h = hdf5::File::create(out.join("residual-summary.h5"))?;
    let lag: Vec<f64> = (1..=NL).map(|l| l as f64 * period_us).collect();
    h.new_dataset_builder().with_data(&lag).create("lag_us")?;
    let times: Vec<f64> = results.iter().map(|r| r.start).collect();
    h.new_dataset_builder()
        .with_data(&times)
        .create("window_start_utc_s")?;
    for (name, idx) in [("real", 0), ("imag", 1)] {
        let s: Vec<f64> = results
            .iter()
            .flat_map(|r| r.sums.iter().map(move |v| v[idx]))
            .collect();
        let q: Vec<f64> = results
            .iter()
            .flat_map(|r| r.squares.iter().map(move |v| v[idx]))
            .collect();
        h.new_dataset::<f64>()
            .shape((results.len(), NL))
            .create(format!("sum_normalized_residual_{name}").as_str())?
            .write_raw(&s)?;
        h.new_dataset::<f64>()
            .shape((results.len(), NL))
            .create(format!("sum_squared_normalized_residual_{name}").as_str())?
            .write_raw(&q)?;
    }
    let counts: Vec<f64> = results
        .iter()
        .flat_map(|r| r.count.iter().map(|c| *c as f64))
        .collect();
    h.new_dataset::<f64>()
        .shape((results.len(), NL))
        .create("count")?
        .write_raw(&counts)?;
    h.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("normalization")?.write_scalar(
        &"(model-data)/assigned sigma; sigma = cycle-scatter standard error of the window mean; not independent normal deviates or calibrated parameter uncertainty"
            .parse::<hdf5::types::VarLenUnicode>()?,
    )?;
    let t0 = results
        .iter()
        .map(|r| r.start)
        .fold(f64::INFINITY, f64::min);
    let t1 = results.iter().map(|r| r.start).fold(0., f64::max) + 300.;
    let data = background(drf, t0, t1, sample_s)?;
    ensure!(!data.is_empty(), "no background spectra");
    background_figure(&data, results[0].az, results[0].el, out)?;
    println!(
        "{} residual figures, {} background windows",
        results.len(),
        data.len()
    );
    Ok(())
}
