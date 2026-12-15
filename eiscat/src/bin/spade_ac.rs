//! Conventional alternating-code lag decoder for the raw UHF beam park.
#[path = "../mat4.rs"]
mod mat4;

use anyhow::{ensure, Context, Result};
use bzip2::read::BzDecoder;
use hdf5::File;
use num_complex::Complex32 as C;
use rayon::prelude::*;
use std::{
    f32::consts::PI,
    fs,
    io::Read,
    path::{Path, PathBuf},
};

const IPP: usize = 20_000;
const REPEATS: usize = 5;
const CODES: usize = 128;
const BAUDS: usize = 64;
const BAUD: usize = 6; // 30 µs, expressed in 5 µs samples.
const STEP: usize = 5;
const FIRST: usize = 107; // ceil(80 km / 0.74948 km).
const LAST: usize = 2670;
const RX_BEG: usize = 464; // Guard the TX pickup and receiver recovery.
const RX_END: usize = 3200;
const LAGS: [usize; 12] = [2, 4, 6, 8, 10, 12, 16, 20, 24, 30, 36, 48];

fn files(root: &Path, paths: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(root)? {
        let p = entry?.path();
        if p.is_dir() {
            files(&p, paths)?;
        } else if p.to_string_lossy().ends_with(".mat.bz2") {
            paths.push(p);
        }
    }
    Ok(())
}

fn impulse_response() -> Vec<f32> {
    let mut taps: Vec<_> = (-40..=40)
        .map(|n| {
            let x = n as f32;
            let sinc = if n == 0 {
                0.1
            } else {
                (0.1 * PI * x).sin() / (PI * x)
            };
            sinc * (0.54 + 0.46 * (PI * x / 40.).cos())
        })
        .collect();
    let dc: f32 = taps.iter().sum();
    for v in &mut taps {
        *v /= dc;
    }
    taps
}

fn walsh_layout(
    code: &[[bool; BAUDS]; CODES],
) -> Result<([usize; CODES], [usize; BAUDS], [bool; BAUDS])> {
    let mut index = [0; CODES];
    let mut dimensions = 0;
    for c in 1..BAUDS {
        let [mask, opposite] = (0..(1 << dimensions))
            .find_map(|mask: usize| {
                let opposite = code[0][c] ^ ((index[0] & mask).count_ones() & 1 != 0);
                index
                    .iter()
                    .zip(code)
                    .all(|(&r, chips)| chips[c] == (opposite ^ ((r & mask).count_ones() & 1 != 0)))
                    .then_some([mask, usize::from(opposite)])
            })
            .unwrap_or([1 << dimensions, 0]);
        if mask == (1 << dimensions) {
            ensure!(
                dimensions < 7,
                "Waveform does not have a seven-bit Walsh representation"
            );
            for (row, chips) in index.iter_mut().zip(code) {
                *row |= usize::from(chips[c]) << dimensions;
            }
            dimensions += 1;
        }
        let _ = opposite;
    }
    ensure!(dimensions == 7, "Incomplete alternating-code set");
    let mut seen = [false; CODES];
    for &r in &index {
        ensure!(!seen[r], "Duplicate alternating code");
        seen[r] = true;
    }
    let mut masks = [0; BAUDS];
    let mut signs = [false; BAUDS];
    for c in 0..BAUDS {
        let (mask, sign) = (0..CODES)
            .find_map(|mask: usize| {
                let sign = code[0][c] ^ ((index[0] & mask).count_ones() & 1 != 0);
                index
                    .iter()
                    .zip(code)
                    .all(|(&r, chips)| chips[c] == (sign ^ ((r & mask).count_ones() & 1 != 0)))
                    .then_some((mask, sign))
            })
            .context("Non-Walsh transmit baud")?;
        masks[c] = mask;
        signs[c] = sign;
    }
    Ok((index, masks, signs))
}

#[derive(Clone)]
struct Gate {
    lo: usize,
    hi: usize,
}
fn gates() -> Vec<Gate> {
    let mut result = vec![];
    let mut i = FIRST;
    while i < LAST {
        let width = match i {
            0..=239 => 6,
            240..=666 => 20,
            667..=1333 => 40,
            _ => 100,
        };
        result.push(Gate {
            lo: i,
            hi: (i + width).min(LAST),
        });
        i += width;
    }
    result
}

struct Decode {
    time: f64,
    power: f64,
    background: f64,
    lag: Vec<C>,
    hybrid: Vec<C>,
}
fn coherent_lag(voltage: &[C], codes: &[[bool; BAUDS]; CODES], range: usize) -> C {
    const WINDOW: usize = 6;
    let n = RX_END - RX_BEG;
    let mut sum = C::default();
    let mut count = 0;
    for (pulse, row) in voltage.chunks_exact(n).enumerate() {
        let code = &codes[pulse % CODES];
        let mut ring = [C::default(); WINDOW];
        let mut index = 0;
        let mut window = C::default();
        for tx in (18..18 + BAUDS * BAUD).step_by(2) {
            let t = range + tx;
            if t < RX_BEG || t >= RX_END {
                continue;
            }
            let slot = index % WINDOW;
            let previous = window;
            let x = row[t - RX_BEG];
            let corrected = if code[(tx - 18) / BAUD] { -x } else { x };
            window += corrected - ring[slot];
            ring[slot] = corrected;
            if index >= WINDOW {
                sum += window * previous.conj();
                count += 1;
            }
            index += 1;
        }
    }
    if count > 0 {
        sum / (count * WINDOW) as f32
    } else {
        C::new(f32::NAN, f32::NAN)
    }
}

fn decode(path: &Path, taps: &[f32], gates: &[Gate], hybrid: bool) -> Result<Decode> {
    let mut bytes = vec![];
    BzDecoder::new(fs::File::open(path)?).read_to_end(&mut bytes)?;
    let dump = mat4::parse(&bytes)?;
    drop(bytes);
    let p = &dump.get("d_parbl").context("parameter block")?.real;
    let mut result = Decode {
        time: p[10],
        power: p[7],
        background: f64::NAN,
        lag: vec![C::new(f32::NAN, f32::NAN); gates.len() * LAGS.len()],
        hybrid: if hybrid {
            vec![C::new(f32::NAN, f32::NAN); gates.len()]
        } else {
            vec![]
        },
    };
    if p[7] <= 0. {
        return Ok(result);
    }
    let raw = dump.get("d_raw").context("raw voltage")?;
    ensure!(raw.real.len() == CODES * REPEATS * IPP && raw.imag.len() == raw.real.len());
    let sample = |pulse: usize, t: usize| {
        let i = pulse * IPP + t;
        C::new(raw.real[i] as f32, raw.imag[i] as f32)
    };
    let mut code = [[false; BAUDS]; CODES];
    for (i, row) in code.iter_mut().enumerate() {
        let first = sample(i, 102).conj();
        for (b, chip) in row.iter_mut().enumerate() {
            *chip = (sample(i, 102 + b * 30) * first).re < 0.;
        }
    }
    let (index, masks, signs) = walsh_layout(&code)?;
    let n = RX_END - RX_BEG;
    let mut voltage = vec![C::default(); CODES * REPEATS * n];
    for (pulse, row) in voltage.chunks_exact_mut(n).enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            let base = (RX_BEG + j) * STEP + 2 - taps.len() / 2;
            *value = taps
                .iter()
                .enumerate()
                .map(|(i, &h)| sample(pulse, base + i) * h)
                .sum();
        }
    }
    result.background = voltage
        .chunks_exact(n)
        .flat_map(|row| &row[n - 150..])
        .map(|v| f64::from(v.norm_sqr()))
        .sum::<f64>()
        / (CODES * REPEATS * 150) as f64;
    if hybrid {
        // The overlapping windows share samples. Estimate their noise covariance
        // from identical code-corrected windows at far range.
        let reference = (2800..3000)
            .step_by(20)
            .map(|r| coherent_lag(&voltage, &code, r))
            .sum::<C>()
            / 10.;
        for (gate, value) in gates.iter().zip(&mut result.hybrid) {
            let mut sum = C::default();
            let mut count = 0;
            for r in (gate.lo..gate.hi).step_by(5) {
                sum += coherent_lag(&voltage, &code, r);
                count += 1;
            }
            *value = sum / count as f32 - reference;
        }
    }
    let mut y = vec![C::default(); CODES * n];
    for (l, &lag) in LAGS.iter().enumerate() {
        y.fill(C::default());
        for (pulse, row) in voltage.chunks_exact(n).enumerate() {
            let rank = index[pulse % CODES];
            let dst = &mut y[rank * n..rank * n + n - lag];
            for (out, (x, z)) in dst.iter_mut().zip(row.iter().zip(&row[lag..])) {
                *out += z * x.conj();
            }
        }
        for stride in [1, 2, 4, 8, 16, 32, 64] {
            for block in y.chunks_exact_mut(2 * stride * n) {
                let (a, b) = block.split_at_mut(stride * n);
                for (x, z) in a.iter_mut().zip(b) {
                    let sum = *x + *z;
                    *z = *x - *z;
                    *x = sum;
                }
            }
        }
        for (g, gate) in gates.iter().enumerate() {
            let mut sum = C::default();
            let mut pairs = 0;
            for r in gate.lo..gate.hi {
                // Within-baud products have no unique code weight. Skip them
                // for short lags and retain the cross-boundary products.
                for tx in (18..18 + BAUDS * BAUD - lag).step_by(2) {
                    let a = (tx - 18) / BAUD;
                    let b = (tx + lag - 18) / BAUD;
                    let t = r + tx;
                    if a == b || t < RX_BEG || t + lag >= RX_END {
                        continue;
                    }
                    let mask = masks[a] ^ masks[b];
                    let sign = if signs[a] ^ signs[b] { -1. } else { 1. };
                    sum += sign * y[mask * n + t - RX_BEG];
                    pairs += 1;
                }
            }
            if pairs > 0 {
                result.lag[g * LAGS.len() + l] = sum / (pairs * CODES * REPEATS) as f32;
            }
        }
    }
    Ok(result)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        (2..=4).contains(&args.len()),
        "spade_ac RAW OUTPUT.h5 [START_INDEX] [COUNT]"
    );
    let mut paths = vec![];
    files(Path::new(&args[0]), &mut paths)?;
    paths.sort_unstable();
    let start: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(0);
    let count: usize = args
        .get(3)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(paths.len());
    ensure!(start < paths.len());
    let paths = &paths[start..start.saturating_add(count).min(paths.len())];
    let gates = gates();
    let km = 299_792_458. * STEP as f64 / 2e9;
    let taps = impulse_response();
    let hybrid = std::env::var_os("SPADE_COHERENT_TRIAL").is_some();
    let out = File::create_excl(&args[1])?;
    out.new_dataset_builder()
        .with_data(
            &gates
                .iter()
                .map(|g| (g.lo + g.hi - 1) as f64 * km / 2.)
                .collect::<Vec<_>>(),
        )
        .create("slant_range_km")?;
    out.new_dataset_builder()
        .with_data(
            &gates
                .iter()
                .map(|g| (g.hi - g.lo) as f64 * km)
                .collect::<Vec<_>>(),
        )
        .create("gate_width_km")?;
    out.new_dataset_builder()
        .with_data(&LAGS.map(|l| l as f64 * STEP as f64 * 1e-6))
        .create("lag_s")?;
    for (i, batch) in paths.chunks(32).enumerate() {
        let decoded: Vec<_> = batch
            .par_iter()
            .map(|p| decode(p, &taps, &gates, hybrid).with_context(|| p.display().to_string()))
            .collect::<Result<_>>()?;
        let g = out.create_group(&format!("batch_{i:04}"))?;
        for (key, values) in [
            (
                "end_unix_s",
                decoded.iter().map(|r| r.time).collect::<Vec<_>>(),
            ),
            ("tx_power_w", decoded.iter().map(|r| r.power).collect()),
            (
                "receiver_power",
                decoded.iter().map(|r| r.background).collect(),
            ),
        ] {
            g.new_dataset_builder().with_data(&values).create(key)?;
        }
        for (key, imag) in [("lag_real", false), ("lag_imag", true)] {
            let values: Vec<_> = decoded
                .iter()
                .flat_map(|r| r.lag.iter().map(move |v| if imag { v.im } else { v.re }))
                .collect();
            g.new_dataset::<f32>()
                .shape((batch.len(), gates.len(), LAGS.len()))
                .create(key)?
                .write_raw(&values)?;
        }
        if hybrid {
            for (key, imaginary) in [("hybrid_lag_real", false), ("hybrid_lag_imag", true)] {
                let values: Vec<_> = decoded
                    .iter()
                    .flat_map(|r| {
                        r.hybrid
                            .iter()
                            .map(move |x| if imaginary { x.im } else { x.re })
                    })
                    .collect();
                g.new_dataset::<f32>()
                    .shape((batch.len(), gates.len()))
                    .create(key)?
                    .write_raw(&values)?;
            }
        }
        out.flush()?;
        eprintln!("{}/{} records", 32 * i + batch.len(), paths.len());
    }
    Ok(())
}
