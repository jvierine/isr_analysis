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
    hybrid: Vec<[C; 2]>,
    hybrid_reference: [C; 2],
}
fn coherent_lag(
    voltage: &[C],
    codes: &[[bool; BAUDS]; CODES],
    range: usize,
    blank: &[bool],
    cross_baud_only: bool,
) -> [C; 2] {
    const WINDOWS: [usize; 2] = [3, 6];
    let n = RX_END - RX_BEG;
    let mut sums = [C::default(); 2];
    let mut counts = [0; 2];
    let first = (RX_BEG.saturating_sub(range)).max(18).div_ceil(2) * 2;
    let end = (RX_END - range).min(18 + BAUDS * BAUD);
    for (pulse, row) in voltage.chunks_exact(n).enumerate() {
        let code = &codes[pulse % CODES];
        let mut ring = [C::default(); 6];
        let mut windows = [C::default(); 2];
        let mut history = [C::default(); 7];
        let mut index = 0;
        for tx in (first..end).step_by(2) {
            if blank[range + tx] {
                index = 0;
                ring.fill(C::default());
                windows.fill(C::default());
                continue;
            }
            let x = row[range + tx - RX_BEG];
            let corrected = if code[(tx - 18) / BAUD] { -x } else { x };
            history[index % 7] = corrected;
            for (j, width) in WINDOWS.into_iter().enumerate() {
                let previous = windows[j];
                windows[j] += corrected - ring[(index + 6 - width) % 6];
                if index >= width {
                    let mut product = windows[j] * previous.conj();
                    if cross_baud_only {
                        // Terms within the same transmitted baud have unit code
                        // weight, including all samples shared by the windows.
                        // Remove them to retain only the phase-coded covariance.
                        let start = index - width;
                        let mut older = [C::default(); 3];
                        let mut newer = older;
                        let baud_offset = (tx - 18) / 2 - width;
                        for k in 0..=width {
                            let baud = (baud_offset + k) / 3 - baud_offset / 3;
                            let sample = history[(start + k) % 7];
                            if k < width {
                                older[baud] += sample;
                            }
                            if k > 0 {
                                newer[baud] += sample;
                            }
                        }
                        product -= newer
                            .into_iter()
                            .zip(older)
                            .map(|(a, b)| a * b.conj())
                            .sum::<C>();
                    }
                    sums[j] += product;
                    counts[j] += 1;
                }
            }
            ring[index % 6] = corrected;
            index += 1;
        }
    }
    std::array::from_fn(|j| {
        if counts[j] > 0 {
            sums[j] / (counts[j] * WINDOWS[j]) as f32
        } else {
            C::new(f32::NAN, f32::NAN)
        }
    })
}

type PulseCode = [[bool; BAUDS]; CODES];

fn captured_code(raw: &mat4::Array) -> PulseCode {
    std::array::from_fn(|pulse| {
        let start = pulse * IPP + 102;
        std::array::from_fn(|baud| {
            let i = start + baud * 30;
            raw.real[i] * raw.real[start] + raw.imag[i] * raw.imag[start] < 0.
        })
    })
}

fn decode(
    path: &Path,
    taps: &[f32],
    gates: &[Gate],
    lags: &[usize],
    hybrid: bool,
    remove_repeat_mean: bool,
    blank: &[bool],
    cross_baud_only: bool,
    control_code: Option<&PulseCode>,
) -> Result<Decode> {
    let mut bytes = vec![];
    BzDecoder::new(fs::File::open(path)?).read_to_end(&mut bytes)?;
    let dump = mat4::parse(&bytes)?;
    drop(bytes);
    let p = &dump.get("d_parbl").context("parameter block")?.real;
    let mut result = Decode {
        time: p[10],
        power: p[7],
        background: f64::NAN,
        lag: vec![C::new(f32::NAN, f32::NAN); gates.len() * lags.len()],
        hybrid: if hybrid {
            vec![[C::new(f32::NAN, f32::NAN); 2]; gates.len()]
        } else {
            vec![]
        },
        hybrid_reference: [C::new(f32::NAN, f32::NAN); 2],
    };
    let tx_off = p[7] <= 0.;
    if tx_off && control_code.is_none() {
        return Ok(result);
    }
    let raw = dump.get("d_raw").context("raw voltage")?;
    ensure!(raw.real.len() == CODES * REPEATS * IPP && raw.imag.len() == raw.real.len());
    let sample = |pulse: usize, t: usize| {
        let i = pulse * IPP + t;
        C::new(raw.real[i] as f32, raw.imag[i] as f32)
    };
    let code = if tx_off {
        *control_code.unwrap()
    } else {
        captured_code(raw)
    };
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
    if remove_repeat_mean {
        // Correct the variance loss from fitting a mean to five repeats.
        // The correction assumes independent plasma fluctuations across repeats.
        let correction = (REPEATS as f32 / (REPEATS - 1) as f32).sqrt();
        for code in 0..CODES {
            for sample in 0..n {
                let mean = (0..REPEATS)
                    .map(|repeat| voltage[(repeat * CODES + code) * n + sample])
                    .sum::<C>()
                    / REPEATS as f32;
                for repeat in 0..REPEATS {
                    let value = &mut voltage[(repeat * CODES + code) * n + sample];
                    *value = (*value - mean) * correction;
                }
            }
        }
    }
    if hybrid {
        // The overlapping windows share samples. Estimate their noise covariance
        // from identical code-corrected windows at far range.
        let mut reference = [C::default(); 2];
        for r in (2700..2800).step_by(10) {
            for (a, b) in
                reference
                    .iter_mut()
                    .zip(coherent_lag(&voltage, &code, r, blank, cross_baud_only))
            {
                *a += b / 10.;
            }
        }
        result.hybrid_reference = reference;
        for (gate, value) in gates.iter().zip(&mut result.hybrid) {
            if gate.hi < 267 {
                continue;
            }
            let stride = (gate.hi - gate.lo).div_ceil(5);
            let mut sum = [C::default(); 2];
            let mut count = 0;
            for r in (gate.lo + stride / 2..gate.hi).step_by(stride) {
                for (a, b) in
                    sum.iter_mut()
                        .zip(coherent_lag(&voltage, &code, r, blank, cross_baud_only))
                {
                    *a += b;
                }
                count += 1;
            }
            *value = std::array::from_fn(|j| sum[j] / count as f32 - reference[j]);
        }
    }
    let mut y = vec![C::default(); CODES * n];
    for (l, &lag) in lags.iter().enumerate() {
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
                    if blank[t] || blank[t + lag] {
                        continue;
                    }
                    let mask = masks[a] ^ masks[b];
                    let sign = if signs[a] ^ signs[b] { -1. } else { 1. };
                    sum += sign * y[mask * n + t - RX_BEG];
                    pairs += 1;
                }
            }
            if pairs > 0 {
                result.lag[g * lags.len() + l] = sum / (pairs * CODES * REPEATS) as f32;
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
    let remove_repeat_mean = std::env::var_os("SPADE_REMOVE_REPEAT_MEAN").is_some();
    let cross_baud_only = std::env::var_os("SPADE_CROSS_BAUD_ONLY").is_some();
    let control_code = std::env::var_os("SPADE_TX_OFF_CODE")
        .map(|path| -> Result<PulseCode> {
            ensure!(hybrid, "TX-off control requires SPADE_COHERENT_TRIAL");
            let mut bytes = vec![];
            BzDecoder::new(fs::File::open(path)?).read_to_end(&mut bytes)?;
            let dump = mat4::parse(&bytes)?;
            ensure!(dump.get("d_parbl").context("parameter block")?.real[7] > 0.);
            let code = captured_code(dump.get("d_raw").context("raw voltage")?);
            walsh_layout(&code)?;
            Ok(code)
        })
        .transpose()?;
    let mut blank = vec![false; RX_END];
    if let Ok(intervals) = std::env::var("SPADE_RECEIVER_MASK_US") {
        for interval in intervals.split(',') {
            let (lo, hi) = interval
                .split_once(':')
                .context("Expected LO:HI in microseconds")?;
            let lo: usize = lo.parse()?;
            let hi: usize = hi.parse()?;
            ensure!(lo < hi);
            for (sample, masked) in blank.iter_mut().enumerate() {
                let t = sample * STEP + 2;
                *masked |= (lo..hi).contains(&t);
            }
        }
    }
    let lags = if hybrid { &LAGS[..1] } else { &LAGS[..] };
    let out = File::create_excl(&args[1])?;
    out.new_attr::<u8>()
        .create("repeat_mean_removed")?
        .write_scalar(&u8::from(remove_repeat_mean))?;
    out.new_attr::<u8>()
        .create("cross_baud_only")?
        .write_scalar(&u8::from(cross_baud_only))?;
    let masked_samples: Vec<_> = blank
        .iter()
        .enumerate()
        .filter_map(|(i, &masked)| masked.then_some((i * STEP + 2) as u32))
        .collect();
    if !masked_samples.is_empty() {
        out.new_dataset_builder()
            .with_data(&masked_samples)
            .create("masked_receiver_sample_us")?;
    }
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
        .with_data(
            &lags
                .iter()
                .map(|&l| l as f64 * STEP as f64 * 1e-6)
                .collect::<Vec<_>>(),
        )
        .create("lag_s")?;
    for (i, batch) in paths.chunks(32).enumerate() {
        let decoded: Vec<_> = batch
            .par_iter()
            .map(|p| {
                decode(
                    p,
                    &taps,
                    &gates,
                    lags,
                    hybrid,
                    remove_repeat_mean,
                    &blank,
                    cross_baud_only,
                    control_code.as_ref(),
                )
                .with_context(|| p.display().to_string())
            })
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
                .shape((batch.len(), gates.len(), lags.len()))
                .create(key)?
                .write_raw(&values)?;
        }
        if hybrid {
            for (index, window) in [30, 60].into_iter().enumerate() {
                for (component, imag) in [("real", false), ("imag", true)] {
                    let values: Vec<_> = decoded
                        .iter()
                        .flat_map(|r| {
                            r.hybrid
                                .iter()
                                .map(move |x| if imag { x[index].im } else { x[index].re })
                        })
                        .collect();
                    g.new_dataset::<f32>()
                        .shape((batch.len(), gates.len()))
                        .create(format!("hybrid_{window}us_lag_{component}").as_str())?
                        .write_raw(&values)?;
                    let reference: Vec<_> = decoded
                        .iter()
                        .map(|r| {
                            if imag {
                                r.hybrid_reference[index].im
                            } else {
                                r.hybrid_reference[index].re
                            }
                        })
                        .collect();
                    g.new_dataset_builder()
                        .with_data(&reference)
                        .create(format!("hybrid_{window}us_reference_{component}").as_str())?;
                }
            }
        }
        out.flush()?;
        eprintln!("{}/{} records", 32 * i + batch.len(), paths.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_match_direct_code_corrected_products() {
        let range = 900;
        let mut codes = [[false; BAUDS]; CODES];
        let mut voltage = vec![C::default(); RX_END - RX_BEG];
        let samples: Vec<_> = (0..BAUDS * 3)
            .map(|i| C::new((i % 7) as f32, -(i as f32 % 5.)))
            .collect();
        for (i, &sample) in samples.iter().enumerate() {
            let inverted = (i / 3) % 2 != 0;
            codes[0][i / 3] = inverted;
            voltage[range + 18 + 2 * i - RX_BEG] = if inverted { -sample } else { sample };
        }
        let blank = vec![false; RX_END];
        for cross_baud_only in [false, true] {
            let result = coherent_lag(&voltage, &codes, range, &blank, cross_baud_only);
            for (j, width) in [3, 6].into_iter().enumerate() {
                let mut sum = C::default();
                for start in 0..samples.len() - width {
                    for x in start + 1..=start + width {
                        for y in start..start + width {
                            if !cross_baud_only || x / 3 != y / 3 {
                                sum += samples[x] * samples[y].conj();
                            }
                        }
                    }
                }
                let expected = sum / ((samples.len() - width) * width) as f32;
                assert!((result[j] - expected).norm() < 1e-4);
            }
        }
    }
}
