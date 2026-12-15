//! SPADE short-segment coherent range decoding and lag profiles.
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
const PULSES: usize = 640;
const PERIOD: usize = 128;
const DECIMATION: usize = 4;
const MAX_SEGMENT: usize = 16;
const DEFAULT_SEGMENT: usize = 6;
// Exclude transmit rise and fall. These pair starts are at 400–1800 us.
const STARTS: [usize; 8] = [100, 150, 200, 250, 300, 350, 400, 450];
const GATE_STEP: usize = 8;
const FIRST: usize = 133; // 79.75 km at 4 µs sampling.
const RECEIVE_START: usize = 2320 / DECIMATION;
const LAST: usize = 17_000 / DECIMATION;
const REF_FIRST: usize = 12_000 / DECIMATION;
const REF_LAST: usize = 15_000 / DECIMATION;
const PERIOD_SECONDS: f64 = 0.020;
const WIDTH_HZ: f64 = 100_000.;

#[derive(Clone, Copy, Default)]
struct Moment {
    sum: [f64; 3],
    squares: [f64; 3],
    cross_power_lag: f64,
}

impl Moment {
    fn push(&mut self, values: [f32; 3]) {
        let v = values.map(f64::from);
        for i in 0..3 {
            self.sum[i] += v[i];
            self.squares[i] += v[i] * v[i];
        }
        self.cross_power_lag += v[0] * v[1];
    }
}

struct Profile {
    timestamp: f64,
    tx_power: f64,
    coherence: f64,
    gates: Vec<Moment>,
    valid_pulses: u32,
    reference: [f64; 3],
    segment_start: usize,
    detail: Option<Vec<f32>>,
}

fn lowpass() -> Vec<f32> {
    let half = 40;
    let cutoff = (WIDTH_HZ / 2e6) as f32;
    let mut taps: Vec<f32> = (-half..=half)
        .map(|n| {
            let x = n as f32;
            let sinc = if n == 0 {
                2. * cutoff
            } else {
                (2. * PI * cutoff * x).sin() / (PI * x)
            };
            sinc * (0.54 + 0.46 * (PI * x / half as f32).cos())
        })
        .collect();
    let norm: f32 = taps.iter().sum();
    taps.iter_mut().for_each(|x| *x /= norm);
    taps
}

fn decode(
    path: &Path,
    taps: &[f32],
    offsets: &[usize],
    segment_length: usize,
    lag_samples: usize,
    keep_detail: bool,
) -> Result<Profile> {
    let mut bytes = Vec::new();
    BzDecoder::new(fs::File::open(path)?).read_to_end(&mut bytes)?;
    let dump = mat4::parse(&bytes)?;
    drop(bytes);
    let info = dump.get("d_ExpInfo").context("experiment identity")?.text();
    let raw = dump.get("d_raw").context("receiver voltage")?;
    let params = &dump.get("d_parbl").context("parameter block")?.real;
    ensure!(
        info.contains("leo_bpark_2.1u")
            && raw.real.len() == PULSES * IPP
            && raw.imag.len() == raw.real.len()
            && (params[6] - PULSES as f64 * PERIOD_SECONDS).abs() < 1e-5,
        "unsupported beam-park voltage layout"
    );
    let mut result = Profile {
        timestamp: params[10],
        tx_power: params[7],
        coherence: f64::NAN,
        gates: vec![Moment::default(); offsets.len()],
        valid_pulses: 0,
        reference: [f64::NAN; 3],
        segment_start: 0,
        detail: keep_detail.then(|| Vec::with_capacity(PULSES * offsets.len() * 3)),
    };
    if params[7] <= 0. {
        return Ok(result);
    }
    let filtered = |pulse: usize, sample: usize| -> C {
        let i = pulse * IPP + sample * DECIMATION - taps.len() / 2;
        let mut re = 0.;
        let mut im = 0.;
        for (j, &tap) in taps.iter().enumerate() {
            re += raw.real[i + j] as f32 * tap;
            im += raw.imag[i + j] as f32 * tap;
        }
        C::new(re, im)
    };
    result.segment_start = STARTS[0] * DECIMATION;
    let mut templates = vec![[[C::default(); 2 * MAX_SEGMENT]; STARTS.len()]; PERIOD];
    let mut coherence = 0.;
    for (code, pairs) in templates.iter_mut().enumerate() {
        for (&start, waveform) in STARTS.iter().zip(pairs) {
            let mut cross = C::default();
            let mut a = 0.;
            let mut b = 0.;
            let samples: Vec<_> = (0..segment_length + lag_samples)
                .map(|j| {
                    (0..PULSES / PERIOD)
                        .map(|k| filtered(code + k * PERIOD, start + j))
                        .sum::<C>()
                })
                .collect();
            for j in 0..samples.len() {
                let i = start + j;
                let x = filtered(code, i);
                let y = filtered(code + PERIOD, i);
                cross += y * x.conj();
                a += x.norm_sqr();
                b += y.norm_sqr();
            }
            coherence += (cross.norm() / (a * b).sqrt().max(1e-20)) as f64;
            for (segment, shift) in waveform[..2 * segment_length]
                .chunks_exact_mut(segment_length)
                .zip([0, lag_samples])
            {
                segment.copy_from_slice(&samples[shift..shift + segment_length]);
                let norm = segment.iter().map(C::norm_sqr).sum::<f32>().sqrt();
                if norm > 0. {
                    segment.iter_mut().for_each(|x| *x = x.conj() / norm);
                }
            }
        }
    }
    result.coherence = coherence / (PERIOD * STARTS.len()) as f64;
    if result.coherence < 0.8 {
        return Ok(result);
    }
    let max_shift = offsets.last().copied().unwrap().max(REF_LAST);
    let length = max_shift + STARTS[STARTS.len() - 1] + lag_samples + segment_length;
    let first_pair: Vec<_> = offsets
        .iter()
        .map(|&shift| STARTS.partition_point(|&start| shift + start < RECEIVE_START))
        .collect();
    let earliest = (offsets[0] + STARTS[first_pair[0]]).min(REF_FIRST + STARTS[0]);
    let mut voltage = vec![C::default(); length];
    let mut reference = [0.; 3];
    for pulse in 0..PULSES {
        for (i, v) in voltage.iter_mut().enumerate().skip(earliest) {
            *v = filtered(pulse, i);
        }
        let pairs = &templates[pulse % PERIOD];
        let estimate = |shift: usize| {
            let mut sums = [[0.; 3]; STARTS.len()];
            for (i, (&start, template)) in STARTS.iter().zip(pairs).enumerate().rev() {
                if shift + start < RECEIVE_START || shift + start < earliest {
                    break;
                }
                let x = shift + start;
                let z0: C = voltage[x..x + segment_length]
                    .iter()
                    .zip(template)
                    .map(|(a, b)| a * b)
                    .sum();
                let z1: C = voltage[x + lag_samples..x + lag_samples + segment_length]
                    .iter()
                    .zip(&template[segment_length..2 * segment_length])
                    .map(|(a, b)| a * b)
                    .sum();
                let lag = z1 * z0.conj();
                let next = sums.get(i + 1).copied().unwrap_or([0.; 3]);
                sums[i] = [
                    next[0] + 0.5 * (z0.norm_sqr() + z1.norm_sqr()),
                    next[1] + lag.re,
                    next[2] + lag.im,
                ];
            }
            sums
        };
        let mut noise = [[0.; 3]; STARTS.len()];
        let mut n = 0;
        for r in (REF_FIRST..REF_LAST).step_by(2 * segment_length) {
            let sample = estimate(r);
            for (sum, sample) in noise.iter_mut().zip(sample) {
                for (x, y) in sum.iter_mut().zip(sample) {
                    *x += y;
                }
            }
            n += 1;
        }
        for i in 0..3 {
            reference[i] += f64::from(noise[0][i] / (n * STARTS.len()) as f32);
        }
        for ((&offset, &first), gate) in offsets.iter().zip(&first_pair).zip(&mut result.gates) {
            let values = estimate(offset)[first];
            let corrected = std::array::from_fn(|i| {
                (values[i] - noise[first][i] / n as f32) / (STARTS.len() - first) as f32
            });
            gate.push(corrected);
            if let Some(detail) = &mut result.detail {
                detail.extend_from_slice(&corrected);
            }
        }
        result.valid_pulses += 1;
    }
    result.reference = reference.map(|x| x / f64::from(result.valid_pulses));
    Ok(result)
}

fn recordings(root: &Path, output: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(root)? {
        let path = entry?.path();
        if path.is_dir() {
            recordings(&path, output)?;
        } else if path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .ends_with(".mat.bz2")
        {
            output.push(path);
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(
        (2..=5).contains(&args.len()),
        "spade_profiles RAW_DIRECTORY OUTPUT.h5 [COUNT] [SEGMENT_SAMPLES] [LAG_SAMPLES]"
    );
    let mut paths = Vec::new();
    recordings(Path::new(&args[0]), &mut paths)?;
    paths.sort_unstable();
    if let Some(count) = args.get(2) {
        paths.truncate(count.to_string_lossy().parse()?);
    }
    ensure!(!paths.is_empty(), "no voltage records");
    let segment_length = args
        .get(3)
        .map(|s| s.to_string_lossy().parse::<usize>())
        .transpose()?
        .unwrap_or(DEFAULT_SEGMENT);
    ensure!(
        (2..=MAX_SEGMENT).contains(&segment_length),
        "invalid segment sample count"
    );
    let lag_samples = args
        .get(4)
        .map(|s| s.to_string_lossy().parse::<usize>())
        .transpose()?
        .unwrap_or(segment_length);
    ensure!(
        (1..=segment_length).contains(&lag_samples),
        "invalid lag sample count"
    );
    let distance_per_sample = 299_792_458. / 2e9 * DECIMATION as f64;
    let detail_range = std::env::var("SPADE_DETAIL_RANGE_KM")
        .ok()
        .map(|value| value.parse::<f64>())
        .transpose()?;
    if let Some(center) = detail_range {
        ensure!(
            (250. ..2400.).contains(&center) && paths.len() <= 8,
            "pulse detail requires 1–8 files and a 250–2400 km center"
        );
    }
    let offsets: Vec<_> = if let Some(center) = detail_range {
        let lo = ((center - 40.) / distance_per_sample) as usize;
        let hi = ((center + 40.) / distance_per_sample) as usize;
        (lo..=hi).collect()
    } else {
        (FIRST..LAST).step_by(GATE_STEP).collect()
    };
    let taps = lowpass();
    let file = File::create_excl(&args[1])?;
    file.new_dataset_builder()
        .with_data(
            &offsets
                .iter()
                .map(|&s| s as f64 * distance_per_sample)
                .collect::<Vec<_>>(),
        )
        .create("slant_range_km")?;
    for (key, value) in [
        ("bandwidth_hz", WIDTH_HZ),
        (
            "coherent_window_s",
            segment_length as f64 * DECIMATION as f64 / 1e6,
        ),
        ("maximum_segment_pairs", STARTS.len() as f64),
        (
            "receive_start_s",
            RECEIVE_START as f64 * DECIMATION as f64 / 1e6,
        ),
        ("lag_s", lag_samples as f64 * DECIMATION as f64 / 1e6),
        ("reference_low_km", REF_FIRST as f64 * distance_per_sample),
        ("reference_high_km", REF_LAST as f64 * distance_per_sample),
    ] {
        file.new_attr::<f64>().create(key)?.write_scalar(&value)?;
    }
    let names = ["auto_power", "coherent_lag_real", "coherent_lag_imag"];
    let chunks = paths.chunks(64);
    for (i, batch) in chunks.enumerate() {
        let results: Vec<_> = batch
            .par_iter()
            .map(|p| {
                decode(
                    p,
                    &taps,
                    &offsets,
                    segment_length,
                    lag_samples,
                    detail_range.is_some(),
                )
                .with_context(|| p.display().to_string())
            })
            .collect::<Result<_>>()?;
        let group = file.create_group(&format!("batch_{i:04}"))?;
        for (name, data) in [
            (
                "end_unix_s",
                results.iter().map(|p| p.timestamp).collect::<Vec<_>>(),
            ),
            ("tx_power_w", results.iter().map(|p| p.tx_power).collect()),
            (
                "tx_repeat_coherence",
                results.iter().map(|p| p.coherence).collect(),
            ),
            (
                "valid_pulses",
                results.iter().map(|p| f64::from(p.valid_pulses)).collect(),
            ),
            (
                "tx_segment_start_sample",
                results.iter().map(|p| p.segment_start as f64).collect(),
            ),
        ] {
            group.new_dataset_builder().with_data(&data).create(name)?;
        }
        for (field, name) in names.iter().enumerate() {
            for (suffix, use_squares) in [("sum", false), ("squares", true)] {
                let values: Vec<_> = results
                    .iter()
                    .flat_map(|p| {
                        p.gates.iter().map(move |m| {
                            if use_squares {
                                m.squares[field]
                            } else {
                                m.sum[field]
                            }
                        })
                    })
                    .collect();
                group
                    .new_dataset::<f64>()
                    .shape((batch.len(), offsets.len()))
                    .create(format!("{name}_{suffix}").as_str())?
                    .write_raw(&values)?;
            }
            group
                .new_dataset_builder()
                .with_data(
                    &results
                        .iter()
                        .map(|p| p.reference[field])
                        .collect::<Vec<_>>(),
                )
                .create(format!("{name}_reference").as_str())?;
        }
        let covariance: Vec<_> = results
            .iter()
            .flat_map(|p| p.gates.iter().map(|m| m.cross_power_lag))
            .collect();
        group
            .new_dataset::<f64>()
            .shape((batch.len(), offsets.len()))
            .create("auto_lag_cross_sum")?
            .write_raw(&covariance)?;
        if detail_range.is_some() {
            for (j, profile) in results.iter().enumerate() {
                if profile.valid_pulses > 0 {
                    if let Some(detail) = &profile.detail {
                        group
                            .new_dataset::<f32>()
                            .shape((PULSES, offsets.len(), 3))
                            .create(format!("pulse_detail_{j}").as_str())?
                            .write_raw(detail)?;
                    }
                }
            }
        }
        file.flush()?;
        eprintln!("{}/{} records", (i * 64 + batch.len()), paths.len());
    }
    Ok(())
}
