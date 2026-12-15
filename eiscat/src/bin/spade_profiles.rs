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
const SEGMENT: usize = 6;
// Exclude transmit rise and fall. These pair starts are at 400–1800 us.
const STARTS: [usize; 8] = [100, 150, 200, 250, 300, 350, 400, 450];
const GATE_STEP: usize = 8;
const FIRST: usize = 1150 / DECIMATION;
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

fn decode(path: &Path, taps: &[f32], offsets: &[usize]) -> Result<Profile> {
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
    let mut templates = vec![[[C::default(); 2 * SEGMENT]; STARTS.len()]; PERIOD];
    let mut coherence = 0.;
    for (code, pairs) in templates.iter_mut().enumerate() {
        for (&start, waveform) in STARTS.iter().zip(pairs) {
            let mut cross = C::default();
            let mut a = 0.;
            let mut b = 0.;
            for (j, w) in waveform.iter_mut().enumerate() {
                let i = start + j;
                let x = filtered(code, i);
                let y = filtered(code + PERIOD, i);
                cross += y * x.conj();
                a += x.norm_sqr();
                b += y.norm_sqr();
                *w = (0..PULSES / PERIOD)
                    .map(|k| filtered(code + k * PERIOD, i))
                    .sum();
            }
            coherence += (cross.norm() / (a * b).sqrt().max(1e-20)) as f64;
            for segment in waveform.chunks_exact_mut(SEGMENT) {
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
    let length = offsets.last().copied().unwrap() + STARTS[STARTS.len() - 1] + 2 * SEGMENT;
    let mut voltage = vec![C::default(); length];
    let mut reference = [0.; 3];
    for pulse in 0..PULSES {
        for (i, v) in voltage.iter_mut().enumerate().skip(FIRST + STARTS[0]) {
            *v = filtered(pulse, i);
        }
        let pairs = &templates[pulse % PERIOD];
        let estimate = |shift: usize| {
            let mut sum = [0.; 3];
            for (&start, template) in STARTS.iter().zip(pairs) {
                let x = shift + start;
                let z0: C = voltage[x..x + SEGMENT]
                    .iter()
                    .zip(template)
                    .map(|(a, b)| a * b)
                    .sum();
                let z1: C = voltage[x + SEGMENT..x + 2 * SEGMENT]
                    .iter()
                    .zip(&template[SEGMENT..])
                    .map(|(a, b)| a * b)
                    .sum();
                let lag = z1 * z0.conj();
                sum[0] += 0.5 * (z0.norm_sqr() + z1.norm_sqr());
                sum[1] += lag.re;
                sum[2] += lag.im;
            }
            sum.map(|x| x / STARTS.len() as f32)
        };
        let mut noise = [0.; 3];
        let mut n = 0;
        for r in (REF_FIRST..REF_LAST).step_by(2 * SEGMENT) {
            let sample = estimate(r);
            for i in 0..3 {
                noise[i] += sample[i];
            }
            n += 1;
        }
        for i in 0..3 {
            noise[i] /= n as f32;
            reference[i] += f64::from(noise[i]);
        }
        for (&offset, gate) in offsets.iter().zip(&mut result.gates) {
            let values = estimate(offset);
            gate.push(std::array::from_fn(|i| values[i] - noise[i]));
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
        (2..=3).contains(&args.len()),
        "spade_profiles RAW_DIRECTORY OUTPUT.h5 [COUNT]"
    );
    let mut paths = Vec::new();
    recordings(Path::new(&args[0]), &mut paths)?;
    paths.sort_unstable();
    if let Some(count) = args.get(2) {
        paths.truncate(count.to_string_lossy().parse()?);
    }
    ensure!(!paths.is_empty(), "no voltage records");
    let offsets: Vec<_> = (FIRST..LAST).step_by(GATE_STEP).collect();
    let taps = lowpass();
    let file = File::create_excl(&args[1])?;
    let distance_per_sample = 299_792_458. / 2e9 * DECIMATION as f64;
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
        ("segment_pairs", STARTS.len() as f64),
        ("lag_s", SEGMENT as f64 * DECIMATION as f64 / 1e6),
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
            .map(|p| decode(p, &taps, &offsets).with_context(|| p.display().to_string()))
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
        file.flush()?;
        eprintln!("{}/{} records", (i * 64 + batch.len()), paths.len());
    }
    Ok(())
}
