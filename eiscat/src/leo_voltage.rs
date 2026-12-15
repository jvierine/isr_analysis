//! Prepare a native LEO 2.1 UHF receive stream for narrowband ISR processing.
use crate::mat4;
use anyhow::{ensure, Context, Result};
use bzip2::read::BzDecoder;
use hdf5::File;
use num_complex::Complex32;
use rustfft::FftPlanner;
use std::{f32::consts::PI, io::Read};

const SAMPLE_HZ: f64 = 1_000_000.;
const BANDWIDTH_HZ: f64 = 100_000.;
const SAMPLES_PER_PULSE: usize = 20_000;
const PULSES_PER_DUMP: usize = 640;
const CODE_PERIOD_PULSES: usize = 128;
const TRANSMIT_WINDOW: usize = 3000;
const TAPS: usize = 161;
const FFT_LEN: usize = 65_536;

pub fn run(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 2,
        "filter-leo-voltage INPUT.mat.bz2 OUTPUT.h5"
    );
    let mut bytes = Vec::new();
    BzDecoder::new(std::fs::File::open(&args[0])?).read_to_end(&mut bytes)?;
    let dump = mat4::parse(&bytes)?;
    let experiment = dump
        .get("d_ExpInfo")
        .context("Missing experiment name")?
        .text();
    ensure!(
        experiment.contains("leo_bpark_2.1u"),
        "Expected Tromsø LEO beam park 2.1 UHF"
    );
    let raw = dump
        .get("d_raw")
        .context("Missing native receiver voltage")?;
    let expected = SAMPLES_PER_PULSE * PULSES_PER_DUMP;
    ensure!(
        raw.real.len() == expected && raw.imag.len() == expected,
        "Unexpected receiver sample count"
    );
    let meta = &dump.get("d_parbl").context("Missing parameter block")?.real;
    ensure!(
        meta.len() >= 11 && (meta[6] - 12.8).abs() < 1e-6,
        "Unexpected integration duration"
    );

    let half = (TAPS - 1) / 2;
    let cutoff = (BANDWIDTH_HZ / (2. * SAMPLE_HZ)) as f32;
    let mut kernel = vec![Complex32::default(); FFT_LEN];
    for (i, value) in kernel[..TAPS].iter_mut().enumerate() {
        let n = i as f32 - half as f32;
        let sinc = if i == half {
            2. * cutoff
        } else {
            (2. * PI * cutoff * n).sin() / (PI * n)
        };
        let window = 0.54 - 0.46 * (2. * PI * i as f32 / (TAPS - 1) as f32).cos();
        value.re = sinc * window;
    }
    let dc: f32 = kernel.iter().map(|z| z.re).sum();
    kernel.iter_mut().for_each(|z| z.re /= dc);
    let mut planner = FftPlanner::<f32>::new();
    let forward = planner.plan_fft_forward(FFT_LEN);
    let inverse = planner.plan_fft_inverse(FFT_LEN);
    forward.process(&mut kernel);

    let mut out = Vec::with_capacity(expected);
    let mut block = vec![Complex32::default(); FFT_LEN];
    let advance = FFT_LEN - TAPS + 1;
    for start in (0..expected).step_by(advance) {
        for (i, v) in block.iter_mut().enumerate() {
            *v = (start + i)
                .checked_sub(half)
                .filter(|&j| j < expected)
                .map(|j| Complex32::new(raw.real[j] as f32, raw.imag[j] as f32))
                .unwrap_or_default();
        }
        forward.process(&mut block);
        block.iter_mut().zip(&kernel).for_each(|(x, &h)| *x *= h);
        inverse.process(&mut block);
        out.extend(
            block[TAPS - 1..]
                .iter()
                .take(expected - out.len())
                .map(|z| [z.re / FFT_LEN as f32, z.im / FFT_LEN as f32]),
        );
    }

    let file = File::create_excl(&args[1])?;
    for (name, value) in [
        ("sample_rate_hz", SAMPLE_HZ),
        ("nominal_bandwidth_hz", BANDWIDTH_HZ),
        ("dump_end_unix_seconds", meta[10]),
    ] {
        file.new_attr::<f64>().create(name)?.write_scalar(&value)?;
    }
    file.new_attr::<u64>()
        .create("edge_samples_per_side")?
        .write_scalar(&(half as u64))?;
    file.new_dataset_builder()
        .with_data(&meta[..])
        .create("parameter_block")?;
    file.new_dataset_builder()
        .with_data(experiment.as_bytes())
        .create("experiment_utf8")?;
    file.new_dataset::<[f32; 2]>()
        .shape((PULSES_PER_DUMP, SAMPLES_PER_PULSE))
        .chunk((1, SAMPLES_PER_PULSE))
        .deflate(1)
        .create("receive_voltage_iq")?
        .write_raw(&out)?;
    // The LEO archive contains one ADC stream. A transmitting dump can
    // capture the radiated pulse pickup in the beginning of each IPP.
    // Test phase-repeat coherence using matching codes one cycle apart.
    let mut coherence = 0.;
    for pulse in 0..PULSES_PER_DUMP - CODE_PERIOD_PULSES {
        let a = pulse * SAMPLES_PER_PULSE;
        let b = a + CODE_PERIOD_PULSES * SAMPLES_PER_PULSE;
        let mut cross = Complex32::default();
        let (mut power_a, mut power_b) = (0., 0.);
        for i in 250..1750 {
            let x = Complex32::new(raw.real[a + i] as f32, raw.imag[a + i] as f32);
            let y = Complex32::new(raw.real[b + i] as f32, raw.imag[b + i] as f32);
            cross += y * x.conj();
            power_a += x.norm_sqr();
            power_b += y.norm_sqr();
        }
        coherence += f64::from(cross.norm() / (power_a * power_b).sqrt().max(1.));
    }
    coherence /= (PULSES_PER_DUMP - CODE_PERIOD_PULSES) as f64;
    file.new_attr::<f64>()
        .create("transmit_interval_code_repeat_coherence")?
        .write_scalar(&coherence)?;
    if meta[7] > 0. && coherence >= 0.8 {
        let samples: Vec<_> = out
            .chunks_exact(SAMPLES_PER_PULSE)
            .flat_map(|pulse| pulse[..TRANSMIT_WINDOW].iter().copied())
            .collect();
        file.new_dataset::<[f32; 2]>()
            .shape((PULSES_PER_DUMP, TRANSMIT_WINDOW))
            .chunk((1, TRANSMIT_WINDOW))
            .deflate(1)
            .create("measured_transmit_pickup_iq")?
            .write_raw(&samples)?;
    }
    Ok(())
}
