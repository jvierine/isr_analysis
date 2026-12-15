//! Pulse-resolved hard-target search with a measured transmit waveform.
#[path = "../mat4.rs"]
mod mat4;

use anyhow::{ensure, Context, Result};
use bzip2::read::BzDecoder;
use hdf5::File;
use num_complex::Complex32 as C;
use rayon::prelude::*;
use rustfft::FftPlanner;
use std::{fs, io::Read};

const IPP: usize = 20_000;
const PULSES: usize = 640;
const CODES: usize = 128;
const STEP: usize = 4;
const TX_START: usize = 100;
const TX_LENGTH: usize = 388;
const FFT: usize = 512;
const PULSE_GROUP: usize = 5;
const KM_PER_SAMPLE: f64 = 299_792_458. * STEP as f64 / 2e9;
const HZ_PER_BIN: f64 = 1e6 / (STEP * FFT) as f64;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() >= 3,
        "spade_target OUTPUT.h5 CENTER_KM RECORD.mat.bz2 [...]"
    );
    let center: f64 = args[1].parse()?;
    ensure!((250. ..2000.).contains(&center), "invalid center range");
    let center = (center / KM_PER_SAMPLE).round() as usize;
    let gates: Vec<_> = (center - 75..=center + 75).collect();
    let bins: Vec<_> = (-65_isize..=65).collect();
    let mut planner = FftPlanner::<f32>::new();
    let transform = planner.plan_fft_forward(FFT);
    let out = File::create_excl(&args[0])?;
    out.new_dataset_builder()
        .with_data(
            &gates
                .iter()
                .map(|&r| r as f64 * KM_PER_SAMPLE)
                .collect::<Vec<_>>(),
        )
        .create("slant_range_km")?;
    out.new_dataset_builder()
        .with_data(
            &bins
                .iter()
                .map(|&k| k as f64 * HZ_PER_BIN)
                .collect::<Vec<_>>(),
        )
        .create("baseband_frequency_hz")?;
    for (record, path) in args[2..].iter().enumerate() {
        let mut bytes = Vec::new();
        BzDecoder::new(fs::File::open(path)?).read_to_end(&mut bytes)?;
        let dump = mat4::parse(&bytes)?;
        drop(bytes);
        let voltage = dump.get("d_raw").context("complex voltage")?;
        let metadata = &dump.get("d_parbl").context("parameter block")?.real;
        ensure!(voltage.real.len() == IPP * PULSES && voltage.imag.len() == IPP * PULSES);
        // A binomial anti-alias filter is applied on both the measured transmit
        // replica and receive data. This hard-target search is separate from
        // the 100 kHz filter used for incoherent scatter.
        let raw = |pulse: usize, fast: usize| {
            const TAPS: [f32; 9] = [1., 8., 28., 56., 70., 56., 28., 8., 1.];
            let start = pulse * IPP + fast * STEP - 4;
            TAPS.iter()
                .enumerate()
                .map(|(i, w)| {
                    C::new(
                        voltage.real[start + i] as f32,
                        voltage.imag[start + i] as f32,
                    ) * (w / 256.)
                })
                .sum::<C>()
        };
        let replicas: Vec<_> = (0..CODES)
            .map(|code| {
                let mut waveform: Vec<_> = (0..TX_LENGTH)
                    .map(|k| {
                        (0..PULSES / CODES)
                            .map(|rep| raw(code + rep * CODES, TX_START + k))
                            .sum::<C>()
                            .conj()
                    })
                    .collect();
                let norm = waveform.iter().map(C::norm_sqr).sum::<f32>().sqrt();
                waveform
                    .iter_mut()
                    .for_each(|x| *x /= norm.max(f32::MIN_POSITIVE));
                waveform
            })
            .collect();
        let size = gates.len() * bins.len();
        let cells: Vec<f32> = (0..PULSES / PULSE_GROUP)
            .into_par_iter()
            .map(|block| {
                let mut data = vec![0.; size];
                let mut filtered =
                    vec![C::default(); gates[gates.len() - 1] - gates[0] + TX_LENGTH];
                let mut spectrum = vec![C::default(); FFT];
                let mut scratch = vec![C::default(); transform.get_inplace_scratch_len()];
                for p in block * PULSE_GROUP..(block + 1) * PULSE_GROUP {
                    for (i, x) in filtered.iter_mut().enumerate() {
                        *x = raw(p, TX_START + gates[0] + i);
                    }
                    for (g, &gate) in gates.iter().enumerate() {
                        let offset = gate - gates[0];
                        for (j, (x, a)) in filtered[offset..offset + TX_LENGTH]
                            .iter()
                            .zip(&replicas[p % CODES])
                            .enumerate()
                        {
                            spectrum[j] = x * a;
                        }
                        spectrum[TX_LENGTH..].fill(C::default());
                        transform.process_with_scratch(&mut spectrum, &mut scratch);
                        for (j, &k) in bins.iter().enumerate() {
                            data[g * bins.len() + j] +=
                                spectrum[k.rem_euclid(FFT as isize) as usize].norm_sqr()
                                    / PULSE_GROUP as f32;
                        }
                    }
                }
                data
            })
            .flatten()
            .collect();
        let group = out.create_group(&format!("record_{record:03}"))?;
        group
            .new_attr::<f64>()
            .create("end_unix_s")?
            .write_scalar(&metadata[10])?;
        group
            .new_dataset::<f32>()
            .shape((PULSES / PULSE_GROUP, gates.len(), bins.len()))
            .deflate(3)
            .create("matched_power")?
            .write_raw(&cells)?;
        out.flush()?;
    }
    Ok(())
}
