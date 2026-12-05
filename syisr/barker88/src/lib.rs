//! Lehtinen,Damtie,Nygren2004 Eq14: inverse of sparse chip code,
//! followed by matched elementary chip. Never invert chip spectral zeros.
use anyhow::{ensure, Result};
use num_complex::Complex64 as C;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;
pub const CODE: [f64; 13] = [1., 1., 1., 1., 1., -1., -1., 1., 1., -1., 1., -1., 1.];
pub const NS: usize = 3;
pub const HALF: usize = 512;
pub const FFT: usize = 4096;
pub struct Decoder {
    pub offsets: Vec<i32>,
    pub kernel: Vec<f64>,
    pub gain: f64,
    pub truncation_l1: f64,
    pub minimum_code_spectrum: f64,
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
    transfer: Vec<C>,
    work: Vec<C>,
}
impl Decoder {
    pub fn new() -> Self {
        let n = 16384;
        let mut planner = FftPlanner::<f64>::new();
        let mut hc = vec![C::new(0., 0.); n];
        for (j, a) in CODE.iter().enumerate() {
            hc[j * NS].re = *a;
        }
        let mut q = vec![C::new(0., 0.); n];
        for v in &mut q[..NS] {
            v.re = 1. / NS as f64;
        }
        planner.plan_fft_forward(n).process(&mut hc);
        planner.plan_fft_forward(n).process(&mut q);
        let minimum_code_spectrum = hc.iter().map(|c| c.norm()).fold(f64::INFINITY, f64::min);
        assert!(minimum_code_spectrum > 1e-6);
        let mut full: Vec<_> = q.iter().zip(&hc).map(|(q, c)| q.conj() / c).collect();
        planner.plan_fft_inverse(n).process(&mut full);
        for v in &mut full {
            *v /= n as f64;
        }
        let total_l1: f64 = full.iter().map(|v| v.norm()).sum();
        let offsets: Vec<_> = (-(HALF as i32)..=HALF as i32).collect();
        let kernel: Vec<_> = offsets
            .iter()
            .map(|k| full[k.rem_euclid(n as i32) as usize].re)
            .collect();
        let retained_l1: f64 = kernel.iter().map(|v| v.abs()).sum();
        let gain = kernel.iter().map(|v| v * v).sum();
        let forward = planner.plan_fft_forward(FFT);
        let inverse = planner.plan_fft_inverse(FFT);
        let mut transfer = vec![C::new(0., 0.); FFT];
        for (k, v) in offsets.iter().zip(&kernel) {
            transfer[k.rem_euclid(FFT as i32) as usize].re = *v;
        }
        forward.process(&mut transfer);
        Self {
            offsets,
            kernel,
            gain,
            truncation_l1: ((total_l1 - retained_l1) / total_l1).max(0.),
            minimum_code_spectrum,
            forward,
            inverse,
            transfer,
            work: vec![C::new(0., 0.); FFT],
        }
    }
    pub fn apply(&mut self, input: &[C]) -> Vec<C> {
        assert!(input.len() + 2 * HALF < FFT);
        self.work.fill(C::new(0., 0.));
        self.work[..input.len()].copy_from_slice(input);
        self.forward.process(&mut self.work);
        for (v, h) in self.work.iter_mut().zip(&self.transfer) {
            *v *= h;
        }
        self.inverse.process(&mut self.work);
        self.work[..input.len()]
            .iter()
            .map(|v| *v / FFT as f64)
            .collect()
    }
    /// Missing out-of-record voltage cannot be recovered by zero padding.
    /// Return absolute kernel mass requiring unavailable input for every gate.
    pub fn boundary_l1(&self, n: usize) -> Vec<f64> {
        let total: f64 = self.kernel.iter().map(|v| v.abs()).sum();
        (0..n)
            .map(|j| {
                self.offsets
                    .iter()
                    .zip(&self.kernel)
                    .filter(|(k, _)| {
                        let source = j as i32 - **k;
                        source < 0 || source >= n as i32
                    })
                    .map(|(_, v)| v.abs())
                    .sum::<f64>()
                    / total
            })
            .collect()
    }
}
pub fn waveform() -> Vec<C> {
    CODE.iter()
        .flat_map(|a| std::iter::repeat(C::new(*a, 0.)).take(NS))
        .collect()
}
pub fn direct(input: &[C], offsets: &[i32], kernel: &[f64]) -> Vec<C> {
    (0..input.len())
        .map(|j| {
            offsets
                .iter()
                .zip(kernel)
                .filter_map(|(k, v)| {
                    let i = j as i32 - *k;
                    if i >= 0 && (i as usize) < input.len() {
                        Some(input[i as usize] * *v)
                    } else {
                        None
                    }
                })
                .sum()
        })
        .collect()
}
pub fn validate() -> Result<()> {
    let mut d = Decoder::new();
    ensure!(
        d.truncation_l1 < 1e-10,
        "filter tail too large {}",
        d.truncation_l1
    );
    let mut x = vec![C::new(0., 0.); 1321];
    x[500..539].copy_from_slice(&waveform());
    let y = d.apply(&x);
    let z = direct(&x, &d.offsets, &d.kernel);
    ensure!(
        y.iter().zip(&z).all(|(a, b)| (*a - *b).norm() < 1e-12),
        "FFT is not linear convolution"
    );
    for (j, v) in y.iter().enumerate() {
        let distance = (j as i32 - 500).abs();
        let expected = if distance < NS as i32 {
            1. - distance as f64 / NS as f64
        } else {
            0.
        };
        ensure!(
            (v.re - expected).abs() < 1e-10 && v.im.abs() < 1e-10,
            "sidelobe at {j}: {v}"
        );
    }
    // A target near the last recorded gate must never wrap to the first gate.
    x.fill(C::new(0., 0.));
    x[1318] = C::new(1., 0.);
    let y = d.apply(&x);
    let z = direct(&x, &d.offsets, &d.kernel);
    ensure!(
        y.iter().zip(&z).all(|(a, b)| (*a - *b).norm() < 1e-12),
        "boundary wraparound"
    );
    ensure!(
        d.boundary_l1(1321)[0] > 0.01 && d.boundary_l1(1321)[660] < 1e-10,
        "boundary support invalid"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    #[test]
    fn inverse_has_only_chip_response_and_no_wrap() {
        super::validate().unwrap();
    }
}

pub mod geomagnetic;
pub mod geometry;
