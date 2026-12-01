//! Kaiser-window linear-phase lowpass FIR, complex mixing and centred decimation.
//!
//! Output sample k is the filter centred on the input sample with the same
//! absolute time, so the filter group delay is removed exactly. Only outputs
//! whose full filter support lies inside one contiguous receive window are
//! produced; no zero padding enters the channel.
use num_complex::{Complex32, Complex64};
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct Design {
    pub input_rate_hz: u64,
    pub decimation: u64,
    pub passband_edge_hz: f64,
    pub stopband_edge_hz: f64,
    pub stopband_attenuation_db: f64,
    pub kaiser_beta: f64,
    /// Symmetric taps, odd length, normalized to unit DC gain.
    pub taps: Vec<f64>,
}

/// Zeroth-order modified Bessel function of the first kind (power series).
pub fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.;
    let mut term = 1.;
    let q = x * x / 4.;
    for k in 1..500 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

impl Design {
    /// Kaiser (1974) window design: beta from attenuation, length from the
    /// transition width, rounded up to an odd length that is a multiple of
    /// the decimation plus one, so the delay is whole output samples.
    pub fn kaiser(
        input_rate_hz: u64,
        decimation: u64,
        passband_edge_hz: f64,
        stopband_edge_hz: f64,
        attenuation_db: f64,
    ) -> Self {
        let a = attenuation_db;
        let beta = if a > 50. {
            0.1102 * (a - 8.7)
        } else if a >= 21. {
            0.5842 * (a - 21.).powf(0.4) + 0.07886 * (a - 21.)
        } else {
            0.
        };
        let dw = 2. * PI * (stopband_edge_hz - passband_edge_hz) / input_rate_hz as f64;
        let n_min = ((a - 7.95) / (2.285 * dw)).ceil() as u64 + 1;
        let order = n_min.div_ceil(2 * decimation) * 2 * decimation; // even order
        let n = order as usize + 1;
        let half = (n / 2) as f64;
        let fc = 0.5 * (passband_edge_hz + stopband_edge_hz) / input_rate_hz as f64;
        let i0b = bessel_i0(beta);
        let mut taps: Vec<f64> = (0..n)
            .map(|i| {
                let m = i as f64 - half;
                let ideal = if m == 0. {
                    2. * fc
                } else {
                    (2. * PI * fc * m).sin() / (PI * m)
                };
                let r = m / half;
                ideal * bessel_i0(beta * (1. - r * r).max(0.).sqrt()) / i0b
            })
            .collect();
        let dc: f64 = taps.iter().sum();
        taps.iter_mut().for_each(|t| *t /= dc);
        Self {
            input_rate_hz,
            decimation,
            passband_edge_hz,
            stopband_edge_hz,
            stopband_attenuation_db: attenuation_db,
            kaiser_beta: beta,
            taps,
        }
    }
    pub fn half_length(&self) -> usize {
        self.taps.len() / 2
    }
    /// Complex frequency response at input-rate frequency f (Hz) relative to the
    /// filter centre (zero phase for the centred, delay-compensated filter).
    pub fn response(&self, f_hz: f64) -> f64 {
        let h = self.half_length() as f64;
        let w = 2. * PI * f_hz / self.input_rate_hz as f64;
        self.taps
            .iter()
            .enumerate()
            .map(|(i, t)| t * (w * (i as f64 - h)).cos())
            .sum()
    }
    /// Sum of squared taps: white-noise power gain for unit-DC-gain taps.
    pub fn noise_power_gain(&self) -> f64 {
        self.taps.iter().map(|t| t * t).sum()
    }
    /// Equivalent noise bandwidth (Hz) of the unit-DC-gain filter.
    pub fn enbw_hz(&self) -> f64 {
        self.noise_power_gain() * self.input_rate_hz as f64
    }
}

/// Mixer exp(+j 2 pi f_shift t) evaluated on absolute input sample index m,
/// with t = m / input_rate since the Unix epoch. Requires the shift to repeat
/// with an integer period P (f_shift * P / rate integer), so the table is exact.
#[derive(Clone, Debug)]
pub struct Mixer {
    pub shift_hz: f64,
    pub table: Vec<Complex64>,
}
impl Mixer {
    pub fn new(shift_hz: f64, input_rate_hz: u64) -> Self {
        let ratio = shift_hz / input_rate_hz as f64;
        let period = (1..=100_000u64)
            .find(|p| {
                let c = ratio * *p as f64;
                (c - c.round()).abs() < 1e-12
            })
            .expect("mixing frequency has no short integer period");
        let table = (0..period)
            .map(|m| Complex64::from_polar(1., 2. * PI * ratio * m as f64))
            .collect();
        Self { shift_hz, table }
    }
    #[inline]
    pub fn at(&self, absolute_index: u64) -> Complex64 {
        self.table[(absolute_index % self.table.len() as u64) as usize]
    }
}

/// Filter state shared by all frames.
pub struct Decimator {
    pub design: Design,
    pub mixer: Mixer,
    taps32: Vec<f32>,
}
impl Decimator {
    pub fn new(design: Design, mixer: Mixer) -> Self {
        let taps32 = design.taps.iter().map(|&t| t as f32).collect();
        Self {
            design,
            mixer,
            taps32,
        }
    }
    /// Valid output range (absolute output indices, half open) for one window
    /// starting at absolute input index g0 with n input samples.
    pub fn valid_outputs(&self, g0: u64, n: usize) -> std::ops::Range<u64> {
        let d = self.design.decimation;
        let h = self.design.half_length() as u64;
        if (n as u64) < 2 * h + 1 {
            return 0..0;
        }
        let lo = (g0 + h).div_ceil(d);
        let hi = (g0 + n as u64 - 1 - h) / d + 1;
        lo..hi.max(lo)
    }
    /// Mix the whole window, then produce the requested centred outputs.
    /// `iq` holds (I, Q) as f32 in input order; `work` is reused scratch.
    pub fn run(
        &self,
        g0: u64,
        iq: &[Complex32],
        outputs: std::ops::Range<u64>,
        work: &mut Vec<Complex32>,
    ) -> Vec<Complex32> {
        work.clear();
        work.extend(iq.iter().enumerate().map(|(j, x)| {
            let p = self.mixer.at(g0 + j as u64);
            Complex32::new(
                (x.re as f64 * p.re - x.im as f64 * p.im) as f32,
                (x.re as f64 * p.im + x.im as f64 * p.re) as f32,
            )
        }));
        let d = self.design.decimation;
        let h = self.design.half_length();
        let taps = &self.taps32;
        outputs
            .map(|k| {
                let c = (k * d - g0) as usize;
                let x = &work[c - h..=c + h];
                let (mut re, mut im) = (0f32, 0f32);
                for (t, v) in taps.iter().zip(x) {
                    re += t * v.re;
                    im += t * v.im;
                }
                Complex32::new(re, im)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn design() -> Design {
        Design::kaiser(16_000_000, 80, 80e3, 120e3, 90.)
    }
    #[test]
    fn kaiser_meets_band_edges() {
        let d = design();
        assert_eq!(d.taps.len() % 2, 1);
        assert_eq!(d.half_length() % 80, 0);
        assert!((d.response(0.) - 1.).abs() < 1e-12);
        for f in [10e3, 40e3, 80e3] {
            assert!((d.response(f) - 1.).abs() < 1e-4, "passband {f}");
        }
        assert!((20. * d.response(100e3).abs().log10() + 6.02).abs() < 0.1);
        for f in [120e3, 150e3, 300e3, 1e6, 6e6, 7.9e6] {
            assert!(20. * d.response(f).abs().log10() < -89., "stopband {f}");
        }
        let enbw = d.enbw_hz();
        // Kaiser transition rounding: ENBW slightly below the -6 dB width.
        assert!((185e3..200e3).contains(&enbw), "ENBW {enbw}");
    }
    #[test]
    fn tone_at_430_mhz_lands_at_dc_with_exact_timing() {
        // Receiver centred at 436 MHz: 430 MHz is a -6 MHz baseband tone.
        let d = design();
        let dec = Decimator::new(d, Mixer::new(6e6, 16_000_000));
        assert_eq!(dec.mixer.table.len(), 8);
        let g0: u64 = 1_795_215_601 * 16_000_000 + 6400 + 37; // arbitrary absolute start
        let n = 20_000;
        let f = -6e6 + 7e3;
        let x: Vec<Complex32> = (0..n)
            .map(|j| {
                // Integer offset from a whole second keeps f64 phase exact.
                let t = (g0 + j as u64 - 1_795_215_601 * 16_000_000) as f64 / 16e6;
                let ph = 2. * PI * f * t + 0.3;
                Complex32::new(ph.cos() as f32, ph.sin() as f32)
            })
            .collect();
        let r = dec.valid_outputs(g0, n);
        let y = dec.run(g0, &x, r.clone(), &mut Vec::new());
        assert_eq!(y.len() as u64, r.end - r.start);
        for (i, v) in y.iter().enumerate() {
            let k = r.start + i as u64;
            let t = (k * 80 - 1_795_215_601 * 16_000_000) as f64 / 16e6;
            // Mixer reference is the epoch; 6 MHz * whole seconds is integer cycles.
            let ph = 2. * PI * 7e3 * t + 0.3;
            let e = Complex64::from_polar(1., ph);
            assert!((v.re as f64 - e.re).abs() < 2e-4 && (v.im as f64 - e.im).abs() < 2e-4);
        }
        // An out-of-band tone (+150 kHz from 430 MHz) is suppressed.
        let x: Vec<Complex32> = (0..n)
            .map(|j| {
                let ph = 2. * PI * (-6e6 + 150e3) * j as f64 / 16e6;
                Complex32::new(ph.cos() as f32, ph.sin() as f32)
            })
            .collect();
        let y = dec.run(g0, &x, r, &mut Vec::new());
        assert!(y.iter().all(|v| v.norm() < 4e-5));
    }
    #[test]
    fn valid_outputs_need_full_support() {
        let dec = Decimator::new(design(), Mixer::new(6e6, 16_000_000));
        let h = dec.design.half_length() as u64;
        let r = dec.valid_outputs(800, 4000);
        assert_eq!(r.start * 80, 800 + h);
        assert!(r.end * 80 - 80 <= 800 + 4000 - 1 - h);
        assert_eq!(dec.valid_outputs(0, 100), 0..0);
    }
}
