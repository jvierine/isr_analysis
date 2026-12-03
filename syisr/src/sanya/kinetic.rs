//! Magnetized thermal Brownian response, in the same fluctuation and frequency
//! convention as the ion-line model. The stationary OU displacement is the
//! one used in lhw_ac/src/coulomb_ou.inc.rs (HPLA Memo 50).
use crate::sanya::config::Brownian;
use num_complex::Complex64 as C;
use std::{
    collections::VecDeque,
    f64::consts::TAU,
    sync::{Arc, Mutex},
};

const KB: f64 = 1.380649e-23;
const E: f64 = 1.602176634e-19;
const EPS: f64 = 8.8541878188e-12;
const ME: f64 = 9.1093837139e-31;
const AMU: f64 = 1.66053906892e-27;
const MASS: [f64; 7] = [
    ME,
    AMU,
    4. * AMU,
    16. * AMU,
    30. * AMU,
    32. * AMU,
    14. * AMU,
];

/// Double integral of the normalized velocity correlation. The series avoids
/// cancellation in the first time samples, including the parallel component.
fn displacement(rate: C, t: f64) -> f64 {
    let x = rate * t;
    if x.norm_sqr() < 0.001 {
        let mut term = C::new(t * t / 2., 0.);
        let mut sum = term;
        for j in 3..10 {
            term *= -x / j as f64;
            sum += term;
        }
        sum.re
    } else {
        ((x - 1. + (-x).exp()) / (rate * rate)).re
    }
}

type Response = Arc<Vec<C>>;
type CacheEntry = ((usize, u64, usize), Response);
pub struct Beam {
    config: Brownian,
    k: f64,
    b: f64,
    angles: Vec<(f64, f64)>,
    // Shared by cells using the same geometry. Keep only a few temperature
    // iterates. Density and drift changes can reuse these unit-density kernels.
    cache: Mutex<VecDeque<CacheEntry>>,
}
impl Beam {
    pub fn new(config: Brownian, k: f64, b: f64, alpha: f64) -> Self {
        let sigma = config.beam_fwhm_deg / (8. * 2_f64.ln()).sqrt();
        let (lo, hi) = (alpha - 4. * sigma, alpha + 4. * sigma);
        let mut edges = vec![lo, hi];
        if lo < 0. && hi > 0. {
            edges.insert(1, 0.);
        }
        // Split at k.B=0 so a single singular pencil ray never represents a
        // finite solid angle. Integrate the Gaussian power cut in aspect.
        let mut angles = Vec::new();
        for segment in edges.windows(2) {
            // Fixed quadrature order keeps the angular response continuous as the split moves.
            let n = config.angle_samples;
            // Concentrate rays at perpendicular, where the central bin changes
            // rapidly. Integrate with the Jacobian for this quadratic map.
            let closest = if segment[0].abs() < segment[1].abs() {
                segment[0]
            } else {
                segment[1]
            };
            let span = segment[0] + segment[1] - 2. * closest;
            for i in 0..n {
                let u = (i as f64 + 0.5) / n as f64;
                let a = closest + span * u * u;
                let da = 2. * span.abs() * u / n as f64;
                angles.push((
                    a.abs().to_radians(),
                    da * (-0.5 * ((a - alpha) / sigma).powi(2)).exp(),
                ));
            }
        }
        let sum: f64 = angles.iter().map(|x| x.1).sum();
        for x in &mut angles {
            x.1 /= sum;
        }
        Self {
            config,
            k,
            b,
            angles,
            cache: Mutex::new(VecDeque::new()),
        }
    }
    fn response(&self, species: usize, temp: f64, angle: usize, nf: usize) -> Response {
        let key = (species, temp.to_bits(), angle);
        if let Some((_, v)) = self
            .cache
            .lock()
            .unwrap()
            .iter()
            .find(|(id, v)| *id == key && v.len() >= nf)
        {
            return v.clone();
        }
        let (parallel, perp) = match species {
            0 => (self.config.electron_parallel_s, self.config.electron_perp_s),
            1 => (
                self.config.proton_collision_s,
                self.config.proton_collision_s,
            ),
            _ => (self.config.heavy_collision_s, self.config.heavy_collision_s),
        };
        let result = Arc::new(transform(
            self.k,
            self.b,
            self.angles[angle].0,
            MASS[species],
            temp,
            parallel,
            perp,
            self.config.step_hz,
            nf,
        ));
        let mut cache = self.cache.lock().unwrap();
        // Each native range cell owns a geometry. Bound its retained spectra
        // in bytes even when a caller refines the frequency grid.
        let limit = (4 * 1024 * 1024 / (nf * std::mem::size_of::<C>())).max(1);
        while cache.len() >= limit.min(self.angles.len() * 7 * 3) {
            cache.pop_front();
        }
        cache.push_back((key, result.clone()));
        result
    }

    /// Return bin-averaged PSD for a unit electron density multiplier. Sum the
    /// collective PSD over rays *after* forming each ray's dielectric response.
    pub fn spectrum(
        &self,
        f: &[f64],
        ti: f64,
        te: f64,
        velocity: f64,
        h: f64,
        he: f64,
        ne: f64,
        heavy: [f64; 4],
        h_ratio: f64,
        e_noise: bool,
    ) -> Vec<f64> {
        let df = f[1] - f[0];
        let ds = self.config.step_hz;
        let doppler = self.k * velocity / TAU;
        let nf = ((f[0].abs().max(f.last().unwrap().abs()) + doppler.abs() + df) / ds).ceil()
            as usize
            + 2;
        let remain = (1. - h) * (1. - he);
        let fractions = [
            1.,
            h,
            (1. - h) * he,
            remain * heavy[0],
            remain * heavy[1],
            remain * heavy[2],
            remain * heavy[3],
        ];
        let temps = [te, ti * h_ratio, ti, ti, ti, ti, ti];
        let mut fine = vec![0.; nf];
        for (a, &(_, weight)) in self.angles.iter().enumerate() {
            let species: Vec<_> = (0..7)
                .filter(|&s| fractions[s] > 0.)
                .map(|s| {
                    let susceptibility =
                        ne * fractions[s] * E * E / (EPS * KB * temps[s] * self.k * self.k);
                    (s, self.response(s, temps[s], a, nf), susceptibility)
                })
                .collect();
            for (j, v) in fine.iter_mut().enumerate() {
                let iw = C::new(0., TAU * j as f64 * ds);
                let (mut ce, mut ci) = (C::default(), C::default());
                let (mut qe, mut qi) = (0., 0.);
                for (s, r, scale) in &species {
                    let g = r[j];
                    let chi = (1. + iw * g) * scale;
                    if *s == 0 {
                        ce = chi;
                        qe = if e_noise { 2. * g.re } else { 0. };
                    } else {
                        ci += chi;
                        qi += 2. * fractions[*s] * g.re;
                    }
                }
                *v += weight * ((1. + ci).norm_sqr() * qe + ce.norm_sqr() * qi)
                    / (1. + ci + ce).norm_sqr();
            }
        }
        // Integrate the symmetric rest-frame spectrum at the shifted bin
        // edges. This conserves in-band power as a narrow peak crosses a bin.
        let mut cumulative = vec![0.; nf];
        for j in 1..nf {
            cumulative[j] = cumulative[j - 1] + ds * (fine[j - 1] + fine[j]) / 2.;
        }
        let integral = |x: f64| {
            let u = x.abs() / ds;
            let j = u.floor() as usize;
            let t = u - j as f64;
            x.signum() * (cumulative[j] + ds * t * (fine[j] + 0.5 * t * (fine[j + 1] - fine[j])))
        };
        f.iter()
            .enumerate()
            .map(|(i, &v)| {
                let l = v - doppler - if i == 0 { 0. } else { df / 2. };
                let r = v - doppler + if i + 1 == f.len() { 0. } else { df / 2. };
                (integral(r) - integral(l)) / (r - l)
            })
            .collect()
    }
}

// The causal Fourier integral of exp(-k_i k_j <dx_i dx_j>/2).
// A late-time envelope bounds gyro recurrences even if one sample is small.
// A zero-padded FFT and local cubic interpolation evaluate the uniform Hz grid.
fn transform(
    k: f64,
    b: f64,
    angle: f64,
    m: f64,
    temp: f64,
    par: f64,
    perp: f64,
    df: f64,
    nf: usize,
) -> Vec<C> {
    let v2 = KB * temp / m;
    let gyro = E * b / m;
    let zp = C::new(perp, -gyro);
    let za = C::new(par, 0.);
    let a = v2 * (k * angle.sin()).powi(2);
    let q = v2 * (k * angle.cos()).powi(2);
    let mut tail = 1e-7;
    loop {
        let lower = ((zp * tail - 1.) / (zp * zp)).re - (-perp * tail).exp() / zp.norm_sqr();
        if a * displacement(za, tail) + q * lower > 32. {
            break;
        }
        tail *= 2.;
    }
    let max_freq = ((nf as f64 * df) / 100000.).ceil() * 100000.;
    let dt = (0.16 / (gyro + k * v2.sqrt() + TAU * max_freq)).min(0.5e-6);
    let used = (tail / dt).ceil() as usize;
    // A sub-degree ray with long phase memory may need many gyroperiods.
    // Fold the samples modulo an FFT period which puts every requested Hz
    // bin on-grid. This bounds the FFT allocation independently of the tail.
    let nfull = ((1. / (df * dt)).ceil() as usize).next_power_of_two();
    let n = (used.saturating_mul(8).max(16))
        .next_power_of_two()
        .min(nfull);
    let dt = if n == nfull { 1. / (df * n as f64) } else { dt };
    let used = (tail / dt).ceil() as usize;
    let mut buf = vec![C::default(); n];
    for j in 0..used {
        let t = j as f64 * dt;
        buf[j % n].re += (-a * displacement(za, t) - q * displacement(zp, t)).exp();
    }
    buf[0].re -= 0.5;
    rustfft::FftPlanner::<f64>::new()
        .plan_fft_inverse(n)
        .process(&mut buf);
    (0..nf)
        .map(|j| {
            let w = TAU * j as f64 * df;
            let u = j as f64 * df * (n as f64 * dt);
            let l = u.floor() as usize;
            let t = u - l as f64;
            let y = [
                buf[(l + n - 1) % n],
                buf[l % n],
                buf[(l + 1) % n],
                buf[(l + 2) % n],
            ];
            let g = y[0] * (-t * (t - 1.) * (t - 2.) / 6.)
                + y[1] * ((t + 1.) * (t - 1.) * (t - 2.) / 2.)
                - y[2] * ((t + 1.) * t * (t - 2.) / 2.)
                + y[3] * ((t + 1.) * t * (t - 1.) / 6.);
            // Euler--Maclaurin endpoint correction for the causal half integral.
            g * dt + C::new(0., w * dt * dt / 12.)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reference() -> Brownian {
        Brownian {
            beam_fwhm_deg: 1.,
            angle_samples: 8,
            step_hz: 5.,
            electron_parallel_s: 194.9851276373333,
            electron_perp_s: 332.8604336213333,
            heavy_collision_s: 0.7819798028318682,
            proton_collision_s: 11.6375,
        }
    }
    #[test]
    fn beam_and_frequency_refinement_at_zero_and_one_degree() {
        let recipe: crate::sanya::config::Analysis =
            serde_json::from_str(include_str!("../../sanya/config/ac-joint.json")).unwrap();
        let model = recipe.brownian.unwrap();
        let k = 2. * TAU * recipe.radar_hz / 299792458.;
        for angle in [0., 1.] {
            let f: Vec<_> = (-100..=100).map(|i| i as f64 * 500.).collect();
            let eval = |m: Brownian| {
                Beam::new(m, k, 4e-5, angle).spectrum(
                    &f,
                    1000.,
                    2000.,
                    0.,
                    0.05,
                    0.,
                    3e11,
                    [1., 0., 0., 0.],
                    1.,
                    true,
                )
            };
            let base = eval(model.clone());
            let mut fine = model.clone();
            fine.angle_samples *= 2;
            fine.step_hz /= 2.;
            let fine = eval(fine);
            let l1 = base
                .iter()
                .zip(&fine)
                .map(|(x, y)| (x - y).abs())
                .sum::<f64>()
                / fine.iter().sum::<f64>();
            let center = (base[100] / fine[100] - 1.).abs();
            eprintln!("aspect {angle} deg: relative L1 {l1:.5}, center bin {center:.5}");
            assert!(l1 < 0.03 && center < 0.05, "refine finite beam quadrature");
        }
    }
    #[test]
    fn recovered_archived_magnetized_oxygen_spectrum() {
        let mut beam = Beam::new(
            reference(),
            2. * TAU * 430e6 / 299792458.,
            0.00004008014434473824,
            0.25,
        );
        beam.angles = vec![(0.25_f64.to_radians(), 1.)];
        let freq: Vec<_> = (-24..=24).map(|j| j as f64 * 500.).collect();
        let s = beam.spectrum(
            &freq,
            500.,
            500.,
            0.,
            0.,
            0.,
            4e10,
            [1., 0., 0., 0.],
            1.,
            true,
        );
        // 500 Hz averages of the independent 5 Hz HPLA composition sweep,
        // bin-test-5.0.h5, row 1. This comparison includes absolute power.
        for (i, expected) in [
            (0, 0.0001552333199197792),
            (1, 0.00014355967042335547),
            (4, 4.2179211416808916e-5),
            (10, 8.145585442712715e-8),
        ] {
            assert!(
                (s[24 + i] / expected - 1.).abs() < 0.003,
                "offset {}: {} vs {}",
                i,
                s[24 + i],
                expected
            );
        }
    }
    #[test]
    fn finite_beam_perpendicular_mass_doppler_and_error_channels() {
        use crate::theory::Theory;
        let k = 2. * TAU * 430.2e6 / 299792458.;
        let mut m = reference();
        m.step_hz = 25.;
        m.angle_samples = 4;
        let t = Theory::with_model(40000., 0., k, 500., Some(m)).unwrap();
        let (s, mass) = t.spectrum_with_mass(900., 1600., 0., 0.1, 0., 3e11);
        assert!(mass.is_finite() && mass > 0.);
        assert!(s.iter().all(|v| v.is_finite() && *v >= 0.));
        assert!((s.windows(2).map(|w| (w[0] + w[1]) * 250.).sum::<f64>() - 1.).abs() < 1e-11);
        let (shift, _) = t.spectrum_with_mass(900., 1600., 500. * TAU / k, 0.1, 0., 3e11);
        let center = s.len() / 2;
        assert!((shift[center + 1] / s[center] - 1.).abs() < 0.0001);
        let d = t.physical_channels_ad(900., 1600., 0., 0.1, 0., 3e11, 1., 300., 1.);
        assert!(d.len() == 7 && d.iter().flatten().all(|v| v.is_finite()));
        assert!((d[0][center] / (s[center] * mass * 3e11 / 300f64.powi(2)) - 1.).abs() < 1e-8);
    }
}
