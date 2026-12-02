//! Shared H+ transition coordinates as a cubic spline in time.
//!
//! Nodes are the normalized sigmoid coordinates [q0, q1] (`h_transition`)
//! estimated per 30 min window from all beams (`syisr_shared`), placed at the
//! window centres. A natural cubic spline through each coordinate gives the
//! value at any time; outside the node range the end values are held. The file
//! is JSON-in-HDF5 (`campaign::save`) with `utc_s`, `q0`, `q1`.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct HTimeSpline {
    pub utc_s: Vec<f64>,
    pub q0: Vec<f64>,
    pub q1: Vec<f64>,
    #[serde(default)]
    pub source: String,
}

fn second_derivatives(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut m = vec![0.; n];
    if n < 3 {
        return m;
    }
    let (mut c, mut d) = (vec![0.; n], vec![0.; n]);
    for i in 1..n - 1 {
        let (h0, h1) = (x[i] - x[i - 1], x[i + 1] - x[i]);
        let a = h0 / 6.;
        let b = (h0 + h1) / 3.;
        let cc = h1 / 6.;
        let r = (y[i + 1] - y[i]) / h1 - (y[i] - y[i - 1]) / h0;
        let den = b - a * c[i - 1];
        c[i] = cc / den;
        d[i] = (r - a * d[i - 1]) / den;
    }
    for i in (1..n - 1).rev() {
        m[i] = d[i] - c[i] * m[i + 1];
    }
    m
}

fn eval(x: &[f64], y: &[f64], m: &[f64], t: f64) -> f64 {
    let n = x.len();
    if n == 1 || t <= x[0] {
        return y[0];
    }
    if t >= x[n - 1] {
        return y[n - 1];
    }
    let i = x.partition_point(|v| *v <= t).saturating_sub(1).min(n - 2);
    let h = x[i + 1] - x[i];
    let (a, b) = ((x[i + 1] - t) / h, (t - x[i]) / h);
    a * y[i] + b * y[i + 1] + ((a * a * a - a) * m[i] + (b * b * b - b) * m[i + 1]) * h * h / 6.
}

impl HTimeSpline {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.utc_s.is_empty()
                && self.utc_s.len() == self.q0.len()
                && self.q0.len() == self.q1.len()
                && self.utc_s.windows(2).all(|w| w[1] > w[0]),
            "invalid H time spline"
        );
        Ok(())
    }
    /// Normalized coordinates [q0, q1] at UTC time `t`, clamped to [0, 1].
    pub fn at(&self, t: f64) -> [f64; 2] {
        let m0 = second_derivatives(&self.utc_s, &self.q0);
        let m1 = second_derivatives(&self.utc_s, &self.q1);
        [
            eval(&self.utc_s, &self.q0, &m0, t).clamp(0., 1.),
            eval(&self.utc_s, &self.q1, &m1, t).clamp(0., 1.),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spline_interpolates_nodes_and_is_smooth() {
        let s = HTimeSpline {
            utc_s: vec![0., 1800., 3600., 5400.],
            q0: vec![0.2, 0.4, 0.3, 0.5],
            q1: vec![0.5; 4],
            source: String::new(),
        };
        for (i, t) in s.utc_s.iter().enumerate() {
            assert!((s.at(*t)[0] - s.q0[i]).abs() < 1e-12);
        }
        let v = s.at(900.)[0];
        assert!(v > 0.2 && v < 0.5);
        assert_eq!(s.at(-100.)[0], 0.2);
    }
}
