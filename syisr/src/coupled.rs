//! Range-coupled H+/He+/O+ profile fitting in measured complex-product space.
//! Amplitude is uncalibrated; density controls Debye shape only. No ACF inversion.
use crate::theory::Theory;
use anyhow::{ensure, Result};
use nalgebra::{DMatrix as M, DVector as V};
use num_complex::Complex64 as C;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Serialize, Deserialize)]
pub struct Product {
    pub value: [f64; 2],
    pub sigma: [f64; 2],
}
#[derive(Clone)]
pub struct Term {
    /// Optional proportional-kernel identity and weight, for exact lag reuse.
    pub reuse: Option<(usize, f64)>,
    pub measurement: usize,
    /// Shared, read-only response kernel: identical kernels (e.g. native gates at
    /// the same lag and source offset) point to one allocation.
    pub kernel: Arc<[C]>,
}
pub struct Cell {
    pub theory: Arc<Theory>,
    /// Optional prescribed Debye-shape density for this physical range cell.
    pub shape_density_m3: Option<f64>,
    /// When set, control amplitude is Ne/1e11; tuple is empirical gain, range km, H taper.
    pub density_calibration: Option<(f64, f64, f64)>,
    pub knot_weights: Vec<(usize, f64)>,
    /// Optional independent H-only spline basis; all other fields use knot_weights.
    pub h_knot_weights: Option<Vec<(usize, f64)>>,
    pub composition: Option<(Arc<crate::h_transition::Shape>, f64)>,
    pub terms: Vec<Term>,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct CoordinatePrior {
    pub coefficients: Vec<(usize, f64)>,
    pub mean: f64,
    pub sigma: f64,
    pub delta: f64,
}
pub struct Problem {
    pub coordinate_priors: Vec<CoordinatePrior>,
    pub frequency_hz: Vec<f64>,
    pub radar_frequency_hz: f64,
    pub shape_density_m3: f64,
    pub cells: Vec<Cell>,
    pub products: Vec<Product>,
    pub knot_count: usize,
    pub background_basis: Vec<C>,
    pub background_sigma: f64,
}
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Node {
    pub power_adu2: f64,
    pub ti_k: f64,
    pub te_k: f64,
    pub velocity_m_s: f64,
    pub h_fraction: f64,
    pub he_fraction: f64,
    pub o_fraction: f64,
}
#[derive(Serialize, Deserialize)]
pub struct Fit {
    pub status: String,
    pub iterations: usize,
    pub chi_square: f64,
    pub degrees_of_freedom: usize,
    pub reduced_chi_square: f64,
    pub nodes: Vec<Node>,
    /// Node-major: power, Ti, Te, velocity, H fraction, He/(1-H).
    /// Last entry is not the marginal error of total He fraction.
    pub conditional_standard_error: Vec<Option<f64>>,
    pub transformed_covariance: Option<Vec<f64>>,
    pub predicted: Vec<[f64; 2]>,
    pub standardized_residual: Vec<[f64; 2]>,
    pub objective_history: Vec<f64>,
    pub active_bounds: Vec<usize>,
    pub normalized_gradient: f64,
    pub uncertainty: String,
}
fn bound(field: usize) -> (f64, f64) {
    match field {
        0 => (-24., 24.),
        1 => (0.15f64.ln(), 6f64.ln()),
        2 => (0.15f64.ln(), 12f64.ln()),
        3 => (-2., 2.),
        4 | 5 => (0., 1.),
        _ => unreachable!(),
    }
}
fn node(p: &[f64]) -> Node {
    let h = p[4];
    let he = (1. - h) * p[5];
    Node {
        power_adu2: p[0].exp(),
        ti_k: 1000. * p[1].exp(),
        te_k: 1000. * p[2].exp(),
        velocity_m_s: 1000. * p[3],
        h_fraction: h,
        he_fraction: he,
        o_fraction: 1. - h - he,
    }
}
pub fn encode(nodes: &[Node]) -> V<f64> {
    V::from_iterator(
        nodes.len() * 6,
        nodes.iter().flat_map(|n| {
            [
                n.power_adu2.ln(),
                (n.ti_k / 1000.).ln(),
                (n.te_k / 1000.).ln(),
                n.velocity_m_s / 1000.,
                n.h_fraction,
                if n.h_fraction < 1. {
                    n.he_fraction / (1. - n.h_fraction)
                } else {
                    0.
                },
            ]
        }),
    )
}
impl Problem {
    fn local(&self, x: &V<f64>, cell: &Cell) -> [f64; 6] {
        let mut p = [0.; 6];
        for &(k, w) in &cell.knot_weights {
            for f in 0..6 {
                if !((f == 4 && (cell.h_knot_weights.is_some() || cell.composition.is_some()))
                    || (f == 5 && cell.composition.is_some()))
                {
                    p[f] += w * x[6 * k + f];
                }
            }
        }
        if let Some(weights) = cell
            .h_knot_weights
            .as_ref()
            .filter(|_| cell.composition.is_none())
        {
            p[4] = weights.iter().map(|(k, w)| w * x[6 * k + 4]).sum();
        }
        if let Some((shape, z)) = &cell.composition {
            p[4] = shape.evaluate(*z, [x[4], x[10]]).0;
            p[5] = crate::h_transition::helium(*z, [x[17], x[23], x[29]]).0;
        }
        p
    }
    fn spectrum(
        &self,
        theory: &Theory,
        p: &[f64; 6],
        density: f64,
        physical: Option<(f64, f64, f64)>,
    ) -> Result<Vec<f64>> {
        if let Some((gain, range, hweight)) = physical {
            let n = node(p);
            let ne = n.power_adu2 * 1e11;
            let (s, mass) = theory.spectrum_with_mass(
                n.ti_k,
                n.te_k,
                n.velocity_m_s,
                n.h_fraction * hweight,
                p[5] * hweight,
                ne,
            );
            return Ok(s
                .into_iter()
                .map(|v| v * ne * mass / (gain * range * range))
                .collect());
        }
        let n = node(p);
        let s = theory.spectrum(
            n.ti_k,
            n.te_k,
            n.velocity_m_s,
            n.h_fraction,
            if n.h_fraction < 1. {
                n.he_fraction / (1. - n.h_fraction)
            } else {
                0.
            },
            density,
        );
        let integral: f64 = s
            .windows(2)
            .zip(self.frequency_hz.windows(2))
            .map(|(s, f)| 0.5 * (s[0] + s[1]) * (f[1] - f[0]))
            .sum();
        ensure!(integral > 0. && integral.is_finite(), "bad spectral mass");
        Ok(s.into_iter().map(|v| v * n.power_adu2 / integral).collect())
    }
    /// Linearized response of the four physical single-gate outputs to a
    /// change in each standardized observed lag component.
    pub fn single_gate_influence(&self, fit: &Fit, tied: bool, whitening: Option<&M<f64>>) -> Result<Option<Vec<[f64; 4]>>> {
        ensure!(self.knot_count == 1 && fit.nodes.len() == 1, "Expected one fitted gate");
        let Some(c) = &fit.transformed_covariance else { return Ok(None) };
        let c = M::from_column_slice(6, 6, c);
        let (_, mut j) = self.evaluate(&encode(&fit.nodes), true)?;
        if tied {
            for row in 0..j.nrows() {
                j[(row, 1)] += j[(row, 2)];
                j[(row, 2)] = 0.;
            }
        }
        if let Some(w) = whitening {
            j = w.transpose() * (w * j);
        }
        let n = &fit.nodes[0];
        let units = [n.power_adu2, n.ti_k, n.te_k, 1000.];
        Ok(Some((0..2 * self.products.len()).map(|r| {
            std::array::from_fn(|p| units[p] * (0..6).map(|k| c[(p, k)] * j[(r, k)]).sum::<f64>())
        }).collect()))
    }

    pub fn evaluate(&self, x: &V<f64>, derivatives: bool) -> Result<(V<f64>, M<f64>)> {
        let (r, j) = self.evaluate_backend(
            x,
            derivatives,
            std::env::var_os("SYISR_FAST_JOINT").is_some(),
            std::env::var_os("SYISR_AUTODIFF_JOINT").is_some(),
        )?;
        Ok(self.append_priors(x, r, j, derivatives))
    }
    /// Gaussian linear coordinate priors as extra residual rows,
    /// (sum_i c_i x_i - mean) / sigma; `delta` is not used here. Problems
    /// without priors are unchanged.
    fn append_priors(&self, x: &V<f64>, r: V<f64>, j: M<f64>, derivatives: bool) -> (V<f64>, M<f64>) {
        if self.coordinate_priors.is_empty() {
            return (r, j);
        }
        let (n, np) = (r.len(), self.coordinate_priors.len());
        let mut r2 = V::zeros(n + np);
        r2.rows_mut(0, n).copy_from(&r);
        for (k, p) in self.coordinate_priors.iter().enumerate() {
            r2[n + k] = (p.coefficients.iter().map(|(i, c)| x[*i] * c).sum::<f64>() - p.mean) / p.sigma;
        }
        if !derivatives || j.nrows() != n {
            return (r2, j);
        }
        let mut j2 = M::zeros(n + np, j.ncols());
        j2.rows_mut(0, n).copy_from(&j);
        for (k, p) in self.coordinate_priors.iter().enumerate() {
            for (i, c) in &p.coefficients {
                j2[(n + k, *i)] += c / p.sigma;
            }
        }
        (r2, j2)
    }
    /// Exact physical model with reference or checked analytic/batched derivatives.
    pub fn evaluate_mode(
        &self,
        x: &V<f64>,
        derivatives: bool,
        fast: bool,
    ) -> Result<(V<f64>, M<f64>)> {
        self.evaluate_backend(x, derivatives, fast, false)
    }
    pub fn evaluate_autodiff(&self, x: &V<f64>, derivatives: bool) -> Result<(V<f64>, M<f64>)> {
        self.evaluate_backend(x, derivatives, false, true)
    }
    fn evaluate_backend(
        &self,
        x: &V<f64>,
        derivatives: bool,
        fast: bool,
        ad: bool,
    ) -> Result<(V<f64>, M<f64>)> {
        ensure!(
            !ad || self.cells.iter().all(|c| c.density_calibration.is_some()),
            "AD requires physically calibrated source cells"
        );
        ensure!(
            x.len() == 6 * self.knot_count && x.iter().all(|v| v.is_finite()),
            "composition parameter dimensions"
        );
        ensure!(
            !fast || self.cells.iter().all(|c| c.composition.is_none()),
            "analytic fast path is not validated for global H/He composition"
        );
        let pieces = self
            .cells
            .par_iter()
            .map(|cell| -> Result<_> {
                let p = self.local(x, cell);
                if ad || fast || std::env::var_os("SYISR_FUSED_JOINT").is_some() {
                    if let Some((gain, range, hw)) = cell.density_calibration {
                        let mut channels = if derivatives && ad {
                            cell.theory.physical_channels_ad(
                                1000. * p[1].exp(),
                                1000. * p[2].exp(),
                                1000. * p[3],
                                p[4] * hw,
                                p[5] * hw,
                                p[0].exp() * 1e11,
                                gain,
                                range,
                                hw,
                            )
                        } else if derivatives && !fast {
                            let mut channels = vec![self.spectrum(
                                &cell.theory,
                                &p,
                                1e11,
                                cell.density_calibration,
                            )?];
                            for f in 0..if cell.composition.is_some() { 6 } else { 5 } {
                                if (f == 4 || f == 5) && hw == 0. {
                                    channels.push(vec![0.; self.frequency_hz.len()]);
                                    continue;
                                }
                                let e = 1e-4;
                                let (lo, hi) = bound(f);
                                let mut a = p;
                                let mut b = p;
                                a[f] = (p[f] + e).min(hi);
                                b[f] = (p[f] - e).max(lo);
                                let sa = self.spectrum(
                                    &cell.theory,
                                    &a,
                                    1e11,
                                    cell.density_calibration,
                                )?;
                                let sb = self.spectrum(
                                    &cell.theory,
                                    &b,
                                    1e11,
                                    cell.density_calibration,
                                )?;
                                channels.push(
                                    sa.iter()
                                        .zip(sb)
                                        .map(|(a, b)| (a - b) / a_span(p[f], e, lo, hi))
                                        .collect(),
                                );
                            }
                            channels
                        } else if derivatives {
                            cell.theory.physical_channels(
                                1000. * p[1].exp(),
                                1000. * p[2].exp(),
                                1000. * p[3],
                                p[4] * hw,
                                p[0].exp() * 1e11,
                                gain,
                                range,
                                hw,
                            )
                        } else {
                            vec![self.spectrum(&cell.theory, &p, 1e11, cell.density_calibration)?]
                        };
                        if derivatives {
                            channels.truncate(if cell.composition.is_some() {
                                if hw == 0. {
                                    5
                                } else {
                                    7
                                }
                            } else {
                                if hw == 0. {
                                    5
                                } else {
                                    6
                                }
                            });
                        }
                        let mut pred = vec![C::default(); cell.terms.len()];
                        let mut deriv = if derivatives {
                            vec![vec![C::default(); cell.terms.len()]; 6]
                        } else {
                            vec![]
                        };
                        let groups = cell
                            .terms
                            .iter()
                            .filter_map(|t| t.reuse.map(|v| v.0))
                            .max()
                            .map_or(0, |x| x + 1);
                        let mut cache: Vec<Option<[C; 7]>> = vec![None; groups];
                        for (j, t) in cell.terms.iter().enumerate() {
                            let mut values = [C::default(); 7];
                            if let Some((group, weight)) = t.reuse.filter(|(_, w)| *w > 0.) {
                                if let Some(base) = cache[group] {
                                    values = base.map(|x| x * weight);
                                } else {
                                    crate::response_dot::fused_into(
                                        &t.kernel,
                                        &channels,
                                        &mut values[..channels.len()],
                                    );
                                    cache[group] = Some(values.map(|x| x / weight));
                                }
                            } else {
                                crate::response_dot::fused_into(
                                    &t.kernel,
                                    &channels,
                                    &mut values[..channels.len()],
                                );
                            }
                            pred[j] = values[0];
                            if derivatives {
                                for f in 0..channels.len() - 1 {
                                    deriv[f][j] = values[f + 1];
                                }
                            }
                        }
                        return Ok((pred, deriv));
                    }
                }
                let spectrum = self.spectrum(
                    &cell.theory,
                    &p,
                    cell.shape_density_m3.unwrap_or(self.shape_density_m3),
                    cell.density_calibration,
                )?;
                let pred: Vec<C> = cell
                    .terms
                    .iter()
                    .map(|t| t.kernel.iter().zip(&spectrum).map(|(a, b)| *a * *b).sum())
                    .collect();
                let mut deriv = vec![];
                if derivatives {
                    for f in 0..6 {
                        if cell.density_calibration.is_some_and(|(_, _, w)| {
                            (f == 5 && cell.composition.is_none())
                                || ((f == 4 || f == 5) && w == 0.)
                        }) {
                            deriv.push(vec![C::default(); cell.terms.len()]);
                            continue;
                        }
                        let eps = 1e-4;
                        let (lo, hi) = bound(f);
                        let mut a = p;
                        let mut b = p;
                        a[f] = (p[f] + eps).min(hi);
                        b[f] = (p[f] - eps).max(lo);
                        let sa = self.spectrum(
                            &cell.theory,
                            &a,
                            cell.shape_density_m3.unwrap_or(self.shape_density_m3),
                            cell.density_calibration,
                        )?;
                        let sb = self.spectrum(
                            &cell.theory,
                            &b,
                            cell.shape_density_m3.unwrap_or(self.shape_density_m3),
                            cell.density_calibration,
                        )?;
                        let ds: Vec<_> = sa
                            .iter()
                            .zip(sb)
                            .map(|(a, b)| (a - b) / (a_span(p[f], eps, lo, hi)))
                            .collect();
                        let d: Vec<C> = cell
                            .terms
                            .iter()
                            .map(|t| t.kernel.iter().zip(&ds).map(|(a, b)| *a * *b).sum())
                            .collect();
                        deriv.push(d);
                    }
                }
                Ok((pred, deriv))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut prediction = V::zeros(self.products.len() * 2 + 1);
        let mut jac = M::zeros(
            self.products.len() * 2 + 1,
            if derivatives { x.len() } else { 0 },
        );
        for (cell, (pred, deriv)) in self.cells.iter().zip(pieces) {
            // All lag and gate contributions from one source cell share its composition.
            let composition_derivatives = cell.composition.as_ref().filter(|_| derivatives).map(|(shape, z)| {
                let (_, dh) = shape.evaluate(*z, [x[4], x[10]]);
                let (_, dhe) = crate::h_transition::helium(*z, [x[17], x[23], x[29]]);
                (dh, dhe)
            });
            for (j, t) in cell.terms.iter().enumerate() {
                let m = t.measurement;
                prediction[2 * m] += pred[j].re;
                prediction[2 * m + 1] += pred[j].im;
                if derivatives {
                    for &(k, w) in &cell.knot_weights {
                        for f in 0..6 {
                            if !((f == 4
                                && (cell.h_knot_weights.is_some() || cell.composition.is_some()))
                                || (f == 5 && cell.composition.is_some()))
                            {
                                jac[(2 * m, 6 * k + f)] += w * deriv[f][j].re;
                                jac[(2 * m + 1, 6 * k + f)] += w * deriv[f][j].im;
                            }
                        }
                    }
                    if let Some((dh, dhe)) = composition_derivatives {
                        for (column, w) in [(4, dh[0]), (10, dh[1])] {
                            jac[(2 * m, column)] += w * deriv[4][j].re;
                            jac[(2 * m + 1, column)] += w * deriv[4][j].im;
                        }
                        for (column, w) in [(17, dhe[0]), (23, dhe[1]), (29, dhe[2])] {
                            jac[(2 * m, column)] += w * deriv[5][j].re;
                            jac[(2 * m + 1, column)] += w * deriv[5][j].im;
                        }
                    }
                    if let Some(weights) = cell
                        .h_knot_weights
                        .as_ref()
                        .filter(|_| cell.composition.is_none())
                    {
                        for &(k, w) in weights {
                            jac[(2 * m, 6 * k + 4)] += w * deriv[4][j].re;
                            jac[(2 * m + 1, 6 * k + 4)] += w * deriv[4][j].im;
                        }
                    }
                }
            }
        }
        // Profile one shared complex-background amplitude against its independent prior.
        let mut den = self.background_sigma.powi(-2);
        let mut num = 0.;
        let mut derivative = V::zeros(x.len());
        for (i, p) in self.products.iter().enumerate() {
            for c in 0..2 {
                let b = [self.background_basis[i].re, self.background_basis[i].im][c];
                let w = p.sigma[c].powi(-2);
                den += w * b * b;
                num += w * b * (p.value[c] - prediction[2 * i + c]);
                if derivatives {
                    for k in 0..x.len() {
                        derivative[k] -= w * b * jac[(2 * i + c, k)];
                    }
                }
            }
        }
        let adjustment = num / den;
        derivative /= den;
        for i in 0..self.products.len() {
            for c in 0..2 {
                let b = [self.background_basis[i].re, self.background_basis[i].im][c];
                prediction[2 * i + c] += adjustment * b;
                if derivatives {
                    for k in 0..x.len() {
                        jac[(2 * i + c, k)] += b * derivative[k];
                    }
                }
            }
        }
        let last = self.products.len() * 2;
        prediction[last] = adjustment / self.background_sigma;
        if derivatives {
            for k in 0..x.len() {
                jac[(last, k)] = derivative[k] / self.background_sigma;
            }
        }
        for (i, p) in self.products.iter().enumerate() {
            for c in 0..2 {
                prediction[2 * i + c] = (prediction[2 * i + c] - p.value[c]) / p.sigma[c];
                if derivatives {
                    jac.row_mut(2 * i + c).scale_mut(1. / p.sigma[c]);
                }
            }
        }
        Ok((prediction, jac))
    }
    pub fn solve(
        &self,
        initial: &[Node],
        max_iterations: usize,
        fixed: &[(usize, f64)],
    ) -> Result<Fit> {
        self.solve_with_tolerance(initial, max_iterations, fixed, 1e-3)
    }
    /// Optimizer score tolerance in local conditional-curvature standard errors.
    pub fn solve_with_tolerance(
        &self,
        initial: &[Node],
        max_iterations: usize,
        fixed: &[(usize, f64)],
        score_tolerance: f64,
    ) -> Result<Fit> {
        self.solve_with_temperature_constraint(initial, max_iterations, fixed, score_tolerance, false)
    }

    /// For a single gate, estimate a shared temperature when the data cannot
    /// resolve the electron and ion temperatures independently.
    pub fn solve_with_temperature_constraint(
        &self,
        initial: &[Node],
        max_iterations: usize,
        fixed: &[(usize, f64)],
        score_tolerance: f64,
        equal_temperatures: bool,
    ) -> Result<Fit> {
        self.solve_whitened(initial, max_iterations, fixed, score_tolerance, equal_temperatures, None)
    }

    /// Whiten the standardized residuals and Jacobian using a fixed factor.
    pub fn solve_whitened(
        &self,
        initial: &[Node],
        max_iterations: usize,
        fixed: &[(usize, f64)],
        score_tolerance: f64,
        equal_temperatures: bool,
        whitening: Option<&M<f64>>,
    ) -> Result<Fit> {
        ensure!(
            !equal_temperatures
                || (self.knot_count == 1 && fixed.iter().all(|&(i, _)| i != 1 && i != 2)),
            "Shared temperature requires a single gate without fixed temperature coordinates"
        );
        let evaluate = |x: &V<f64>, derivatives| -> Result<_> {
            let (r, mut j) = self.evaluate(x, derivatives)?;
            if derivatives && equal_temperatures {
                for row in 0..j.nrows() {
                    j[(row, 1)] += j[(row, 2)];
                    j[(row, 2)] = 0.;
                }
            }
            if let Some(w) = whitening {
                ensure!(w.nrows() == r.len() && w.ncols() == r.len(), "Invalid whitening shape");
                Ok((w * r, if derivatives { w * j } else { j }))
            } else {
                Ok((r, j))
            }
        };
        ensure!(
            score_tolerance.is_finite() && score_tolerance > 0. && score_tolerance <= 0.1,
            "invalid optimizer tolerance"
        );
        ensure!(
            initial.len() == self.knot_count
                && self
                    .products
                    .iter()
                    .all(|p| p.sigma.iter().all(|s| s.is_finite() && *s > 0.)),
            "invalid fit input"
        );
        ensure!(
            self.frequency_hz.len() > 1
                && self
                    .frequency_hz
                    .windows(2)
                    .all(|f| f[0].is_finite() && f[1].is_finite() && f[1] > f[0]),
            "invalid frequency grid"
        );
        ensure!(
            self.cells.iter().all(|c| !c.knot_weights.is_empty()
                && c.knot_weights
                    .iter()
                    .all(|&(k, w)| k < self.knot_count && w.is_finite() && w >= 0.)
                && (c.knot_weights.iter().map(|(_, w)| w).sum::<f64>() - 1.).abs() < 1e-10
                && c.h_knot_weights
                    .as_ref()
                    .is_none_or(|weights| !weights.is_empty()
                        && weights
                            .iter()
                            .all(|(k, w)| *k < self.knot_count && w.is_finite() && *w >= 0.)
                        && (weights.iter().map(|(_, w)| w).sum::<f64>() - 1.).abs() < 1e-10)
                && c.terms.iter().all(|t| t.measurement < self.products.len()
                    && t.kernel.len() == self.frequency_hz.len())),
            "invalid response or knot weights"
        );
        ensure!(
            fixed.iter().all(|&(i, v)| i < 6 * self.knot_count
                && v.is_finite()
                && v >= bound(i % 6).0
                && v <= bound(i % 6).1),
            "invalid fixed parameter"
        );
        let mut x = encode(initial);
        for &(i, v) in fixed {
            x[i] = v;
        }
        if equal_temperatures {
            x[2] = x[1];
        }
        let (mut r, mut j) = evaluate(&x, true)?;
        let mut cost = r.norm_squared();
        let mut hist = vec![cost];
        let mut lambda = 1e-3;
        let mut status = "not_converged";
        let mut iterations = 0;
        let mut ng = f64::INFINITY;
        for it in 0..max_iterations {
            iterations = it + 1;
            let mut h = j.transpose() * &j;
            let mut g = j.transpose() * &r;
            let mut blocked = vec![false; x.len()];
            for i in 0..x.len() {
                let (lo, hi) = bound(i % 6);
                blocked[i] = fixed.iter().any(|&(k, _)| k == i)
                    || h[(i, i)] < 1e-20
                    || (x[i] <= lo + 1e-8 && g[i] > 0.)
                    || (x[i] >= hi - 1e-8 && g[i] < 0.);
            }
            ng = (0..x.len())
                .filter(|&i| !blocked[i])
                .map(|i| g[i].abs() / h[(i, i)].sqrt().max(1e-12))
                .fold(0., f64::max);
            if std::env::var_os("SYISR_JOINT_PROGRESS").is_some() && it % 10 == 0 {
                eprintln!("JOINT_ITER {it} Q={cost:.6e} gradient={ng:.4e}");
            }
            if ng < score_tolerance {
                status = "converged";
                break;
            }
            for i in 0..x.len() {
                h[(i, i)] += lambda * h[(i, i)].max(1e-10);
                if blocked[i] {
                    for k in 0..x.len() {
                        h[(i, k)] = 0.;
                        h[(k, i)] = 0.;
                    }
                    h[(i, i)] = 1.;
                    g[i] = 0.;
                }
            }
            let Some(chol) = h.cholesky() else {
                lambda *= 10.;
                continue;
            };
            let mut step = chol.solve(&(-g));
            if self.cells.iter().any(|c| c.density_calibration.is_some()) {
                // A weak halo/composition coordinate must not throttle every
                // identifiable field in the joint profile. Project individual
                // transformed coordinates; accept only if the exact cost falls.
                for i in 0..step.len() {
                    let radius = match i % 6 {
                        0 => 0.5,
                        1 | 2 => 0.3,
                        3 => 0.25,
                        _ => 0.15,
                    };
                    step[i] = step[i].clamp(-radius, radius);
                }
            } else if step.amax() > 1. {
                step /= step.amax();
            }
            let mut candidate = &x + step;
            for i in 0..x.len() {
                let (lo, hi) = bound(i % 6);
                candidate[i] = candidate[i].clamp(lo, hi);
            }
            for &(i, v) in fixed {
                candidate[i] = v;
            }
            if equal_temperatures {
                candidate[2] = candidate[1];
            }
            let (nr, _) = evaluate(&candidate, false)?;
            let nc = nr.norm_squared();
            if nc < cost {
                let change = (&candidate - &x).amax();
                let improvement = cost - nc;
                x = candidate;
                cost = nc;
                hist.push(cost);
                (r, j) = evaluate(&x, true)?;
                lambda = (lambda / 3.).max(1e-10);
                if change < 1e-6 && improvement < 1e-10 * cost.max(1.) {
                    status = "converged_small_step";
                    break;
                }
            } else {
                lambda *= 8.;
                if lambda > 1e15 {
                    status = "stalled";
                    break;
                }
            }
        }
        let active: Vec<_> = (0..x.len())
            .filter(|&i| {
                let (lo, hi) = bound(i % 6);
                x[i] <= lo + 1e-6 || x[i] >= hi - 1e-6
            })
            .collect();
        let h = j.transpose() * &j;
        // Curvature is conditional on fixed and active-bound coordinates.
        let free: Vec<_> = (0..x.len())
            .filter(|i| {
                !active.contains(i) && !fixed.iter().any(|&(k, _)| k == *i) && h[(*i, *i)] > 1e-20
            })
            .collect();
        let sub = M::from_fn(free.len(), free.len(), |i, j| h[(free[i], free[j])]);
        let mut cov = sub
            .cholesky()
            .map(|c| c.inverse())
            .filter(|c| c.iter().all(|v| v.is_finite()))
            .map(|c| {
                let mut full = M::zeros(x.len(), x.len());
                for (i, &a) in free.iter().enumerate() {
                    for (j, &b) in free.iter().enumerate() {
                        full[(a, b)] = c[(i, j)];
                    }
                }
                full
            });
        let mut se: Vec<_> = (0..x.len())
            .map(|i| {
                if !free.contains(&i) {
                    None
                } else {
                    cov.as_ref().map(|c| {
                        c[(i, i)].sqrt()
                            * match i % 6 {
                                0 => x[i].exp(),
                                1 | 2 => 1000. * x[i].exp(),
                                3 => 1000.,
                                _ => 1.,
                            }
                    })
                }
            })
            .collect();
        if equal_temperatures {
            se[2] = se[1];
            if let Some(c) = &mut cov {
                for i in 0..x.len() {
                    c[(2, i)] = c[(1, i)];
                    c[(i, 2)] = c[(i, 1)];
                }
                c[(2, 2)] = c[(1, 1)];
            }
        }
        let dof = (self
            .products
            .iter()
            .map(|p| p.sigma.iter().filter(|&&s| s < 1e20).count())
            .sum::<usize>()
            + 1)
        .saturating_sub(x.len() - fixed.len() - usize::from(equal_temperatures));
        if whitening.is_some() {
            r = self.evaluate(&x, false)?.0;
        }
        let uncertainty = if whitening.is_some() {
            "Conditional curvature with the supplied whitening matrix. Covariance estimation and response uncertainty are not marginalized."
        } else {
            "Conditional diagonal-weight curvature; range/lag correlations and response uncertainty are not marginalized. Fraction errors at bounds are withheld."
        };
        Ok(Fit{status:status.into(),iterations,chi_square:cost,degrees_of_freedom:dof,reduced_chi_square:cost/dof.max(1)as f64,nodes:x.as_slice().chunks(6).map(node).collect(),conditional_standard_error:se,transformed_covariance:cov.map(|c|c.as_slice().to_vec()),predicted:self.products.iter().enumerate().map(|(i,p)|[r[2*i]*p.sigma[0]+p.value[0],r[2*i+1]*p.sigma[1]+p.value[1]]).collect(),standardized_residual:r.as_slice()[..2*self.products.len()].chunks(2).map(|a|[a[0],a[1]]).collect(),objective_history:hist,active_bounds:active,normalized_gradient:ng,uncertainty:uncertainty.into()})
    }
}
fn a_span(p: f64, eps: f64, lo: f64, hi: f64) -> f64 {
    (p + eps).min(hi) - (p - eps).max(lo)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (Problem, Node) {
        let theory = Arc::new(Theory::new(725., 500.).unwrap());
        let f = theory.f.clone();
        let terms = (0..41)
            .map(|l| Term {
                reuse: None,
                measurement: l,
                kernel: f
                    .iter()
                    .enumerate()
                    .map(|(j, &f)| {
                        C::from_polar(
                            500. * if j == 0 || j == 200 { 0.5 } else { 1. },
                            -std::f64::consts::TAU * f * l as f64 * 1e-5,
                        )
                    })
                    .collect(),
            })
            .collect();
        let mut p = Problem {
            coordinate_priors: vec![],
            frequency_hz: f,
            radar_frequency_hz: crate::theory::radar_frequency_hz(),
            shape_density_m3: 1e11,
            cells: vec![Cell {
                theory,
                shape_density_m3: None,
                density_calibration: None,
                h_knot_weights: None,
                composition: None,
                knot_weights: vec![(0, 1.)],
                terms,
            }],
            products: (0..41)
                .map(|l| Product {
                    value: [0., 0.],
                    sigma: [0.1, if l == 0 { 1e30 } else { 0.1 }],
                })
                .collect(),
            knot_count: 1,
            background_basis: (0..41)
                .map(|l| C::new(if l == 0 { 1. } else { 0.01 }, 0.))
                .collect(),
            background_sigma: 1.,
        };
        let n = Node {
            power_adu2: 1000.,
            ti_k: 1000.,
            te_k: 1500.,
            velocity_m_s: 50.,
            h_fraction: 0.3,
            he_fraction: 0.1,
            o_fraction: 0.6,
        };
        let x = encode(&[n.clone()]);
        let local = p.local(&x, &p.cells[0]);
        let s = p.spectrum(&p.cells[0].theory, &local, 1e11, None).unwrap();
        for t in &p.cells[0].terms {
            let z: C = t.kernel.iter().zip(&s).map(|(k, s)| *k * *s).sum();
            p.products[t.measurement].value = [z.re, z.im];
        }
        (p, n)
    }
    #[test]
    fn whitening_preserves_unwhitened_prediction_diagnostics() {
        let (mut problem, seed) = fixture();
        problem.products[4].value[0] += 0.2;
        let x = encode(&[seed.clone()]);
        let fixed = (0..6).map(|i| (i, x[i])).collect::<Vec<_>>();
        let (residual, _) = problem.evaluate(&x, false).unwrap();
        let mut whitening = M::identity(residual.len(), residual.len());
        whitening[(8, 10)] = -0.4;
        let fit = problem.solve_whitened(&[seed], 3, &fixed, 0.005, false, Some(&whitening)).unwrap();
        assert!((fit.chi_square - (&whitening * &residual).norm_squared()).abs() < 1e-12);
        assert_eq!(fit.standardized_residual[4], [residual[8], residual[9]]);
    }

    #[test]
    fn collisional_single_gate_recovers_one_shared_temperature() {
        let (mut problem, mut truth) = fixture();
        Arc::make_mut(&mut problem.cells[0].theory)
            .set_ion_neutral_collision_rate(2500.)
            .unwrap();
        truth.te_k = truth.ti_k;
        let x = encode(&[truth.clone()]);
        let cell = &problem.cells[0];
        let local = problem.local(&x, cell);
        let s = problem.spectrum(&cell.theory, &local, 1e11, None).unwrap();
        for term in &cell.terms {
            let value: C = term.kernel.iter().zip(&s).map(|(k, s)| *k * *s).sum();
            problem.products[term.measurement].value = [value.re, value.im];
        }
        let mut seed = truth.clone();
        seed.ti_k = 700.;
        seed.te_k = 1400.;
        let fixed = [0, 3, 4, 5].map(|i| (i, x[i]));
        let fit = problem
            .solve_with_temperature_constraint(&[seed], 80, &fixed, 1e-5, true)
            .unwrap();
        assert_eq!(fit.nodes[0].ti_k, fit.nodes[0].te_k);
        assert!((fit.nodes[0].ti_k - truth.ti_k).abs() < 0.1);
        assert!(fit.conditional_standard_error[1].unwrap() > 0.);
        assert_eq!(fit.conditional_standard_error[1], fit.conditional_standard_error[2]);
    }

    #[test]
    fn near_perpendicular_range_mixed_lags_recover_drift_and_density() {
        // Two overlapping source cells illuminate the same gate. Fit absolute
        // density and signed velocity jointly at fixed temperature/composition.
        let (mut problem, mut truth) = fixture();
        truth.power_adu2 = 1.2;
        truth.h_fraction = 0.1;
        truth.he_fraction = 0.;
        truth.o_fraction = 0.9;
        let recipe: crate::sanya::config::Analysis =
            serde_json::from_str(include_str!("../sanya/config/ac-joint.json")).unwrap();
        let mut model = recipe.brownian.unwrap();
        model.angle_samples = 4;
        model.step_hz = 50.;
        let k = 4. * std::f64::consts::PI * recipe.radar_hz / 299792458.;
        let cell = &mut problem.cells[0];
        cell.theory = Arc::new(Theory::with_model(40000., 0.2, k, 500., Some(model.clone())).unwrap());
        cell.density_calibration = Some((1200., 600., 1.));
        let other = Cell {
            theory: Arc::new(Theory::with_model(40050., 0.7, k, 500., Some(model)).unwrap()),
            density_calibration: Some((1200., 615., 1.)), shape_density_m3: None,
            knot_weights: vec![(0,1.)], h_knot_weights: None, composition: None,
            terms: cell.terms.clone(),
        };
        problem.cells.push(other);
        for measured in &mut problem.products { measured.value = [0.; 2]; }
        let x = encode(&[truth.clone()]);
        for cell in &problem.cells {
            let spectrum = problem.spectrum(&cell.theory, &problem.local(&x, cell), 1e11, cell.density_calibration).unwrap();
            for t in &cell.terms {
                let z: C = t.kernel.iter().zip(&spectrum).map(|(k,s)| *k * *s).sum();
                problem.products[t.measurement].value[0] += z.re;
                problem.products[t.measurement].value[1] += z.im;
            }
        }
        let mut seed = truth.clone();
        seed.power_adu2 *= 0.8;
        seed.velocity_m_s = -35.;
        let fixed = [1,2,4,5].map(|i| (i,x[i]));
        let fit = problem.solve(&[seed], 25, &fixed).unwrap();
        assert!((fit.nodes[0].velocity_m_s - truth.velocity_m_s).abs() < 0.1);
        assert!((fit.nodes[0].power_adu2 / truth.power_adu2 - 1.).abs() < 0.001);
    }
    #[test]
    fn proportional_lag_reuse_matches_full_spectral_sums_and_ad() {
        let (mut p,mut n)=fixture();n.power_adu2=1.;p.cells[0].density_calibration=Some((700.,725.,1.));
        for j in (1..p.cells[0].terms.len()).step_by(2){p.cells[0].terms[j].kernel=p.cells[0].terms[j-1].kernel.iter().map(|v|*v*0.37).collect();}
        let x=encode(&[n]);let(r,j)=p.evaluate_autodiff(&x,true).unwrap();
        for(k,t)in p.cells[0].terms.iter_mut().enumerate(){t.reuse=Some((k/2,if k%2==0{1.}else{0.37}));}
        let(a,b)=p.evaluate_autodiff(&x,true).unwrap();assert!((&a-&r).norm()<1e-11*r.norm().max(1.));assert!((&b-&j).norm()<1e-11*j.norm().max(1.));
    }
    #[test]
    fn profiled_background_jacobian_matches_finite_differences() {
        let (p, n) = fixture();
        let x = encode(&[n]);
        let (_, j) = p.evaluate(&x, true).unwrap();
        for k in 0..x.len() {
            let eps = 1e-5;
            let mut a = x.clone();
            let mut b = x.clone();
            a[k] += eps;
            b[k] -= eps;
            let (ra, _) = p.evaluate(&a, false).unwrap();
            let (rb, _) = p.evaluate(&b, false).unwrap();
            let d = (ra - rb) / (2. * eps);
            let err = (d - j.column(k)).norm() / j.column(k).norm().max(1e-8);
            assert!(err < 2e-4, "field {k}: {err}");
        }
    }
    #[test]
    fn noiseless_h_he_mix_recovered_with_background_profiled() {
        let (p, n) = fixture();
        let mut seed = n.clone();
        seed.h_fraction = 0.1;
        seed.he_fraction = 0.2;
        seed.o_fraction = 0.7;
        seed.ti_k = 800.;
        seed.te_k = 1700.;
        let f = p.solve(&[seed], 100, &[]).unwrap();
        assert!((f.nodes[0].h_fraction - n.h_fraction).abs() < 0.002);
        assert!((f.nodes[0].he_fraction - n.he_fraction).abs() < 0.002);
        assert!(f.chi_square < 1e-4, "{}", f.chi_square);
    }
    #[test]
    fn physical_density_jacobian_tracks_debye_shape_and_mass() {
        let (mut p, mut n) = fixture();
        n.power_adu2 = 1.2;
        n.he_fraction = 0.;
        n.h_fraction = 0.2;
        p.cells[0].density_calibration = Some((700., 500., 0.8));
        let x = encode(&[n]);
        let (_, j) = p.evaluate(&x, true).unwrap();
        for k in 0..5 {
            let eps = 1e-5;
            let mut a = x.clone();
            let mut b = x.clone();
            a[k] += eps;
            b[k] -= eps;
            let (ra, _) = p.evaluate(&a, false).unwrap();
            let (rb, _) = p.evaluate(&b, false).unwrap();
            let d = (ra - rb) / (2. * eps);
            let err = (d - j.column(k)).norm() / j.column(k).norm().max(1e-8);
            assert!(err < 3e-4, "physical field{k}: {err}");
        }
    }
    #[test]
    fn analytic_batched_profile_matches_reference_residual_and_jacobian() {
        let (mut p, mut n) = fixture();
        n.power_adu2 = 1.2;
        n.h_fraction = 0.3;
        n.he_fraction = 0.;
        n.velocity_m_s = 37.123;
        n.te_k = 1500.123;
        p.cells[0].density_calibration = Some((700., 500., 0.8));
        let x = encode(&[n]);
        let (a, ja) = p.evaluate_mode(&x, true, false).unwrap();
        let (b, jb) = p.evaluate_mode(&x, true, true).unwrap();
        assert!((&a - &b).norm() / a.norm() < 1e-12);
        for k in 0..x.len() {
            let scale = ja.column(k).norm().max(1e-10);
            assert!(
                (ja.column(k) - jb.column(k)).norm() / scale < 4e-4,
                "column{k}"
            );
        }
    }
    #[test]
    fn independent_h_basis_jacobian_matches_finite_differences() {
        let (mut p, mut a) = fixture();
        a.power_adu2 = 1.1;
        a.he_fraction = 0.;
        a.h_fraction = 0.2;
        a.velocity_m_s = 37.123;
        let mut b = a.clone();
        b.h_fraction = 0.7;
        b.ti_k = 1300.;
        p.knot_count = 2;
        p.cells[0].knot_weights = vec![(0, 0.2), (1, 0.8)];
        p.cells[0].h_knot_weights = Some(vec![(0, 0.75), (1, 0.25)]);
        p.cells[0].density_calibration = Some((700., 500., 0.8));
        let x = encode(&[a, b]);
        let (_, j) = p.evaluate(&x, true).unwrap();
        for k in 0..x.len() {
            if k % 6 == 5 {
                continue;
            }
            let e = 1e-5;
            let mut a = x.clone();
            let mut b = x.clone();
            a[k] += e;
            b[k] -= e;
            let (ra, _) = p.evaluate(&a, false).unwrap();
            let (rb, _) = p.evaluate(&b, false).unwrap();
            let d = (ra - rb) / (2. * e);
            assert!(
                (d - j.column(k)).norm() / j.column(k).norm().max(1e-8) < 4e-4,
                "field{k}"
            );
        }
    }
    #[test]
    fn global_h_he_jacobian_matches_physical_finite_difference() {
        let (mut p, n) = fixture();
        p.knot_count = 5;
        let shape = Arc::new(crate::h_transition::Shape {
            altitude_km: vec![500., 1000., 2000.],
            scale_height_km: vec![60., 90., 150.],
            source: "test".into(),
        });
        p.cells[0].composition = Some((shape, 825.));
        p.cells[0].density_calibration = Some((1e3, 850., 1.));
        p.cells[0].knot_weights = vec![(0, 0.2), (1, 0.5), (2, 0.3)];
        let mut x = encode(&vec![n; 5]);
        let h = crate::h_transition::Shape::encode(900., 100.);
        let he = crate::h_transition::helium_encode(0.1, 800., 150.);
        for k in 0..5 {
            x[6 * k + 4] = 0.;
            x[6 * k + 5] = 0.;
        }
        x[4] = h[0];
        x[10] = h[1];
        x[17] = he[0];
        x[23] = he[1];
        x[29] = he[2];
        let (reference, j) = p.evaluate_mode(&x, true, false).unwrap();
        let (ad, jad) = p.evaluate_autodiff(&x, true).unwrap();
        assert!(
            (&ad - &reference).norm() / reference.norm().max(1e-20) < 1e-12,
            "AD changed residuals"
        );
        for k in 0..x.len() {
            let scale = j.column(k).norm().max(1e-15);
            assert!(
                (jad.column(k) - j.column(k)).norm() / scale < 4e-4,
                "AD chain column{k}"
            );
        }
        for k in [4, 10, 17, 23, 29] {
            let mut a = x.clone();
            let mut b = x.clone();
            a[k] += 1e-5;
            b[k] -= 1e-5;
            let fd = (p.evaluate_mode(&a, false, false).unwrap().0
                - p.evaluate_mode(&b, false, false).unwrap().0)
                / 2e-5;
            let col = j.column(k);
            assert!(
                (&fd - col).norm() / fd.norm().max(1e-20) < 0.003,
                "column{k}"
            );
        }
    }
}
