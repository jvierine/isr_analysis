//! Joint spline-profile inversion of the original signed decoded complex lag products.
//! All native source cells enter the gate integrals; knots never replace gate geometry.
use crate::{
    ac_range,
    campaign::{self, Campaign, Job},
    coupled::{encode, Cell, Fit, Node, Problem, Product, Term},
    decode::{ProductDwell, NL},
    fitting::{Gate, Profile},
    grid,
    spline::{h_weight, Spline},
    theory::Theory,
};
use anyhow::{ensure, Result};
use num_complex::Complex64 as C;
use serde::Serialize;
use std::{collections::BTreeMap, path::Path, sync::Arc};
#[derive(Clone)]
pub(crate) struct Block {
    dwell: usize,
    sum: Vec<C>,
    count: Vec<usize>,
}
#[derive(Serialize)]
pub struct Joint {
    #[serde(flatten)]
    pub profile: Profile,
    pub spline: Spline,
    pub h_spline: Spline,
    pub h_transition: Option<crate::h_transition::Transition>,
    pub helium_layer: Option<crate::h_transition::HeliumLayer>,
    pub h_control_altitude_km: Vec<f64>,
    pub h_smoothing_spacing_multiplier: f64,
    pub control_altitude_km: Vec<f64>,
    #[serde(serialize_with = "serialize_controls")]
    pub control_nodes: Vec<Node>,
    #[serde(serialize_with = "serialize_fit")]
    pub nominal_fit: Fit,
    #[serde(serialize_with = "serialize_bootstrap_controls")]
    pub bootstrap_control_nodes: Vec<Vec<Node>>,
    pub product_sigma: Vec<[f64; 2]>,
    pub bootstrap_status: Vec<String>,
    pub bootstrap_ne_m3: Vec<Vec<f64>>,
    pub likelihood: String,
    pub forward_model: String,
}
fn control(n: &Node) -> serde_json::Value {
    serde_json::json!({"ne_m3":n.power_adu2*1e11,"ti_k":n.ti_k,"te_k":n.te_k,"velocity_m_s":n.velocity_m_s,"h_coefficient":n.h_fraction,"he_other_coordinate":if n.h_fraction<1. {n.he_fraction/(1.-n.h_fraction)}else{0.}})
}
fn serialize_controls<S: serde::Serializer>(
    v: &[Node],
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    v.iter().map(control).collect::<Vec<_>>().serialize(s)
}
fn serialize_bootstrap_controls<S: serde::Serializer>(
    v: &[Vec<Node>],
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    v.iter()
        .map(|n| n.iter().map(control).collect::<Vec<_>>())
        .collect::<Vec<_>>()
        .serialize(s)
}
fn serialize_fit<S: serde::Serializer>(v: &Fit, s: S) -> std::result::Result<S::Ok, S::Error> {
    serde_json::json!({"status":v.status,"iterations":v.iterations,"chi_square":v.chi_square,"degrees_of_freedom":v.degrees_of_freedom,"reduced_chi_square":v.reduced_chi_square,"normalized_gradient":v.normalized_gradient,"active_bounds":v.active_bounds,"objective_history":v.objective_history,"transformed_covariance":v.transformed_covariance,"control_coordinates":"control-major log(Ne/1e11),log(Ti/1000),log(Te/1000),vi/1000,H coordinate,He-other coordinate; see h_transition and helium_layer for global composition coordinate definitions; column-major covariance; conditional working curvature"}).serialize(s)
}
fn sample(
    s: &Spline,
    hs: &Spline,
    shape: Option<&crate::h_transition::Shape>,
    n: &[Node],
    z: f64,
) -> Node {
    let x = encode(n);
    let mut p = [0.; 6];
    for (k, w) in s.weights(z) {
        for f in 0..6 {
            p[f] += x[6 * k + f] * w;
        }
    }
    let h = if let Some(shape) = shape {
        shape.evaluate(z, [n[0].h_fraction, n[1].h_fraction]).0 * h_weight(z)
    } else {
        hs.weights(z)
            .iter()
            .map(|(k, w)| w * n[*k].h_fraction)
            .sum::<f64>()
            * h_weight(z)
    };
    let he = if shape.is_some() {
        (1. - h) * crate::h_transition::helium(z, [x[17], x[23], x[29]]).0 * h_weight(z)
    } else {
        0.
    };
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
/// SYISR_NO_HELIUM set (any value): He+ fixed to zero in the H/O sigmoid model.
fn no_helium() -> bool {
    std::env::var_os("SYISR_NO_HELIUM").is_some()
}
fn set_composition_seed(shape: &crate::h_transition::Shape, prior: &Profile, nodes: &mut [Node]) {
    let mut best = (
        f64::INFINITY,
        crate::h_transition::Shape::encode(1000., 100.),
    );
    for c in (550..=2000).step_by(50) {
        for w in [20., 40., 80., 150., 300.] {
            let q = crate::h_transition::Shape::encode(c as f64, w);
            let score = prior
                .gates
                .iter()
                .filter(|g| g.altitude_km > 530.)
                .filter_map(|g| {
                    g.node
                        .as_ref()
                        .map(|n| (shape.evaluate(g.altitude_km, q).0 - n.h_fraction).powi(2))
                })
                .sum::<f64>();
            if score < best.0 {
                best = (score, q);
            }
        }
    }
    let he = if no_helium() {
        [0.; 3]
    } else {
        crate::h_transition::helium_encode(0.05, 850., 150.)
    };
    for (i, n) in nodes.iter_mut().enumerate() {
        n.h_fraction = if i < 2 { best.1[i] } else { 0. };
        n.he_fraction = (1. - n.h_fraction) * if (2..5).contains(&i) { he[i - 2] } else { 0. };
        n.o_fraction = 1. - n.h_fraction - n.he_fraction;
    }
}
fn amplitude(problem: &Problem, range: f64, n: &Node, ne: f64, gain: f64) -> f64 {
    let cell = problem
        .cells
        .iter()
        .min_by(|a, b| {
            let ra = a.density_calibration.unwrap().1;
            let rb = b.density_calibration.unwrap().1;
            (ra - range).abs().total_cmp(&(rb - range).abs())
        })
        .unwrap();
    let mass = cell
        .theory
        .spectrum_with_mass(
            n.ti_k,
            n.te_k,
            n.velocity_m_s,
            n.h_fraction,
            n.he_fraction / (1. - n.h_fraction).max(1e-12),
            ne,
        )
        .1;
    ne * mass / (gain * range * range)
}
fn percentile(v: &mut Vec<f64>, q: f64) -> Option<f64> {
    v.retain(|v| v.is_finite());
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    Some(v[((v.len() - 1) as f64 * q).round() as usize])
}
/// Code cycles per variance block: four, or two for profiles under 32 cycles.
pub(crate) fn block_cycles(total_cycles: usize) -> usize {
    if total_cycles >= 32 { 4 } else { 2 }
}

fn mean(blocks: &[Block], indices: &[usize], m: usize) -> (Vec<C>, Vec<usize>) {
    let mut sums = vec![C::default(); m];
    let mut n = vec![0; m];
    for i in indices {
        for j in 0..m {
            sums[j] += blocks[*i].sum[j];
            n[j] += blocks[*i].count[j];
        }
    }
    for j in 0..m {
        if n[j] > 0 {
            sums[j] /= n[j] as f64;
        }
    }
    (sums, n)
}
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / ((1u64 << 53) as f64)
    }
    fn normal(&mut self) -> f64 {
        (-2. * self.next().max(1e-12).ln()).sqrt() * (std::f64::consts::TAU * self.next()).cos()
    }
}

/// Robust median and 1.4826 MAD.
fn median_mad(v: &mut [f64]) -> (f64, f64) {
    v.sort_by(|a, b| a.total_cmp(b));
    let med = v[v.len() / 2];
    let mut d: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
    d.sort_by(|a, b| a.total_cmp(b));
    (med, 1.4826 * d[d.len() / 2])
}

/// Coherent echoes (space debris, satellites) that the voltage screen missed.
/// Per gate, the zero-lag power and the mean magnitude of lags 4-31 of each
/// code cycle are compared with their median over the dwell's valid cycles.
/// A cycle exceeding the median by more than SYISR_ECHO_SCREEN_SIGMA (default
/// 6) robust standard deviations in either statistic is an echo; the cycle is
/// invalidated at every gate within 100 km in range of a flagged gate (the
/// span of a decoded hard target over the 640 us code). Incoherent scatter
/// varies smoothly between cycles, so it does not trigger. Disabled with
/// SYISR_ECHO_SCREEN_SIGMA=0. Returns the number of cycle-gate products
/// invalidated.
fn screen_cycle_echoes(d: &mut ProductDwell) -> usize {
    let threshold: f64 = std::env::var("SYISR_ECHO_SCREEN_SIGMA")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6.);
    if threshold <= 0. || d.cycles < 6 {
        return 0;
    }
    let ng = d.heights.len();
    let m = ng * NL;
    let mut hit = vec![vec![]; d.cycles];
    for g in 0..ng {
        for stat in 0..2 {
            let value = |cy: usize| -> Option<f64> {
                let base = cy * m + g * NL;
                if stat == 0 {
                    d.valid[base].then(|| d.values[base][0])
                } else {
                    let lags: Vec<f64> = (4..32.min(NL))
                        .filter(|l| d.valid[base + l])
                        .map(|l| d.values[base + l][0].hypot(d.values[base + l][1]))
                        .collect();
                    (lags.len() >= 8).then(|| lags.iter().sum::<f64>() / lags.len() as f64)
                }
            };
            let xs: Vec<(usize, f64)> = (0..d.cycles).filter_map(|cy| value(cy).map(|v| (cy, v))).collect();
            if xs.len() < 6 {
                continue;
            }
            let (med, mad) = median_mad(&mut xs.iter().map(|x| x.1).collect::<Vec<_>>());
            if !(mad > 0.) {
                continue;
            }
            for (cy, v) in xs {
                if (v - med) / mad > threshold {
                    hit[cy].push(g);
                }
            }
        }
    }
    let mut removed = 0;
    for (cy, gates) in hit.iter().enumerate() {
        for &g in gates {
            for h in 0..ng {
                if (d.ranges[h] - d.ranges[g]).abs() <= 100. {
                    for l in 0..NL {
                        let k = cy * m + h * NL + l;
                        if d.valid[k] {
                            d.valid[k] = false;
                            removed += 1;
                        }
                    }
                }
            }
        }
    }
    removed
}

/// Prepared data likelihood, reused unchanged by single- and shared-composition fits.
pub struct Prepared {
    pub shape: Option<Arc<crate::h_transition::Shape>>,
    pub(crate) baseline: Profile,
    pub(crate) gain: f64,
    pub(crate) gain_error: f64,
    pub(crate) dwells: Vec<ProductDwell>,
    pub(crate) ng: usize,
    pub(crate) m: usize,
    pub(crate) blocks: Vec<Block>,
    pub exposure: f64,
    pub(crate) observed: Vec<C>,
    pub(crate) spline: Spline,
    pub(crate) h_spline: Spline,
    pub(crate) h_controls: Vec<f64>,
    pub(crate) controls: Vec<f64>,
    pub(crate) gated_seed: Vec<Node>,
    pub initial: Vec<Node>,
    pub(crate) fixed: Vec<(usize, f64)>,
    pub problem: Problem,
    pub(crate) reused_joint_seed: bool,
}

/// Directory of baseline (gated) fits: SYISR_BASELINE_ROOT/fits when set,
/// else ROOT/fits.
fn baseline_dir(root: &Path) -> std::path::PathBuf {
    std::env::var_os("SYISR_BASELINE_ROOT")
        .map(|r| Path::new(&r).join("fits"))
        .unwrap_or_else(|| root.join("fits"))
}
/// Baseline fit for density gain and starting values: this job's own gated
/// fit when present, else (SYISR_BASELINE_ROOT) the gated fit of the same beam
/// for the 30 min window containing the job start. No separate gate-by-gate
/// pass is then needed for per-visit jobs.
fn load_baseline(root: &Path, job: &Job) -> Result<Profile> {
    let own = root.join("fits").join(format!("{}.h5", job.id));
    if own.exists() {
        return campaign::load(&own);
    }
    let beam = job.id.split_once('_').map(|(_, b)| b).unwrap_or("");
    let window = (job.start as i64).div_euclid(1800) * 1800;
    let path = baseline_dir(root).join(format!("{window}_{beam}.h5"));
    if let Ok(v) = campaign::load(&path) {
        return Ok(v);
    }
    // Window fit missing: the same beam's fit in the previous or next window
    // (starting values only when a per-beam gain table sets the calibration).
    for w in [window - 1800, window + 1800] {
        let p = baseline_dir(root).join(format!("{w}_{beam}.h5"));
        if let Ok(v) = campaign::load(&p) {
            eprintln!("JOINT {} baseline from adjacent window {}", job.id, p.display());
            return Ok(v);
        }
    }
    anyhow::bail!("no baseline fit for {} ({} or adjacent windows)", job.id, path.display())
}
/// Empirical density gain when this job's own L2 match failed (no matched L2
/// record or fewer than three reference gates): the median gain of gated fits
/// of the same beam within +-1 h, with fractional error the larger of 0.25 and
/// 1.4826 MAD of those gains. The density calibration is otherwise unchanged.
fn neighbour_gain(root: &Path, job: &Job) -> Result<(f64, f64)> {
    let mut gains = vec![];
    let model = crate::sanya::config::configured_model()?;
    for e in std::fs::read_dir(baseline_dir(root))? {
        let p = e?.path();
        if p.extension().is_none_or(|x| x != "h5") {
            continue;
        }
        let Ok(v) = campaign::load::<Profile>(&p) else { continue };
        if v.brownian != model || (v.job.az - job.az).abs() > 0.01
            || (v.job.el - job.el).abs() > 0.01
            || (v.job.start - job.start).abs() > 3600.
        {
            continue;
        }
        if let Some(g) = v.calibration_gain {
            gains.push(g);
        }
    }
    anyhow::ensure!(
        gains.len() >= 2,
        "No empirical density gain for this profile or its neighbours"
    );
    gains.sort_by(|a, b| a.total_cmp(b));
    let g = gains[gains.len() / 2];
    let mut dev: Vec<f64> = gains.iter().map(|x| (x / g - 1.).abs()).collect();
    dev.sort_by(|a, b| a.total_cmp(b));
    let err = (1.4826 * dev[dev.len() / 2]).max(0.25);
    eprintln!(
        "JOINT {} density gain from {} neighbouring fits (+-1 h): {g:.4e}, fractional error {err:.2}",
        job.id,
        gains.len()
    );
    Ok((g, err))
}
pub fn prepare(_c: &Campaign, job: &Job, root: &Path, codes: &[Vec<f64>]) -> Result<Prepared> {
    let shape = if std::env::var("SYISR_H_MODEL").ok().as_deref() == Some("iri_sigmoid") {
        // Per-job shape files, else the campaign's 30 min IRI reference table
        // (the same IRI Ti/g diffusive-height coordinate as the LP480 inversion).
        let v: crate::h_transition::Shape = match std::env::var_os("SYISR_H_SHAPE_ROOT") {
            Some(dir) => campaign::load(&Path::new(&dir).join(format!("{}.h5", job.id)))?,
            None => {
                let slot = ((0.5 * (job.start + job.end)) as i64).div_euclid(1800) * 1800;
                let r: crate::lp480_fit::Reference = campaign::load(
                    &root.join("references").join(format!("{slot}.h5")),
                )
                .map_err(|e| anyhow::anyhow!("IRI shape: no SYISR_H_SHAPE_ROOT and no reference table: {e:#}"))?;
                r.shape
            }
        };
        v.validate()?;
        Some(Arc::new(v))
    } else {
        None
    };
    let mut baseline: Profile = load_baseline(root, job)?;
    let brownian=crate::sanya::config::configured_model()?;
    ensure!(baseline.brownian==brownian,"gated seed/gain scattering model differs from full-profile configuration");

    // Per-beam constant gain (SYISR_GAIN_TABLE) replaces the per-profile L2
    // match; baseline seed densities are rescaled to it.
    let table = crate::gain_table::GainTable::from_env()?;
    let fixed = match &table {
        Some(t) => Some(t.lookup(job.az, job.el).ok_or_else(|| {
            anyhow::anyhow!("no constant gain for beam az {:.2} el {:.2} in SYISR_GAIN_TABLE", job.az, job.el)
        })?),
        None => None,
    };
    let (gain, gain_error) = if let Some((g, e)) = fixed {
        for gate in baseline.gates.iter_mut() {
            gate.ne_m3 = match (baseline.calibration_gain, &gate.node) {
                (Some(b), _) => gate.ne_m3.map(|n| n * g / b),
                (None, Some(n)) => Some(g * n.power_adu2 * gate.range_km * gate.range_km),
                (None, None) => gate.ne_m3,
            };
        }
        (g, e)
    } else {
    match baseline.calibration_gain {
        Some(g) => (
            g,
            baseline.calibration_fractional_error.unwrap_or(0.15).max(0.15),
        ),
        None => {
            let (g, e) = neighbour_gain(root, job)?;
            // Seed densities for the uncalibrated gated fit: gain * power * r^2,
            // without the spectral-mass factor (initial guess only).
            for gate in baseline.gates.iter_mut() {
                if let Some(n) = &gate.node {
                    gate.ne_m3 = Some(g * n.power_adu2 * gate.range_km * gate.range_km);
                }
            }
            (g, e)
        }
    }
    };
    let mut dwells: Vec<ProductDwell> = job
        .dwells
        .iter()
        .map(|d| campaign::load(&root.join("decoded").join(format!("{d:06}.h5"))))
        .collect::<Result<_>>()?;
    let ng = dwells[0].heights.len();
    let m = ng * NL;
    let screened: usize = dwells.iter_mut().map(screen_cycle_echoes).sum();
    if screened > 0 {
        eprintln!("JOINT {} cycle echo screen removed {screened} cycle-gate products", job.id);
    }
    ensure!(
        dwells
            .iter()
            .all(|d| d.heights == dwells[0].heights
                && d.schema == "syisr-ac-native-adaptive-dwell-v2"),
        "native/adaptive data only"
    );
    let mut blocks = vec![];
    let mut noise = vec![[0.; 2]; NL + 1];
    let exposure = dwells.iter().map(|d| d.pulses as f64 * 0.02133).sum();
    let pulses: usize = dwells.iter().map(|d| d.pulses).sum();
    // Data covariance from the scatter of block means, each block made of
    // complete code cycles of one dwell. Four-cycle blocks when the profile
    // has at least 32 cycles (60 s visits); otherwise two-cycle blocks, so
    // that a 30 s visit (22 cycles, the L2 cadence of 30 s-dwell scans) still
    // gives the eight or more blocks the variance estimate needs.
    let block_cycles = block_cycles(dwells.iter().map(|d| d.cycles).sum());
    for (di, d) in dwells.iter().enumerate() {
        for l in 0..=NL {
            for k in 0..2 {
                noise[l][k] += d.noise[l][k] * d.pulses as f64 / pulses as f64;
            }
        }
        for first in (0..d.cycles).step_by(block_cycles) {
            let end = (first + block_cycles).min(d.cycles);
            if end - first < 2 {
                continue;
            }
            let mut b = Block {
                dwell: di,
                sum: vec![C::default(); m],
                count: vec![0; m],
            };
            for cy in first..end {
                for j in 0..m {
                    let k = cy * m + j;
                    if d.valid[k] {
                        b.sum[j] += C::new(d.values[k][0], d.values[k][1]);
                        b.count[j] += 1;
                    }
                }
            }
            blocks.push(b);
        }
    }
    ensure!(
        blocks.len() >= 8,
        "insufficient code-cycle blocks for profile"
    );
    let all: Vec<_> = (0..blocks.len()).collect();
    let (observed, counts) = mean(&blocks, &all, m);
    // Lag products from gates whose native cells reach the decoder's flagged
    // ground-clutter samples are excluded: a cell i uses samples 2i..2i+63.
    // The margin past the last flagged sample is SYISR_CLUTTER_MARGIN samples
    // (default 2, where the total power reaches its minimum on 2025-06-01).
    // SYISR_KEEP_CLUTTER_GATES restores all gates.
    let margin: usize = std::env::var("SYISR_CLUTTER_MARGIN")
        .ok()
        .map(|v| v.parse().expect("integer clutter margin"))
        .unwrap_or(2);
    let clutter_cells = if std::env::var_os("SYISR_KEEP_CLUTTER_GATES").is_some() {
        0
    } else {
        dwells
            .iter()
            .filter_map(|d| d.ground_samples.iter().max().map(|k| (k + margin) / 2 + 1))
            .max()
            .unwrap_or(0)
    };
    let clutter_grid = grid::build(job.el, grid::maximum_altitude_km());
    let mut products = vec![];
    for j in 0..m {
        let clutter = clutter_grid
            .get(j / NL)
            .is_some_and(|g| g.native_cells.first().is_some_and(|c| *c < clutter_cells));
        let vals: Vec<_> = blocks
            .iter()
            .filter(|b| b.count[j] >= 2)
            .map(|b| b.sum[j] / b.count[j] as f64)
            .collect();
        let mut sd = [1e30; 2];
        if !clutter && counts[j] >= 8 && vals.len() >= 6 {
            for k in 0..2 {
                let mu = if k == 0 {
                    observed[j].re
                } else {
                    observed[j].im
                };
                let variance = vals
                    .iter()
                    .map(|v| {
                        let z = if k == 0 { v.re } else { v.im };
                        (z - mu).powi(2)
                    })
                    .sum::<f64>()
                    / ((vals.len() - 1) * vals.len()) as f64;
                sd[k] = variance.sqrt().max(noise[0][0].abs() * 1e-6);
            }
        }
        products.push(Product {
            value: [observed[j].re, observed[j].im],
            sigma: sd,
        });
    }
    eprintln!(
        "JOINT {} building range-resolved AC response, {} gates, {} blocks",
        job.id,
        ng,
        blocks.len()
    );
    let freq: Vec<_> = (0..201).map(|j| -50000. + j as f64 * 500.).collect();
    let response = ac_range::stencil(codes, &ac_range::fir(&noise), NL, &freq);
    let gategrid = grid::build(job.el, grid::maximum_altitude_km());
    ensure!(gategrid.len() == ng && dwells.iter().all(|d|
        d.ranges.len() == ng && d.ranges.iter().zip(&gategrid).all(|(r, g)| (r - g.slant_range_km).abs() < 1e-6)),
        "configured range/delay grid differs from decoded products; use the decoding geometry");
    let mut terms: BTreeMap<i32, Vec<Term>> = BTreeMap::new();
    // Bit-identical kernels (native gates at the same lag and source offset,
    // equal wide-gate shapes) share one allocation.
    let mut interned: std::collections::HashMap<u64, Vec<Arc<[C]>>> = Default::default();
    let mut intern = |v: &[C]| -> Arc<[C]> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for z in v {
            z.re.to_bits().hash(&mut h);
            z.im.to_bits().hash(&mut h);
        }
        let bucket = interned.entry(h.finish()).or_default();
        if let Some(a) = bucket.iter().find(|a| a.len() == v.len() && a.iter().zip(v).all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits())) {
            return a.clone();
        }
        let a: Arc<[C]> = v.into();
        bucket.push(a.clone());
        a
    };
    for (g, bin) in gategrid.iter().enumerate() {
        let mut kernels: BTreeMap<i32, Vec<C>> = BTreeMap::new();
        for lag in 0..NL {
            kernels.clear();
            for (j, w) in bin.native_cells.iter().zip(&bin.weights) {
                for d in ac_range::FIRST..=ac_range::LAST {
                    let source = *j as i32 + d;
                    let r = grid::ac_first_sample_delay_s() * 149896.229 + source as f64 * grid::NATIVE_RANGE_KM;
                    if r < 10. {
                        continue;
                    }
                    let kernel = &response[lag][(d - ac_range::FIRST) as usize];
                    if kernel.iter().all(|v| v.norm() < 1e-13) {
                        continue;
                    }
                    let v = kernels
                        .entry(source)
                        .or_insert_with(|| vec![C::default(); freq.len()]);
                    for (k, z) in v.iter_mut().enumerate() {
                        *z += kernel[k] * w * 500. * if k == 0 || k == 200 { 0.5 } else { 1. };
                    }
                }
            }
            for (source, kernel) in &kernels {
                terms.entry(*source).or_default().push(Term {
                    reuse: None,
                    measurement: g * NL + lag,
                    kernel: intern(kernel),
                });
            }
        }
    }
    let spline = Spline::model_to(grid::maximum_altitude_km());
    let h_spline = spline.doubled_spacing();
    let h_controls = h_spline.controls();
    let controls = spline.controls();
    let mut cells = vec![];
    eprintln!(
        "JOINT {} {} native source cells, {} spline controls; building magnetized response",
        job.id,
        terms.len(),
        spline.count()
    );
    // Magnetized-electron tables depend on field and aspect, which change
    // negligibly over a few cells: one base Theory per 15 km range bucket,
    // cloned per cell (the table is shared), with per-cell composition.
    let mut theory_bucket: BTreeMap<i64, Theory> = BTreeMap::new();
    let year = crate::lp480::decimal_year(job.start as i64)?;
    for (source, terms) in terms {
        let range = grid::ac_first_sample_delay_s() * 149896.229 + source as f64 * grid::NATIVE_RANGE_KM;
        let z = campaign::altitude(range, job.el);
        // The plasma near perpendicular B can change spectral shape within
        // one legacy geometry bucket. Evaluate each contributing native cell.
        let near = brownian.is_some() && Theory::beam_field_at_year(range, job.az, job.el, year)?.1 < 4.5;
        let evaluation_range = if near { range } else { (range / 15.).round() * 15. };
        let bucket = evaluation_range.to_bits() as i64;

        if !theory_bucket.contains_key(&bucket) {
            theory_bucket.insert(bucket, Theory::from_beam_at_year(evaluation_range,job.az,job.el,500.,year)?);
        }
        let mut theory = theory_bucket[&bucket].clone();
        if let Some(h) =
            crate::iri_composition::heavy_fractions(root, 0.5 * (job.start + job.end), z)?
        {
            theory.heavy_ion_fractions = h;
        }
        let theory = Arc::new(theory);
        cells.push(Cell {
            theory,
            shape_density_m3: None,
            density_calibration: Some((gain, range, h_weight(z))),
            h_knot_weights: if shape.is_some() {
                None
            } else {
                Some(h_spline.weights(z))
            },
            composition: shape.as_ref().map(|s| (s.clone(), z)),
            knot_weights: spline.weights(z),
            terms,
        });
    }
    ensure!(
        baseline.gates.iter().any(|g| g.node.is_some() && g.ne_m3.is_some()),
        "baseline gated fit has no fitted gates"
    );
    let initial: Vec<_> = controls
        .iter()
        .map(|z| {
            let g = baseline
                .gates
                .iter()
                .filter(|g| g.node.is_some() && g.ne_m3.is_some())
                .min_by(|a, b| {
                    (a.altitude_km - z)
                        .abs()
                        .total_cmp(&(b.altitude_km - z).abs())
                })
                .unwrap();
            let n = g.node.as_ref().unwrap();
            let h = if *z <= 500. {
                0.
            } else {
                n.h_fraction.clamp(0.01, 0.8)
            };
            Node {
                power_adu2: (g.ne_m3.unwrap() / 1e11).clamp(1e-5, 1e4),
                ti_k: n.ti_k.clamp(300., 4000.),
                te_k: n.te_k.clamp(300., 8000.),
                velocity_m_s: n.velocity_m_s.clamp(-1000., 1000.),
                h_fraction: h,
                he_fraction: 0.,
                o_fraction: 1. - h,
            }
        })
        .collect();
    let gated_seed = initial.clone();
    let mut initial = crate::initialization::project(&spline, &baseline, &initial);
    let h_seed: Vec<_> = h_controls
        .iter()
        .map(|z| {
            initial[controls
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (*a - z).abs().total_cmp(&(*b - z).abs()))
                .unwrap()
                .0]
                .clone()
        })
        .collect();
    let h_initial = crate::initialization::project(&h_spline, &baseline, &h_seed);
    for (i, n) in initial.iter_mut().enumerate() {
        n.h_fraction = h_initial.get(i).map_or(0., |n| n.h_fraction);
        n.o_fraction = 1. - n.h_fraction;
    }

    if let Some(shape) = shape.as_deref() {
        set_composition_seed(shape, &baseline, &mut initial);
    }
    let mut fixed = vec![];
    for k in 0..controls.len() {
        if shape.is_some() {
            if k >= 2 {
                fixed.push((6 * k + 4, 0.));
            }
            // He coordinates live in slots 2..4; SYISR_NO_HELIUM fixes them at
            // zero amplitude (no He+ anywhere).
            if k < 2 || k >= 5 || no_helium() {
                fixed.push((6 * k + 5, 0.));
            }
        } else {
            fixed.push((6 * k + 5, 0.));
            if k >= h_controls.len() || h_controls[k] <= 500. {
                fixed.push((6 * k + 4, 0.));
            }
        }
    }
    // SYISR_H_SPLINE: shared H+ transition fixed to a time spline of the
    // all-beam 30 min nodes (syisr_shared), evaluated at the job mid-time.
    if let Some(path) = std::env::var_os("SYISR_H_SPLINE") {
        ensure!(shape.is_some(), "SYISR_H_SPLINE requires SYISR_H_MODEL=iri_sigmoid");
        let sp: crate::h_time_spline::HTimeSpline = campaign::load(Path::new(&path))?;
        sp.validate()?;
        let q = sp.at(0.5 * (job.start + job.end));
        fixed.retain(|(i, _)| *i != 4 && *i != 10);
        fixed.push((4, q[0]));
        fixed.push((10, q[1]));
    }

    // Optional smoothness: second differences of log Ne, log Ti and log Te
    // between adjacent spline controls, with standard deviations
    // SYISR_NE_ROUGHNESS, SYISR_TI_ROUGHNESS and SYISR_TE_ROUGHNESS (e.g.
    // 0.3, 0.03). The Ne term suppresses the knot-to-knot alternation that
    // the alternating-code lag products constrain only weakly.
    let mut coordinate_priors = vec![];
    for (name, slot) in [("SYISR_NE_ROUGHNESS", 0), ("SYISR_TI_ROUGHNESS", 1), ("SYISR_TE_ROUGHNESS", 2)] {
        let Some(sigma) = std::env::var(name).ok().map(|v| v.parse::<f64>().unwrap_or(f64::NAN)) else { continue };
        ensure!(sigma > 0. && sigma.is_finite(), "{name} must be a positive number");
        for k in 1..controls.len().saturating_sub(1) {
            coordinate_priors.push(crate::coupled::CoordinatePrior {
                coefficients: vec![(6 * (k - 1) + slot, 1.), (6 * k + slot, -2.), (6 * (k + 1) + slot, 1.)],
                mean: 0.,
                sigma,
                // Large pseudo-Huber scale: Gaussian in practice (shared solver).
                delta: 1e3,
            });
        }
    }
    let problem = Problem {
        coordinate_priors,
        frequency_hz: freq,
        radar_frequency_hz: crate::theory::radar_frequency_hz(),
        shape_density_m3: 1e11,
        cells,
        products,
        knot_count: spline.count(),
        background_basis: vec![C::default(); m],
        background_sigma: 1.,
    };

    let mut reused_joint_seed = false;
    if let Some(seed_root) = std::env::var_os("SYISR_JOINT_SEED_ROOT") {
        // This job's own previous fit, else (lower time resolution seeds) the
        // same beam's 30 min fits interpolated linearly in time between the
        // two windows whose centres bracket the job's mid-time (log Ne, log
        // Ti, log Te, velocity and composition, after projection onto this
        // job's spline); a single neighbour is used at the ends. A seed is
        // adopted only if it lowers the objective below the gated start (one
        // objective evaluation; no starting-point search).
        let root = Path::new(&seed_root);
        let load = |path: &Path| -> Result<Option<(Vec<Node>, serde_json::Value)>> {
            let Ok(v) = campaign::load::<serde_json::Value>(path) else { return Ok(None) };
            if !v["gates"].is_array() {
                return Ok(None);
            }
            let prior_profile: Profile = campaign::load(path)?;
            let mut nodes = crate::initialization::project(&spline, &prior_profile, &initial);
            let hfit = crate::initialization::project(&h_spline, &prior_profile, &h_seed);
            for (i, n) in nodes.iter_mut().enumerate() {
                n.h_fraction = hfit.get(i).map_or(0., |n| n.h_fraction);
                n.o_fraction = 1. - n.h_fraction;
            }
            if let Some(shape) = shape.as_deref() {
                set_composition_seed(shape, &prior_profile, &mut nodes);
            }
            Ok(Some((nodes, v)))
        };
        let own = root.join(format!("{}.h5", job.id));
        let (seed, label) = if own.exists() {
            (load(&own)?, "own previous fit".to_string())
        } else {
            let beam = job.id.split_once('_').map(|(_, b)| b).unwrap_or("");
            let mid = 0.5 * (job.start + job.end);
            let w0 = ((mid - 900.) / 1800.).floor() as i64 * 1800;
            let a = ((mid - (w0 as f64 + 900.)) / 1800.).clamp(0., 1.);
            let s0 = load(&root.join(format!("{w0}_{beam}.h5")))?;
            let s1 = load(&root.join(format!("{}_{beam}.h5", w0 + 1800)))?;
            match (s0, s1) {
                (Some((n0, v0)), Some((n1, _))) => {
                    let mix = |x: f64, y: f64| (1. - a) * x + a * y;
                    let lmix = |x: f64, y: f64| mix(x.ln(), y.ln()).exp();
                    let nodes = n0
                        .iter()
                        .zip(&n1)
                        .map(|(p, q)| {
                            let h = mix(p.h_fraction, q.h_fraction);
                            let he = mix(p.he_fraction, q.he_fraction);
                            Node {
                                power_adu2: lmix(p.power_adu2, q.power_adu2),
                                ti_k: lmix(p.ti_k, q.ti_k),
                                te_k: lmix(p.te_k, q.te_k),
                                velocity_m_s: mix(p.velocity_m_s, q.velocity_m_s),
                                h_fraction: h,
                                he_fraction: he,
                                o_fraction: 1. - h - he,
                            }
                        })
                        .collect();
                    (Some((nodes, v0)), format!("30 min seed interpolated, weight {a:.2} on window {}", w0 + 1800))
                }
                (Some(s), None) => (Some(s), format!("30 min seed of window {w0}")),
                (None, Some(s)) => (Some(s), format!("30 min seed of window {}", w0 + 1800)),
                (None, None) => (None, String::new()),
            }
        };
        if let Some((nodes, v)) = seed {
            let candidate = problem.evaluate(&encode(&nodes), false)?.0.norm_squared();
            let current = problem.evaluate(&encode(&initial), false)?.0.norm_squared();
            if candidate < current {
                initial = nodes;
                reused_joint_seed = shape.is_none()
                    && v["h_spline"]["knots"] == serde_json::to_value(&h_spline.knots)?
                    && v["spline"]["knots"] == serde_json::to_value(&spline.knots)?;
                eprintln!("JOINT {} projected converged seed ({label}) Q={candidate}", job.id);
            }
        }
    }
    Ok(Prepared {
        shape,
        baseline,
        gain,
        gain_error,
        dwells,
        ng,
        m,
        blocks,
        exposure,
        observed,
        spline,
        h_spline,
        h_controls,
        controls,
        gated_seed,
        initial,
        fixed,
        problem,
        reused_joint_seed,
    })
}
pub fn fit(
    c: &Campaign,
    job: &Job,
    root: &Path,
    out: &Path,
    codes: &[Vec<f64>],
    nboot: usize,
) -> Result<Joint> {
    let Prepared {
        shape,
        baseline,
        gain,
        gain_error,
        dwells,
        ng,
        m,
        blocks,
        exposure,
        observed,
        spline,
        h_spline,
        h_controls,
        controls,
        gated_seed,
        initial,
        fixed,
        mut problem,
        reused_joint_seed,
    } = prepare(c, job, root, codes)?;
    let gategrid = grid::build(job.el, grid::maximum_altitude_km());
    if let Some(path) = std::env::var_os("SYISR_JOINT_BENCH_FILE") {
        use std::time::Instant;
        let x = encode(&initial);
        let mut trials = vec![];
        let mut previous = None;
        let mut residual_error = 0f64;
        let mut jacobian_error = 0f64;
        for trial in 0..5 {
            for fast in if trial % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let start = Instant::now();
                let (r, j) = problem.evaluate_mode(&x, true, fast)?;
                let wall = start.elapsed().as_secs_f64();
                trials.push(serde_json::json!({"trial":trial,"fast":fast,"wall_s":wall}));
                if !fast {
                    previous = Some((r, j));
                } else if let Some((a, b)) = &previous {
                    residual_error = residual_error.max((&r - a).norm() / a.norm().max(1e-30));
                    jacobian_error = jacobian_error.max((&j - b).norm() / b.norm().max(1e-30));
                }
            }
        }
        let q_gated = problem
            .evaluate_mode(&encode(&gated_seed), false, true)?
            .0
            .norm_squared();
        let q_projected = problem.evaluate_mode(&x, false, true)?.0.norm_squared();
        let mut quality = serde_json::Value::Null;
        if let Some(reference) = std::env::var_os("SYISR_JOINT_REFERENCE") {
            let v: serde_json::Value = campaign::load(Path::new(&reference))?;
            let old_nodes: Vec<Node> = v["control_nodes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| {
                    let h = n["h_coefficient"].as_f64().unwrap();
                    Node {
                        power_adu2: n["ne_m3"].as_f64().unwrap() / 1e11,
                        ti_k: n["ti_k"].as_f64().unwrap(),
                        te_k: n["te_k"].as_f64().unwrap(),
                        velocity_m_s: n["velocity_m_s"].as_f64().unwrap(),
                        h_fraction: h,
                        he_fraction: 0.,
                        o_fraction: 1. - h,
                    }
                })
                .collect();
            let (r, _) = problem.evaluate_mode(&encode(&old_nodes), false, true)?;
            let prediction: Vec<_> = (0..m)
                .map(|j| {
                    [
                        r[2 * j] * problem.products[j].sigma[0] + problem.products[j].value[0],
                        r[2 * j + 1] * problem.products[j].sigma[1] + problem.products[j].value[1],
                    ]
                })
                .collect();
            let mut joint_q = vec![];
            let mut gated_q = vec![];
            for g in 0..ng {
                joint_q.push(
                    (0..NL)
                        .map(|l| r[2 * (g * NL + l)].powi(2) + r[2 * (g * NL + l) + 1].powi(2))
                        .sum::<f64>(),
                );
                let old = &baseline.gates[g].prediction;
                gated_q.push(if old.len() == NL {
                    Some(
                        (0..NL)
                            .map(|l| {
                                let j = g * NL + l;
                                ((old[l][0] - observed[j].re) / problem.products[j].sigma[0])
                                    .powi(2)
                                    + ((old[l][1] - observed[j].im) / problem.products[j].sigma[1])
                                        .powi(2)
                            })
                            .sum::<f64>(),
                    )
                } else {
                    None
                });
            }
            quality = serde_json::json!({"height_km":dwells[0].heights,"observed":observed.iter().map(|z|[z.re,z.im]).collect::<Vec<_>>(),"sigma":problem.products.iter().map(|p|p.sigma).collect::<Vec<_>>(),"joint_prediction":prediction,"gated_prediction":baseline.gates.iter().map(|g|g.prediction.clone()).collect::<Vec<_>>(),"joint_q_by_gate":joint_q,"gated_q_by_gate":gated_q,"same_diagonal_working_variances":true});
        }
        let kernel_bytes = problem
            .cells
            .iter()
            .flat_map(|c| &c.terms)
            .map(|t| t.kernel.len() * 16)
            .sum::<usize>();
        campaign::save(
            Path::new(&path),
            &serde_json::json!({"job":job,"source_cells":problem.cells.len(),"products":m,"controls":spline.count(),"kernel_bytes":kernel_bytes,"initial_objective_nearest_gated_controls":q_gated,"initial_objective_projected_controls":q_projected,"residual_relative_error":residual_error,"jacobian_relative_error":jacobian_error,"trials":trials,"quality":quality,"cpu_info":std::fs::read_to_string("/proc/cpuinfo").ok(),"rayon_threads":std::env::var("RAYON_NUM_THREADS").ok()}),
        )?;
        anyhow::bail!("benchmark-only: wrote comparison; no fitted product created");
    }
    let mut fitted = problem.solve_with_tolerance(&initial, 200, &fixed, 0.03)?;
    eprintln!(
        "JOINT {} first solve {} Q={} gradient={}",
        job.id, fitted.status, fitted.chi_square, fitted.normalized_gradient
    );
    for hv in if (shape.is_some() || reused_joint_seed) && fitted.status.starts_with("converged") {
        vec![]
    } else {
        vec![0.05, 0.5]
    } {
        let mut start = fitted.nodes.clone();
        if shape.is_some() {
            let q = crate::h_transition::Shape::encode(if hv < 0.1 { 1100. } else { 750. }, 100.);
            for k in 0..2 {
                let he = if start[k].h_fraction < 1. {
                    start[k].he_fraction / (1. - start[k].h_fraction)
                } else {
                    0.
                };
                start[k].h_fraction = q[k];
                start[k].he_fraction = (1. - q[k]) * he;
            }
        } else {
            for (k, n) in start.iter_mut().enumerate() {
                if k < h_controls.len() && h_controls[k] > 500. {
                    n.h_fraction = hv;
                    n.o_fraction = 1. - hv;
                }
            }
        }
        let alternative = problem.solve_with_tolerance(&start, 60, &fixed, 0.03)?;
        if alternative.chi_square < fitted.chi_square {
            fitted = alternative;
        }
    }
    for continuation in 0..3 {
        if fitted.status.starts_with("converged") && fitted.normalized_gradient < 0.05 {
            break;
        }
        let retry = problem.solve_with_tolerance(&fitted.nodes, 200, &fixed, 0.03)?;
        eprintln!(
            "JOINT {} continuation {} {} Q={} gradient={}",
            job.id, continuation, retry.status, retry.chi_square, retry.normalized_gradient
        );
        if retry.chi_square <= fitted.chi_square {
            fitted = retry;
        } else {
            break;
        }
    }
    let mut gates = vec![];
    for (g, bin) in gategrid.iter().enumerate() {
        let n = sample(
            &spline,
            &h_spline,
            shape.as_deref(),
            &fitted.nodes,
            bin.altitude_km,
        );
        let mut flags = vec![];
        if bin.altitude_km < 200. {
            flags.push("molecular_species_omitted".into());
        }
        if bin.altitude_km < 130. || bin.altitude_km > grid::maximum_altitude_km() - 30. {
            flags.push("constant_extrapolated_profile_halo".into());
        }
        if !fitted.status.starts_with("converged") {
            flags.push("joint_optimizer_not_converged".into());
        }
        if problem.products[g * NL..(g + 1) * NL]
            .iter()
            .any(|p| p.sigma[0] >= 1e20)
        {
            flags.push("insufficient_cycles_in_lag".into());
        }
        let mut reported = n.clone();
        reported.power_adu2 =
            amplitude(&problem, bin.slant_range_km, &n, n.power_adu2 * 1e11, gain);
        gates.push(Gate {
            altitude_km: bin.altitude_km,
            range_km: bin.slant_range_km,
            width_km: bin.upper_altitude_km - bin.lower_altitude_km,
            node: Some(reported),
            ne_m3: Some(n.power_adu2 * 1e11),
            lower68: vec![None; 5],
            upper68: vec![None; 5],
            lower95: vec![None; 5],
            upper95: vec![None; 5],
            bootstrap_converged: 0,
            bootstrap_requested: nboot,
            flags,
            chi_square: None,
            observed: observed[g * NL..(g + 1) * NL]
                .iter()
                .map(|z| [z.re, z.im])
                .collect(),
            prediction: fitted.predicted[g * NL..(g + 1) * NL].to_vec(),
            conditional_standard_error: vec![None; 5],
            h_profile: vec![],
            bootstrap_nodes: vec![],
        });
    }
    let profile=Profile{brownian:crate::sanya::config::configured_model()?,response_model:None,schema:"syisr-ac-joint-spline-profile-v3".into(),job:job.clone(),exposure_s:exposure,cycles:dwells.iter().map(|d|d.cycles).sum(),screen_fraction:baseline.screen_fraction,calibration_gain:Some(gain),calibration_fractional_error:Some(gain_error),gates,bootstrap:format!("Stratified {}-complete-code-cycle blocks, synchronized over all altitudes and lags; full joint nuisance refit in each draw; one common calibration perturbation per draw; conditional on spline spacing, H/O composition and receiver model",block_cycles(dwells.iter().map(|d|d.cycles).sum())),source_dwells:job.dwells.clone(),altitude_edges_km:gategrid.iter().map(|g|g.lower_altitude_km).chain(std::iter::once(gategrid.last().unwrap().upper_altitude_km)).collect()};
    let mut result=Joint{h_transition:shape.as_deref().map(|s|crate::h_transition::Transition::new(s.clone(),[fitted.nodes[0].h_fraction,fitted.nodes[1].h_fraction])),helium_layer:shape.as_ref().map(|_|{let x=encode(&fitted.nodes);crate::h_transition::HeliumLayer::new([x[17],x[23],x[29]])}),profile,spline,h_spline,h_control_altitude_km:h_controls,h_smoothing_spacing_multiplier:2.,control_altitude_km:controls,control_nodes:fitted.nodes.clone(),product_sigma:problem.products.iter().map(|p|p.sigma).collect(),nominal_fit:fitted,bootstrap_control_nodes:vec![],bootstrap_status:vec![],bootstrap_ne_m3:vec![vec![];ng],likelihood:"Joint signed real+imag lag likelihood with empirical block variances; off-diagonal covariance not used in the working objective; common block bootstrap retains lag/range correlation in conditional intervals".into(),forward_model:"Cubic B-splines for log Ne, log Ti, log Te, velocity, bounded H; Ne/Ti/Te/vi control spacing 15km below400km increasing linearly to150km at2000km; H-only control spacing doubled by retaining every second original breakpoint; H coefficients use h_control_altitude_km and first h_spline.count() H slots; native20us source cells integrated exactly in two10us subcells through 64-code whole/half-baud decoder, empirical voltage FIR, 1/range^2 and density-dependent spectral mass; H composition is described by h_transition and helium_layer when present; H spline metadata are then unused; normalized H controls occupy slots0,1, normalized He coordinates occupy He slots2,3,4; H identically zero below500km with C2 onset over500-530km; He zero only in legacy spline mode; lower molecular ions omitted and flagged; native-cell response extends beyond the fitted altitude domain with endpoint-constant extrapolation, boundary estimates flagged".into()};
    campaign::save(
        &out.join("joint-nominal").join(format!("{}.h5", job.id)),
        &result,
    )?;
    let mut strata = BTreeMap::<usize, Vec<usize>>::new();
    for (i, b) in blocks.iter().enumerate() {
        strata.entry(b.dwell).or_default().push(i);
    }
    let mut random = Rng(job.start as u64 ^ 0x3521321);
    for draw in 0..nboot {
        let mut indices = vec![];
        for group in strata.values() {
            for _ in group {
                indices.push(group[(random.next() * group.len() as f64) as usize % group.len()]);
            }
        }
        let (y, _) = mean(&blocks, &indices, m);
        for (j, z) in y.iter().enumerate() {
            problem.products[j].value = [z.re, z.im];
        }
        let perturbed = gain * (gain_error * random.normal()).exp();
        for cell in &mut problem.cells {
            if let Some((_, r, w)) = cell.density_calibration {
                cell.density_calibration = Some((perturbed, r, w));
            }
        }
        let fit = problem.solve_with_tolerance(&result.control_nodes, 80, &fixed, 0.05)?;
        let valid = fit.status.starts_with("converged") && fit.normalized_gradient < 0.1;
        result.bootstrap_status.push(fit.status.clone());
        if valid {
            for (i, g) in result.profile.gates.iter_mut().enumerate() {
                let mut n = sample(
                    &result.spline,
                    &result.h_spline,
                    result.h_transition.as_ref().map(|v| &v.shape),
                    &fit.nodes,
                    g.altitude_km,
                );
                let ne = n.power_adu2 * 1e11;
                result.bootstrap_ne_m3[i].push(ne);
                n.power_adu2 = amplitude(&problem, g.range_km, &n, ne, perturbed);
                g.bootstrap_nodes.push(n);
            }
            result.bootstrap_control_nodes.push(fit.nodes);
        }
        eprintln!(
            "JOINT {} bootstrap {}/{} {}",
            job.id,
            draw + 1,
            nboot,
            fit.status
        );
    }
    for (i, g) in result.profile.gates.iter_mut().enumerate() {
        g.bootstrap_converged = g.bootstrap_nodes.len();
        if nboot == 0 {
            g.flags.push("joint_bootstrap_pending".into());
        } else if g.bootstrap_converged * 5 < nboot * 4 {
            g.flags.push("joint_bootstrap_failures".into());
        }
        if g.bootstrap_converged >= 32 {
            for f in 0..5 {
                let mut v: Vec<_> = if f == 0 {
                    result.bootstrap_ne_m3[i].clone()
                } else {
                    g.bootstrap_nodes
                        .iter()
                        .map(|n| match f {
                            1 => n.ti_k,
                            2 => n.te_k,
                            3 => n.velocity_m_s,
                            _ => n.h_fraction,
                        })
                        .collect()
                };
                g.lower68[f] = percentile(&mut v, 0.16);
                g.upper68[f] = percentile(&mut v, 0.84);
                g.lower95[f] = percentile(&mut v, 0.025);
                g.upper95[f] = percentile(&mut v, 0.975);
            }
        }
    }
    campaign::save(
        &out.join("joint-fits").join(format!("{}.h5", job.id)),
        &result,
    )?;
    let _ = c;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn noiseless_joint_profile_is_recovered_through_range_mixing() {
        let spline = Spline {
            knots: vec![100., 100., 100., 100., 1000., 1000., 1000., 1000.],
        };
        let theory = Arc::new(Theory::new(500., 500.).unwrap());
        let freq = theory.f.clone();
        let mut cells = vec![];
        let groups = 8;
        let lags = 20;
        for i in 0..31 {
            let z = 100. + i as f64 * 30.;
            let mut terms = vec![];
            for g in 0..groups {
                let center = 100. + g as f64 * 900. / (groups - 1) as f64;
                let norm = (0..31)
                    .map(|j| (-0.5 * ((100. + j as f64 * 30. - center) / 55.).powi(2)).exp())
                    .sum::<f64>();
                let w = (-0.5 * ((z - center) / 55.).powi(2)).exp() / norm;
                for l in 1..=lags {
                    terms.push(Term {
                        reuse: None,
                        measurement: g * lags + l - 1,
                        kernel: freq
                            .iter()
                            .enumerate()
                            .map(|(k, f)| {
                                C::from_polar(
                                    w * 500. * if k == 0 || k == 200 { 0.5 } else { 1. },
                                    -std::f64::consts::TAU * f * l as f64 * 1e-5,
                                )
                            })
                            .collect(),
                    });
                }
            }
            cells.push(Cell {
                theory: theory.clone(),
                shape_density_m3: None,
                density_calibration: Some((700., z + 100., h_weight(z))),
                h_knot_weights: None,
                composition: None,
                knot_weights: spline.weights(z),
                terms,
            });
        }
        let mut p = Problem {
            coordinate_priors: vec![],
            frequency_hz: freq,
            radar_frequency_hz: crate::theory::radar_frequency_hz(),
            shape_density_m3: 1e11,
            cells,
            products: vec![
                Product {
                    value: [0., 0.],
                    sigma: [1., 1.]
                };
                groups * lags
            ],
            knot_count: 4,
            background_basis: vec![C::default(); groups * lags],
            background_sigma: 1.,
        };
        let truth: Vec<_> = (0..4)
            .map(|i| Node {
                power_adu2: [0.8, 1.3, 0.9, 0.3][i],
                ti_k: 800. + i as f64 * 150.,
                te_k: 1200. + i as f64 * 400.,
                velocity_m_s: 10. + i as f64 * 10.,
                h_fraction: if i < 2 { 0. } else { (i - 1) as f64 * 0.2 },
                he_fraction: 0.,
                o_fraction: 1. - if i < 2 { 0. } else { (i - 1) as f64 * 0.2 },
            })
            .collect();
        let (y, _) = p.evaluate(&encode(&truth), false).unwrap();
        for (i, obs) in p.products.iter_mut().enumerate() {
            obs.value = [y[2 * i], y[2 * i + 1]];
        }
        let mut seed = truth.clone();
        for n in &mut seed {
            n.power_adu2 *= 1.08;
            n.ti_k *= 0.96;
            n.te_k *= 1.04;
            n.velocity_m_s += 5.;
        }
        seed[2].h_fraction += 0.02;
        seed[3].h_fraction += 0.02;
        let fixed = [(5, 0.), (11, 0.), (17, 0.), (23, 0.), (4, 0.), (10, 0.)];
        let fit = p.solve_with_tolerance(&seed, 100, &fixed, 0.001).unwrap();
        assert!(
            fit.chi_square < 1e-5,
            "{} Q{} gradient{}",
            fit.status,
            fit.chi_square,
            fit.normalized_gradient
        );
        for i in 0..4 {
            assert!((fit.nodes[i].power_adu2 / truth[i].power_adu2 - 1.).abs() < 0.01);
            assert!((fit.nodes[i].h_fraction - truth[i].h_fraction).abs() < 0.01);
        }
    }
}

/// Report shared-composition results at each beam's original adaptive gate grid.
pub fn report_shared(p: &Prepared, job: &Job, fitted: Fit) -> Result<Joint> {
    let shape = p.shape.clone();
    let spline = p.spline.clone();
    let h_spline = p.h_spline.clone();
    let h_controls = p.h_controls.clone();
    let controls = p.controls.clone();
    let problem = &p.problem;
    let dwells = &p.dwells;
    let ng = p.ng;
    let nboot = 0;
    let gain = p.gain;
    let gain_error = p.gain_error;
    let exposure = p.exposure;
    let baseline = &p.baseline;
    let observed = &p.observed;
    let gategrid = grid::build(job.el, grid::maximum_altitude_km());
    let mut gates = vec![];
    for (g, bin) in gategrid.iter().enumerate() {
        let n = sample(
            &spline,
            &h_spline,
            shape.as_deref(),
            &fitted.nodes,
            bin.altitude_km,
        );
        let mut flags = vec![];
        if bin.altitude_km < 200. {
            flags.push("molecular_species_omitted".into());
        }
        if bin.altitude_km < 130. || bin.altitude_km > grid::maximum_altitude_km() - 30. {
            flags.push("constant_extrapolated_profile_halo".into());
        }
        if !fitted.status.starts_with("converged") {
            flags.push("joint_optimizer_not_converged".into());
        }
        if problem.products[g * NL..(g + 1) * NL]
            .iter()
            .any(|p| p.sigma[0] >= 1e20)
        {
            flags.push("insufficient_cycles_in_lag".into());
        }
        let mut reported = n.clone();
        reported.power_adu2 =
            amplitude(&problem, bin.slant_range_km, &n, n.power_adu2 * 1e11, gain);
        gates.push(Gate {
            altitude_km: bin.altitude_km,
            range_km: bin.slant_range_km,
            width_km: bin.upper_altitude_km - bin.lower_altitude_km,
            node: Some(reported),
            ne_m3: Some(n.power_adu2 * 1e11),
            lower68: vec![None; 5],
            upper68: vec![None; 5],
            lower95: vec![None; 5],
            upper95: vec![None; 5],
            bootstrap_converged: 0,
            bootstrap_requested: nboot,
            flags,
            chi_square: None,
            observed: observed[g * NL..(g + 1) * NL]
                .iter()
                .map(|z| [z.re, z.im])
                .collect(),
            prediction: fitted.predicted[g * NL..(g + 1) * NL].to_vec(),
            conditional_standard_error: vec![None; 5],
            h_profile: vec![],
            bootstrap_nodes: vec![],
        });
    }
    let profile=Profile{brownian:crate::sanya::config::configured_model()?,response_model:None,schema:"syisr-ac-joint-spline-profile-v3".into(),job:job.clone(),exposure_s:exposure,cycles:dwells.iter().map(|d|d.cycles).sum(),screen_fraction:baseline.screen_fraction,calibration_gain:Some(gain),calibration_fractional_error:Some(gain_error),gates,bootstrap:format!("Stratified {}-complete-code-cycle blocks, synchronized over all altitudes and lags; full joint nuisance refit in each draw; one common calibration perturbation per draw; conditional on spline spacing, H/O composition and receiver model",block_cycles(dwells.iter().map(|d|d.cycles).sum())),source_dwells:job.dwells.clone(),altitude_edges_km:gategrid.iter().map(|g|g.lower_altitude_km).chain(std::iter::once(gategrid.last().unwrap().upper_altitude_km)).collect()};
    let result=Joint{h_transition:shape.as_deref().map(|s|crate::h_transition::Transition::new(s.clone(),[fitted.nodes[0].h_fraction,fitted.nodes[1].h_fraction])),helium_layer:shape.as_ref().map(|_|{let x=encode(&fitted.nodes);crate::h_transition::HeliumLayer::new([x[17],x[23],x[29]])}),profile,spline,h_spline,h_control_altitude_km:h_controls,h_smoothing_spacing_multiplier:2.,control_altitude_km:controls,control_nodes:fitted.nodes.clone(),product_sigma:problem.products.iter().map(|p|p.sigma).collect(),nominal_fit:fitted,bootstrap_control_nodes:vec![],bootstrap_status:vec![],bootstrap_ne_m3:vec![vec![];ng],likelihood:"Joint signed real+imag lag likelihood with empirical block variances; off-diagonal covariance not used in the working objective; common block bootstrap retains lag/range correlation in conditional intervals".into(),forward_model:"Cubic B-splines for log Ne, log Ti, log Te, velocity, bounded H; Ne/Ti/Te/vi control spacing 15km below400km increasing linearly to150km at2000km; H-only control spacing doubled by retaining every second original breakpoint; H coefficients use h_control_altitude_km and first h_spline.count() H slots; native20us source cells integrated exactly in two10us subcells through 64-code whole/half-baud decoder, empirical voltage FIR, 1/range^2 and density-dependent spectral mass; H composition is described by h_transition and helium_layer when present; H spline metadata are then unused; normalized H controls occupy slots0,1, normalized He coordinates occupy He slots2,3,4; H identically zero below500km with C2 onset over500-530km; He zero only in legacy spline mode; lower molecular ions omitted and flagged; native-cell response extends beyond the fitted altitude domain with endpoint-constant extrapolation, boundary estimates flagged".into()};

    let mut result = result;
    result.profile.schema = "syisr-ac-shared-composition-profile-v1".into();
    result.profile.bootstrap =
        "Disabled for this exploratory shared-composition fit; no uncertainty intervals claimed"
            .into();
    result.likelihood="Joint Huber loss (threshold 3) on signed real/imaginary lag residuals with empirical block sigma; all beams share five composition coordinates, four plasma spline fields per beam; optional neighboring-time H fraction penalty".into();
    Ok(result)
}
