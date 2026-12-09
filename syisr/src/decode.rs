use crate::{
    campaign::{save_with, Dwell},
    reader::read_frame,
    screen::{screen_with, Summary},
};
use anyhow::{ensure, Result};
use num_complex::{Complex32 as C32, Complex64 as C};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{BufReader, Seek, SeekFrom},
    path::Path,
};
pub const NL: usize = 62;
/// Receive-window layout seen by the decoder: two samples per baud, 64-sample
/// pulses. `quiet` is the sample range used for the lag-product background.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Layout {
    pub samples: usize,
    pub sample_period_s: f64,
    pub first_sample_delay_s: f64,
    pub quiet: (usize, usize),
}
impl Layout {
    /// 2026-11-19 campaign: 100 kHz, 20 us bauds, samples from 667 us.
    pub fn ac_100khz() -> Self {
        Self {
            samples: 1334,
            sample_period_s: 1e-5,
            first_sample_delay_s: crate::grid::ac_first_sample_delay_s(),
            quiet: (1200, 1250),
        }
    }
    pub fn cells(&self) -> usize {
        (self.samples - 64) / 2
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub struct ProductDwell {
    pub schema: String,
    pub dwell: Dwell,
    pub pulses: usize,
    pub cycles: usize,
    pub cycle_time: Vec<f64>,
    pub heights: Vec<f64>,
    pub ranges: Vec<f64>,
    pub widths: Vec<f64>,
    pub altitude_edges_km: Vec<f64>,
    pub values: Vec<[f64; 2]>,
    pub valid: Vec<bool>,
    pub noise: Vec<[f64; 2]>,
    pub mask_summary: Summary,
    pub ground_samples: Vec<usize>,
    pub reference_ne: Vec<Option<f64>>,
    pub reference_ne_error: Vec<Option<f64>>,
    /// Receive-window layout; absent in products decoded before it was recorded.
    #[serde(default)]
    pub layout: Option<Layout>,
}
#[derive(Clone)]
struct Coeff {
    p: usize,
    k: usize,
    w: f64,
}
pub fn phase(path: &Path) -> Result<Vec<Vec<f64>>> {
    let c: Vec<Vec<f64>> = fs::read_to_string(path)?
        .lines()
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.chars()
                .map(|c| match c {
                    '+' => Ok(1.),
                    '-' => Ok(-1.),
                    _ => anyhow::bail!("phase"),
                })
                .collect()
        })
        .collect::<Result<_>>()?;
    ensure!(
        (c.len() == 64 || c.len() == 32) && c.iter().all(|a| a.len() == 32),
        "64x32 (strong) or 32x32 (weak subset) phase table required"
    );
    Ok(c)
}
fn make_plan(
    codes: &[Vec<f64>],
    el: f64,
    layout: &Layout,
    native_prefix: usize,
) -> (Vec<Vec<Coeff>>, Vec<crate::grid::GateBin>) {
    let grid = crate::grid::build_layout(
        el,
        crate::grid::maximum_altitude_km(),
        layout.first_sample_delay_s,
        layout.sample_period_s,
        layout.cells(),
    );
    let plans = grid[native_prefix..]
        .iter()
        .flat_map(|gate| {
            (1..=NL)
                .map(move |lag| gate_coefficients(codes, &gate.native_cells, &gate.weights, lag))
        })
        .collect();
    (plans, grid)
}

fn gate_coefficients(
    codes: &[Vec<f64>],
    cells: &[usize],
    weights: &[f64],
    lag: usize,
) -> Vec<Coeff> {
    let nk = codes.len();
    // A 32-code (weak) cycle cancels only whole-baud cross terms: no
    // half-baud (odd sample) lag estimates are formed.
    if nk == 32 && lag % 2 == 1 {
        return vec![];
    }
    // A gate uses only the samples spanned by its cells and one coded pulse.
    let start = 2 * cells[0];
    let n = 2 * (cells[cells.len() - 1] - cells[0]) + 64;
    let mut coeff = vec![0f64; nk * n];
    let branches: Vec<_> = [(0, lag / 2), (1, (lag + 1) / 2)]
        .into_iter()
        .filter(|(_, l)| *l > 0)
        .collect();
    for (a, l) in &branches {
        let factor = (if lag % 2 == 1 { 2. } else { 1. }) / (branches.len() * nk * (32 - l)) as f64;
        for b in 0..32 - l {
            for (j, weight) in cells.iter().zip(weights) {
                let k = j * 2 - start + b * 2 + a;
                for c in 0..nk {
                    coeff[c * n + k] += factor * weight * codes[c][b] * codes[c][b + l];
                }
            }
        }
    }
    coeff
        .into_iter()
        .enumerate()
        .filter(|(_, w)| w.abs() > 1e-14)
        .map(|(j, w)| Coeff {
            p: j / n,
            k: start + j % n,
            w,
        })
        .collect()
}
type PlanData = (Vec<Vec<Coeff>>, Vec<crate::grid::GateBin>);
#[cfg(test)]
fn plan(codes: &[Vec<f64>], el: f64) -> std::sync::Arc<PlanData> {
    plan_layout(codes, el, &Layout::ac_100khz(), 0)
}
fn plan_layout(
    codes: &[Vec<f64>],
    el: f64,
    layout: &Layout,
    native_prefix: usize,
) -> std::sync::Arc<PlanData> {
    use std::collections::BTreeMap;
    use std::hash::{Hash, Hasher};
    use std::sync::{Arc, Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<BTreeMap<(u64, u64), Arc<PlanData>>>> = OnceLock::new();
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    native_prefix.hash(&mut hash);
    crate::grid::maximum_altitude_km().to_bits().hash(&mut hash);
    layout.samples.hash(&mut hash);
    layout.sample_period_s.to_bits().hash(&mut hash);
    layout.first_sample_delay_s.to_bits().hash(&mut hash);
    for c in codes {
        for v in c {
            v.to_bits().hash(&mut hash);
        }
    }
    let key = (el.to_bits(), hash.finish());
    let mut cache = CACHE
        .get_or_init(|| Mutex::new(BTreeMap::new()))
        .lock()
        .unwrap();
    // Keep only the current plan: at 200 kHz with a 1200 km top one plan is
    // of order 1 GB, and beam-swinging runs visit many elevations per rank.
    if !cache.contains_key(&key) {
        cache.clear();
    }
    cache
        .entry(key)
        .or_insert_with(|| Arc::new(make_plan(codes, el, layout, native_prefix)))
        .clone()
}
/// On a native grid every gate uses the same signed code weights. Form each
/// voltage product once for all gates that use it, then accumulate adjacent
/// gates in parallel lanes. The sum within each gate retains pulse/sample order.
#[allow(clippy::too_many_arguments)]
fn native_lags(
    codes: &[Vec<f64>],
    first: usize,
    gates: usize,
    output_gates: usize,
    samples: usize,
    cycles: usize,
    voltage: &[C32],
    mask: &[u8],
    support: &[bool],
    means: &[C],
    counts: &[usize],
    noise: &[C],
    values: &mut [[f64; 2]],
    valid: &mut [bool],
) {
    let weights: Vec<_> = (1..=NL)
        .map(|lag| gate_coefficients(codes, &[0], &[1.], lag))
        .collect();
    let mut products = vec![C::default(); samples];
    let mut rejected = vec![0u8; samples];
    let mut sums = vec![C::default(); gates];
    let mut bad = vec![0u8; gates];
    for cycle in 0..cycles {
        for (l, coeffs) in weights.iter().enumerate() {
            let lag = l + 1;
            if coeffs.is_empty() {
                continue;
            }
            sums.fill(C::default());
            bad.fill(0);
            let mut last_code = None;
            for coeff in coeffs {
                if last_code != Some(coeff.p) {
                    last_code = Some(coeff.p);
                    let base = (cycle * codes.len() + coeff.p) * samples;
                    let mean_base = coeff.p * samples;
                    let stop = (2 * (first + gates - 1) + 64 - lag).min(samples - lag);
                    for k in 2 * first..stop {
                        let i = base + k;
                        let j = i + lag;
                        let subtract = support[k] || support[k + lag];
                        let nn = counts[mean_base + k].min(counts[mean_base + k + lag]);
                        let invalid = mask[i] != 0 || mask[j] != 0 || (subtract && nn < 4);
                        rejected[k] = u8::from(invalid);
                        products[k] = if invalid {
                            C::default()
                        } else {
                            let u = C::new(voltage[i].re as f64, voltage[i].im as f64);
                            let v = C::new(voltage[j].re as f64, voltage[j].im as f64);
                            let p = if subtract {
                                (u - means[mean_base + k])
                                    * (v - means[mean_base + k + lag]).conj()
                                    * nn as f64
                                    / (nn - 1) as f64
                            } else {
                                u * v.conj()
                            };
                            p - noise[lag]
                        };
                    }
                }
                let start = 2 * first + coeff.k;
                let end = start + 2 * gates - 1;
                let row = &products[start..end];
                let flags = &rejected[start..end];
                for (i, sum) in sums.iter_mut().enumerate() {
                    *sum += row[2 * i] * coeff.w;
                    bad[i] |= flags[2 * i];
                }
            }
            for g in 0..gates {
                let index = (cycle * output_gates + g) * NL + l;
                values[index] = [sums[g].re, sums[g].im];
                valid[index] = bad[g] == 0;
            }
        }
    }
}
pub fn decode(d: &Dwell, codes: &[Vec<f64>], out: &Path, keepmask: bool) -> Result<ProductDwell> {
    let (product, mask) = decode_recording(d, codes)?;
    save_dwell(out, &product, keepmask.then_some(mask.as_slice()))?;
    Ok(product)
}
/// Decode one recording dwell so its L2 density can be attached before writing.
pub fn decode_recording(d: &Dwell, codes: &[Vec<f64>]) -> Result<(ProductDwell, Vec<u8>)> {
    let mut frames = vec![];
    for s in &d.spans {
        let mut f = BufReader::new(fs::File::open(&s.file)?);
        f.seek(SeekFrom::Start(s.offset))?;
        for _ in 0..s.pulses {
            frames.push(read_frame(&mut f)?.ok_or_else(|| anyhow::anyhow!("EOF"))?);
        }
    }
    decode_samples(d, frames, &Layout::ac_100khz(), codes)
}
/// Decode already assembled receive windows (raw SYISR frames or Digital RF).
pub fn decode_frames(
    d: &Dwell,
    frames: Vec<crate::reader::Frame>,
    layout: &Layout,
    codes: &[Vec<f64>],
    out: &Path,
    keepmask: bool,
) -> Result<ProductDwell> {
    let (product, mask) = decode_samples(d, frames, layout, codes)?;
    save_dwell(out, &product, keepmask.then_some(mask.as_slice()))?;
    Ok(product)
}

fn decode_samples(
    d: &Dwell,
    frames: Vec<crate::reader::Frame>,
    layout: &Layout,
    codes: &[Vec<f64>],
) -> Result<(ProductDwell, Vec<u8>)> {
    let n = layout.samples;
    ensure!(
        frames.iter().all(|f| f.iq.len() == n),
        "every receive window must hold {n} samples"
    );
    ensure!(
        layout.quiet.0 < layout.quiet.1 && layout.quiet.1 + NL <= n,
        "quiet reference outside the receive window"
    );
    // Keep complete0..63 cycles only; partial file-edge dwell data is explicit.
    let first = frames
        .iter()
        .position(|f| f.header.little_code == 0)
        .ok_or_else(|| anyhow::anyhow!("no full cycle"))?;
    let nk = codes.len();
    let np = (frames.len() - first) / nk * nk;
    ensure!(np >= nk, "no complete code cycle");
    let frames = &frames[first..first + np];
    ensure!(
        frames
            .iter()
            .enumerate()
            .all(|(p, f)| f.header.little_code as usize == p % nk),
        "code phase sequence changed"
    );
    let x: Vec<C32> = frames.iter().flat_map(|f| f.iq.clone()).collect();
    let (mut mask, summary) = screen_with(&x, np, n, codes, 4, layout.sample_period_s);
    // Range checks against catalogued satellites need the hard-target echoes
    // that the screen removes: SYISR_NO_SCREEN keeps every sample.
    if std::env::var_os("SYISR_NO_SCREEN").is_some() {
        mask.iter_mut().for_each(|m| *m = 0);
    }
    let nc = np / nk;
    let mut noise = vec![C::default(); NL + 1];
    for l in 0..=NL {
        let mut count = 0;
        for p in 0..np {
            for k in layout.quiet.0..layout.quiet.1 {
                if mask[p * n + k] == 0 && mask[p * n + k + l] == 0 {
                    let a = x[p * n + k];
                    let b = x[p * n + k + l];
                    noise[l] +=
                        C::new(a.re as f64, a.im as f64) * C::new(b.re as f64, b.im as f64).conj();
                    count += 1;
                }
            }
        }
        ensure!(count > 100, "quiet reference rejected");
        noise[l] /= count as f64;
    }
    // Stationary-coherence detector uses independent first/second repeat halves.
    let mut ground = vec![];
    let mut means = vec![C::default(); nk * n];
    let mut mean_count = vec![0usize; nk * n];
    for c in 0..nk {
        for k in 0..n {
            for p in (c..np).step_by(nk) {
                if mask[p * n + k] == 0 {
                    means[c * n + k] += C::new(x[p * n + k].re as f64, x[p * n + k].im as f64);
                    mean_count[c * n + k] += 1;
                }
            }
            if mean_count[c * n + k] > 0 {
                means[c * n + k] /= mean_count[c * n + k] as f64;
            }
        }
    }
    for k in 0..n {
        let (mut cross, mut variance) = (0., 0.);
        for c in 0..nk {
            let mut half = [C::default(); 2];
            let mut count = [0usize; 2];
            let mut energy = [0.; 2];
            for (p, q) in (c..np).step_by(nk).enumerate() {
                let part = usize::from(p >= nc / 2);
                if mask[q * n + k] == 0 {
                    let v = C::new(x[q * n + k].re as f64, x[q * n + k].im as f64);
                    half[part] += v;
                    energy[part] += v.norm_sqr();
                    count[part] += 1;
                }
            }
            if count.iter().all(|n| *n >= 4) {
                let a = half[0] / count[0] as f64;
                let b = half[1] / count[1] as f64;
                cross += (a * b.conj()).re;
                let va = (energy[0] / count[0] as f64 - a.norm_sqr()).max(0.) / count[0] as f64;
                let vb = (energy[1] / count[1] as f64 - b.norm_sqr()).max(0.) / count[1] as f64;
                variance += va * vb / 2.;
            }
        }
        if cross > 8. * variance.sqrt().max(1e-20) {
            ground.push(k);
        }
    }
    // Three adjacent detections and ten-sample support margin.
    let original = ground.clone();
    ground.retain(|k| {
        original.binary_search(&k.saturating_sub(1)).is_ok()
            && original.binary_search(&(k + 1)).is_ok()
    });
    let mut support = vec![false; n];
    for &k in &ground {
        for j in k.saturating_sub(10)..(k + 11).min(n) {
            support[j] = true;
        }
    }
    let grid = crate::grid::build_layout(
        d.el,
        crate::grid::maximum_altitude_km(),
        layout.first_sample_delay_s,
        layout.sample_period_s,
        layout.cells(),
    );
    ensure!(
        !grid.is_empty(),
        "no gates within the configured altitude limits"
    );
    let ng = grid.len();
    let heights = grid.iter().map(|g| g.altitude_km).collect();
    let ranges = grid.iter().map(|g| g.slant_range_km).collect();
    let widths = grid
        .iter()
        .map(|g| g.upper_altitude_km - g.lower_altitude_km)
        .collect();
    let mut altitude_edges_km: Vec<_> = grid.iter().map(|g| g.lower_altitude_km).collect();
    altitude_edges_km.push(grid.last().unwrap().upper_altitude_km);
    let mut values = vec![[0.; 2]; nc * ng * NL];
    let mut valid = vec![false; values.len()];
    // A native gate translates a single range response by two samples. Wide
    // gates still use their individually weighted coefficients.
    let first = grid[0].native_cells[0];
    let native_prefix = grid
        .iter()
        .enumerate()
        .take_while(|(i, g)| g.native_cells == [first + i] && g.weights == [1.0])
        .count();
    if native_prefix > 0 {
        native_lags(
            codes,
            first,
            native_prefix,
            ng,
            n,
            nc,
            &x,
            &mask,
            &support,
            &means,
            &mean_count,
            &noise,
            &mut values,
            &mut valid,
        );
    }
    if native_prefix < ng {
        let cached = plan_layout(codes, d.el, layout, native_prefix);
        let (plans, _) = cached.as_ref();
        for cycle in 0..nc {
            for (gate, coeff) in plans.iter().enumerate() {
                let l = gate % NL + 1;
                let mut sum = C::default();
                let mut good = !coeff.is_empty();
                for a in coeff {
                    let p = cycle * nk + a.p;
                    let i = p * n + a.k;
                    let j = i + l;
                    if mask[i] != 0 || mask[j] != 0 {
                        good = false;
                        continue;
                    }
                    let u = C::new(x[i].re as f64, x[i].im as f64);
                    let v = C::new(x[j].re as f64, x[j].im as f64);
                    let mut product = u * v.conj();
                    if support[a.k] || support[a.k + l] {
                        let nn = mean_count[a.p * n + a.k].min(mean_count[a.p * n + a.k + l]);
                        if nn < 4 {
                            good = false;
                            continue;
                        }
                        product = (u - means[a.p * n + a.k])
                            * (v - means[a.p * n + a.k + l]).conj()
                            * nn as f64
                            / (nn - 1) as f64;
                    }
                    sum += (product - noise[l]) * a.w;
                }
                let idx = (cycle * ng + native_prefix) * NL + gate;
                values[idx] = [sum.re, sum.im];
                valid[idx] = good;
            }
        }
    }
    let product = ProductDwell {
        schema: "syisr-ac-native-adaptive-dwell-v2".into(),
        dwell: d.clone(),
        pulses: np,
        cycles: nc,
        cycle_time: (0..nc)
            .map(|c| frames[c * nk].header.header_clock_unix_s - 28800.)
            .collect(),
        heights,
        ranges,
        widths,
        altitude_edges_km,
        values,
        valid,
        noise: noise.iter().map(|v| [v.re, v.im]).collect(),
        mask_summary: summary,
        ground_samples: ground,
        reference_ne: vec![None; ng],
        reference_ne_error: vec![None; ng],
        layout: Some(layout.clone()),
    };
    Ok((product, mask))
}

pub fn save_dwell(out: &Path, product: &ProductDwell, mask: Option<&[u8]>) -> Result<()> {
    save_with(out, product, |f| {
        if let Some(mask) = mask {
            let layout = product.layout.as_ref().ok_or_else(|| anyhow::anyhow!("missing receive layout"))?;
            f.new_dataset::<u8>()
                .shape((product.pulses, layout.samples))
                .deflate(4)
                .create("voltage_mask")?
                .write_raw(mask)?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod native_tests {
    use super::*;
    #[test]
    fn translated_native_lags_match_each_gate_with_masks_and_clutter() {
        let strong = phase(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/m32-reference.bc"
        )))
        .unwrap();
        let (n, gates, first, cycles) = (84usize, 7, 2, 2);
        for codes in [&strong[..32], &strong[..]] {
            let nk = codes.len();
            let x: Vec<_> = (0..n * nk * cycles)
                .map(|i| {
                    C32::new(
                        ((i * 53 % 251) as f32 - 123.) * 0.7,
                        ((i * 31 % 317) as f32 - 140.) * 0.3,
                    )
                })
                .collect();
            let mask: Vec<_> = (0..x.len()).map(|i| u8::from(i % 1427 == 3)).collect();
            let ground: Vec<_> = (0..n).map(|k| (15..27).contains(&k)).collect();
            let means: Vec<_> = (0..n * nk)
                .map(|i| C::new((i % 7) as f64 / 3., -(i as f64) / 99.))
                .collect();
            let counts: Vec<_> = (0..n * nk)
                .map(|i| if i % 1957 == 18 { 2 } else { 7 })
                .collect();
            let noise: Vec<_> = (0..=NL)
                .map(|l| C::new(l as f64 * 0.1, -(l as f64) * 0.02))
                .collect();
            let output_gates = gates + 3; // Three wide gates follow the native prefix.
            let mut a = vec![[0.; 2]; cycles * output_gates * NL];
            let mut accepted = vec![false; a.len()];
            native_lags(
                codes,
                first,
                gates,
                output_gates,
                n,
                cycles,
                &x,
                &mask,
                &ground,
                &means,
                &counts,
                &noise,
                &mut a,
                &mut accepted,
            );
            for g in 0..gates {
                for lag in 1..=NL {
                    let coeffs = gate_coefficients(codes, &[first + g], &[1.], lag);
                    for cy in 0..cycles {
                        let mut sum = C::default();
                        let mut good = !coeffs.is_empty();
                        for c in &coeffs {
                            let k = c.p * n + c.k;
                            let i = cy * nk * n + k;
                            let sub = ground[c.k] || ground[c.k + lag];
                            let nn = counts[k].min(counts[k + lag]);
                            if mask[i] != 0 || mask[i + lag] != 0 || (sub && nn < 4) {
                                good = false;
                                continue;
                            }
                            let u = C::new(x[i].re as f64, x[i].im as f64);
                            let v = C::new(x[i + lag].re as f64, x[i + lag].im as f64);
                            let p = if sub {
                                (u - means[k]) * (v - means[k + lag]).conj() * nn as f64
                                    / (nn - 1) as f64
                            } else {
                                u * v.conj()
                            };
                            sum += (p - noise[lag]) * c.w;
                        }
                        let idx = (cy * output_gates + g) * NL + lag - 1;
                        assert_eq!(a[idx], [sum.re, sum.im]);
                        assert_eq!(accepted[idx], good);
                    }
                }
            }
        }
    }
    #[test]
    fn homogeneous_acf_and_background_cancel_on_native_and_wide_gates() {
        let c = phase(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/m32-reference.bc"
        )))
        .unwrap();
        let p = plan(&c, 90.);
        let (plans, grid) = p.as_ref();
        assert!(grid.len() > 100);
        for g in [0, 40, grid.len() - 1] {
            for lag in [1, 2, 5, 20, 62] {
                let raw: Vec<f64> = (0..64)
                    .map(|code| {
                        (0..64 - lag)
                            .map(|s| c[code][s / 2] * c[code][(s + lag) / 2])
                            .sum()
                    })
                    .collect();
                let coeff = &plans[g * NL + lag - 1];
                let estimate: f64 = coeff.iter().map(|a| a.w * raw[a.p]).sum();
                let background: f64 = coeff.iter().map(|a| a.w).sum();
                assert!(
                    (estimate - 2.).abs() < 1e-10,
                    "gate{g} lag{lag}: {estimate}"
                );
                assert!(background.abs() < 1e-10);
            }
        }
    }

    #[test]
    fn ion_line_drf_layout_has_half_length_native_cells_and_unbiased_plans() {
        let c = phase(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/m32-reference.bc"
        )))
        .unwrap();
        let layout = Layout {
            samples: 1838,
            sample_period_s: 5e-6,
            first_sample_delay_s: 475e-6,
            quiet: (1725, 1775),
        };
        let p = plan_layout(&c, 90., &layout, 0);
        let (plans, grid) = p.as_ref();
        let bottom = &grid[5];
        assert!((bottom.upper_altitude_km - bottom.lower_altitude_km - 1.49896229).abs() < 1e-8);
        assert!(
            (grid[0].slant_range_km
                - (475e-6 * 149896.229 + grid[0].native_cells[0] as f64 * 1.49896229))
                .abs()
                < 1e-9
        );
        for g in [0, grid.len() / 2, grid.len() - 1] {
            for lag in [1, 2, 7, 62] {
                let raw: Vec<f64> = (0..64)
                    .map(|code| {
                        (0..64 - lag)
                            .map(|s| c[code][s / 2] * c[code][(s + lag) / 2])
                            .sum()
                    })
                    .collect();
                let coeff = &plans[g * NL + lag - 1];
                let estimate: f64 = coeff.iter().map(|a| a.w * raw[a.p]).sum();
                let background: f64 = coeff.iter().map(|a| a.w).sum();
                assert!(
                    (estimate - 2.).abs() < 1e-10,
                    "gate{g} lag{lag}: {estimate}"
                );
                assert!(background.abs() < 1e-10);
            }
        }
    }

    #[test]
    fn weak_32_code_cycle_decodes_whole_baud_lags_only() {
        let all = phase(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/m32-reference.bc"
        )))
        .unwrap();
        let c: Vec<Vec<f64>> = all[..32].to_vec();
        let layout = Layout {
            samples: 1838,
            sample_period_s: 5e-6,
            first_sample_delay_s: 475e-6,
            quiet: (1725, 1775),
        };
        let p = plan_layout(&c, 90., &layout, 0);
        let (plans, grid) = p.as_ref();
        for g in [0, grid.len() / 2, grid.len() - 1] {
            for lag in 1..=NL {
                let coeff = &plans[g * NL + lag - 1];
                if lag % 2 == 1 {
                    assert!(coeff.is_empty(), "half-baud lag {lag} formed");
                    continue;
                }
                let raw: Vec<f64> = (0..32)
                    .map(|code| {
                        (0..64 - lag)
                            .map(|s| c[code][s / 2] * c[code][(s + lag) / 2])
                            .sum()
                    })
                    .collect();
                let estimate: f64 = coeff.iter().map(|a| a.w * raw[a.p]).sum();
                let background: f64 = coeff.iter().map(|a| a.w).sum();
                assert!(
                    (estimate - 2.).abs() < 1e-10,
                    "gate{g} lag{lag}: {estimate}"
                );
                // Unlike the full set, weak-subset weights need not sum to zero:
                // uncoded stationary lag products (receiver noise) are removed by
                // the explicit noise[l] subtraction before weighting, not by the code.
                assert!(background.is_finite());
            }
        }
    }
}
