//! ionline_acf_plot DECODED.h5 OUT_PREFIX
//!
//! Plots a `syisr_ac decode-drf` product: a) cycle-averaged real lag product at
//! the first lag against altitude; b) real lag products normalized by their
//! first lag at selected altitudes. Lags are in units of the 5 us sample period
//! recorded in the product layout. These are decoded alternating-code lag
//! products (background subtracted), not fitted plasma parameters.
include!("../glibc217.rs");
use anyhow::{ensure, Result};
use rustplotlib::*;

const NL: usize = 62;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 3, "DECODED.h5 OUT_PREFIX");
    let f = hdf5::File::open(&a[1])?;
    let json = f.dataset("json_utf8")?.read_raw::<u8>()?;
    let p: serde_json::Value = serde_json::from_slice(&json)?;
    let heights: Vec<f64> = serde_json::from_value(p["heights"].clone())?;
    let values: Vec<[f64; 2]> = serde_json::from_value(p["values"].clone())?;
    let valid: Vec<bool> = serde_json::from_value(p["valid"].clone())?;
    let cycles = p["cycles"].as_u64().unwrap() as usize;
    let period = p["layout"]["sample_period_s"].as_f64().unwrap_or(1e-5);
    let ng = heights.len();
    ensure!(values.len() == cycles * ng * NL, "unexpected product shape");
    // Mean over valid cycles of Re R(gate, lag).
    let mean = |g: usize, l: usize| -> Option<f64> {
        let (mut s, mut n) = (0., 0usize);
        for c in 0..cycles {
            let i = c * ng * NL + g * NL + l - 1;
            if valid[i] {
                s += values[i][0];
                n += 1;
            }
        }
        (n > 0).then(|| s / n as f64)
    };
    let lag1: Vec<[f64; 2]> = (0..ng)
        .filter_map(|g| mean(g, 1).map(|v| [v, heights[g]]))
        .collect();
    let peak = lag1.iter().map(|p| p[0]).fold(0., f64::max);
    ensure!(peak > 0., "no positive first-lag power");
    let mut fig = ArticleLayout::new(177., 10.)?.figure(1., 72.)?;
    let ids = fig.grid(1, 2)?;
    let lo = lag1.iter().map(|p| p[0]).fold(0., f64::min);
    fig.panels[ids[0]].axes = Some(Axes::new(
        [lo.min(0.) / peak, 1.05],
        [100., heights.last().copied().unwrap_or(1000.)],
        r"$\mathrm{Re}\,R(5\,\mu\mathrm{s})/\max$",
        r"$\mathrm{altitude}\;[\mathrm{km}]$",
    ));
    fig.panels[ids[0]].plot(
        lag1.iter().map(|p| [p[0] / peak, p[1]]).collect(),
        "decoded",
    );
    fig.panels[ids[1]].axes = Some(Axes::new(
        [0., NL as f64 * period * 1e6],
        [-0.4, 1.05],
        r"$\mathrm{lag}\;[\mu\mathrm{s}]$",
        r"$\mathrm{Re}\,R(\tau)/\mathrm{Re}\,R(5\,\mu\mathrm{s})$",
    ));
    for target in [200., 300., 400., 600.] {
        let g = (0..ng)
            .min_by(|&i, &j| {
                (heights[i] - target)
                    .abs()
                    .total_cmp(&(heights[j] - target).abs())
            })
            .unwrap();
        let Some(r1) = mean(g, 1) else { continue };
        let pts: Vec<[f64; 2]> = (1..=NL)
            .filter_map(|l| mean(g, l).map(|v| [l as f64 * period * 1e6, v / r1]))
            .collect();
        fig.panels[ids[1]].plot(pts, format!("{:.0} km", heights[g]));
    }
    fig.labels.push(Label::new(r"$a)$", 12., 4.));
    fig.labels.push(Label::new(r"$b)$", 100., 4.));
    for ext in ["png", "svg"] {
        fig.save(format!("{}.{ext}", a[2]))?;
    }
    println!("{cycles} cycles, {ng} gates");
    Ok(())
}
