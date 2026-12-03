//! Figures for the HPLA Sanya full-profile methods memo.
//! Usage: sanya_methods REFERENCE.h5 CONFIG.json OUTPUT_DIR
use anyhow::{ensure, Result};
use rustplotlib::*;
use std::path::Path;
use syisr_ac::{
    campaign,
    h_transition::Shape,
    lp480,
    lp480_fit::Reference,
    sanya::config::Analysis,
    spline::{h_weight, Spline},
    theory::Theory,
};
const BLUE: &str = "#165885";
const RED: &str = "#B24C21";
const GREEN: &str = "#137566";
fn panel(x: [f64; 2], y: [f64; 2], xl: &str, yl: &str) -> Panel {
    Panel::new(Rect::new(22., 5., 149., 46.), Axes::new(x, y, xl, yl))
}
fn line(p: &mut Panel, points: Vec<[f64; 2]>, color: &str) {
    p.push(Layer::Line(Line::new(points, color)));
}
fn export(out: &Path, name: &str, p: Panel) -> Result<()> {
    let layout = ArticleLayout::new(179.324, 10.)?;
    let mut fig = layout.figure(1., 68.)?;
    fig.panels.push(p);
    fig.save_for_article(
        out.join(format!("{name}.pdf")),
        &format!("figures/memo112/{name}.pdf"),
    )
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        args.len() == 4,
        "sanya_methods REFERENCE.h5 CONFIG.json OUTPUT_DIR"
    );
    let r: Reference = campaign::load(Path::new(&args[1]))?;
    let config: Analysis = serde_json::from_slice(&std::fs::read(&args[2])?)?;
    let model = config
        .brownian
        .ok_or_else(|| anyhow::anyhow!("a finite-beam recipe is required"))?;
    let out = Path::new(&args[3]);
    std::fs::create_dir_all(out)?;
    let mut p = panel(
        [400., 1800.],
        [0., 1.],
        "Altitude (km)",
        "Hydrogen ion fraction",
    );
    let constant = Shape {
        altitude_km: vec![0., 2000.],
        scale_height_km: vec![100., 100.],
        source: String::new(),
    };
    for (shape, w, c) in [
        (&constant, 100., "#787878"),
        (&r.shape, 100., BLUE),
        (&r.shape, 50., RED),
    ] {
        line(
            &mut p,
            (400..=1800)
                .map(|z| {
                    [
                        z as f64,
                        h_weight(z as f64) * shape.evaluate(z as f64, Shape::encode(950., w)).0,
                    ]
                })
                .collect(),
            c,
        );
    }
    export(out, "composition", p)?;
    let s = Spline::adaptive_to(1800.);
    let mut p = panel(
        [100., 1800.],
        [0., 1.02],
        "Altitude (km)",
        "Cubic basis weight",
    );
    for i in 0..s.count() {
        line(
            &mut p,
            (100..=1800)
                .step_by(2)
                .map(|z| {
                    [
                        z as f64,
                        s.weights(z as f64)
                            .iter()
                            .find(|x| x.0 == i)
                            .map_or(0., |x| x.1),
                    ]
                })
                .collect(),
            [BLUE, RED, GREEN][i % 3],
        );
    }
    export(out, "basis", p)?;
    let mut p = panel(
        [100., 1800.],
        [0., 200.],
        "Lower knot altitude (km)",
        "Interval to next knot (km)",
    );
    for (s, c) in [(s, BLUE), (Spline::coarse_topside_to(1800.), RED)] {
        let mut k = s.knots;
        k.dedup();
        line(
            &mut p,
            k.windows(2)
                .flat_map(|v| [[v[0], v[1] - v[0]], [v[1], v[1] - v[0]]])
                .collect(),
            c,
        );
    }
    export(out, "knots", p)?;
    let mut p = panel(
        [-15., 15.],
        [0., 0.32],
        "Frequency offset (kHz)",
        "Spectral density (per kHz)",
    );
    for (angle, c) in [(0., BLUE), (1., RED), (6., GREEN)] {
        let k = 2. * std::f64::consts::TAU * config.radar_hz / 299792458.;
        let t = Theory::with_model(40000., angle, k, 500., Some(model.clone()))?;
        let (s, m) = t.spectrum_with_mass(1000., 2000., 0., 0.05, 0., 3e11);
        eprintln!(
            "aspect {angle} mass {m} peak per kHz {}",
            1000. * s.iter().copied().fold(0., f64::max)
        );
        line(
            &mut p,
            t.f.iter()
                .zip(s)
                .filter(|(f, _)| f.abs() <= 15000.)
                .map(|(f, y)| [f / 1000., y * 1000.])
                .collect(),
            c,
        );
    }
    export(out, "spectra", p)?;
    let mut p = panel(
        [100., 1800.],
        [0., 30.],
        "Nominal slant range (km)",
        "Altitude correction magnitude (km)",
    );
    for (el, c) in [(90., BLUE), (60., RED), (45., GREEN)] {
        line(
            &mut p,
            (100..=1800)
                .map(|j| {
                    let r = j as f64;
                    [
                        r,
                        lp480::altitude(r, el) - lp480::altitude(r - 0.299792458 * 162. / 2., el),
                    ]
                })
                .collect(),
            c,
        );
    }
    export(out, "delay", p)?;
    Ok(())
}
