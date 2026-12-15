//! Paired short-lag detection using the same raw records and range gates.
use anyhow::{ensure, Result};
use hdf5::File;
use rustplotlib::*;
use std::path::Path;

fn median(mut v: Vec<f64>) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_unstable_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() == 2, "spade_hybrid_plot PILOT.h5 OUTPUT.png");
    let f = File::open(&args[0])?;
    let ranges = f.dataset("slant_range_km")?.read_raw::<f64>()?;
    let lag_count = f.dataset("lag_s")?.size();
    let mut records = vec![];
    for key in f
        .member_names()?
        .into_iter()
        .filter(|s| s.starts_with("batch_"))
    {
        let g = f.group(&key)?;
        let noise = g.dataset("receiver_power")?.read_raw::<f64>()?;
        let time = g.dataset("end_unix_s")?.read_raw::<f64>()?;
        let a = g.dataset("lag_real")?.read_raw::<f32>()?;
        let b = g.dataset("hybrid_lag_real")?.read_raw::<f32>()?;
        for (i, &n) in noise.iter().enumerate() {
            if n.is_finite() && n > 0. {
                let values: Vec<_> = (0..ranges.len())
                    .map(|j| {
                        let k = i * ranges.len() + j;
                        [f64::from(a[k * lag_count]) / n, f64::from(b[k]) / n]
                    })
                    .collect();
                records.push((time[i], values));
            }
        }
    }
    ensure!(!records.is_empty());
    records.sort_by(|a, b| a.0.total_cmp(&b.0));
    let groups = records.chunk_by(|a, b| b.0 - a.0 < 40.);
    let mut blocks = vec![];
    for group in groups.filter(|r| r.len() >= 8) {
        let per_gate: Vec<_> = (0..ranges.len())
            .map(|j| {
                std::array::from_fn::<_, 2, _>(|method| {
                    let values: Vec<_> = group.iter().map(|r| r.1[j][method]).collect();
                    let center = median(values.clone());
                    let scatter =
                        1.4826 * median(values.iter().map(|v| (v - center).abs()).collect());
                    if scatter > 0. {
                        center / scatter * (group.len() as f64).sqrt()
                    } else {
                        f64::NAN
                    }
                })
            })
            .collect();
        blocks.push(per_gate);
    }
    ensure!(!blocks.is_empty());
    let curves: Vec<_> = (0..2)
        .map(|method| {
            (0..ranges.len())
                .map(|j| median(blocks.iter().map(|b| b[j][method]).collect()))
                .collect::<Vec<_>>()
        })
        .collect();
    println!("{} records in {} blocks", records.len(), blocks.len());
    for (lo, hi) in [
        (250., 450.),
        (550., 650.),
        (650., 815.),
        (842., 930.),
        (1150., 1300.),
        (1700., 1980.),
    ] {
        let med: Vec<_> = curves
            .iter()
            .map(|c| {
                median(
                    ranges
                        .iter()
                        .zip(c)
                        .filter(|(r, _)| (lo..hi).contains(*r))
                        .map(|(_, v)| *v)
                        .collect(),
                )
            })
            .collect();
        println!(
            "{lo}–{hi} km: {:.2} standard / {:.2} coherent",
            med[0], med[1]
        );
    }
    let scores = ranges
        .iter()
        .enumerate()
        .filter(|(_, r)| (200. ..2000.).contains(*r));
    let lower = scores
        .clone()
        .map(|(j, _)| curves[0][j].min(curves[1][j]))
        .fold(0., f64::min);
    let upper = scores
        .map(|(j, _)| curves[0][j].max(curves[1][j]))
        .fold(1., f64::max);
    let mut fig = Figure::new(IntendedUse::Custom {
        width_mm: 210.,
        font_pt: 10.,
    });
    fig.height_mm = 112.;
    fig.labels
        .push(Label::new("EISCAT UHF · Paired 10 µs lag trial", 105., 7.));
    let mut panel = Panel::new(
        Rect::new(22., 24., 172., 66.),
        Axes::new(
            [200., 2000.],
            [10. * (lower / 10.).floor(), 10. * (upper / 10.).ceil()],
            "Slant range (km)",
            "Median signed detection score",
        ),
    );
    for (i, (name, color)) in [
        ("Standard alternating-code lag", "#245b9c"),
        ("Code-corrected coherent windows (60 µs)", "#aa402d"),
    ]
    .into_iter()
    .enumerate()
    {
        let points = ranges
            .iter()
            .zip(&curves[i])
            .filter(|&(r, v)| (200. ..2000.).contains(r) && v.is_finite())
            .map(|(&r, &v)| [r, v])
            .collect();
        panel.push(Layer::Line(Line::new(points, color)));
        let mut label = Label::new(name, [59., 151.][i], 16.);
        label.color = color.into();
        fig.labels.push(label);
    }
    fig.panels.push(panel);
    fig.save(Path::new(&args[1]))?;
    Ok(())
}
