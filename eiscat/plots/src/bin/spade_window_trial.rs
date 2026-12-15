//! Paired full-day, range-matched comparison of SPADE coherence windows.
use anyhow::{ensure, Result};
use hdf5::File;
use rustplotlib::*;
use std::path::Path;

const SERIES: [&str; 3] = ["lag_real", "hybrid_30us_lag_real", "hybrid_60us_lag_real"];
const BIN_S: f64 = 600.;

fn percentile(mut values: Vec<f64>, p: f64) -> f64 {
    values.retain(|x| x.is_finite());
    if values.is_empty() {
        return f64::NAN;
    }
    let index = ((values.len() - 1) as f64 * p).round() as usize;
    *values.select_nth_unstable_by(index, f64::total_cmp).1
}

fn score(values: &[f64]) -> f64 {
    const MIN_RECORDS: usize = 10;
    if values.len() < MIN_RECORDS {
        return f64::NAN;
    }
    let median = percentile(values.to_vec(), 0.5);
    let spread = 1.4826 * percentile(values.iter().map(|v| (v - median).abs()).collect(), 0.5);
    if spread > 0. {
        median * (values.len() as f64).sqrt() / spread
    } else {
        f64::NAN
    }
}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        a.len() == 3,
        "spade_window_trial PROFILES.h5 SUMMARY.h5 OUTPUT.png"
    );
    let f = File::open(&a[0])?;
    let ranges = f.dataset("slant_range_km")?.read_raw::<f64>()?;
    let widths = f.dataset("gate_width_km")?.read_raw::<f64>()?;
    ensure!(
        f.dataset("lag_s")?.size() == 1,
        "Expected the trial's 10 µs standard lag"
    );
    let mut records = vec![];
    let mut total = 0;
    for name in f
        .member_names()?
        .into_iter()
        .filter(|n| n.starts_with("batch_"))
    {
        let group = f.group(&name)?;
        let times = group.dataset("end_unix_s")?.read_raw::<f64>()?;
        let noise = group.dataset("receiver_power")?.read_raw::<f64>()?;
        let products = SERIES
            .iter()
            .map(|key| group.dataset(key)?.read_raw::<f32>())
            .collect::<hdf5::Result<Vec<_>>>()?;
        for (i, &time) in times.iter().enumerate() {
            total += 1;
            if noise[i] > 0. && noise[i].is_finite() {
                let paired: Vec<[f64; 3]> = (0..ranges.len())
                    .map(|j| {
                        std::array::from_fn(|k| {
                            f64::from(products[k][i * ranges.len() + j]) / noise[i]
                        })
                    })
                    .collect();
                records.push((time, paired));
            }
        }
    }
    ensure!(!records.is_empty());
    records.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let origin = (records[0].0 / BIN_S).floor() * BIN_S;
    let n = ((records.last().unwrap().0 - origin) / BIN_S) as usize + 1;
    let mut accumulated = vec![Vec::<[f64; 3]>::new(); ranges.len() * n];
    for (time, row) in &records {
        let i = ((*time - origin) / BIN_S) as usize;
        for (j, value) in row.iter().enumerate() {
            if value.iter().all(|x| x.is_finite()) {
                accumulated[j * n + i].push(*value);
            }
        }
    }
    let mut data = vec![vec![f64::NAN; accumulated.len()]; SERIES.len()];
    for (j, values) in accumulated.iter().enumerate() {
        for (k, series) in data.iter_mut().enumerate() {
            series[j] = score(&values.iter().map(|x| x[k]).collect::<Vec<_>>());
        }
    }
    let out = File::create_excl(&a[1])?;
    out.new_dataset_builder()
        .with_data(&ranges)
        .create("slant_range_km")?;
    out.new_dataset_builder()
        .with_data(
            &(0..=n)
                .map(|i| origin + i as f64 * BIN_S)
                .collect::<Vec<_>>(),
        )
        .create("utc_unix_edges")?;
    println!("{total} decoded records, {} usable", records.len());
    for (name, values) in SERIES.iter().zip(&data) {
        out.new_dataset::<f64>()
            .shape((ranges.len(), n))
            .create(*name)?
            .write_raw(values)?;
        let band = |lo: f64, hi: f64| {
            ranges
                .iter()
                .enumerate()
                .filter(|(_, r)| (lo..hi).contains(*r))
                .flat_map(|(j, _)| values[j * n..(j + 1) * n].iter().copied())
                .collect::<Vec<_>>()
        };
        let cutoff = percentile(band(1700., 1980.), 0.95);
        let topside = band(650., 815.);
        let usable = topside.iter().filter(|x| x.is_finite()).count();
        let above = topside.iter().filter(|x| **x > cutoff).count();
        println!("{name}: median 550–650={:.2}, 650–815={:.2}, 842–930={:.2}, control median={:.2}, control p95={cutoff:.2}, above control p95={above}/{usable}",
            percentile(band(550.,650.),0.5), percentile(topside,0.5),
            percentile(band(842.,930.),0.5), percentile(band(1700.,1980.),0.5));
    }
    let hour0 = origin.rem_euclid(86400.) / 3600.;
    let x: Vec<_> = (0..=n).map(|i| hour0 + i as f64 * BIN_S / 3600.).collect();
    let mut y: Vec<_> = ranges
        .iter()
        .zip(&widths)
        .map(|(r, w)| r - w / 2.)
        .collect();
    y.push(ranges[ranges.len() - 1] + widths[widths.len() - 1] / 2.);
    let mut fig = Figure::new(IntendedUse::Custom {
        width_mm: 220.,
        font_pt: 10.,
    });
    fig.height_mm = 181.;
    fig.labels.push(Label::new(
        "EISCAT UHF · Topside coherent trial · 17–18 September 2023",
        110.,
        7.,
    ));
    let scale = fig.scale(Scale::new(
        [-12., 12.],
        Normalization::Linear,
        ColorMap::diverging(),
    )?);
    for (i, name) in [
        "Standard alternating code",
        "30 µs coherent window",
        "60 µs coherent window",
    ]
    .into_iter()
    .enumerate()
    {
        let top = 20. + i as f64 * 47.;
        fig.labels.push(Label::new(name, 109., top - 3.));
        let mut axes = Axes::new(
            [x[0], x[n]],
            [500., 2000.],
            if i == 2 { "Time (UTC)" } else { "" },
            "Slant range (km)",
        );
        axes.yticks = vec![500., 1000., 1500., 2000.];
        axes.xticks = if i == 2 {
            (0..=48)
                .step_by(3)
                .map(f64::from)
                .filter(|t| *t >= x[0] && *t <= x[n])
                .collect()
        } else {
            vec![]
        };
        axes.xticklabels = Some(
            axes.xticks
                .iter()
                .map(|t| format!("{:02}:00", *t as usize % 24))
                .collect(),
        );
        let mut panel = Panel::new(Rect::new(23., top, 171., 39.), axes);
        panel.pcolormesh(x.clone(), y.clone(), data[i].clone(), scale)?;
        fig.panels.push(panel);
    }
    fig.colorbars.push(Colorbar::new(
        Rect::new(198., 20., 3., 133.),
        scale,
        "Signed detection score",
        vec![-12., -6., 0., 6., 12.],
    ));
    fig.save(Path::new(&a[2]))?;
    Ok(())
}
