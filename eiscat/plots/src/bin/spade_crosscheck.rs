//! Compare short-window coherent and standard AC estimates on identical dumps and gates.
use anyhow::{ensure, Result};
use hdf5::File;
use rustplotlib::*;
use std::{collections::BTreeMap, path::Path};

const BIN: f64 = 600.;

#[derive(Clone, Copy, Default)]
struct Stats {
    n: u32,
    mean: f64,
    m2: f64,
}
impl Stats {
    fn add(&mut self, x: f64) {
        self.n += 1;
        let d = x - self.mean;
        self.mean += d / f64::from(self.n);
        self.m2 += d * (x - self.mean);
    }
    fn score(self) -> f64 {
        if self.n < 10 || self.m2 <= 0. {
            return f64::NAN;
        }
        let n = f64::from(self.n);
        self.mean / (self.m2 / (n * (n - 1.))).sqrt()
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() == 3,
        "spade_crosscheck STANDARD.h5 COHERENT.h5 OUTPUT.png"
    );
    let ac = File::open(&args[0])?;
    let co = File::open(&args[1])?;
    let ranges = ac.dataset("slant_range_km")?.read_raw::<f64>()?;
    let widths = ac.dataset("gate_width_km")?.read_raw::<f64>()?;
    let lag_count = ac.dataset("lag_s")?.size();
    let ar: Vec<usize> = ranges
        .iter()
        .enumerate()
        .filter_map(|(i, &r)| (650. ..2000.).contains(&r).then_some(i))
        .collect();
    let cr = co.dataset("slant_range_km")?.read_raw::<f64>()?;
    let dr = cr[1] - cr[0];
    let overlapping: Vec<Vec<_>> = ar
        .iter()
        .map(|&i| {
            let lo = ranges[i] - widths[i] / 2.;
            let hi = ranges[i] + widths[i] / 2.;
            cr.iter()
                .enumerate()
                .filter_map(|(j, &r)| {
                    let w = (hi.min(r + dr / 2.) - lo.max(r - dr / 2.)).max(0.);
                    (w > 0.).then_some((j, w))
                })
                .collect()
        })
        .collect();
    let mut records = BTreeMap::new();
    for b in ac
        .member_names()?
        .into_iter()
        .filter(|x| x.starts_with("batch_"))
    {
        let g = ac.group(&b)?;
        let time = g.dataset("end_unix_s")?.read_raw::<f64>()?;
        let tx = g.dataset("tx_power_w")?.read_raw::<f64>()?;
        let noise = g.dataset("receiver_power")?.read_raw::<f64>()?;
        let data = g.dataset("lag_real")?.read_raw::<f32>()?;
        for (i, &t) in time.iter().enumerate() {
            if !(tx[i] > 0. && noise[i] > 0.) {
                continue;
            }
            let v = ar
                .iter()
                .map(|&j| {
                    f64::from(data[(i * ranges.len() + j) * lag_count]) / (tx[i] / 1e6 * noise[i])
                })
                .collect::<Vec<_>>();
            records.insert((t * 1e3).round() as i64, v);
        }
    }
    ensure!(!records.is_empty());
    let origin = (*records.keys().next().unwrap() as f64 / 1e3 / BIN).floor() * BIN;
    let count = ((*records.keys().next_back().unwrap() as f64 / 1e3 - origin) / BIN) as usize + 1;
    let mut grid = vec![[Stats::default(); 2]; count * ar.len()];
    let mut pairs = 0;
    for b in co
        .member_names()?
        .into_iter()
        .filter(|x| x.starts_with("batch_"))
    {
        let g = co.group(&b)?;
        let time = g.dataset("end_unix_s")?.read_raw::<f64>()?;
        let pulses = g.dataset("valid_pulses")?.read_raw::<f64>()?;
        let reference = g.dataset("auto_power_reference")?.read_raw::<f64>()?;
        let tx = g.dataset("tx_power_w")?.read_raw::<f64>()?;
        let coherent = g.dataset("coherent_lag_real_sum")?.read_raw::<f64>()?;
        let power = g.dataset("auto_power_sum")?.read_raw::<f64>()?;
        for (i, &t) in time.iter().enumerate() {
            if !(pulses[i] > 0. && reference[i] > 0. && tx[i] > 0.) {
                continue;
            }
            let Some(standard) = records.get(&((t * 1e3).round() as i64)) else {
                continue;
            };
            let row = &power[i * cr.len()..(i + 1) * cr.len()];
            let (extreme, gates) = cr
                .iter()
                .zip(row)
                .filter(|(r, _)| (650. ..1400.).contains(*r))
                .fold((0, 0), |(n, m), (_, x)| {
                    (n + usize::from(*x > 10. * pulses[i] * reference[i]), m + 1)
                });
            if extreme * 10 >= gates {
                continue;
            }
            pairs += 1;
            let bin = ((t - origin) / BIN) as usize;
            let c = &coherent[i * cr.len()..(i + 1) * cr.len()];
            for (k, overlap) in overlapping.iter().enumerate() {
                let total: f64 = overlap.iter().map(|&(_, w)| w).sum();
                let mean = overlap.iter().map(|&(j, w)| w * c[j]).sum::<f64>()
                    / (total * pulses[i] * reference[i] * tx[i] / 1e6);
                if standard[k].is_finite() && mean.is_finite() {
                    grid[k * count + bin][0].add(standard[k]);
                    grid[k * count + bin][1].add(mean);
                }
            }
        }
    }
    let out: Vec<_> = grid
        .into_iter()
        .map(|pair| pair.map(Stats::score))
        .collect();
    println!("{pairs} matched records");
    for [lo, hi] in [[650., 850.], [850., 1050.], [1050., 1250.], [1700., 1950.]] {
        let mut cells: Vec<_> = ar
            .iter()
            .enumerate()
            .filter(|&(_, &i)| (lo..hi).contains(&ranges[i]))
            .flat_map(|(i, _)| out[i * count..(i + 1) * count].iter().copied())
            .filter(|c| c.iter().all(|x| x.is_finite()))
            .collect();
        if cells.is_empty() {
            continue;
        }
        let n = cells.len() / 2;
        cells.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let standard = cells[n][0];
        cells.sort_by(|a, b| a[1].total_cmp(&b[1]));
        println!(
            "{lo}–{hi} km: {} paired cells, median signed score {:.2} / {:.2}",
            cells.len(),
            standard,
            cells[n][1]
        );
    }

    let time0 = origin.rem_euclid(86400.);
    let x: Vec<_> = (0..=count)
        .map(|i| (time0 + i as f64 * BIN) / 3600.)
        .collect();
    let mut y: Vec<_> = ar.iter().map(|&i| ranges[i] - widths[i] / 2.).collect();
    let i = *ar.last().unwrap();
    y.push(ranges[i] + widths[i] / 2.);
    let mut fig = Figure::new(IntendedUse::Custom {
        width_mm: 220.,
        font_pt: 10.,
    });
    fig.height_mm = 145.;
    fig.labels.push(Label::new(
        "EISCAT UHF · Paired topside comparison · 17–18 September 2023",
        110.,
        7.,
    ));
    let scale = fig.scale(Scale::new(
        [-9., 9.],
        Normalization::Linear,
        ColorMap::diverging(),
    )?);
    for (j, title) in [
        "Standard alternating code · 10 µs lag",
        "Overlapping coherent windows · 4 µs lag",
    ]
    .into_iter()
    .enumerate()
    {
        let top = 19. + j as f64 * 55.;
        fig.labels.push(Label::new(title, 109., top - 3.));
        let mut axes = Axes::new(
            [x[0], x[count]],
            [650., 2000.],
            if j == 0 { "" } else { "Time (UTC)" },
            "Slant range (km)",
        );
        axes.xticks = if j == 0 {
            vec![]
        } else {
            (0..=48)
                .step_by(3)
                .map(f64::from)
                .filter(|t| *t >= x[0] && *t <= x[count])
                .collect()
        };
        axes.xticklabels = Some(
            axes.xticks
                .iter()
                .map(|t| format!("{:02}:00", *t as usize % 24))
                .collect(),
        );
        let mut panel = Panel::new(Rect::new(23., top, 172., 47.), axes);
        panel.pcolormesh(
            x.clone(),
            y.clone(),
            out.iter().map(|r| r[j]).collect(),
            scale,
        )?;
        fig.panels.push(panel);
    }
    fig.colorbars.push(Colorbar::new(
        Rect::new(199., 19., 3., 102.),
        scale,
        "Mean / standard error",
        vec![-9., -4.5, 0., 4.5, 9.],
    ));
    fig.save(Path::new(&args[2]))?;
    Ok(())
}
