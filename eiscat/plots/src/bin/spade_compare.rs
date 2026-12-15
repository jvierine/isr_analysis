//! Compare paired SPADE profiles with uncertainty across independent voltage dumps.
use anyhow::{ensure, Result};
use hdf5::File;
use rustplotlib::*;
use std::path::Path;

const BIN: f64 = 600.;

#[derive(Clone, Copy, Default)]
struct Stats {
    n: usize,
    mean: f64,
    m2: f64,
}

impl Stats {
    fn add(&mut self, value: f64) {
        if value.is_finite() {
            self.n += 1;
            let delta = value - self.mean;
            self.mean += delta / self.n as f64;
            self.m2 += delta * (value - self.mean);
        }
    }

    fn summary(self) -> [f64; 3] {
        if self.n < 10 {
            return [f64::NAN; 3];
        }
        let error = (self.m2 / ((self.n - 1) * self.n) as f64).sqrt();
        [
            self.mean,
            error,
            if error > 0. {
                self.mean / error
            } else {
                f64::NAN
            },
        ]
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(
        args.len() == 3,
        "spade_compare PROFILES.h5 OUTPUT.h5 OUTPUT.png"
    );
    let src = File::open(&args[0])?;
    let range = src.dataset("slant_range_km")?.read_raw::<f64>()?;
    let names = ["auto_power", "coherent_lag_real", "coherent_lag_imag"];
    let batches = src
        .member_names()?
        .into_iter()
        .filter(|s| s.starts_with("batch_"))
        .collect::<Vec<_>>();
    ensure!(!batches.is_empty(), "No processed batches");
    let start = src
        .group(&batches[0])?
        .dataset("end_unix_s")?
        .read_raw::<f64>()?[0];
    let origin = (start / BIN).floor() * BIN;
    let last_batch_times = src
        .group(batches.last().unwrap())?
        .dataset("end_unix_s")?
        .read_raw::<f64>()?;
    let end = *last_batch_times.last().unwrap();
    let bins = ((end - origin) / BIN).floor() as usize + 1;
    let mut all = vec![vec![Stats::default(); bins * range.len()]; names.len()];
    let mut accepted = 0;
    let mut total = 0;
    let mut coherence: f64 = 0.;
    let mut exclusions = Vec::new();
    let mut rejected = 0;
    let suspect: Vec<_> = range
        .iter()
        .enumerate()
        .filter_map(|(i, range)| (650. ..1400.).contains(range).then_some(i))
        .collect();
    for batch in batches {
        let g = src.group(&batch)?;
        let time = g.dataset("end_unix_s")?.read_raw::<f64>()?;
        let pulses = g.dataset("valid_pulses")?.read_raw::<f64>()?;
        let tx = g.dataset("tx_repeat_coherence")?.read_raw::<f64>()?;
        let reference = g.dataset("auto_power_reference")?.read_raw::<f64>()?;
        let data = names
            .iter()
            .map(|name| g.dataset(&format!("{name}_sum"))?.read_raw::<f64>())
            .collect::<hdf5::Result<Vec<_>>>()?;
        for (i, &timestamp) in time.iter().enumerate() {
            total += 1;
            let bin = ((timestamp - origin) / BIN).floor() as usize;
            if bin >= bins || pulses[i] <= 0. {
                continue;
            }
            // A narrow echo can cross several gates. Flag only intense enhancements
            // covering a substantial fraction of the high-range region.
            let extreme = suspect
                .iter()
                .filter(|&&j| data[0][i * range.len() + j] / pulses[i] > 10. * reference[i])
                .count();
            if extreme * 10 >= suspect.len() {
                rejected += 1;
                exclusions.push(timestamp);
                continue;
            }
            accepted += 1;
            coherence += tx[i];
            for (j, _) in range.iter().enumerate() {
                for (group, values) in all.iter_mut().zip(&data) {
                    group[j * bins + bin].add(values[i * range.len() + j] / pulses[i]);
                }
            }
        }
    }
    ensure!(
        accepted > 0,
        "No voltage records with usable transmit pickup"
    );
    let summary = all
        .into_iter()
        .map(|grid| grid.into_iter().map(Stats::summary).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let output = File::create_excl(&args[1])?;
    for (key, value) in [
        ("records_total", total as u64),
        ("records_retained", accepted as u64),
        ("minimum_records_per_bin", 10),
    ] {
        output.new_attr::<u64>().create(key)?.write_scalar(&value)?;
    }
    output
        .new_dataset_builder()
        .with_data(&exclusions)
        .create("broad_transient_excluded_utc_unix_s")?;
    output
        .new_dataset_builder()
        .with_data(&range)
        .create("slant_range_km")?;
    output
        .new_dataset_builder()
        .with_data(
            &(0..=bins)
                .map(|i| origin + BIN * i as f64)
                .collect::<Vec<_>>(),
        )
        .create("utc_unix_edges")?;
    for (grid, name) in summary.iter().zip(names) {
        for (i, quantity) in ["mean", "standard_error", "signed_snr"]
            .into_iter()
            .enumerate()
        {
            output
                .new_dataset::<f64>()
                .shape((range.len(), bins))
                .create(format!("{name}_{quantity}").as_str())?
                .write_raw(&grid.iter().map(|x| x[i]).collect::<Vec<_>>())?;
        }
    }
    let lag_us = src.attr("lag_s")?.read_scalar::<f64>()? * 1e6;
    output
        .new_attr::<f64>()
        .create("lag_us")?
        .write_scalar(&lag_us)?;
    let lag_title = format!("Coherent {lag_us:.0} µs lag");
    let mut figure = Figure::new(IntendedUse::Custom {
        width_mm: 220.,
        font_pt: 10.,
    });
    figure.height_mm = 144.;
    figure.labels.push(Label::new(
        "EISCAT UHF beam park · 17–18 September 2023",
        110.,
        7.,
    ));
    let scale = figure.scale(Scale::new(
        [-6., 6.],
        Normalization::Linear,
        ColorMap::diverging(),
    )?);
    let offset = origin.rem_euclid(86400.) / 3600.;
    let time_edges = (0..=bins)
        .map(|i| offset + i as f64 * BIN / 3600.)
        .collect::<Vec<_>>();
    let dr = range[1] - range[0];
    let range_edges = (0..=range.len())
        .map(|i| range[0] + (i as f64 - 0.5) * dr)
        .collect::<Vec<_>>();
    for (row, title) in ["Decoded power", lag_title.as_str()]
        .into_iter()
        .enumerate()
    {
        let y = 19. + row as f64 * 55.;
        figure.labels.push(Label::new(title, 109., y - 3.));
        let mut axes = Axes::new(
            [time_edges[0], time_edges[bins]],
            [175., 1450.],
            if row == 1 { "Time (UTC)" } else { "" },
            "Slant range (km)",
        );
        axes.xticks = (0..=48)
            .step_by(3)
            .map(f64::from)
            .filter(|h| *h >= time_edges[0] && *h <= time_edges[bins])
            .collect();
        axes.xticklabels = Some(
            axes.xticks
                .iter()
                .map(|h| {
                    if row == 0 {
                        String::new()
                    } else {
                        format!("{:02}:00", *h as u32 % 24)
                    }
                })
                .collect(),
        );
        let mut panel = Panel::new(Rect::new(23., y, 172., 47.), axes);
        panel.pcolormesh(
            time_edges.clone(),
            range_edges.clone(),
            summary[row].iter().map(|x| x[2]).collect(),
            scale,
        )?;
        figure.panels.push(panel);
    }
    figure.colorbars.push(Colorbar::new(
        Rect::new(199., 19., 3., 102.),
        scale,
        "Mean / standard error",
        vec![-6., -3., 0., 3., 6.],
    ));
    figure.save(Path::new(&args[2]))?;
    println!(
        "records {total}, retained {accepted}, broad transient exclusions {rejected}, mean repeat coherence {:.5}",
        coherence / accepted as f64
    );
    let noise_control = 2250. ..2450.;
    let mut thresholds = [0.; 2];
    for (method, grid) in summary[..2].iter().enumerate() {
        let mut scores: Vec<_> = range
            .iter()
            .zip(grid.chunks_exact(bins))
            .filter(|(r, _)| noise_control.contains(*r))
            .flat_map(|(_, row)| row.iter().map(|x| x[2]))
            .filter(|x| x.is_finite())
            .collect();
        scores.sort_unstable_by(f64::total_cmp);
        thresholds[method] = scores
            .get((scores.len().saturating_sub(1) as f64 * 0.95) as usize)
            .copied()
            .unwrap_or(f64::NAN);
    }
    println!(
        "2250–2450 km comparison control, empirical p95: {:.2} / {:.2}",
        thresholds[0], thresholds[1]
    );
    for [lo, hi] in [
        [450., 650.],
        [650., 850.],
        [850., 1050.],
        [1050., 1250.],
        [1800., 2200.],
    ] {
        let select = range
            .iter()
            .enumerate()
            .filter(|(_, r)| (lo..hi).contains(*r));
        let mut paired: Vec<_> = select
            .flat_map(|(j, _)| j * bins..(j + 1) * bins)
            .filter_map(|i| {
                let [a, b] = [summary[0][i][2], summary[1][i][2]];
                (a.is_finite() && b.is_finite()).then_some([a, b])
            })
            .collect();
        if paired.is_empty() {
            continue;
        }
        let n = paired.len();
        let a3 = paired.iter().filter(|x| x[0] >= 3.).count();
        let b3 = paired.iter().filter(|x| x[1] >= 3.).count();
        let improved = paired.iter().filter(|x| x[1] > x[0]).count();
        paired.sort_by(|x, y| x[0].total_cmp(&y[0]));
        let a = paired[n / 2][0];
        paired.sort_by(|x, y| x[1].total_cmp(&y[1]));
        let b = paired[n / 2][1];
        let a95 = paired.iter().filter(|x| x[0] > thresholds[0]).count();
        let b95 = paired.iter().filter(|x| x[1] > thresholds[1]).count();
        println!("{lo:.0}–{hi:.0} km: paired {n}, median score {a:.2} / {b:.2}, ≥3 {a3} / {b3}, coherent higher {improved}; above comparison threshold {a95} / {b95}");
    }
    Ok(())
}
