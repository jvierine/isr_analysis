//! HPLA 112, Fig. 6. Use the archived baseline window with lag diagnostics and
//! its matching LP480 decoded dwell, not a compact delivery without residuals.
//! Arguments: WINDOW.h5 DECODED_JOB.h5 OUTPUT_DIRECTORY
use anyhow::{Context, Result, ensure};
use rustplotlib::*;
use std::path::Path;
use syisr_ac::{campaign, lp480::Decoded, lp480_fit::WindowFit};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(args.len() == 3, "WINDOW.h5 DECODED_JOB.h5 OUTPUT_DIRECTORY");
    let window: WindowFit = campaign::load(Path::new(&args[0]))?;
    let dwell: Decoded = campaign::load(Path::new(&args[1]))?;
    let beam = window
        .beams
        .iter()
        .find(|b| b.id == dwell.job.id)
        .context("unmatched dwell")?;
    ensure!(
        window.start_utc_s == 1715365800 && beam.elevation_deg == 90.,
        "expected the 10 May zenith window"
    );
    // This archival fit precedes the independent +162 us range calibration.
    let correction_km = 0.299792458 * 162. / 2.;
    let (g, gate) = dwell
        .gates
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (a.range_km - correction_km - 300.)
                .abs()
                .total_cmp(&(b.range_km - correction_km - 300.).abs())
        })
        .context("no gates")?;
    let rows: Vec<_> = beam
        .measurement_gate
        .iter()
        .enumerate()
        .filter_map(|(i, &j)| (j == g).then_some(i))
        .collect();
    ensure!(
        rows.len() == 47
            && rows
                .iter()
                .enumerate()
                .all(|(j, &i)| beam.measurement_lag[i] == j + 1),
        "expected 47 consecutive lags"
    );
    let mut fig = ArticleLayout::new(179.324, 10.)?.figure(1., 71.)?;
    for (c, left, bounds, label) in [
        (0, 16., [-4., 24.], "Real ACF ($10^3$ ADU$^2$)"),
        (1, 107., [-1.6, 1.6], "Imaginary ACF ($10^3$ ADU$^2$)"),
    ] {
        let mut panel = Panel::new(
            Rect::new(left, 6., 67., 47.),
            Axes::new([0., 480.], bounds, "Lag ($\\mu$s)", label),
        );
        let mut fit = Vec::new();
        let mut error = Vec::new();
        let mut measured = Vec::new();
        for &i in &rows {
            let lag = dwell.lags_us[beam.measurement_lag[i] - 1];
            let y = beam.observed[i][c] / 1000.;
            let sigma = beam.assigned_sigma[i][c] / 1000.;
            error.extend([[lag, y - sigma], [lag, y + sigma], [f64::NAN; 2]]);
            measured.extend([[lag - 2.3, y], [lag + 2.3, y], [f64::NAN; 2]]);
            fit.push([lag, beam.predicted[i][c] / 1000.]);
        }
        for (points, color, width) in [
            (error, "#777777", 0.6),
            (fit, "#B34E21", 1.05),
            (measured, "#222222", 1.4),
        ] {
            let mut l = Line::new(points, color);
            l.width_pt = width;
            panel.push(Layer::Line(l));
        }
        fig.panels.push(panel);
    }
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out)?;
    fig.save_for_article(
        out.join("measured-acf.pdf"),
        "figures/memo112/measured-acf.pdf",
    )?;
    println!(
        "UTC {} exposure {:.2} s original {:.3} km corrected {:.3} km",
        window.start_utc_s,
        beam.exposure_s,
        gate.range_km,
        gate.range_km - correction_km
    );
    Ok(())
}
