//! Plot magnetic velocity components and formal standard errors for individual converged dwells.
use anyhow::{Context, Result, ensure};
use chrono::{DateTime, Utc};
use rustplotlib::*;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        args.len() == 3
            || (args.len() == 4 && matches!(args[3].as_str(), "--zenith" | "--zenith-plasma")),
        "tristatic_dwell_velocities FIT.h5 OUTPUT.png [--zenith|--zenith-plasma]"
    );
    let input = hdf5::File::open(&args[1])?;
    let read = |name: &str| input.dataset(name)?.read_raw::<f64>();
    let time = read("utc_unix_s")?;
    let converged = read("converged")?;
    ensure!(
        time.len() == converged.len(),
        "time/convergence dimensions differ"
    );
    let elevation = if args.len() == 4 {
        let elevation = read("tx_elevation_deg")?;
        ensure!(
            elevation.len() == time.len(),
            "elevation and time dimensions differ"
        );
        Some(elevation)
    } else {
        None
    };
    let mut indices: Vec<_> = (0..time.len())
        .filter(|&i| {
            converged[i] == 1.
                && time[i].is_finite()
                && elevation.as_ref().is_none_or(|el| el[i] >= 89.5)
        })
        .collect();
    indices.sort_by(|&a, &b| time[a].total_cmp(&time[b]));
    let start = time[*indices.first().context("no converged dwells")?].floor() as i64;
    let end = time[*indices.last().unwrap()].ceil() as i64;
    let start = start.div_euclid(60) * 60;
    let tick_minutes = ((end - start + 299) / 300).max(1);
    let duration = ((end - start + 59) / 60).max(1) as f64;
    let ticks: Vec<_> = (0..=duration as i64)
        .step_by(tick_minutes as usize)
        .collect();
    let labels: Vec<_> = ticks
        .iter()
        .map(|t| {
            DateTime::<Utc>::from_timestamp(start + 60 * t, 0)
                .unwrap()
                .format("%H:%M")
                .to_string()
        })
        .collect();
    let first_day = DateTime::<Utc>::from_timestamp(start, 0)
        .unwrap()
        .date_naive();
    let last_day = DateTime::<Utc>::from_timestamp(end, 0)
        .unwrap()
        .date_naive();
    let xlabel = if first_day == last_day {
        format!("{} (UTC)", first_day.format("%d %B %Y"))
    } else {
        format!(
            "{} to {} (UTC)",
            first_day.format("%d %b %Y"),
            last_day.format("%d %b %Y")
        )
    };
    println!("{} converged dwells", indices.len());
    let mut fig = Figure::new(IntendedUse::ArticleWide);
    fig.height_mm = 127.;
    let plasma = args.get(3).is_some_and(|s| s == "--zenith-plasma");
    let panels = if plasma {
        [
            ("ne_m3_sanya", "log10 Ne (per cubic metre)"),
            ("ti_k", "Ti (K)"),
            ("te_k", "Te (K)"),
        ]
    } else {
        [
            ("v_parallel", "Along B (m/s)"),
            ("v_perp_east", "Perp. east (m/s)"),
            ("v_perp_north", "Perp. north (m/s)"),
        ]
    };
    for (row, (key, label)) in panels.into_iter().enumerate() {
        let (v, se) = match key {
            "ne_m3_sanya" => (
                read(key)?.into_iter().map(f64::log10).collect(),
                vec![0.; time.len()],
            ),
            "ti_k" => (read(key)?, read("ti_sigma_k")?),
            "te_k" => (read(key)?, read("te_sigma_k")?),
            _ => (
                read(&format!("{key}_m_s"))?,
                read(&format!("{key}_sigma_m_s"))?,
            ),
        };
        ensure!(
            v.len() == time.len() && se.len() == time.len(),
            "invalid velocity dimensions"
        );
        let mut points = Vec::new();
        let mut limits = Vec::new();
        let mut bound = 0.0_f64;
        for &i in &indices {
            if !(v[i].is_finite() && se[i].is_finite() && se[i] >= 0.) {
                continue;
            }
            points.push([(time[i] - start as f64) / 60., v[i]]);
            limits.push([v[i] - se[i], v[i] + se[i]]);
            bound = bound.max(v[i].abs() + se[i]);
        }
        ensure!(!points.is_empty(), "no velocity uncertainties for {key}");
        let scale = 10_f64.powf(bound.max(1.).log10().floor());
        let max = (bound.max(1.) / scale).ceil() * scale;
        let ymin = if plasma {
            limits
                .iter()
                .map(|b| b[0])
                .fold(f64::INFINITY, f64::min)
                .floor()
        } else {
            -max
        };
        let ymax = if plasma {
            limits
                .iter()
                .map(|b| b[1])
                .fold(f64::NEG_INFINITY, f64::max)
                .ceil()
                .max(ymin + 1.)
        } else {
            max
        };
        let mut axes = Axes::new(
            [-0.05, duration + 0.05],
            [ymin, ymax],
            if row == 2 { &xlabel } else { "" },
            label,
        );
        axes.xticks = ticks.iter().map(|x| *x as f64).collect();
        axes.xticklabels = Some(labels.clone());
        axes.show_x_axis = row == 2;
        if !plasma {
            axes.yticks = vec![-max, 0., max];
        }
        let mut panel = Panel::new(Rect::new(32., 6. + 36. * row as f64, 134., 29.), axes);
        if !plasma {
            panel.push(Layer::Line(Line::new(
                vec![[-0.05, 0.], [duration + 0.05, 0.]],
                "#aaaaaa",
            )));
        }
        panel.errorbars(&points, None, Some(&limits), "#216286", 0.7, 1.5, 0.9)?;
        panel.markers(
            &mut fig,
            &points,
            &MarkerStyle {
                shape: MarkerShape::Circle,
                size_pt: 2.5,
                color: [0.13, 0.38, 0.53],
            },
        )?;
        fig.panels.push(panel);
    }
    fig.save(&args[2])?;
    Ok(())
}
