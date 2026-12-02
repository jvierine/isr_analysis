//! ionline_tsys_plot NOISE_TEMPERATURE.h5 SUN_ANGLE_DEG OUT_PREFIX [--ylim MIN MAX] [--per-day]
//!
//! System temperature over time from an `ionline_noise fit` product: P/g with
//! the night gain, the fit T_rx + T_sky and T_sky (GSM2016). Markers along the
//! top flag samples where the Sun is within SUN_ANGLE_DEG of the vertical beam
//! axis (stored sun_beam_angle_deg, else zenith angle = 90 deg - solar elevation).
//! Lines break across gaps longer than 30 min. Without --ylim the temperature
//! axis is 0 to 1.15 x min(max P/g, 1000 K). With --per-day one figure is
//! written per UTC day (OUT_PREFIX_YYYYMMDD, hours on the time axis, days with
//! fewer than ten samples skipped). Values beyond the axis run off the panel.
include!("../glibc217.rs");
use anyhow::{ensure, Result};
use rustplotlib::*;

struct Data {
    t: Vec<f64>,
    tsys: Vec<f64>,
    tsky: Vec<f64>,
    sun: Vec<f64>,
    trx: f64,
}

#[allow(clippy::too_many_arguments)]
fn render(
    d: &Data,
    idx: &[usize],
    x: &dyn Fn(f64) -> f64,
    xlim: [f64; 2],
    ticks: Vec<f64>,
    labels: Vec<String>,
    xlabel: &str,
    ylim: [f64; 2],
    limit: f64,
    out: &str,
) -> Result<usize> {
    let mut ax = Axes::new(xlim, ylim, xlabel, r"$T\;[\mathrm{K}]$");
    ax.xticks = ticks;
    ax.xticklabels = Some(labels);
    // T_sky below the temperature axis is drawn offset by the axis minimum and
    // read on the right-hand axis (T_sky = left value - axis minimum).
    let sky_offset = if idx.iter().all(|&i| d.tsky[i] < ylim[0]) { ylim[0] } else { 0. };
    if sky_offset > 0. {
        let span = ylim[1] - ylim[0];
        let step = if span > 300. { 100. } else { 50. };
        let values: Vec<f64> = (0..).map(|k| k as f64 * step).take_while(|v| *v <= span).collect();
        ax.secondary_y = Some(SecondaryAxis::new(r"$T_\mathrm{sky}\;[\mathrm{K}]$", values, |v| v + sky_offset)?);
    }
    let mut fig = Figure::new(IntendedUse::ArticleWide);
    fig.height_mm = 110.;
    let mut p = Panel::new(Rect::new(20., 30., 142., 62.), ax);
    let segs = |y: &dyn Fn(usize) -> f64| -> Vec<Vec<[f64; 2]>> {
        let mut out: Vec<Vec<[f64; 2]>> = vec![vec![]];
        for (k, &i) in idx.iter().enumerate() {
            if k > 0 && d.t[i] - d.t[idx[k - 1]] > 1800. {
                out.push(vec![]);
            }
            out.last_mut().unwrap().push([x(d.t[i]), y(i)]);
        }
        out
    };
    let curves: [(Box<dyn Fn(usize) -> f64>, String); 3] = [
        (Box::new(|i| d.tsys[i]), r"$T_\mathrm{sys}=P/g$".to_string()),
        (
            Box::new(|i| d.trx + d.tsky[i]),
            r"$T_\mathrm{rx}+T_\mathrm{sky}$ (fit)".to_string(),
        ),
        (
            Box::new(move |i| d.tsky[i] + sky_offset),
            if sky_offset > 0. {
                r"$T_\mathrm{sky}$ (GSM2016, right axis)".to_string()
            } else {
                r"$T_\mathrm{sky}$ (GSM2016)".to_string()
            },
        ),
    ];
    let mut legend = Legend::new(vec![]);
    // Receiver temperature reference level.
    let mut rx = Line::new(vec![[xlim[0], d.trx], [xlim[1], d.trx]], "#555555".to_string());
    rx.dash = Some("4 2".into());
    legend.entries.push(rx.legend(format!(r"$T_\mathrm{{rx}}={:.0}$\,K", d.trx)));
    p.push(Layer::Line(rx));
    for (k, (y, label)) in curves.iter().enumerate() {
        // Curves entirely outside the temperature axis are left out (no legend).
        if idx.iter().all(|&i| y(i) < ylim[0] || y(i) > ylim[1]) {
            continue;
        }
        for (j, seg) in segs(y.as_ref()).into_iter().enumerate() {
            if seg.is_empty() {
                continue;
            }
            let line = Line::series(seg, k);
            if j == 0 {
                legend.entries.push(line.legend(label.as_str()));
            }
            p.push(Layer::Line(line));
        }
    }
    // Discrete Sun indicator: one marker per sample with the Sun near the beam.
    let top = ylim[0] + 0.95 * (ylim[1] - ylim[0]);
    let near: Vec<[f64; 2]> = idx
        .iter()
        .filter(|&&i| 90. - d.sun[i] <= limit)
        .map(|&i| [x(d.t[i]), top])
        .collect();
    if !near.is_empty() {
        let sun_label = format!(r"$\text{{Sun within }}{limit:.0}^\circ\text{{ of the beam}}$");
        let groups = [MarkerGroup {
            label: sun_label.as_str(),
            points: &near,
            style: MarkerStyle { shape: MarkerShape::Triangle, size_pt: 3.0, color: [0.80, 0.47, 0.65] },
        }];
        let mut sunlegend = p.marker_groups(&groups)?;
        if let Some(e) = sunlegend.entries.pop() {
            legend.entries.push(e);
        }
    }
    // Above the axes: the curves fill the panel.
    legend.position = LegendPosition::OutsideAboveCenter;
    p.legend = Some(legend);
    fig.panels.push(p);
    for ext in ["png", "pdf", "svg"] {
        fig.save(format!("{out}.{ext}"))?;
    }
    Ok(near.len())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(
        a.len() >= 4,
        "ionline_tsys_plot NOISE_TEMPERATURE.h5 SUN_ANGLE_DEG OUT_PREFIX [--ylim MIN MAX] [--per-day]"
    );
    let f = hdf5::File::open(&a[1])?;
    let d = Data {
        t: f.dataset("utc_unix_s")?.read_raw()?,
        tsys: f.dataset("system_temperature_k")?.read_raw()?,
        tsky: f.dataset("sky_temperature_k")?.read_raw()?,
        // Sun-beam angle when stored (any beam), else zenith angle (vertical beam).
        sun: match f.dataset("sun_beam_angle_deg") {
            Ok(ds) => ds.read_raw::<f64>()?.iter().map(|a| 90. - a).collect(),
            Err(_) => f.dataset("sun_elevation_deg")?.read_raw()?,
        },
        trx: f.group("night")?.attr("receiver_temperature_k")?.read_scalar()?,
    };
    ensure!(!d.t.is_empty(), "empty product");
    let limit: f64 = a[2].parse()?;
    let out = &a[3];
    let (mut ylim, mut per_day) = (None, false);
    let mut k = 4;
    while k < a.len() {
        match a[k].as_str() {
            "--ylim" => {
                ylim = Some([a[k + 1].parse::<f64>()?, a[k + 2].parse::<f64>()?]);
                k += 3;
            }
            "--per-day" => {
                per_day = true;
                k += 1;
            }
            other => anyhow::bail!("unknown option {other}"),
        }
    }
    let ylim = ylim.unwrap_or([0., (d.tsys.iter().cloned().fold(0., f64::max).min(1000.) * 1.15).max(400.)]);
    if per_day {
        let first = (d.t[0] / 86400.).floor() as i64;
        let last = (d.t[d.t.len() - 1] / 86400.).floor() as i64;
        for day in first..=last {
            let t0 = (day * 86400) as f64;
            let idx: Vec<usize> = (0..d.t.len()).filter(|&i| d.t[i] >= t0 && d.t[i] < t0 + 86400.).collect();
            if idx.len() < 10 {
                continue;
            }
            let date = chrono::DateTime::from_timestamp(t0 as i64, 0).unwrap();
            let ticks: Vec<f64> = (0..=8).map(|h| (3 * h) as f64).collect();
            let labels: Vec<String> = ticks.iter().map(|h| format!(r"$\text{{{:02.0}:00}}$", h)).collect();
            let xlabel = format!(r"$\text{{UTC hours, {}}}$", date.format("%-d %B %Y"));
            let name = format!("{out}_{}", date.format("%Y%m%d"));
            let n = render(&d, &idx, &|t| (t - t0) / 3600., [0., 24.], ticks, labels, &xlabel, ylim, limit, &name)?;
            println!("{name}: {} samples, {n} with the Sun within {limit} deg of the beam", idx.len());
        }
    } else {
        // Day axis from the UTC midnight nearest the first sample.
        let t0 = (d.t[0] / 86400.).round() * 86400.;
        let x1 = ((d.t[d.t.len() - 1] - t0) / 86400.).ceil();
        let ticks: Vec<f64> = (0..=x1 as i64).map(|v| v as f64).collect();
        let labels: Vec<String> = ticks
            .iter()
            .map(|v| {
                let tt = chrono::DateTime::from_timestamp((t0 + v * 86400.) as i64, 0).unwrap();
                format!(r"$\text{{{}}}$", tt.format("%d %b"))
            })
            .collect();
        let idx: Vec<usize> = (0..d.t.len()).collect();
        let x0 = ((d.t[0] - t0) / 86400.).min(0.);
        let n = render(&d, &idx, &|t| (t - t0) / 86400., [x0, x1], ticks, labels, r"$\text{UTC}$", ylim, limit, out)?;
        println!("{n} samples with the Sun within {limit} deg of the beam");
    }
    Ok(())
}
