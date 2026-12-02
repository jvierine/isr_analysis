//! ionline_pp_plot PP_ROOT OUT_PREFIX
//!
//! Time-altitude maps of gated AC fits (`fits/*.h5`) from the 200 kHz
//! ion-line channel: relative electron density, Te, Ti and line-of-sight
//! velocity. Density is uncalibrated, Ne_rel = P r^2 (1 + Te/Ti) from the fitted
//! power (no Debye/composition correction, no absolute calibration), shown as
//! log10 relative to the map's 99th percentile, and the fitted H+ fraction
//! (zero below 500 km by model construction). Gates without a converged node
//! are blank. Also writes the merged arrays to OUT_PREFIX.h5.
//! SYISR_PLOT_BEAM selects fits whose file name contains it (e.g.
//! `az65171_el16384`, one pointing direction); SYISR_PLOT_TOP_KM sets the top
//! of the maps (default: fit top, at most 1000 km); SYISR_PLOT_CELL_S draws
//! each fit over its integration slot.
include!("../glibc217.rs");
use anyhow::{ensure, Result};
use rustplotlib::*;
use serde_json::Value;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(
        (3..=4).contains(&a.len()),
        "PP_ROOT OUT_PREFIX [NOISE_TEMPERATURE.h5]"
    );
    let tsys_path = a.get(3).cloned();
    let npanels = if tsys_path.is_some() { 6 } else { 5 };
    let beam = std::env::var("SYISR_PLOT_BEAM").ok();
    let root = std::path::Path::new(&a[1]);
    let mut profiles: Vec<Value> = vec![];
    for e in std::fs::read_dir(root.join("fits"))? {
        let p = e?.path();
        let wanted = beam
            .as_ref()
            .map_or(true, |b| p.file_name().unwrap().to_string_lossy().contains(b.as_str()));
        if p.extension().is_some_and(|x| x == "h5") && wanted {
            let f = hdf5::File::open(&p)?;
            profiles.push(serde_json::from_slice(
                &f.dataset("json_utf8")?.read_raw::<u8>()?,
            )?);
        }
    }
    ensure!(!profiles.is_empty(), "no fits");
    profiles.sort_by(|x, y| {
        x["job"]["start"]
            .as_f64()
            .unwrap()
            .total_cmp(&y["job"]["start"].as_f64().unwrap())
    });
    let edges: Vec<f64> = serde_json::from_value(profiles[0]["altitude_edges_km"].clone())?;
    let ng = edges.len() - 1;
    let nt = profiles.len();
    let t0 = (profiles[0]["job"]["start"].as_f64().unwrap() / 86400.).floor() * 86400.;
    // Time edges: job windows; gaps become empty columns.
    let mut x = vec![];
    let mut cols: Vec<Option<usize>> = vec![];
    // SYISR_PLOT_CELL_S: draw each fit over its whole integration slot
    // (e.g. 1800 for per-beam 30 min jobs) instead of its dwell span.
    let cell = std::env::var("SYISR_PLOT_CELL_S").ok().and_then(|v| v.parse::<f64>().ok());
    for (i, p) in profiles.iter().enumerate() {
        let (mut ts, mut te) = (
            p["job"]["start"].as_f64().unwrap(),
            p["job"]["end"].as_f64().unwrap(),
        );
        if let Some(c) = cell {
            ts = (ts / c).floor() * c;
            te = ts + c;
        }
        let s = (ts - t0) / 3600.;
        let e = (te - t0) / 3600.;
        if let Some(&last) = x.last() {
            if s > last + 1e-6 {
                cols.push(None);
                x.push(s);
            }
        } else {
            x.push(s);
        }
        cols.push(Some(i));
        x.push(e.max(s + 1e-3));
    }
    let nx = cols.len();
    let mut fields = vec![vec![f64::NAN; ng * nx]; 5];
    let mut hf = vec![f64::NAN; nt * ng];
    let (mut ne, mut te, mut ti, mut vi) = (
        vec![f64::NAN; nt * ng],
        vec![f64::NAN; nt * ng],
        vec![f64::NAN; nt * ng],
        vec![f64::NAN; nt * ng],
    );
    for (i, p) in profiles.iter().enumerate() {
        let gates = p["gates"].as_array().unwrap();
        ensure!(gates.len() == ng, "gate grid changes between jobs");
        for (g, gate) in gates.iter().enumerate() {
            let node = &gate["node"];
            if node.is_null() {
                continue;
            }
            let r = gate["range_km"].as_f64().unwrap();
            let pw = node["power_adu2"].as_f64().unwrap();
            let (tti, tte) = (
                node["ti_k"].as_f64().unwrap(),
                node["te_k"].as_f64().unwrap(),
            );
            ne[i * ng + g] = pw * r * r * (1. + tte / tti);
            te[i * ng + g] = tte;
            ti[i * ng + g] = tti;
            vi[i * ng + g] = node["velocity_m_s"].as_f64().unwrap();
            hf[i * ng + g] = node["h_fraction"].as_f64().unwrap_or(f64::NAN);
        }
    }
    let mut sorted: Vec<f64> = ne
        .iter()
        .cloned()
        .filter(|v| v.is_finite() && *v > 0.)
        .collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let ref99 = sorted[(sorted.len() as f64 * 0.99) as usize];
    for (c, col) in cols.iter().enumerate() {
        let Some(i) = col else { continue };
        for g in 0..ng {
            let k = i * ng + g;
            fields[0][g * nx + c] = (ne[k] / ref99).log10();
            fields[1][g * nx + c] = te[k];
            fields[2][g * nx + c] = ti[k];
            fields[3][g * nx + c] = vi[k];
            fields[4][g * nx + c] = hf[k];
        }
    }
    let day = |h: f64| {
        chrono::DateTime::from_timestamp((t0 + h * 3600.) as i64, 0)
            .unwrap()
            .format("%-d %b %Y")
            .to_string()
    };
    let (d0, d1) = (day(x[0]), day(x[x.len() - 1]));
    let span = if d0 == d1 {
        d0
    } else {
        format!("{d0} to {d1}")
    };
    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.height_mm = npanels as f64 * 40. + 18.;
    let ticks = [
        vec![-2., -1., 0.],
        vec![500., 1500., 2500., 3500.],
        vec![500., 1500., 2500.],
        vec![-200., 0., 200.],
        vec![0., 0.5, 1.],
    ];
    let specs = [
        (
            [-2.0, 0.2],
            Normalization::Linear,
            ColorMap::storm(),
            r"$\log_{10}N_e/N_{e,99\%}$ (uncal.)",
        ),
        (
            [500., 3500.],
            Normalization::Linear,
            ColorMap::storm(),
            r"$T_e\;[\mathrm{K}]$",
        ),
        (
            [500., 2500.],
            Normalization::Linear,
            ColorMap::storm(),
            r"$T_i\;[\mathrm{K}]$",
        ),
        (
            [-200., 200.],
            Normalization::Linear,
            ColorMap::diverging(),
            r"$v_i\;[\mathrm{m/s}]$",
        ),
        (
            [0., 1.],
            Normalization::Linear,
            ColorMap::storm(),
            r"$\mathrm{H}^+$ fraction",
        ),
    ];
    let top = std::env::var("SYISR_PLOT_TOP_KM")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(1000.)
        .min(edges[ng]);
    // Clock-time ticks every 3 h; midnight ticks carry the date.
    let time_ticks = |ax: &mut Axes| {
        let first = (x[0] / 3.).ceil() as i64 * 3;
        let ticks: Vec<f64> = (0..)
            .map(|i| (first + 3 * i) as f64)
            .take_while(|h| *h <= x[nx])
            .collect();
        let labels = ticks
            .iter()
            .map(|h| {
                let t = chrono::DateTime::from_timestamp((t0 + h * 3600.) as i64, 0).unwrap();
                if t.format("%H").to_string() == "00" {
                    format!(r"$\text{{{}}}$", t.format("%d %b"))
                } else {
                    format!(r"$\text{{{}}}$", t.format("%H:%M"))
                }
            })
            .collect();
        ax.xticks = ticks;
        ax.xminor_ticks = vec![];
        ax.xticklabels = Some(labels);
    };
    let (az, el) = (
        profiles[0]["job"]["az"].as_f64().unwrap(),
        profiles[0]["job"]["el"].as_f64().unwrap(),
    );
    let utc_label = if beam.is_some() {
        format!(r"$\text{{UTC, {}; azimuth }}{:.0}^\circ\text{{, elevation }}{:.0}^\circ$", span, az, el)
    } else {
        format!(r"$\text{{UTC, {}}}$", span)
    };
    for (k, (lim, norm, map, label)) in specs.into_iter().enumerate() {
        let scale = f.scale(Scale::new(lim, norm, map)?);
        let rect = Rect::new(20., 6. + k as f64 * 40., 130., 28.);
        let mut panel = Panel::new(
            rect,
            Axes::new(
                [x[0], x[nx]],
                [100., top],
                if k + 1 == npanels {
                    utc_label.clone()
                } else {
                    String::new()
                },
                r"$h\;[\mathrm{km}]$",
            ),
        );
        if let Some(ax) = panel.axes.as_mut() {
            time_ticks(ax);
        }
        let clipped: Vec<f64> = fields[k]
            .iter()
            .map(|v| {
                if v.is_finite() {
                    v.clamp(lim[0], lim[1])
                } else {
                    *v
                }
            })
            .collect();
        panel.push(Layer::Pcolormesh(Field::new(
            x.clone(),
            edges.clone(),
            clipped,
            scale,
        )?));
        f.panels.push(panel);
        let mut bar = Colorbar::new(
            Rect::new(154., 6. + k as f64 * 40., 2.5, 28.),
            scale,
            label,
            ticks[k].clone(),
        );
        bar.horizontal = false;
        f.colorbars.push(bar);
    }
    if let Some(path) = &tsys_path {
        let h = hdf5::File::open(path)?;
        let t: Vec<f64> = h.dataset("utc_unix_s")?.read_raw()?;
        let tsys: Vec<f64> = h.dataset("system_temperature_k")?.read_raw()?;
        let tsky: Vec<f64> = h.dataset("sky_temperature_k")?.read_raw()?;
        let hours: Vec<f64> = t.iter().map(|v| (v - t0) / 3600.).collect();
        let inside = |i: &usize| hours[*i] >= x[0] && hours[*i] <= x[nx];
        let ymax = (0..t.len())
            .filter(inside)
            .map(|i| tsys[i])
            .fold(0., f64::max)
            * 1.15;
        let mut ax = Axes::new(
            [x[0], x[nx]],
            [0., ymax],
            utc_label.clone(),
            r"$T\;[\mathrm{K}]$",
        );
        time_ticks(&mut ax);
        let mut panel = Panel::new(Rect::new(20., 6. + 5. * 40., 130., 28.), ax);
        for (series, (y, label)) in [
            (&tsys, r"$T_\mathrm{sys}$"),
            (&tsky, r"$T_\mathrm{sky}$ (GSM2016)"),
        ]
        .into_iter()
        .enumerate()
        {
            // Lines break across recording gaps longer than five minutes.
            let mut segments: Vec<Vec<[f64; 2]>> = vec![vec![]];
            for i in (0..t.len()).filter(inside) {
                if let Some(last) = segments.last().unwrap().last() {
                    if hours[i] - last[0] > 5. / 60. {
                        segments.push(vec![]);
                    }
                }
                segments.last_mut().unwrap().push([hours[i], y[i]]);
            }
            for (j, seg) in segments.into_iter().filter(|s| !s.is_empty()).enumerate() {
                let line = Line::series(seg, series);
                if j == 0 {
                    let key = line.legend(label);
                    match &mut panel.legend {
                        Some(l) => l.entries.push(key),
                        None => panel.legend = Some(Legend::new(vec![key])),
                    }
                }
                panel.push(Layer::Line(line));
            }
        }
        f.panels.push(panel);
    }
    for ext in ["png", "svg"] {
        f.save(format!("{}.{ext}", a[2]))?;
    }
    let h = hdf5::File::create(format!("{}.h5", a[2]))?;
    let starts: Vec<f64> = profiles
        .iter()
        .map(|p| p["job"]["start"].as_f64().unwrap())
        .collect();
    let ends: Vec<f64> = profiles
        .iter()
        .map(|p| p["job"]["end"].as_f64().unwrap())
        .collect();
    h.new_dataset_builder()
        .with_data(&starts)
        .create("utc_start_unix_s")?;
    h.new_dataset_builder()
        .with_data(&ends)
        .create("utc_end_unix_s")?;
    h.new_dataset_builder()
        .with_data(&edges)
        .create("altitude_edges_km")?;
    for (n, v) in [
        ("ne_relative", &ne),
        ("te_k", &te),
        ("ti_k", &ti),
        ("velocity_m_s", &vi),
        ("h_fraction", &hf),
    ] {
        h.new_dataset::<f64>()
            .shape((nt, ng))
            .create(n)?
            .write_raw(v)?;
    }
    h.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("description")?.write_scalar(
        &"Gated AC fits of the 200 kHz ion-line channel centred on the transmitter frequency (5 us samples). ne_relative = fitted power * range^2 * (1 + Te/Ti), uncalibrated. Velocity sign: toward-radar positive as in the AC fitter. Conditional on the composition model: IRI NO+/O2+ below 500 km when the run has IRI references, fitted H+ fraction above 500 km."
            .parse::<hdf5::types::VarLenUnicode>()?,
    )?;
    println!("{nt} profiles, {ng} gates");
    Ok(())
}
