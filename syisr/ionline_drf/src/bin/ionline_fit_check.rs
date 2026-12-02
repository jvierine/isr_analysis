//! ionline_fit_check PP_ROOT DAY_UNIX NIGHT_UNIX OUT_PREFIX
//!
//! Validation of gated AC fits: a, b) observed and fitted real lag profiles
//! at four altitudes for the five-minute fits nearest DAY_UNIX and NIGHT_UNIX,
//! normalized by the fitted first lag; c) residual (observed - model) divided by
//! the fitted first lag, median and interquartile range over every converged
//! gate between 200 and 450 km and all fits, for real and imaginary parts;
//! d) median reduced chi-square (chi^2 / (124 - 5)) against altitude.
//! SYISR_PLOT_BEAM selects one pointing direction (substring of the fit file
//! name); SYISR_PLOT_TOP_KM sets the top of panel d (default 1000 km).
//! The working chi-square uses the empirical block covariance with shrinkage,
//! so reduced values are diagnostics, not calibrated goodness of fit.
include!("../glibc217.rs");
use anyhow::{ensure, Result};
use rustplotlib::*;
use serde_json::Value;

const NL: usize = 62;

fn pairs(v: &Value) -> Vec<[f64; 2]> {
    v.as_array()
        .map(|a| {
            a.iter()
                .map(|p| {
                    [
                        p[0].as_f64().unwrap_or(f64::NAN),
                        p[1].as_f64().unwrap_or(f64::NAN),
                    ]
                })
                .collect()
        })
        .unwrap_or_default()
}
fn quantile(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 5, "PP_ROOT DAY_UNIX NIGHT_UNIX OUT_PREFIX");
    let root = std::path::Path::new(&a[1]);
    let (day, night): (f64, f64) = (a[2].parse()?, a[3].parse()?);
    let mut profiles: Vec<Value> = vec![];
    for e in std::fs::read_dir(root.join("fits"))? {
        let p = e?.path();
        // SYISR_PLOT_BEAM: only fits whose file name contains it (one beam).
        let wanted = std::env::var("SYISR_PLOT_BEAM")
            .map_or(true, |b| p.file_name().unwrap().to_string_lossy().contains(b.as_str()));
        if p.extension().is_some_and(|x| x == "h5") && wanted {
            let f = hdf5::File::open(&p)?;
            profiles.push(serde_json::from_slice(
                &f.dataset("json_utf8")?.read_raw::<u8>()?,
            )?);
        }
    }
    ensure!(!profiles.is_empty(), "no fits");
    let period = 5e-6;
    let lag_us: Vec<f64> = (1..=NL).map(|l| l as f64 * period * 1e6).collect();
    let nearest = |t: f64| {
        profiles
            .iter()
            .min_by(|x, y| {
                (x["job"]["start"].as_f64().unwrap() - t)
                    .abs()
                    .total_cmp(&(y["job"]["start"].as_f64().unwrap() - t).abs())
            })
            .unwrap()
    };
    // Lags not formed (weak 32-code cycles) are stored as zeros; skip them.
    let used = |obs: &[[f64; 2]], l: usize| obs[l][0] != 0. || obs[l][1] != 0.;

    let mut titles: Vec<String> = vec![];
    let mut fig = ArticleLayout::new(177., 10.)?.figure(1., 140.)?;
    let ids = fig.grid(2, 2)?;
    // SYISR_FIT_CHECK_LABELS="first,second" renames the two reference times
    // (default "day,night"; e.g. "evening,pre-dawn" for a night-only run).
    let names: Vec<String> = std::env::var("SYISR_FIT_CHECK_LABELS")
        .unwrap_or_else(|_| "day,night".into())
        .split(',')
        .map(String::from)
        .collect();
    ensure!(names.len() == 2, "SYISR_FIT_CHECK_LABELS needs two names");
    for (panel, t, tag) in [(ids[0], day, names[0].as_str()), (ids[1], night, names[1].as_str())] {
        let p = nearest(t);
        let start = chrono::DateTime::from_timestamp(p["job"]["start"].as_f64().unwrap() as i64, 0)
            .unwrap()
            .format("%H:%M")
            .to_string();
        let gates = p["gates"].as_array().unwrap();
        titles.push(format!("{tag}, {start} UTC"));
        fig.panels[panel].axes = Some(Axes::new(
            [0., NL as f64 * period * 1e6],
            [-0.5, 1.25],
            r"$\mathrm{lag}\;[\mu\mathrm{s}]$",
            r"$\mathrm{Re}\,R(\tau)/\hat R_1$",
        ));
        for (series, target) in [200., 300., 400., 500.].into_iter().enumerate() {
            let g = gates
                .iter()
                .filter(|g| !g["node"].is_null())
                .min_by(|x, y| {
                    (x["altitude_km"].as_f64().unwrap() - target)
                        .abs()
                        .total_cmp(&(y["altitude_km"].as_f64().unwrap() - target).abs())
                });
            let Some(g) = g else { continue };
            let (obs, pred) = (pairs(&g["observed"]), pairs(&g["prediction"]));
            if pred.len() != NL {
                continue;
            }
            let norm = pred[0][0];
            let style = LineStyle::for_series(series);
            let model: Vec<[f64; 2]> = (0..NL)
                .filter(|&l| used(&obs, l))
                .map(|l| [lag_us[l], pred[l][0] / norm])
                .collect();
            let line = style.line(model);
            let key = line.legend(format!("{:.0} km", g["altitude_km"].as_f64().unwrap()));
            fig.panels[panel].push(Layer::Line(line));
            let pts: Vec<[f64; 2]> = (0..NL)
                .filter(|&l| used(&obs, l))
                .map(|l| [lag_us[l], obs[l][0] / norm])
                .collect();
            let c = &style.color;
            let h =
                |k: usize| u8::from_str_radix(&c[1 + 2 * k..3 + 2 * k], 16).unwrap() as f64 / 255.;
            let pnl = &mut fig.panels[panel];
            // Open data markers; the line key carries the legend.
            let _ = pnl.marker_groups(&[MarkerGroup {
                label: "data",
                points: &pts,
                style: MarkerStyle {
                    shape: MarkerShape::Circle,
                    size_pt: 1.8,
                    color: [h(0), h(1), h(2)],
                },
            }])?;
            match &mut pnl.legend {
                Some(l) => l.entries.push(key),
                None => pnl.legend = Some(Legend::new(vec![key])),
            }
        }
        // The data fill panels a and b; the altitude key is a note below
        // the figure instead of a legend.
        fig.panels[panel].legend = None;
    }
    // c) systematic residual against lag, 200-450 km, all converged gates.
    let mut re: Vec<Vec<f64>> = vec![vec![]; NL];
    let mut im: Vec<Vec<f64>> = vec![vec![]; NL];
    let mut chi: Vec<(f64, f64, bool)> = vec![];
    for p in &profiles {
        let t = p["job"]["start"].as_f64().unwrap();
        let is_day = (t - day).abs() % 86400. < 4. * 3600.
            || (86400. - (t - day).abs() % 86400.) < 4. * 3600.;
        for g in p["gates"].as_array().unwrap() {
            if g["node"].is_null() {
                continue;
            }
            let h = g["altitude_km"].as_f64().unwrap();
            if let Some(c) = g["chi_square"].as_f64() {
                chi.push((h, c / (2. * NL as f64 - 5.), is_day));
            }
            if !is_day || !(200.0..=450.0).contains(&h) {
                continue;
            }
            let (obs, pred) = (pairs(&g["observed"]), pairs(&g["prediction"]));
            if pred.len() != NL || pred[0][0] <= 0. {
                continue;
            }
            for l in (0..NL).filter(|&l| used(&obs, l)) {
                re[l].push((obs[l][0] - pred[l][0]) / pred[0][0]);
                im[l].push((obs[l][1] - pred[l][1]) / pred[0][0]);
            }
        }
    }
    let band = |v: &mut Vec<Vec<f64>>| -> Vec<(f64, [f64; 3])> {
        let mut out = vec![];
        for (l, x) in v.iter_mut().enumerate() {
            if !x.is_empty() {
                out.push((
                    lag_us[l],
                    [quantile(x, 0.25), quantile(x, 0.5), quantile(x, 0.75)],
                ));
            }
        }
        out
    };
    let (bre, bim) = (band(&mut re), band(&mut im));
    let pc = &mut fig.panels[ids[2]];
    pc.axes = Some(Axes::new(
        [0., NL as f64 * period * 1e6],
        [-0.1, 0.1],
        r"$\mathrm{lag}\;[\mu\mathrm{s}]$",
        r"$(R-\hat R)/\hat R_1$",
    ));
    for (series, (b, label)) in [(&bre, "real"), (&bim, "imag.")].into_iter().enumerate() {
        let style = LineStyle::for_series(series);
        let mut poly: Vec<[f64; 2]> = b.iter().map(|(x, q)| [*x, q[2]]).collect();
        poly.extend(b.iter().rev().map(|(x, q)| [*x, q[0]]));
        let mut fill = Line::new(poly, style.color.clone());
        fill.width_pt = 0.;
        fill.fill = Some(style.color.clone());
        fill.fill_opacity = 0.2;
        fill.opacity = 0.;
        pc.push(Layer::Line(fill));
        pc.plot(b.iter().map(|(x, q)| [*x, q[1]]).collect(), label);
    }
    // d) median reduced chi-square against altitude, day and night.
    let top = std::env::var("SYISR_PLOT_TOP_KM")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(1000.);
    let pd = &mut fig.panels[ids[3]];
    pd.axes = Some(Axes::new(
        [0., 4.],
        [100., top],
        r"$\text{median reduced }\chi^2$",
        r"$h\;[\mathrm{km}]$",
    ));
    for (label, want) in [(names[0].as_str(), true), (names[1].as_str(), false)] {
        let mut pts = vec![];
        let mut h0 = 100.;
        while h0 < top {
            let mut v: Vec<f64> = chi
                .iter()
                .filter(|c| c.2 == want && c.0 >= h0 && c.0 < h0 + 25.)
                .map(|c| c.1)
                .collect();
            if v.len() >= 5 {
                pts.push([quantile(&mut v, 0.5), h0 + 12.5]);
            }
            h0 += 25.;
        }
        pd.plot(pts, label);
    }
    for (i, pos) in [
        (ids[2], LegendPosition::UpperRight),
        (ids[3], LegendPosition::LowerRight),
    ] {
        // Panel c is filled by the quartile bands; its curves are named in
        // the panel title instead.
        if std::env::var("NOLEG_CD").is_ok() || i == ids[2] {
            fig.panels[i].legend = None;
        }
        if let Some(l) = fig.panels[i].legend.as_mut() {
            l.position = pos;
        }
    }
    titles.push("200-450 km; real solid, imag. dashed".into());
    titles.push("all fits".into());
    for (k, l) in ["a", "b", "c", "d"].iter().enumerate() {
        let r = fig.panels[ids[k]].rect;
        let text = format!(r"${l})\ \text{{{}}}$", titles[k]);
        fig.labels
            .push(Label::new(text, r.x + 22., (r.y - 4.).max(4.)));
    }
    // Extend the figure below the grid for the one-line key.
    let bottom = fig.height_mm + 2.;
    fig.height_mm += 7.;
    fig.labels.push(Label::new(
        r"$\text{a, b: 200 km solid, 300 km dashed, 400 km dotted, 500 km dash-dot; circles: data}$",
        88.5, // centred on the 177 mm figure
        bottom,
    ));
    for ext in ["png", "svg"] {
        fig.save(format!("{}.{ext}", a[4]))?;
    }
    let h = hdf5::File::create(format!("{}.h5", a[4]))?;
    let col = |b: &[(f64, [f64; 3])], i: usize| b.iter().map(|x| x.1[i]).collect::<Vec<_>>();
    h.new_dataset_builder()
        .with_data(&bre.iter().map(|x| x.0).collect::<Vec<_>>())
        .create("lag_us")?;
    for (n, b) in [("real", &bre), ("imag", &bim)] {
        for (i, q) in ["q25", "median", "q75"].iter().enumerate() {
            h.new_dataset_builder()
                .with_data(&col(b, i))
                .create(format!("residual_{n}_{q}").as_str())?;
        }
    }
    println!(
        "{} fits; residual median |re| max {:.4}",
        profiles.len(),
        bre.iter().map(|x| x.1[1].abs()).fold(0., f64::max)
    );
    Ok(())
}
