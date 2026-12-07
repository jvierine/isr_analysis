//! storm_joint OUT_PREFIX QUIET_DAYS SPAN_START SPAN_DAYS MAX_CELL_S JOINT_ROOT...
//!
//! Multi-day vertical-beam maps from syisr_joint profiles (joint-fits/*.h5 in
//! each JOINT_ROOT): Ne, Te, Ti, line-of-sight ion velocity (toward the radar
//! positive) and the H+ fraction, at the profiles' own time support. Each profile is drawn from its
//! job start to the next profile's start, at most MAX_CELL_S (1800 for 30 min
//! windows; about 700 for one 60 s visit per 11 min beam cycle); longer gaps
//! stay blank. Altitude cells are the stored native/adaptive gate edges; no
//! interpolation. QUIET_DAYS (comma-separated YYYYMMDD, UTC days) are only
//! recorded in the HDF5 product. Use none if no quiet reference is selected. H+ is zero at and below
//! 500 km by model construction and is drawn as such. Profiles whose optimizer
//! did not converge are kept and counted. Labels use China local time (UTC+8).
//! STORM_MARK_ALT_KM="centre[,low,high]" marks an altitude (solid) and an
//! interval (dashed) on every panel.
use anyhow::{ensure, Context, Result};
use chrono::{DateTime, NaiveDate};
use rustplotlib::*;
use std::{fs, path::Path};
use syisr_ac::fitting::Profile;

const LOCAL_S: i64 = 8 * 3600;

fn day(s: &str) -> Result<i64> {
    Ok(NaiveDate::parse_from_str(s, "%Y%m%d")?
        .and_hms_opt(0, 0, 0)
        .unwrap()
        .and_utc()
        .timestamp())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(
        a.len() >= 7,
        "storm_joint OUT_PREFIX QUIET_DAYS SPAN_START SPAN_DAYS MAX_CELL_S JOINT_ROOT..."
    );
    let out = &a[1];
    let quiet: Vec<i64> = if a[2] == "none" { vec![] } else { a[2].split(',').map(day).collect::<Result<_>>()? };
    // Span start at local midnight of SPAN_START (UTC+8).
    let t0 = day(&a[3])? - LOCAL_S;
    // SPAN_DAYS may be fractional (e.g. 6.34 to end at 08 LT, 00 UTC).
    let ndays: f64 = a[4].parse()?;
    let t1 = t0 + (ndays * 86400.) as i64;
    let max_cell: f64 = a[5].parse()?;
    let mut profiles: Vec<Profile> = vec![];
    let mut not_converged = 0;
    for root in &a[6..] {
        let dir = Path::new(root).join("joint-fits");
        for e in fs::read_dir(&dir).with_context(|| dir.display().to_string())? {
            let p = e?.path();
            if p.extension().is_none_or(|x| x != "h5") {
                continue;
            }
            let v: Profile = syisr_ac::campaign::load(&p)?;
            if v.job.el < 89.5 {
                continue;
            }
            if v
                .gates
                .iter()
                .any(|g| g.flags.iter().any(|f| f == "joint_optimizer_not_converged"))
            {
                not_converged += 1;
            }
            profiles.push(v);
        }
    }
    ensure!(!profiles.is_empty(), "no vertical joint profiles");
    profiles.sort_by(|x, y| x.job.start.total_cmp(&y.job.start));
    profiles.dedup_by(|x, y| (x.job.start - y.job.start).abs() < 1.);
    let edges = profiles[0].altitude_edges_km.clone();
    let ng = profiles[0].gates.len();
    for p in &profiles {
        ensure!(
            p.gates.len() == ng
                && p.altitude_edges_km.len() == edges.len()
                && p
                    .altitude_edges_km
                    .iter()
                    .zip(&edges)
                    .all(|(x, y)| (x - y).abs() < 1e-6),
            "gate grids differ between profiles"
        );
    }
    let alt: Vec<f64> = profiles[0].gates.iter().map(|g| g.altitude_km).collect();

    // Columns at each profile's own support; blank columns over gaps.
    let span: Vec<&Profile> = profiles
        .iter()
        .filter(|p| p.job.start >= t0 as f64 && p.job.start < t1 as f64)
        .collect();
    ensure!(!span.is_empty(), "no profiles in the span");
    let xd = |t: f64| (t - t0 as f64) / 86400.;
    let mut xe = vec![xd(span[0].job.start)];
    let mut cols: Vec<Option<usize>> = vec![];
    for (i, p) in span.iter().enumerate() {
        let start = p.job.start;
        if xd(start) > *xe.last().unwrap() + 1e-9 {
            cols.push(None);
            xe.push(xd(start));
        }
        let next = span.get(i + 1).map_or(f64::INFINITY, |q| q.job.start);
        let end = next.min(start + max_cell).min(t1 as f64);
        cols.push(Some(i));
        xe.push(xd(end));
    }
    let nc = cols.len();
    let mut grid = vec![vec![f64::NAN; ng * nc]; 5];
    for (c, col) in cols.iter().enumerate() {
        let Some(i) = col else { continue };
        let p = span[*i];
        for (g, gate) in p.gates.iter().enumerate() {
            let idx = g * nc + c;
            let ne = gate.ne_m3.filter(|n| *n > 0.);
            if let Some(n) = ne {
                grid[0][idx] = n.log10();
            }
            if let Some(n) = &gate.node {
                grid[1][idx] = n.velocity_m_s;
                grid[2][idx] = n.te_k;
                grid[3][idx] = n.ti_k;
                grid[4][idx] = if gate.altitude_km <= 500. { 0. } else { n.h_fraction };
            }
        }
    }

    // HDF5 product.
    let h = hdf5::File::create(format!("{out}.h5"))?;
    let w = |n: &str, v: &[f64]| -> Result<()> {
        h.new_dataset_builder().with_data(v).create(n)?;
        Ok(())
    };
    let starts: Vec<f64> = span.iter().map(|p| p.job.start).collect();
    let ends: Vec<f64> = span.iter().map(|p| p.job.end).collect();
    w("profile_start_utc_unix_s", &starts)?;
    w("profile_end_utc_unix_s", &ends)?;
    w("altitude_km", &alt)?;
    w("altitude_edges_km", &edges)?;
    let mut ne = vec![f64::NAN; ng * span.len()];
    let mut te = ne.clone();
    let mut ti = ne.clone();
    let mut vi = ne.clone();
    let mut hf = ne.clone();
    for (i, p) in span.iter().enumerate() {
        for (g, gate) in p.gates.iter().enumerate() {
            let idx = g * span.len() + i;
            if let Some(n) = gate.ne_m3 {
                ne[idx] = n;
            }
            if let Some(n) = &gate.node {
                te[idx] = n.te_k;
                ti[idx] = n.ti_k;
                vi[idx] = n.velocity_m_s;
                hf[idx] = n.h_fraction;
            }
        }
    }
    for (n, v) in [
        ("ne_m3", &ne),
        ("te_k", &te),
        ("ti_k", &ti),
        ("velocity_m_s", &vi),
        ("h_fraction", &hf),
    ] {
        h.new_dataset::<f64>()
            .shape((ng, span.len()))
            .create(n)?
            .write_raw(v)?;
    }
    let qd: Vec<f64> = quiet.iter().map(|d| *d as f64).collect();
    w("quiet_day_start_utc_unix_s", &qd)?;
    h.new_attr::<hdf5::types::VarLenUnicode>()
        .shape(())
        .create("description")?
        .write_scalar(&"syisr_joint vertical-beam profiles (nominal fits; no bootstrap intervals). Arrays are [gate, profile]. h_fraction is the fitted value; H+ is fixed to zero at and below 500 km by the model.".parse::<hdf5::types::VarLenUnicode>()?)?;

    // Figure.
    let mut ye = edges.clone();
    let top = 1400f64.min(*ye.last().unwrap());
    ye.truncate(ye.iter().position(|z| *z >= top).map_or(ye.len(), |i| i + 1));
    let ngd = ye.len() - 1;
    // At article width about eight date labels fit. Keep the intervening
    // midnights as minor ticks on the fortnight and monthly views.
    let step = if ndays <= 5. { 0.5 } else { (ndays / 8.).ceil() };
    let ticks: Vec<f64> = (0..=(ndays / step).floor() as usize).map(|i| i as f64 * step).collect();
    let minor_step = if step <= 1. { 0.5 } else { 1. };
    let minor_ticks: Vec<f64> = (0..=(ndays / minor_step).floor() as usize)
        .map(|i| i as f64 * minor_step)
        .filter(|d| !ticks.contains(d))
        .collect();
    let labels: Vec<String> = ticks
        .iter()
        .map(|d| {
            let t = DateTime::from_timestamp(t0 + LOCAL_S + (d * 86400.) as i64, 0).unwrap();
            if d.fract() == 0. {
                format!(r"$\text{{{}}}$", t.format("%d %b"))
            } else {
                r"$\text{12:00}$".to_string()
            }
        })
        .collect();
    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.height_mm = 222.;
    let maps: [(&str, [f64; 2], ColorMap, Vec<f64>); 5] = [
        (r"$\log_{10} N_e\;[\mathrm{m^{-3}}]$", [10., 12.5], ColorMap::storm(), vec![10., 11., 12.]),
        (r"$v_i\;[\mathrm{m\,s^{-1}}]$", [-100., 100.], ColorMap::diverging(), vec![-100., -50., 0., 50., 100.]),
        (r"$T_e\;[\mathrm{K}]$", [500., 4000.], ColorMap::storm(), vec![1000., 2000., 3000., 4000.]),
        (r"$T_i\;[\mathrm{K}]$", [500., 2500.], ColorMap::storm(), vec![500., 1500., 2500.]),
        (r"$\mathrm{H^+}$ fraction", [0., 1.], ColorMap::storm(), vec![0., 0.5, 1.]),
    ];
    let (top_mm, hgt, gapy) = (6., 30., 11.);
    // Panel order: Ne, Te, Ti, vi, H+ (grid index order is Ne, vi, Te, Ti, H+).
    let order = [0usize, 2, 3, 1, 4];
    let mut maps: Vec<_> = maps.into_iter().map(Some).collect();
    for (row, &k) in order.iter().enumerate() {
        let (label, lim, cmap, cticks) = maps[k].take().unwrap();
        let scale = f.scale(Scale::new(lim, Normalization::Linear, cmap)?);
        let y = top_mm + row as f64 * (hgt + gapy);
        let mut cells = vec![f64::NAN; ngd * nc];
        for g in 0..ngd {
            for c in 0..nc {
                let v = grid[k][g * nc + c];
                if v.is_finite() {
                    cells[g * nc + c] = v.clamp(lim[0], lim[1]);
                }
            }
        }
        let mut ax = Axes::new(
            [0., ndays],
            [ye[0].max(100.), ye[ngd]],
            if row == 4 { r"$\text{China local time (UTC+8)}$" } else { "" },
            r"$h\;[\mathrm{km}]$",
        );
        ax.xticks = ticks.clone();
        ax.xminor_ticks = minor_ticks.clone();
        ax.xticklabels = Some(labels.clone());
        let mut p = Panel::new(Rect::new(20., y, 130., hgt), ax);
        p.push(Layer::Pcolormesh(Field::new(xe.clone(), ye.clone(), cells, scale)?));
        // Optional marker: STORM_MARK_ALT_KM="centre[,low,high]" draws a solid
        // line at centre and dashed lines at low and high (e.g. the tri-static
        // common-volume altitude and its averaged echo window).
        if let Ok(m) = std::env::var("STORM_MARK_ALT_KM") {
            let z: Vec<f64> = m.split(',').filter_map(|x| x.parse().ok()).collect();
            for (i, h) in z.iter().enumerate() {
                let mut l = Line::new(vec![[0., *h], [ndays, *h]], "#ffffff");
                l.width_pt = if i == 0 { 1.0 } else { 0.6 };
                if i > 0 {
                    l.dash = Some("1.2 0.8".into());
                }
                p.push(Layer::Line(l));
            }
        }
        f.panels.push(p);
        let mut bar = Colorbar::new(Rect::new(154., y, 2.5, hgt), scale, label, cticks);
        bar.horizontal = false;
        f.colorbars.push(bar);
        let letter = ["a", "b", "c", "d", "e"][row];
        f.labels.push(Label::new(format!(r"${letter})$"), 6., y - 2.));
    }
    for ext in ["png", "svg"] {
        f.save(format!("{out}.{ext}"))?;
    }
    println!(
        "{} vertical profiles ({} in span), {not_converged} flagged not converged, {ng} gates",
        profiles.len(),
        span.len()
    );
    Ok(())
}
