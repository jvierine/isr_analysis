//! beam_maps EXPORT.h5 OUT_DIR SPAN_START SPAN_DAYS MAX_CELL_S
//!
//! One figure per beam of an `export_joint_beams` product: altitude-time maps
//! of Ne, Te, Ti, line-of-sight ion velocity (toward the radar positive) and
//! the H+ fraction on the beam's own gate altitudes
//! (OUT_DIR/beam-azAAAAA-elEEEEE.pdf), and the same layout for the one-sigma
//! errors (OUT_DIR/beam-azAAAAA-elEEEEE-uncertainty.pdf; Ne as the error of
//! log10 Ne). Colour scales and time support follow `allbeams_maps`: each
//! profile is drawn from its start to the next profile's start, at most
//! MAX_CELL_S; longer gaps stay blank. The span starts at local midnight of
//! SPAN_START (UTC+8). H+ is zero at and below 500 km by model construction.
use anyhow::{ensure, Result};
use chrono::{DateTime, NaiveDate};
use rustplotlib::*;

const LOCAL_S: i64 = 8 * 3600;

fn direction(az: f64) -> &'static str {
    match ((az.rem_euclid(360.) + 45.) / 90.) as i64 % 4 {
        0 => "north",
        1 => "east",
        2 => "south",
        _ => "west",
    }
}

type Param = (&'static str, &'static str, [f64; 2], ColorMap, Vec<f64>);

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 6, "beam_maps EXPORT.h5 OUT_DIR SPAN_START SPAN_DAYS MAX_CELL_S");
    let f = hdf5::File::open(&a[1])?;
    let out = std::path::Path::new(&a[2]);
    std::fs::create_dir_all(out)?;
    let t0 = NaiveDate::parse_from_str(&a[3], "%Y%m%d")?.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp() - LOCAL_S;
    let ndays: i64 = a[4].parse()?;
    let max_cell: f64 = a[5].parse()?;
    let names = ["ne_m3", "te_k", "ti_k", "velocity_m_s", "h_fraction"];
    let snames = ["ne_sigma_m3", "te_sigma_k", "ti_sigma_k", "velocity_sigma_m_s", "h_fraction_sigma"];

    let half_day = ndays <= 5;
    let ticks: Vec<f64> = (0..=2 * ndays).map(|i| i as f64 * 0.5).filter(|d| half_day || d.fract() == 0.).collect();
    let noon: Vec<f64> = if half_day { vec![] } else { (0..ndays).map(|i| i as f64 + 0.5).collect() };
    let labels: Vec<String> = ticks
        .iter()
        .map(|d| {
            let t = DateTime::from_timestamp(t0 + LOCAL_S + (d * 86400.) as i64, 0).unwrap();
            if d.fract() == 0. { format!(r"$\text{{{}}}$", t.format("%d %b")) } else { r"$\text{12:00}$".to_string() }
        })
        .collect();
    let values: [Param; 5] = [
        ("ne", r"$\log_{10} N_e\;[\mathrm{m^{-3}}]$", [10., 12.5], ColorMap::storm(), vec![10., 11., 12.]),
        ("te", r"$T_e\;[\mathrm{K}]$", [500., 4000.], ColorMap::storm(), vec![1000., 2000., 3000., 4000.]),
        ("ti", r"$T_i\;[\mathrm{K}]$", [500., 2500.], ColorMap::storm(), vec![500., 1500., 2500.]),
        ("vi", r"$v_i\;[\mathrm{m\,s^{-1}}]$", [-100., 100.], ColorMap::diverging(), vec![-100., -50., 0., 50., 100.]),
        ("h", r"$\mathrm{H^+}$ fraction", [0., 1.], ColorMap::storm(), vec![0., 0.5, 1.]),
    ];
    let sigmas: [Param; 5] = [
        ("ne", r"$\sigma(\log_{10} N_e)$", [0.003, 1.], ColorMap::storm(), vec![0.01, 0.1, 1.]),
        ("te", r"$\sigma(T_e)\;[\mathrm{K}]$", [0., 300.], ColorMap::storm(), vec![0., 100., 200., 300.]),
        ("ti", r"$\sigma(T_i)\;[\mathrm{K}]$", [0., 200.], ColorMap::storm(), vec![0., 100., 200.]),
        ("vi", r"$\sigma(v_i)\;[\mathrm{m\,s^{-1}}]$", [0., 100.], ColorMap::storm(), vec![0., 50., 100.]),
        ("h", r"$\sigma(\mathrm{H^+}$ fraction$)$", [0., 0.1], ColorMap::storm(), vec![0., 0.05, 0.1]),
    ];

    let mut nbeams = 0;
    for name in f.member_names()? {
        if !name.starts_with("beam_") {
            continue;
        }
        let g = f.group(&name)?;
        let az: f64 = g.attr("azimuth_deg")?.read_scalar()?;
        let el: f64 = g.attr("elevation_deg")?.read_scalar()?;
        let start: Vec<f64> = g.dataset("profile_start_utc_unix_s")?.read_raw()?;
        let edges: Vec<f64> = g.dataset("altitude_edges_km")?.read_raw()?;
        let np = start.len();
        let xd = |t: f64| (t - t0 as f64) / 86400.;
        let idx: Vec<usize> = (0..np)
            .filter(|&i| start[i] >= t0 as f64 && start[i] < (t0 + ndays * 86400) as f64)
            .collect();
        if idx.is_empty() {
            continue;
        }
        let mut xe = vec![xd(start[idx[0]])];
        let mut cols: Vec<Option<usize>> = vec![];
        for (j, &i) in idx.iter().enumerate() {
            if xd(start[i]) > *xe.last().unwrap() + 1e-9 {
                cols.push(None);
                xe.push(xd(start[i]));
            }
            let next = idx.get(j + 1).map_or(f64::INFINITY, |&q| start[q]);
            cols.push(Some(i));
            xe.push(xd(next.min(start[i] + max_cell).min((t0 + ndays * 86400) as f64)));
        }
        let mut ye = edges.clone();
        ye.truncate(ye.iter().position(|z| *z >= 1400.).map_or(ye.len(), |i| i + 1));
        let ng = ye.len() - 1;
        let nc = cols.len();
        let pointing = if el > 89.5 {
            r"\text{zenith}".to_string()
        } else {
            format!(r"\text{{{} {:.0}}}^\circ", direction(az), el)
        };
        let stem = format!("beam-az{:.0}-el{:.0}", (az * 100.).round(), (el * 100.).round());

        for (sigma, params) in [(false, &values), (true, &sigmas)] {
            let mut fields = vec![];
            for (n, sn) in names.iter().zip(snames) {
                let v: Vec<f64> = g.dataset(n)?.read_raw()?;
                let v = if sigma {
                    let e: Vec<f64> = g.dataset(sn)?.read_raw()?;
                    if *n == "ne_m3" {
                        v.iter().zip(&e).map(|(x, e)| if *x > 0. { e / (x * std::f64::consts::LN_10) } else { f64::NAN }).collect()
                    } else {
                        e
                    }
                } else if *n == "ne_m3" {
                    v.iter().map(|x| if *x > 0. { x.log10() } else { f64::NAN }).collect()
                } else {
                    v
                };
                fields.push(v);
            }
            let (top_mm, hgt, gapy) = (9., 30., 6.);
            let mut fig = Figure::new(IntendedUse::ArticleWide);
            fig.height_mm = top_mm + 5. * (hgt + gapy) + 10.;
            let title = if sigma {
                format!(r"$\text{{One-sigma errors, }}{pointing}$")
            } else {
                format!(r"$\text{{Sanya, }}{pointing}$")
            };
            fig.labels.push(Label::new(title, 75., 4.));
            for (k, (tag, label, lim, cmap, cticks)) in params.iter().cloned().enumerate() {
                let norm = if sigma && tag == "ne" { Normalization::Log } else { Normalization::Linear };
                let scale = fig.scale(Scale::new(lim, norm, cmap)?);
                let mut cells = vec![f64::NAN; ng * nc];
                for gi in 0..ng {
                    let zc = 0.5 * (ye[gi] + ye[gi + 1]);
                    for (c, col) in cols.iter().enumerate() {
                        let Some(i) = col else { continue };
                        let mut v = fields[k][gi * np + i];
                        if tag == "h" && zc <= 500. && v.is_finite() {
                            v = 0.;
                        }
                        if v.is_finite() {
                            cells[gi * nc + c] = v.clamp(lim[0], lim[1]);
                        }
                    }
                }
                let y = top_mm + k as f64 * (hgt + gapy);
                let last = k == 4;
                let mut ax = Axes::new(
                    [0., ndays as f64],
                    [ye[0].max(100.), ye[ng]],
                    if last { r"$\text{China local time (UTC+8)}$" } else { "" },
                    r"$h\;[\mathrm{km}]$",
                );
                ax.xticks = ticks.clone();
                ax.xminor_ticks = noon.clone();
                ax.xticklabels = Some(labels.clone());
                ax.show_x_axis = last;
                ax.yticks = vec![500., 1000.];
                let mut p = Panel::new(Rect::new(18., y, 120., hgt), ax);
                p.push(Layer::Pcolormesh(Field::new(xe.clone(), ye.clone(), cells, scale)?));
                fig.panels.push(p);
                let mut bar = Colorbar::new(Rect::new(142., y, 2.5, hgt), scale, label, cticks);
                bar.horizontal = false;
                fig.colorbars.push(bar);
            }
            let file = if sigma { format!("{stem}-uncertainty") } else { stem.clone() };
            fig.save(out.join(format!("{file}.pdf")))?;
            fig.save(out.join(format!("{file}.png")))?;
        }
        nbeams += 1;
    }
    println!("{nbeams} beams");
    Ok(())
}
