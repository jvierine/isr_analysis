//! allbeams_maps EXPORT.h5 OUT_PREFIX SPAN_START SPAN_DAYS MAX_CELL_S
//!
//! Altitude-time maps of every beam in an `export_joint_beams` product, one
//! figure per parameter (OUT_PREFIX_{ne,te,ti,vi,h}.png/svg): Ne, Te, Ti,
//! line-of-sight ion velocity (toward the radar positive) and H+ fraction,
//! one panel per beam on the beam's own gate altitudes. Each profile is drawn
//! from its start to the next profile's start, at most MAX_CELL_S; longer
//! gaps stay blank. The span starts at local midnight of SPAN_START (UTC+8).
//! H+ is zero at and below 500 km by model construction and is drawn as such.
//! ALLBEAMS_SIGMA=1 maps the one-sigma errors (OUT_PREFIX_sigma_*).
use anyhow::{ensure, Result};
use chrono::{DateTime, NaiveDate};
use rustplotlib::*;

const LOCAL_S: i64 = 8 * 3600;

struct Beam {
    az: f64,
    el: f64,
    start: Vec<f64>,
    edges: Vec<f64>,
    fields: Vec<Vec<f64>>, // [parameter][gate * np + profile]
}

fn direction(az: f64) -> &'static str {
    match ((az.rem_euclid(360.) + 45.) / 90.) as i64 % 4 {
        0 => "north",
        1 => "east",
        2 => "south",
        _ => "west",
    }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 6, "allbeams_maps EXPORT.h5 OUT_PREFIX SPAN_START SPAN_DAYS MAX_CELL_S");
    let f = hdf5::File::open(&a[1])?;
    let out = &a[2];
    let t0 = NaiveDate::parse_from_str(&a[3], "%Y%m%d")?.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp() - LOCAL_S;
    // SPAN_DAYS may be fractional (e.g. 6.34 to end at 08 LT, 00 UTC).
    let ndays: f64 = a[4].parse()?;
    let max_cell: f64 = a[5].parse()?;
    // ALLBEAMS_SIGMA=1 maps the one-sigma errors instead (Ne as the error of
    // log10 Ne); OUT files then end in _sigma.
    let sigma = std::env::var("ALLBEAMS_SIGMA").ok().as_deref() == Some("1");
    let names = ["ne_m3", "te_k", "ti_k", "velocity_m_s", "h_fraction"];
    let snames = ["ne_sigma_m3", "te_sigma_k", "ti_sigma_k", "velocity_sigma_m_s", "h_fraction_sigma"];
    let mut beams = vec![];
    for name in f.member_names()? {
        if !name.starts_with("beam_") {
            continue;
        }
        let g = f.group(&name)?;
        let mut fields = vec![];
        for (n, sn) in names.iter().zip(snames) {
            let mut v: Vec<f64> = g.dataset(n)?.read_raw()?;
            if sigma {
                let e: Vec<f64> = g.dataset(sn)?.read_raw()?;
                v = if *n == "ne_m3" {
                    v.iter().zip(&e).map(|(x, e)| if *x > 0. { e / (x * std::f64::consts::LN_10) } else { f64::NAN }).collect()
                } else { e };
            } else if *n == "ne_m3" {
                v.iter_mut().for_each(|x| *x = if *x > 0. { x.log10() } else { f64::NAN });
            }
            fields.push(v);
        }
        beams.push(Beam {
            az: g.attr("azimuth_deg")?.read_scalar()?,
            el: g.attr("elevation_deg")?.read_scalar()?,
            start: g.dataset("profile_start_utc_unix_s")?.read_raw()?,
            edges: g.dataset("altitude_edges_km")?.read_raw()?,
            fields,
        });
    }
    ensure!(!beams.is_empty(), "no beam groups");
    // Zenith first, then by elevation (high to low) and azimuth.
    beams.sort_by(|x, y| y.el.total_cmp(&x.el).then(x.az.total_cmp(&y.az)));

    // Noon ticks are labelled up to five days; longer spans show them as minor ticks.
    let half_day = ndays <= 5.;
    let ticks: Vec<f64> = (0..=(2. * ndays).floor() as i64).map(|i| i as f64 * 0.5).filter(|d| half_day || d.fract() == 0.).collect();
    let noon: Vec<f64> = if half_day { vec![] } else { (0..ndays.ceil() as i64).map(|i| i as f64 + 0.5).filter(|d| *d <= ndays).collect() };
    let labels: Vec<String> = ticks
        .iter()
        .map(|d| {
            let t = DateTime::from_timestamp(t0 + LOCAL_S + (d * 86400.) as i64, 0).unwrap();
            if d.fract() == 0. { format!(r"$\text{{{}}}$", t.format("%d %b")) } else { r"$\text{12:00}$".to_string() }
        })
        .collect();
    let params: [(&str, &str, [f64; 2], ColorMap, Vec<f64>); 5] = [
        ("ne", r"$\log_{10} N_e\;[\mathrm{m^{-3}}]$", [10., 12.5], ColorMap::storm(), vec![10., 11., 12.]),
        ("te", r"$T_e\;[\mathrm{K}]$", [500., 4000.], ColorMap::storm(), vec![1000., 2000., 3000., 4000.]),
        ("ti", r"$T_i\;[\mathrm{K}]$", [500., 2500.], ColorMap::storm(), vec![500., 1500., 2500.]),
        ("vi", r"$v_i\;[\mathrm{m\,s^{-1}}]$", [-100., 100.], ColorMap::diverging(), vec![-100., -50., 0., 50., 100.]),
        ("h", r"$\mathrm{H^+}$ fraction", [0., 1.], ColorMap::storm(), vec![0., 0.5, 1.]),
    ];
    let nb = beams.len();
    let (top_mm, hgt, gapy) = (4., 19., 5.5);
    let sparams: [(&str, &str, [f64; 2], ColorMap, Vec<f64>); 5] = [
        ("ne", r"$\sigma(\log_{10} N_e)$", [0.003, 1.], ColorMap::storm(), vec![0.01, 0.1, 1.]),
        ("te", r"$\sigma(T_e)\;[\mathrm{K}]$", [0., 300.], ColorMap::storm(), vec![0., 100., 200., 300.]),
        ("ti", r"$\sigma(T_i)\;[\mathrm{K}]$", [0., 200.], ColorMap::storm(), vec![0., 100., 200.]),
        ("vi", r"$\sigma(v_i)\;[\mathrm{m\,s^{-1}}]$", [0., 100.], ColorMap::storm(), vec![0., 50., 100.]),
        ("h", r"$\sigma(\mathrm{H^+}$ fraction$)$", [0., 0.1], ColorMap::storm(), vec![0., 0.05, 0.1]),
    ];
    let params = if sigma { sparams } else { params };
    let out = if sigma { format!("{out}_sigma") } else { out.to_string() };
    for (k, (tag, label, lim, cmap, cticks)) in params.into_iter().enumerate() {
        let mut fig = Figure::new(IntendedUse::ArticleWide);
        fig.height_mm = top_mm + nb as f64 * (hgt + gapy) + 10.;
        // The density uncertainty spans orders of magnitude: logarithmic colours.
        let norm = if sigma && tag == "ne" { Normalization::Log } else { Normalization::Linear };
        let scale = fig.scale(Scale::new(lim, norm, cmap)?);
        for (b, beam) in beams.iter().enumerate() {
            let np = beam.start.len();
            let xd = |t: f64| (t - t0 as f64) / 86400.;
            // Columns at each profile's own support; blank columns over gaps.
            let idx: Vec<usize> = (0..np)
                .filter(|&i| beam.start[i] >= t0 as f64 && beam.start[i] < (t0 + (ndays * 86400.) as i64) as f64)
                .collect();
            let mut xe = vec![xd(beam.start[idx[0]])];
            let mut cols: Vec<Option<usize>> = vec![];
            for (j, &i) in idx.iter().enumerate() {
                if xd(beam.start[i]) > *xe.last().unwrap() + 1e-9 {
                    cols.push(None);
                    xe.push(xd(beam.start[i]));
                }
                let next = idx.get(j + 1).map_or(f64::INFINITY, |&q| beam.start[q]);
                cols.push(Some(i));
                xe.push(xd(next.min(beam.start[i] + max_cell).min((t0 + (ndays * 86400.) as i64) as f64)));
            }
            let mut ye = beam.edges.clone();
            ye.truncate(ye.iter().position(|z| *z >= 1400.).map_or(ye.len(), |i| i + 1));
            let ng = ye.len() - 1;
            let nc = cols.len();
            let mut cells = vec![f64::NAN; ng * nc];
            for g in 0..ng {
                let zc = 0.5 * (ye[g] + ye[g + 1]);
                for (c, col) in cols.iter().enumerate() {
                    let Some(i) = col else { continue };
                    let mut v = beam.fields[k][g * np + i];
                    if tag == "h" && zc <= 500. && v.is_finite() {
                        v = 0.;
                    }
                    if v.is_finite() {
                        cells[g * nc + c] = v.clamp(lim[0], lim[1]);
                    }
                }
            }
            let y = top_mm + b as f64 * (hgt + gapy);
            let last = b + 1 == nb;
            let mut ax = Axes::new(
                [0., ndays],
                [ye[0].max(100.), ye[ng]],
                if last { r"$\text{China local time (UTC+8)}$" } else { "" },
                r"$h\;[\mathrm{km}]$",
            );
            ax.xticks = ticks.clone();
            ax.xminor_ticks = noon.clone();
            ax.xticklabels = Some(labels.clone());
            // Shared time axis: drawn on the bottom panel only.
            ax.show_x_axis = last;
            ax.yticks = vec![500., 1000.];
            let mut p = Panel::new(Rect::new(18., y, 114., hgt), ax);
            p.push(Layer::Pcolormesh(Field::new(xe, ye, cells, scale)?));
            fig.panels.push(p);
            let name = if beam.el > 89.5 {
                r"$\text{zenith}$".to_string()
            } else {
                format!(r"$\text{{{} {:.0}}}^\circ$", direction(beam.az), beam.el)
            };
            fig.labels.push(Label::new(name, 144., y + 0.5 * hgt));
        }
        let mut bar = Colorbar::new(Rect::new(158.5, top_mm, 2.5, nb as f64 * (hgt + gapy) - gapy), scale, label, cticks);
        bar.horizontal = false;
        fig.colorbars.push(bar);
        for ext in ["png", "svg"] {
            fig.save(format!("{out}_{tag}.{ext}"))?;
        }
    }
    println!("{nb} beams");
    Ok(())
}
