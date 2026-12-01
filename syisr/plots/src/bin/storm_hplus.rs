//! H+ development through the May 2024 storm from the LP480 full-profile fits.
//!
//! Usage: storm_hplus SNAPSHOT_DIR OUTPUT_DIR [AZ_CENTIDEG EL_CENTIDEG]
//! Reads completed 30-minute window fits (compact snapshots), selects one look
//! (default zenith) and renders: (a) H+ fraction with the f_H = 0.5 transition
//! height, (b) ion temperature, (c) f_H at fixed altitudes.
//! Values at heights with fewer than two supporting beams (the shared-H support
//! test used by lp480_maps) are drawn at half opacity in maps and omitted from
//! the line panel. Below 500 km f_H is prescribed zero, not measured.
//! Ti is faded where lp480_maps fades it: unaccepted window, residual RMS
//! above 3 sigma, or no stored temperature data support at that gate.
//! The extracted time-altitude arrays are also written as HDF5.
use anyhow::{Result, ensure};
use chrono::{DateTime, Utc};
use rustplotlib::*;
use std::path::Path;
use syisr_ac::{
    campaign,
    lp480_fit::{BeamFit, WindowFit},
};

const DZ: f64 = 5.;
const Z0: f64 = 100.;
const ZMIN_PLOT: f64 = 500.;
// Storm sudden commencement, 2024-05-10 17:05 UTC.
const SSC_UTC_S: i64 = 1715360700;

fn h_supported(w: &WindowFit, z: f64) -> bool {
    let accepted = matches!(w.status.as_str(), "converged" | "data_stable_gradient_pending");
    let contributors = w
        .beams
        .iter()
        .filter(|beam| {
            beam.altitude_km
                .binary_search_by(|h| h.total_cmp(&z))
                .ok()
                .is_some_and(|i| {
                    beam.residual_rms_sigma <= 3.
                        && beam
                            .short_lag_detection_sigma
                            .get(i)
                            .is_some_and(|s| s.is_finite() && *s >= 5.)
                })
        })
        .count();
    accepted && contributors >= 2
}

fn find_beam(w: &WindowFit, az: i64, el: i64) -> Option<&BeamFit> {
    w.beams
        .iter()
        .find(|b| (b.azimuth_deg * 100.).round() as i64 == az && (b.elevation_deg * 100.).round() as i64 == el)
}

fn image_layer(
    values: &[f64],
    weak: &[bool],
    nt: usize,
    nz: usize,
    zlim: [f64; 2],
    scale: &Scale,
) -> image::RgbaImage {
    let (width, height) = (1400u32, 400u32);
    let mut im = image::RgbaImage::new(width, height);
    for y in 0..height {
        let z = zlim[1] - (y as f64 + 0.5) / height as f64 * (zlim[1] - zlim[0]);
        let zi = ((z - (Z0 - DZ / 2.)) / DZ).floor().clamp(0., (nz - 1) as f64) as usize;
        for x in 0..width {
            let t = ((x as f64 + 0.5) / width as f64 * nt as f64).floor().min((nt - 1) as f64) as usize;
            let k = zi * nt + t;
            if let Some(mut rgba) = scale.map(values[k]) {
                if weak[k] {
                    rgba[3] = 128;
                }
                im.put_pixel(x, y, image::Rgba(rgba));
            }
        }
    }
    im
}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    ensure!(a.len() == 3 || a.len() == 5, "SNAPSHOT_DIR OUTPUT_DIR [AZ_CENTIDEG EL_CENTIDEG]");
    let root = Path::new(&a[1]);
    let out = Path::new(&a[2]);
    let (az, el): (i64, i64) = if a.len() == 5 { (a[3].parse()?, a[4].parse()?) } else { (35799, 9000) };
    std::fs::create_dir_all(out)?;

    let mut windows = vec![];
    for p in std::fs::read_dir(root)? {
        let p = p?.path();
        if p.extension().is_some_and(|x| x == "h5") && !p.to_string_lossy().contains("checkpoint") {
            if let Ok(w) = campaign::load::<WindowFit>(&p) {
                windows.push(w);
            }
        }
    }
    windows.sort_by_key(|w| w.start_utc_s);
    ensure!(!windows.is_empty(), "no completed fit windows");
    let first = windows[0].start_utc_s;
    let last = windows.last().unwrap().start_utc_s;
    let nt = ((last - first) / 1800 + 1) as usize;
    let day0 = first.div_euclid(86400) * 86400;
    // Hours since the first UTC midnight; cell edges at window boundaries.
    let hour = |t: i64| (t - day0) as f64 / 3600.;
    let x: Vec<_> = (0..=nt).map(|i| hour(first) + i as f64 * 0.5).collect();
    let xc: Vec<_> = (0..nt).map(|i| hour(first) + i as f64 * 0.5 + 0.25).collect();

    let top = windows
        .iter()
        .filter_map(|w| find_beam(w, az, el).and_then(|b| b.altitude_km.last().copied()))
        .fold(Z0, f64::max);
    let nz = ((top - Z0) / DZ).round() as usize + 1;

    let mut fh = vec![f64::NAN; nt * nz];
    let mut ti = vec![f64::NAN; nt * nz];
    let mut ti_weak = vec![false; nt * nz];
    let mut weak = vec![false; nt * nz];
    let mut transition = vec![f64::NAN; nt];
    for w in &windows {
        let Some(b) = find_beam(w, az, el) else { continue };
        let t = ((w.start_utc_s - first) / 1800) as usize;
        for (k, &alt) in b.altitude_km.iter().enumerate() {
            let zi = ((alt - Z0) / DZ).round() as usize;
            if zi >= nz {
                continue;
            }
            let i = zi * nt + t;
            fh[i] = b.h_fraction[k];
            ti[i] = b.ti_k[k];
            ti_weak[i] = !matches!(w.status.as_str(), "converged" | "data_stable_gradient_pending")
                || !(b.residual_rms_sigma <= 3.)
                || !b.temperature_data_supported.get(k).copied().unwrap_or(false);
            weak[i] = alt > 500. && !h_supported(w, alt);
        }
        // Lowest altitude above the prescribed-zero region where f_H reaches 0.5.
        for k in 1..b.altitude_km.len() {
            let (f0, f1) = (b.h_fraction[k - 1], b.h_fraction[k]);
            if b.altitude_km[k - 1] >= 500. && f0 < 0.5 && f1 >= 0.5 {
                let s = (0.5 - f0) / (f1 - f0);
                // Draw the transition only where H at that height has beam support.
                if h_supported(w, b.altitude_km[k]) && h_supported(w, b.altitude_km[k - 1]) {
                    transition[t] = b.altitude_km[k - 1] + s * (b.altitude_km[k] - b.altitude_km[k - 1]);
                }
                break;
            }
        }
    }

    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.width_mm = 205.;
    f.height_mm = 192.;
    f.font_pt = 10.;
    f.raster_dpi = 220.;
    f.latex.cache = out.join("latex-cache");
    f.labels.push(Label::new(
        format!(
            "SYISR 480 $\\mu$s full-profile fits; azimuth {:.2}$^\\circ$, elevation {:.2}$^\\circ$; 10--17 May 2024",
            az as f64 / 100.,
            el as f64 / 100.
        ),
        103.,
        5.,
    ));

    let xlim = [x[0], *x.last().unwrap()];
    let xticks: Vec<f64> = ((xlim[0] / 24.).ceil() as i64..=(xlim[1] / 24.).floor() as i64)
        .map(|d| d as f64 * 24.)
        .collect();
    let xlabels: Vec<String> = xticks
        .iter()
        .map(|v| DateTime::<Utc>::from_timestamp(day0 + (*v * 3600.) as i64, 0).unwrap().format("%d/%m").to_string())
        .collect();
    let ssc = hour(SSC_UTC_S);
    let zlim = [ZMIN_PLOT, top];
    let yticks: Vec<f64> = [500., 800., 1200., 1600.].into_iter().filter(|v| *v <= top).collect();
    let mk_axes = |ylim: [f64; 2], ylabel: &str, show_x: bool| {
        let mut ax = Axes::new(xlim, ylim, if show_x { "UTC" } else { "" }, ylabel);
        ax.xticks = xticks.clone();
        ax.xticklabels = Some(xlabels.clone());
        ax.show_x_axis = show_x;
        ax
    };
    let ssc_line = |ylim: [f64; 2]| {
        let mut l = Line::new(vec![[ssc, ylim[0]], [ssc, ylim[1]]], "black");
        l.dash = Some("3 2".into());
        l.width_pt = 0.8;
        l.protect_from_legend = false;
        l
    };

    // (a) H+ fraction with transition height.
    let s_fh = f.scale(Scale::new([0., 1.], Normalization::Linear, ColorMap::storm())?);
    let mut ax = mk_axes(zlim, "Altitude (km)", false);
    ax.yticks = yticks.clone();
    let mut p = Panel::new(Rect::new(20., 16., 150., 42.), ax);
    p.push(Layer::Image(image_layer(&fh, &weak, nt, nz, zlim, &f.scales[s_fh])));
    let mut tl = Line::new(xc.iter().zip(&transition).map(|(a, b)| [*a, *b]).collect(), "white");
    tl.width_pt = 1.3;
    p.push(Layer::Line(tl));
    p.push(Layer::Line(ssc_line(zlim)));
    f.panels.push(p);
    f.colorbars.push(Colorbar::new(Rect::new(175., 16., 3., 42.), s_fh, r"H$^+$ fraction", vec![0., 0.5, 1.]));
    f.labels.push(Label::new("(a)", 14., 14.));

    // (b) Ion temperature.
    let s_ti = f.scale(Scale::new([150., 3000.], Normalization::Linear, ColorMap::storm())?);
    let mut ax = mk_axes(zlim, "Altitude (km)", false);
    ax.yticks = yticks.clone();
    let mut p = Panel::new(Rect::new(20., 66., 150., 42.), ax);
    p.push(Layer::Image(image_layer(&ti, &ti_weak, nt, nz, zlim, &f.scales[s_ti])));
    p.push(Layer::Line(ssc_line(zlim)));
    f.panels.push(p);
    f.colorbars.push(Colorbar::new(Rect::new(175., 66., 3., 42.), s_ti, r"$T_i$ (K)", vec![150., 1000., 2000., 3000.]));
    f.labels.push(Label::new("(b)", 14., 64.));

    // (c) f_H at fixed altitudes.
    let levels = [800., 1000., 1200., 1400.];
    let mut ax = mk_axes([0., 1.3], r"H$^+$ fraction", true);
    ax.yticks = vec![0., 0.5, 1.];
    let mut p = Panel::new(Rect::new(20., 116., 150., 42.), ax);
    for zl in levels {
        let zi = ((zl - Z0) / DZ).round() as usize;
        let pts: Vec<[f64; 2]> = (0..nt)
            .map(|t| {
                let i = zi * nt + t;
                [xc[t], if weak[i] { f64::NAN } else { fh[i] }]
            })
            .collect();
        p.plot(pts, format!("{zl:.0} km"));
    }
    p.push(Layer::Line(ssc_line([0., 1.3])));
    if let Some(l) = &mut p.legend {
        l.columns = 4;
        l.position = LegendPosition::UpperRight;
    }
    p.label_at("SSC", [ssc + 5., 1.15]);
    f.panels.push(p);
    f.labels.push(Label::new("(c)", 14., 114.));

    let strict = windows.iter().filter(|w| w.status == "converged").count();
    for (k, text) in [
        format!("{strict} converged 30-min windows; white: $f_{{\\mathrm{{H}}}}=0.5$ height; dashed: SSC"),
        "$f_{\\mathrm{H}}=0$ prescribed below 500 km; shared H$^+$ profile, He$^+=0$".to_string(),
        "Faded: H$^+$ $<2$ beams at $\\geq5\\sigma$, $T_i$ unsupported; not error bars".to_string(),
    ]
    .into_iter()
    .enumerate()
    {
        f.labels.push(Label::new(text, 103., 172. + 7. * k as f64));
    }

    let name = format!("storm-hplus-az{az}-el{el}");
    f.save(out.join(format!("{name}.png")))?;
    f.save(out.join(format!("{name}.pdf")))?;

    let h = hdf5::File::create(out.join(format!("{name}.h5")))?;
    h.new_attr::<hdf5::types::VarLenUnicode>()
        .create("generator")?
        .write_scalar(&"syisr plots/src/bin/storm_hplus.rs".parse::<hdf5::types::VarLenUnicode>().unwrap())?;
    h.new_dataset_builder().with_data(&(0..nt).map(|t| first + 1800 * t as i64).collect::<Vec<_>>()).create("window_start_utc_s")?;
    h.new_dataset_builder().with_data(&(0..nz).map(|i| Z0 + DZ * i as f64).collect::<Vec<_>>()).create("altitude_km")?;
    let field = |name: &str, v: &[f64]| -> Result<()> {
        h.new_dataset::<f64>().shape((nz, nt)).create(name)?.write_raw(v)?;
        Ok(())
    };
    field("h_fraction", &fh)?;
    field("ti_k", &ti)?;
    h.new_dataset::<u8>().shape((nz, nt)).create("ti_weak_support")?
        .write_raw(&ti_weak.iter().map(|w| *w as u8).collect::<Vec<_>>())?;
    h.new_dataset::<u8>().shape((nz, nt)).create("weak_support")?
        .write_raw(&weak.iter().map(|w| *w as u8).collect::<Vec<_>>())?;
    h.new_dataset_builder().with_data(&transition).create("transition_altitude_km")?;
    Ok(())
}
