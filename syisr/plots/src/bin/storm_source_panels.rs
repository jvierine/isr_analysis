//! The storm_hplus three-panel layout for any source in the storm model cube.
//!
//! Usage: storm_source_panels CUBE_HDF SOURCE OUTPUT_DIR   (SOURCE: syisr|sami2|iri)
//! CUBE_HDF is written by operations/storm_model_cube.py (time-major arrays on
//! a common 30-minute, 500-1800 km grid). Panels: (a) H+ fraction with the
//! lowest f_H = 0.5 height, (b) ion temperature, (c) f_H at fixed altitudes.
//! Axes, colour scales and line levels match storm_hplus so figures compare
//! directly. Only SYISR carries support masks; model fields are drawn opaque.
use anyhow::{Result, bail, ensure};
use chrono::{DateTime, Utc};
use rustplotlib::*;
use std::path::Path;

// Storm sudden commencement, 2024-05-10 17:05 UTC.
const SSC_UTC_S: f64 = 1715360700.;

fn image_layer(v: &[f64], weak: &[bool], nt: usize, nz: usize, scale: &Scale) -> image::RgbaImage {
    let (width, height) = (1400u32, 400u32);
    let mut im = image::RgbaImage::new(width, height);
    for y in 0..height {
        let zi = (((height - 1 - y) as f64 + 0.5) / height as f64 * nz as f64).floor().min((nz - 1) as f64) as usize;
        for x in 0..width {
            let t = ((x as f64 + 0.5) / width as f64 * nt as f64).floor().min((nt - 1) as f64) as usize;
            let k = t * nz + zi;
            if let Some(mut rgba) = scale.map(v[k]) {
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
    ensure!(a.len() == 4, "CUBE_HDF syisr|sami2|iri OUTPUT_DIR");
    let source = a[2].as_str();
    let (title, note) = match source {
        "syisr" => ("SYISR 480 $\\mu$s full-profile fits, zenith", "Faded: H$^+$ $<2$ beams at $\\geq5\\sigma$, $T_i$ unsupported; not error bars"),
        "sami2" => (
            "SAMI2 at Sanya",
            "Fejer--Scherliess drifts, HWM14, F10.7/Ap; $T_i$: ion-density-weighted mean",
        ),
        "iri" => ("IRI2020 at Sanya", "TBT-2015 topside composition; fractions of total ions, including He$^+$ and N$^+$"),
        _ => bail!("unknown source {source}"),
    };
    let out = Path::new(&a[3]);
    std::fs::create_dir_all(out)?;
    let h = hdf5::File::open(&a[1])?;
    let tm = h.dataset("utc_midpoint_unix_s")?.read_raw::<f64>()?;
    let z = h.dataset("altitude_km")?.read_raw::<f64>()?;
    let (nt, nz) = (tm.len(), z.len());
    let fh = h.dataset(&format!("{source}/h_fraction"))?.read_raw::<f64>()?;
    let ti = h.dataset(&format!("{source}/ti_k"))?.read_raw::<f64>()?;
    let mask = |name: &str| -> Result<Vec<bool>> {
        Ok(if source == "syisr" {
            h.dataset(&format!("syisr/{name}"))?.read_raw::<u8>()?.iter().map(|w| *w != 0).collect()
        } else {
            vec![false; nt * nz]
        })
    };
    let weak = mask("weak_support")?;
    let ti_weak = mask("ti_weak_support")?;

    // Lowest f_H = 0.5 height, only where both bracketing cells are supported.
    let transition: Vec<f64> = (0..nt)
        .map(|t| {
            for j in 1..nz {
                let (p, q) = (fh[t * nz + j - 1], fh[t * nz + j]);
                if p < 0.5 && q >= 0.5 {
                    if weak[t * nz + j - 1] || weak[t * nz + j] {
                        return f64::NAN;
                    }
                    return z[j - 1] + (0.5 - p) / (q - p) * (z[j] - z[j - 1]);
                }
            }
            f64::NAN
        })
        .collect();

    let day0 = (tm[0] - 900.).div_euclid(86400.) * 86400.;
    let hour = |t: f64| (t - day0) / 3600.;
    let xc: Vec<f64> = tm.iter().map(|t| hour(*t)).collect();
    let xlim = [xc[0] - 0.25, xc[nt - 1] + 0.25];
    let xticks: Vec<f64> = ((xlim[0] / 24.).ceil() as i64..=(xlim[1] / 24.).floor() as i64).map(|d| d as f64 * 24.).collect();
    let xlabels: Vec<String> = xticks
        .iter()
        .map(|v| DateTime::<Utc>::from_timestamp((day0 + v * 3600.) as i64, 0).unwrap().format("%d/%m").to_string())
        .collect();
    let zlim = [z[0], z[nz - 1]];
    let ssc = hour(SSC_UTC_S);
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

    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.width_mm = 205.;
    f.height_mm = 192.;
    f.font_pt = 10.;
    f.raster_dpi = 220.;
    f.latex.cache = out.join("latex-cache");
    f.labels.push(Label::new(format!("{title}; 10--17 May 2024"), 103., 5.));
    let yticks = vec![500., 800., 1200., 1600.];

    // (a) H+ fraction with transition height.
    let s_fh = f.scale(Scale::new([0., 1.], Normalization::Linear, ColorMap::storm())?);
    let mut ax = mk_axes(zlim, "Altitude (km)", false);
    ax.yticks = yticks.clone();
    let mut p = Panel::new(Rect::new(20., 16., 150., 42.), ax);
    p.push(Layer::Image(image_layer(&fh, &weak, nt, nz, &f.scales[s_fh])));
    let mut tl = Line::new(xc.iter().zip(&transition).map(|(x, y)| [*x, *y]).collect(), "white");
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
    p.push(Layer::Image(image_layer(&ti, &ti_weak, nt, nz, &f.scales[s_ti])));
    p.push(Layer::Line(ssc_line(zlim)));
    f.panels.push(p);
    f.colorbars.push(Colorbar::new(Rect::new(175., 66., 3., 42.), s_ti, r"$T_i$ (K)", vec![150., 1000., 2000., 3000.]));
    f.labels.push(Label::new("(b)", 14., 64.));

    // (c) f_H at fixed altitudes.
    let mut ax = mk_axes([0., 1.3], r"H$^+$ fraction", true);
    ax.yticks = vec![0., 0.5, 1.];
    let mut p = Panel::new(Rect::new(20., 116., 150., 42.), ax);
    for zl in [800., 1000., 1200., 1400.] {
        let zi = z.iter().position(|v| (*v - zl).abs() < 1e-6).unwrap();
        let pts: Vec<[f64; 2]> = (0..nt)
            .map(|t| {
                let k = t * nz + zi;
                [xc[t], if weak[k] { f64::NAN } else { fh[k] }]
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

    for (k, text) in ["White: lowest $f_{\\mathrm{H}}=0.5$ height; dashed: SSC 17:05 UTC 10 May", note].iter().enumerate() {
        f.labels.push(Label::new(*text, 103., 172. + 7. * k as f64));
    }
    f.save(out.join(format!("storm-panels-{source}.png")))?;
    f.save(out.join(format!("storm-panels-{source}.pdf")))?;
    Ok(())
}
