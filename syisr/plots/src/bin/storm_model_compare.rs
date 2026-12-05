//! May 2024 storm H+ fraction: SYISR full-profile fits against SAMI2 and IRI2020.
//!
//! Usage: storm_model_compare CUBE_HDF OUTPUT_DIR
//! CUBE_HDF is written by operations/storm_model_cube.py (time-major arrays on
//! a common 30-minute, 500-1800 km grid). Rows (a)-(c) are absolute H+ fraction
//! maps with each source's f_H = 0.5 height; (d) overlays the three heights.
//! SYISR heights with fewer than two supporting beams are faded and the radar
//! transition is drawn only where both bracketing heights are supported.
use anyhow::{Result, ensure};
use chrono::{DateTime, Utc};
use rustplotlib::*;
use std::path::Path;

// Storm sudden commencement, 2024-05-10 17:05 UTC.
const SSC_UTC_S: f64 = 1715360700.;

fn image_layer(v: &[f64], weak: &[bool], nt: usize, nz: usize, scale: &Scale) -> image::RgbaImage {
    let (width, height) = (1400u32, 300u32);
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

/// Lowest altitude where f rises through 0.5; NaN where none or unsupported.
fn transition(f: &[f64], weak: &[bool], z: &[f64], nt: usize) -> Vec<f64> {
    let nz = z.len();
    (0..nt)
        .map(|t| {
            for j in 1..nz {
                let (a, b) = (f[t * nz + j - 1], f[t * nz + j]);
                if a < 0.5 && b >= 0.5 {
                    if weak[t * nz + j - 1] || weak[t * nz + j] {
                        return f64::NAN;
                    }
                    return z[j - 1] + (0.5 - a) / (b - a) * (z[j] - z[j - 1]);
                }
            }
            f64::NAN
        })
        .collect()
}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    ensure!(a.len() == 3, "CUBE_HDF OUTPUT_DIR");
    let out = Path::new(&a[2]);
    std::fs::create_dir_all(out)?;
    let h = hdf5::File::open(&a[1])?;
    let tm = h.dataset("utc_midpoint_unix_s")?.read_raw::<f64>()?;
    let z = h.dataset("altitude_km")?.read_raw::<f64>()?;
    let (nt, nz) = (tm.len(), z.len());
    let radar = h.dataset("syisr/h_fraction")?.read_raw::<f64>()?;
    let radar_weak: Vec<bool> = h.dataset("syisr/weak_support")?.read_raw::<u8>()?.iter().map(|w| *w != 0).collect();
    let sami2 = h.dataset("sami2/h_fraction")?.read_raw::<f64>()?;
    let iri = h.dataset("iri/h_fraction")?.read_raw::<f64>()?;
    let none = vec![false; nt * nz];

    let day0 = (tm[0] - 900.).div_euclid(86400.) * 86400.;
    let hour = |t: f64| (t - day0) / 3600.;
    let xc: Vec<f64> = tm.iter().map(|t| hour(*t)).collect();
    let xlim = [xc[0] - 0.25, xc[nt - 1] + 0.25];
    let xticks: Vec<f64> = ((xlim[0] / 24.).ceil() as i64..=(xlim[1] / 24.).floor() as i64).map(|d| d as f64 * 24.).collect();
    let xlabels: Vec<String> = xticks
        .iter()
        .map(|v| DateTime::<Utc>::from_timestamp((day0 + v * 3600.) as i64, 0).unwrap().format("%d/%m").to_string())
        .collect();
    let zlim = [z[0] - 2.5, z[nz - 1] + 2.5];
    let ssc = hour(SSC_UTC_S);

    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.width_mm = 205.;
    f.height_mm = 214.;
    f.font_pt = 10.;
    f.raster_dpi = 220.;
    f.latex.cache = out.join("latex-cache");
    f.labels.push(Label::new("H$^+$ fraction over Sanya, 10--17 May 2024: SYISR zenith, SAMI2 and IRI2020", 103., 5.));
    let scale = f.scale(Scale::new([0., 1.], Normalization::Linear, ColorMap::storm())?);
    let axes = |ylim: [f64; 2], ylabel: &str, bottom: bool| {
        let mut ax = Axes::new(xlim, ylim, if bottom { "UTC" } else { "" }, ylabel);
        ax.xticks = xticks.clone();
        ax.xticklabels = Some(xlabels.clone());
        ax.show_x_axis = bottom;
        ax.yticks = vec![500., 800., 1200., 1600.];
        ax
    };
    let dashed = |ylim: [f64; 2]| {
        let mut l = Line::new(vec![[ssc, ylim[0]], [ssc, ylim[1]]], "black");
        l.dash = Some("3 2".into());
        l.width_pt = 0.8;
        l.protect_from_legend = false;
        l
    };

    let rows: [(&str, &[f64], &[bool]); 3] = [
        ("(a) SYISR full-profile fits", &radar, &radar_weak),
        ("(b) SAMI2: HWM14, Fejer--Scherliess drifts, observed F10.7/Ap", &sami2, &none),
        ("(c) IRI2020: TBT-2015 topside composition", &iri, &none),
    ];
    let mut heights = vec![];
    for (r, (title, v, weak)) in rows.iter().enumerate() {
        let top = 14. + 44. * r as f64;
        let mut p = Panel::new(Rect::new(20., top, 150., 34.), axes(zlim, "Altitude (km)", false));
        p.push(Layer::Image(image_layer(v, weak, nt, nz, &f.scales[scale])));
        let th = transition(v, weak, &z, nt);
        let mut l = Line::new(xc.iter().zip(&th).map(|(x, y)| [*x, *y]).collect(), "white");
        l.width_pt = 1.3;
        p.push(Layer::Line(l));
        p.push(Layer::Line(dashed(zlim)));
        f.panels.push(p);
        f.labels.push(Label::new(*title, 95., top - 4.5));
        heights.push(th);
    }
    f.colorbars.push(Colorbar::new(Rect::new(175., 14., 3., 122.), scale, r"H$^+$ fraction", vec![0., 0.25, 0.5, 0.75, 1.]));

    let ylim = [500., 1800.];
    let mut p = Panel::new(Rect::new(20., 146., 150., 40.), axes(ylim, r"$f_{\mathrm{H}}=0.5$ height (km)", true));
    for (name, th) in ["SYISR", "SAMI2", "IRI2020"].iter().zip(&heights) {
        p.plot(xc.iter().zip(th).map(|(x, y)| [*x, *y]).collect(), *name);
    }
    p.push(Layer::Line(dashed(ylim)));
    if let Some(l) = &mut p.legend {
        l.columns = 3;
        l.position = LegendPosition::LowerRight;
    }
    p.label_at("SSC", [ssc + 5., 620.]);
    f.panels.push(p);
    f.labels.push(Label::new("(d) Transition height", 95., 141.5));

    for (k, text) in [
        "White: lowest $f_{\\mathrm{H}}=0.5$ height; dashed: SSC 17:05 UTC 10 May",
        "SYISR: He$^+=0$; faded where $<2$ beams detect at $\\geq5\\sigma$ (not error bars)",
    ]
    .iter()
    .enumerate()
    {
        f.labels.push(Label::new(*text, 103., 200. + 7. * k as f64));
    }
    f.save(out.join("storm-hplus-models.png"))?;
    f.save(out.join("storm-hplus-models.pdf"))?;
    Ok(())
}
