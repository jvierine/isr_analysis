//! Geographic all-beam apparent-density atlas. Signed HDF5 values are never clipped.
use anyhow::{Result, ensure};
use rustplotlib::*;
use std::{fs, path::Path};
fn v(h: &hdf5::Group, k: &str) -> Result<Vec<f64>> {
    Ok(h.dataset(k)?.read_raw::<f64>()?)
}
fn edges(x: &[f64]) -> Vec<f64> {
    (0..=x.len())
        .map(|j| {
            if j == 0 {
                x[0] - (x[1] - x[0]) / 2.
            } else if j == x.len() {
                x[j - 1] + (x[j - 1] - x[j - 2]) / 2.
            } else {
                (x[j - 1] + x[j]) / 2.
            }
        })
        .collect()
}
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    let h = hdf5::File::open(&a[1])?;
    let out = Path::new(&a[2]);
    let background = h
        .group("beam_043.0_60.0")?
        .link_exists("background_equalized_Ne_m3");
    let before = a.iter().any(|x| x == "before");
    fs::create_dir_all(out)?;
    let mut names: Vec<_> = h
        .member_names()?
        .into_iter()
        .filter(|k| k.starts_with("beam_") && h.group(k).is_ok())
        .collect();
    names.sort();
    ensure!(names.len() == 11, "expected all11beams");
    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.width_mm = 268.;
    f.height_mm = 354.;
    f.raster_dpi = 600.;
    f.font_pt = 12.;
    f.latex.cache = out.join("latex-cache");
    let scale = f.scale(Scale::new(
        [10., 14.],
        Normalization::Linear,
        ColorMap::storm(),
    )?);
    let mut audit = String::new();
    for (i, name) in names.iter().enumerate() {
        let g = h.group(name)?;
        let t = v(&g, "time_unix_s")?;
        let z = v(&g, "altitude_km")?;
        let ne = v(
            &g,
            if background {
                if before {
                    "before_Ne_m3"
                } else {
                    "background_equalized_Ne_m3"
                }
            } else {
                "common_calibration_Ne_m3"
            },
        )?;
        let nt = t.len();
        let nz = z.len();
        let x: Vec<_> = t.iter().map(|t| (t - 1772323200.) / 3600.).collect();
        let xe = edges(&x);
        let ze = edges(&z);
        let values = (0..nz)
            .flat_map(|k| (0..nt).map(move |j| (j, k)))
            .map(|(j, k)| {
                let q = ne[j * nz + k];
                if !q.is_finite() {
                    f64::NAN
                } else if q > 0. {
                    q.log10()
                } else {
                    10.
                }
            })
            .collect();
        let (row, col) = match i + 1 {
            8 => (0, 0),
            9 => (0, 1),
            1 => (0, 2),
            10 => (1, 1),
            7 => (2, 0),
            11 => (2, 1),
            2 => (2, 2),
            5 => (3, 1),
            6 => (4, 0),
            4 => (4, 1),
            3 => (4, 2),
            _ => unreachable!(),
        };
        let rect = Rect::new(21. + col as f64 * 73., 12. + row as f64 * 65., 73., 65.);
        let visible_t = x.iter().filter(|t| **t >= 11.75 && **t < 13.75).count();
        let visible_z = z.iter().filter(|z| **z >= 150. && **z <= 900.).count();
        let pw = (rect.width * f.raster_dpi / 25.4).floor() as usize;
        let ph = (rect.height * f.raster_dpi / 25.4).floor() as usize;
        ensure!(
            pw >= visible_t && ph >= visible_z,
            "render would lose cells"
        );
        audit += &format!(
            "beam{} native_visible={}x{} output_panel={}x{}\n",
            i + 1,
            visible_t,
            visible_z,
            pw,
            ph
        );
        let mut ax = Axes::new([11.75, 13.75], [150., 900.], "", "");
        ax.xticks = vec![12., 12.5, 13., 13.5];
        ax.xticklabels = Some(vec![
            "12:00".into(),
            "12:30".into(),
            "13:00".into(),
            "13:30".into(),
        ]);
        ax.yticks = vec![200., 400., 600., 800.];
        ax.show_x_axis = row == 4;
        ax.show_y_axis = col == 0;
        let mut p = Panel::new(rect, ax);
        p.pcolormesh(xe, ze, values, scale)?;
        let az = g.attr("azimuth_deg")?.read_scalar::<f64>()?;
        let el = g.attr("elevation_deg")?.read_scalar::<f64>()?;
        p.label_at(
            format!(
                "{}{}: ${:.0}^\\circ$, ${:.0}^\\circ$",
                i + 1,
                if background && g.attr("supported")?.read_scalar::<i64>()? == 0 {
                    "$^\\dagger$"
                } else {
                    ""
                },
                az,
                el
            ),
            [12.75, 855.],
        )
        .color = "#ffffff".into();
        f.panels.push(p);
    }
    f.colorbars.push(Colorbar::new(
        Rect::new(246., 12., 2.5, 325.),
        scale,
        "$\\log_{10} N_{e,app}$ (m$^{-3}$)",
        vec![10., 11., 12., 13., 14.],
    ));
    f.labels.push(Label::new("$\\geq10^{14}$", 247., 7.));
    f.labels
        .push(Label::new("UTC (Beijing = UTC + 8 h)", 130., 350.));
    let mut label = Label::new("Nominal altitude (km)", 4., 175.);
    label.rotation = -90.;
    f.labels.push(label);
    let stem = if background {
        if before {
            "all_beams_background_before"
        } else {
            "all_beams_background_after"
        }
    } else {
        "all_beams_apparent_density"
    };
    f.save(out.join(format!("{stem}.pdf")))?;
    f.save(out.join(format!("{stem}.png")))?;
    fs::write(out.join("all_beams_pixel_support.txt"), audit)?;
    Ok(())
}
