//! Before/after quiet background tests of constant per-beam multipliers.
use anyhow::Result;
use rustplotlib::*;
use std::path::Path;
fn v(h: &hdf5::Group, k: &str) -> Result<Vec<f64>> {
    Ok(h.dataset(k)?.read_raw::<f64>()?)
}
fn med(mut x: Vec<f64>) -> f64 {
    x.retain(|x| x.is_finite());
    if x.is_empty() {
        return f64::NAN;
    }
    x.sort_by(f64::total_cmp);
    x[x.len() / 2]
}
fn color(i: usize) -> String {
    let c = ColorMap::storm().sample(0.15 + 0.8 * i as f64 / 10.);
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}
fn line(p: &mut Panel, x: Vec<[f64; 2]>, c: &str, width: f64, dash: bool) {
    let mut l = Line::new(x, c);
    l.width_pt = width;
    if dash {
        l.dash = Some("3 2".into());
    }
    p.push(Layer::Line(l));
}
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    let h = hdf5::File::open(&a[1])?;
    let out = Path::new(&a[2]);
    std::fs::create_dir_all(out)?;
    let z = v(&h, "height_grid_km")?;
    let nz = z.len();
    let summary = v(&h, "summary")?;
    let nc = 17;
    let mut names: Vec<_> = h
        .member_names()?
        .into_iter()
        .filter(|k| k.starts_with("beam_") && h.group(k).is_ok())
        .collect();
    names.sort();
    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.width_mm = 190.;
    f.height_mm = 156.;
    f.raster_dpi = 600.;
    f.font_pt = 8.;
    f.latex.cache = out.join("latex-cache");
    for (mode, rect) in [
        (0, Rect::new(20., 8., 65., 56.)),
        (1, Rect::new(113., 8., 65., 56.)),
    ] {
        let mut ax = Axes::new(
            [0., 3.2],
            [280., 620.],
            "$N_{e,app}$ ($10^{12}$ m$^{-3}$)",
            "Altitude (km)",
        );
        ax.xticks = vec![0., 1., 2., 3.];
        ax.yticks = vec![300., 400., 500., 600.];
        let mut p = Panel::new(rect, ax);
        for (i, name) in names.iter().enumerate() {
            let g = h.group(name)?;
            if g.attr("supported")?.read_scalar::<i64>()? == 0 {
                continue;
            }
            let y = v(&g, "matched_beam_Ne_m3")?;
            let mask = g.dataset("fit_mask")?.read_raw::<bool>()?;
            let nt = y.len() / nz;
            let factor = if mode == 0 {
                1.
            } else {
                g.attr("relative_multiplier")?.read_scalar::<f64>()?
            };
            let pts = (0..nz)
                .map(|k| {
                    [
                        factor
                            * med((0..nt)
                                .filter(|j| mask[j * nz + k])
                                .map(|j| y[j * nz + k])
                                .collect())
                            / 1e12,
                        z[k],
                    ]
                })
                .collect();
            let curve_color = color(i);
            line(
                &mut p,
                pts,
                if i == 10 {
                    "#111111"
                } else {
                    curve_color.as_str()
                },
                if i == 10 { 2.0 } else { 0.9 },
                false,
            );
        }
        p.label_at(if mode == 0 { "(a)" } else { "(b)" }, [0.15, 600.]);
        f.panels.push(p);
    }
    let mut ax = Axes::new([0.5, 11.5], [0.85, 2.3], "Beam", "Relative multiplier");
    ax.xticks = (1..=11).map(|i| i as f64).collect();
    ax.yticks = vec![1., 1.5, 2.];
    let mut p = Panel::new(Rect::new(20., 87., 65., 50.), ax);
    line(&mut p, vec![[0.5, 1.], [11.5, 1.]], "#888888", 0.6, true);
    for row in summary.chunks_exact(nc) {
        let i = row[0];
        let g = row[1];
        if row[2] == 0. {
            p.label_at("$\\dagger$", [i, 1.07]);
            continue;
        }
        line(
            &mut p,
            vec![[i, row[7]], [i, row[8]]],
            "#111111",
            1.2,
            false,
        );
        line(
            &mut p,
            vec![[i - 0.13, g], [i + 0.13, g]],
            "#111111",
            1.8,
            false,
        );
    }
    p.label_at("(c)", [1., 2.2]);
    f.panels.push(p);
    let mut ax = Axes::new(
        [0.5, 11.5],
        [-65., 25.],
        "Beam",
        "Holdout median difference (\\%)",
    );
    ax.xticks = (1..=11).map(|i| i as f64).collect();
    ax.yticks = vec![-60., -40., -20., 0., 20.];
    let mut p = Panel::new(Rect::new(113., 87., 65., 50.), ax);
    line(&mut p, vec![[0.5, 0.], [11.5, 0.]], "#888888", 0.6, true);
    for (col, c) in [(13, "#888888"), (15, "#a72860")] {
        let pts = summary
            .chunks_exact(nc)
            .map(|q| {
                [
                    q[0],
                    if q[2] > 0. {
                        100. * q[col].exp_m1()
                    } else {
                        f64::NAN
                    },
                ]
            })
            .collect();
        line(&mut p, pts, c, 1.3, false);
    }
    p.label_at("(d)", [1., 20.]);
    f.panels.push(p);
    f.save(out.join("quiet_background_diagnostics.pdf"))?;
    f.save(out.join("quiet_background_diagnostics.png"))?;
    Ok(())
}
