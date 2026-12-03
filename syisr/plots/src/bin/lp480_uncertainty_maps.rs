//! Render archived LP480 working standard errors on the corrected altitude grid.
use anyhow::{Result, ensure};
use rustplotlib::*;
use std::{collections::BTreeMap, path::Path};

const START: i64 = 1714867200;
const NT: usize = 13 * 48;
const NZ: usize = 341;
const FIELDS: [(&str, &str, [f64; 2]); 5] = [
    ("ne_std_m3", r"$\sigma(\log_{10} N_e)$", [0.003, 1.]),
    ("ti_std_k", r"$\sigma(T_i)$ (K)", [0., 200.]),
    ("te_std_k", r"$\sigma(T_e)$ (K)", [0., 300.]),
    (
        "velocity_los_std_m_s",
        r"$\sigma(v_{\rm LOS})$ (m/s)",
        [0., 100.],
    ),
    ("h_fraction_std", r"$\sigma(f_{\rm H^+})$", [0., 0.1]),
];
type Maps = [Vec<f64>; 5];

fn axes(bottom: bool, left: bool) -> Axes {
    let mut a = Axes::new(
        [0., NT as f64 / 48.],
        [100., 1800.],
        if bottom {
            "China local time (UTC+8)"
        } else {
            ""
        },
        if left { "h (km)" } else { "" },
    );
    a.xticks = vec![
        2. / 3.,
        2. + 2. / 3.,
        4. + 2. / 3.,
        6. + 2. / 3.,
        8. + 2. / 3.,
        10. + 2. / 3.,
        12. + 2. / 3.,
    ];
    a.xticklabels = Some(
        [6, 8, 10, 12, 14, 16, 18]
            .map(|day| format!("{day:02} May"))
            .to_vec(),
    );
    a.yticks = vec![100., 500., 1000., 1500., 1800.];
    a.show_x_axis = bottom;
    a.show_y_axis = left;
    a
}

fn panel(rect: Rect, axis: Axes, values: &[f64], scale: usize) -> Result<Panel> {
    let mut p = Panel::new(rect, axis);
    p.pcolormesh(
        (0..=NT).map(|i| i as f64 / 48.).collect(),
        (0..=NZ).map(|i| 97.5 + 5. * i as f64).collect(),
        values.to_vec(),
        scale,
    )?;
    Ok(p)
}

fn save(f: &Figure, out: &Path, name: &str) -> Result<()> {
    f.save(out.join(format!("{name}.pdf")))?;
    f.save(out.join(format!("{name}.png")))?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    ensure!(
        args.len() == 3,
        "usage: lp480_uncertainty_maps H5_DIRECTORY OUTPUT"
    );
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out)?;
    let mut beams = BTreeMap::<(i32, i32), Maps>::new();
    let mut windows = 0;
    for entry in std::fs::read_dir(&args[1])? {
        let path = entry?.path();
        if path.extension().is_none_or(|e| e != "h5") {
            continue;
        }
        let f = hdf5::File::open(path)?;
        let g = f.group("parameter_uncertainty")?;
        let start = g.attr("start_utc_s")?.read_scalar::<i64>()?;
        let elapsed = start - START;
        ensure!(
            elapsed >= 0 && elapsed % 1800 == 0 && elapsed / 1800 < NT as i64,
            "window outside campaign grid"
        );
        windows += 1;
        if (3 * 86400 + 34200..3 * 86400 + 45000).contains(&elapsed) {
            continue;
        }
        let it = (elapsed / 1800) as usize;
        let nominal: serde_json::Value =
            serde_json::from_slice(&f.dataset("json_utf8")?.read_raw::<u8>()?)?;
        for id in g.member_names()? {
            let b = g.group(&id)?;
            let angle = |key| -> Result<i32> {
                Ok((100. * b.attr(key)?.read_scalar::<f64>()?).round() as i32)
            };
            let maps = beams
                .entry((angle("azimuth_deg")?, angle("elevation_deg")?))
                .or_insert_with(|| std::array::from_fn(|_| vec![f64::NAN; NZ * NT]));
            let z = b.dataset("altitude_km")?.read_raw::<f64>()?;
            ensure!(
                z.len() >= 2 && z.windows(2).all(|pair| pair[0] < pair[1]),
                "invalid altitude grid"
            );
            let density = nominal["beams"]
                .as_array()
                .unwrap()
                .iter()
                .find(|beam| beam["id"].as_str() == Some(&id))
                .unwrap()["ne_m3"]
                .as_array()
                .unwrap();
            ensure!(density.len() == z.len(), "density grid mismatch");
            for (j, (key, _, _)) in FIELDS.iter().enumerate() {
                let sigma = b.dataset(key)?.read_raw::<f64>()?;
                ensure!(
                    sigma.len() == z.len(),
                    "altitude and uncertainty length mismatch"
                );
                for iz in 0..NZ {
                    let height = 100. + 5. * iz as f64;
                    if height < z[0] || height > z[z.len() - 1] {
                        continue;
                    }
                    let hi = z.partition_point(|v| *v < height).clamp(1, z.len() - 1);
                    let k = if height - z[hi - 1] <= z[hi] - height {
                        hi - 1
                    } else {
                        hi
                    };
                    if sigma[k].is_finite() && sigma[k] > 0. {
                        maps[j][iz * NT + it] = sigma[k]
                            / if j == 0 {
                                density[k].as_f64().unwrap_or(f64::NAN) * std::f64::consts::LN_10
                            } else {
                                1.
                            };
                    }
                }
            }
        }
    }
    ensure!(
        windows == 574 && beams.len() == 9,
        "unexpected campaign coverage"
    );
    let order = [
        ((35799, 9000), "zenith"),
        ((8799, 7500), r"east $75^\circ$"),
        ((17799, 7500), r"south $75^\circ$"),
        ((26799, 7500), r"west $75^\circ$"),
        ((35799, 7500), r"north $75^\circ$"),
        ((8799, 6000), r"east $60^\circ$"),
        ((17799, 6000), r"south $60^\circ$"),
        ((26799, 6000), r"west $60^\circ$"),
        ((17799, 4500), r"south $45^\circ$"),
    ];
    let names = ["ne", "ti", "te", "vi", "h"];
    let ticks = [
        vec![0.01, 0.1, 1.],
        vec![0., 100., 200.],
        vec![0., 100., 200., 300.],
        vec![0., 50., 100.],
        vec![0., 0.05, 0.1],
    ];
    for (field, (_, label, limits)) in FIELDS.iter().enumerate() {
        let mut f = Figure::new(IntendedUse::ArticleWide);
        f.width_mm = 195.;
        f.height_mm = 254.;
        f.font_pt = 9.;
        f.raster_dpi = 200.;
        f.latex.cache = out.join("latex-cache");
        let normalization = if field == 0 {
            Normalization::Log
        } else {
            Normalization::Linear
        };
        let scale = f.scale(Scale::new(*limits, normalization, ColorMap::storm())?);
        for (i, (key, name)) in order.iter().enumerate() {
            let y = 5. + 26. * i as f64;
            f.panels.push(panel(
                Rect::new(21., y, 124., 21.),
                axes(i == 8, true),
                &beams[key][field],
                scale,
            )?);
            f.labels.push(Label::new(*name, 158., y + 10.5));
        }
        f.colorbars.push(Colorbar::new(
            Rect::new(173., 5., 2.7, 229.),
            scale,
            *label,
            ticks[field].clone(),
        ));
        let name = format!("allbeams_30min_sigma_{}", names[field]);
        save(&f, out, &name)?;
        f.save(out.join(format!("{name}.svg")))?;
    }
    Ok(())
}
