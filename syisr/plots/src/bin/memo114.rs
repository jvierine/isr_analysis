//! memo114 PHASE_TABLE DECODED_DWELL JOINT_FITS_DIR EXAMPLE_JOB OUT_DIR
//!
//! Figures for HPLA Memo 114 (alternating-code full-profile inversion):
//! response.{png,svg}  decoded range-lag response of the 64-code set at zero
//!                     Doppler: ideal receiver and the filter inferred from the
//!                     quiet-sample noise ACF of DECODED_DWELL;
//! geometry.{png,svg}  zenith gate altitude widths and plasma spline spacing
//!                     (171 us delay, 1400 km ceiling, coarse topside);
//! fit.{png,svg}       measured and predicted signed lag products of EXAMPLE_JOB;
//! residuals.{png,svg} mean standardized residual versus lag over all profiles
//!                     in JOINT_FITS_DIR (200-500 km gates), and fitted h50.
//! memo114.h5 holds every plotted array. Provenance stays in this source and in
//! the HDF5 attributes; nothing is printed on the figures.
use anyhow::{ensure, Result};
use num_complex::Complex64 as C;
use rustplotlib::*;
use serde_json::Value;
use std::path::Path;

const NL: usize = 62;

fn load(p: &Path) -> Result<Value> {
    let f = hdf5::File::open(p)?;
    Ok(serde_json::from_slice(&f.dataset("json_utf8")?.read_raw::<u8>()?)?)
}
fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or(f64::NAN)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 6, "memo114 PHASE_TABLE DECODED_DWELL JOINT_FITS_DIR EXAMPLE_JOB OUT_DIR");
    let out = Path::new(&a[5]);
    std::fs::create_dir_all(out)?;
    let h5 = hdf5::File::create(out.join("memo114.h5"))?;
    let put = |name: &str, v: &[f64], shape: &[usize]| -> Result<()> {
        h5.new_dataset::<f64>().shape(shape.to_vec()).create(name)?.write_raw(v)?;
        Ok(())
    };
    let note = |text: &str| -> Result<()> {
        h5.new_attr::<hdf5::types::VarLenUnicode>()
            .shape(())
            .create("description")?
            .write_scalar(&text.parse::<hdf5::types::VarLenUnicode>()?)?;
        Ok(())
    };
    note("HPLA Memo 114 figure data, written by isr_analysis/syisr/plots/src/bin/memo114.rs. response: zero-Doppler decoded range-lag response of the 64x32 strong alternating-code table, [ideal single-tap receiver | filter inferred from the dwell noise ACF, lag 1..62, source offset -40..40 native cells]. geometry: zenith gates with 171 us receiver delay and 1400 km ceiling, coarse-topside cubic spline breakpoints. fit/residuals: syisr_joint nominal fits.")?;

    // ---------------------------------------------------------------- response
    // Ideal single-tap receiver and the 21-tap filter that the inversion infers
    // from the quiet-sample noise ACF of DECODED_DWELL (ac_range::fir).
    let codes = syisr_ac::decode::phase(Path::new(&a[1]))?;
    let dwell = load(Path::new(&a[2]))?;
    let noise: Vec<[f64; 2]> = dwell["noise"].as_array().unwrap().iter().map(|v| [f(&v[0]), f(&v[1])]).collect();
    let taps = syisr_ac::ac_range::fir(&noise);
    let ideal = syisr_ac::ac_range::stencil(&codes, &[C::new(1., 0.)], NL, &[0.]);
    let measured = syisr_ac::ac_range::stencil(&codes, &taps, NL, &[0.]);
    let nd = (syisr_ac::ac_range::LAST - syisr_ac::ac_range::FIRST + 1) as usize;
    let km = syisr_ac::grid::NATIVE_RANGE_KM;
    let first = syisr_ac::ac_range::FIRST;
    let mut resp = vec![0.; 2 * NL * nd];
    let mut outside = vec![0.; NL];
    for l in 0..NL {
        let (mut out_, mut tot) = (0., 0.);
        for d in 0..nd {
            resp[l * nd + d] = ideal[l][d][0].re;
            let m = measured[l][d][0];
            resp[NL * nd + l * nd + d] = m.re;
            let off = first + d as i32;
            tot += m.norm();
            if off != 0 && off != -1 {
                out_ += m.norm();
            }
        }
        outside[l] = out_ / tot;
    }
    put("response_zero_doppler_ideal_measured", &resp, &[2, NL, nd])?;
    put("measured_fir_taps_re_im", &taps.iter().flat_map(|c| [c.re, c.im]).collect::<Vec<_>>(), &[taps.len(), 2])?;
    put("measured_fraction_outside_own_cells", &outside, &[NL])?;
    println!(
        "noise rho(10us)={:.4} rho(20us)={:.4}; centre tap {:.4}, neighbours {:.4} {:.4}; |K| outside own cells: lag10 {:.4} lag20 {:.4} max {:.4}",
        noise[1][0] / noise[0][0], noise[2][0] / noise[0][0], taps[10].re, taps[9].re, taps[11].re,
        outside[0], outside[1], outside.iter().cloned().fold(0., f64::max)
    );
    {
        let mut fig = Figure::new(IntendedUse::ArticleWide);
        fig.height_mm = 58.;
        for (col, lag) in [1usize, 2, 32].iter().enumerate() {
            let l = lag - 1;
            let m = (0..nd).map(|d| resp[l * nd + d].abs()).fold(0., f64::max).max(1e-30);
            let cells: Vec<usize> = (0..nd).filter(|d| (first + *d as i32).abs() <= 5).collect();
            let pi: Vec<_> = cells.iter().map(|d| [(first + *d as i32) as f64 * km, resp[l * nd + d] / m]).collect();
            let pm: Vec<_> = cells.iter().map(|d| [(first + *d as i32) as f64 * km, resp[NL * nd + l * nd + d] / m]).collect();
            let mut ax = Axes::new([-16., 16.], [-0.15, 2.0], r"Source offset (km)", if col == 0 { r"$K/\max K_{\mathrm{ideal}}$" } else { "" });
            ax.xticks = vec![-15., -6., 0., 6., 15.];
            ax.yticks = vec![0., 0.5, 1.];
            ax.show_y_axis = true;
            let x0 = 16. + col as f64 * 55.;
            let mut p = Panel::new(Rect::new(x0, 4., 46., 40.), ax);
            let mut li = Line::series(pi.clone(), 0);
            li.width_pt = 0.9;
            let mut lm = Line::series(pm.clone(), 1);
            lm.width_pt = 0.9;
            lm.dash = Some("1.6 1.0".into());
            if col == 0 {
                let mut legend = Legend::new(vec![li.legend("Ideal receiver"), lm.legend("Inferred filter")]);
                legend.columns = 1;
                p.legend = Some(legend);
            }
            p.push(Layer::Line(li));
            p.push(Layer::Line(lm));
            p.markers(&mut fig, &pi, &MarkerStyle { shape: MarkerShape::Circle, size_pt: 2.4, color: [0.0, 0.447, 0.698] })?;
            fig.panels.push(p);
            fig.labels.push(Label::new(format!(r"${})$ {} $\mu$s", ["a", "b", "c"][col], lag * 10), x0 + 8., 3.));
        }
        for ext in ["png", "svg"] {
            fig.save(out.join(format!("response.{ext}")))?;
        }
    }

    // ---------------------------------------------------------------- geometry
    let grid = syisr_ac::grid::build_layout(90., 1400., 667e-6 - 171e-6, 1e-5, 635);
    let spline = syisr_ac::spline::Spline::coarse_topside_to(1400.);
    let mut br = spline.knots.clone();
    br.dedup();
    {
        let mut gz = vec![];
        let mut gw = vec![];
        let mut gn = vec![];
        for g in &grid {
            gz.push(g.altitude_km);
            gw.push(g.upper_altitude_km - g.lower_altitude_km);
            gn.push(g.native_cells.len() as f64);
        }
        put("gate_altitude_km", &gz, &[gz.len()])?;
        put("gate_width_km", &gw, &[gw.len()])?;
        put("gate_native_cells", &gn, &[gn.len()])?;
        put("spline_breakpoints_km", &br, &[br.len()])?;
        let mut fig = Figure::new(IntendedUse::ArticleColumn);
        fig.height_mm = 66.;
        let mut ax = Axes::new([0., 160.], [100., 1400.], r"Width or spacing (km)", r"Altitude (km)");
        ax.xticks = vec![0., 50., 100., 150.];
        ax.yticks = vec![200., 600., 1000., 1400.];
        let mut p = Panel::new(Rect::new(19., 3., 62., 50.), ax);
        let gates = Line::series(gz.iter().zip(&gw).map(|(z, w)| [*w, *z]).collect(), 0);
        let spacing = Line::series(br.windows(2).map(|b| [b[1] - b[0], 0.5 * (b[0] + b[1])]).collect(), 1);
        let mut legend = Legend::new(vec![gates.legend("Gate width"), spacing.legend("Knot spacing")]);
        legend.position = LegendPosition::LowerRight;
        p.legend = Some(legend);
        p.push(Layer::Line(gates));
        p.push(Layer::Line(spacing));
        let pts: Vec<_> = br.iter().map(|z| [1.5, *z]).collect();
        p.markers(&mut fig, &pts, &MarkerStyle { shape: MarkerShape::HorizontalCap, size_pt: 4., color: [0., 0., 0.] })?;
        fig.panels.push(p);
        for ext in ["png", "svg"] {
            fig.save(out.join(format!("geometry.{ext}")))?;
        }
    }

    // --------------------------------------------------------------------- fit
    let dir = Path::new(&a[3]);
    let ex = load(&dir.join(format!("{}.h5", a[4])))?;
    {
        let gates = ex["gates"].as_array().unwrap();
        let sig = ex["product_sigma"].as_array().unwrap();
        let mut fig = Figure::new(IntendedUse::ArticleWide);
        fig.height_mm = 150.;
        let mut stored = vec![];
        for (row, target) in [260., 400., 600., 900.].iter().enumerate() {
            let g = (0..gates.len())
                .min_by(|x, y| (f(&gates[*x]["altitude_km"]) - target).abs().total_cmp(&(f(&gates[*y]["altitude_km"]) - target).abs()))
                .unwrap();
            let obs = &gates[g]["observed"];
            let pre = &gates[g]["prediction"];
            let scale = f(&obs[0][0]).abs().max(1e-30);
            let z = f(&gates[g]["altitude_km"]);
            let w = f(&gates[g]["width_km"]);
            for part in 0..2 {
                let (mut data, mut errors, mut model) = (vec![], vec![], vec![]);
                let (mut lo, mut hi) = (0f64, 0f64);
                for l in 0..NL {
                    let x = (l + 1) as f64 * 10.;
                    let y = f(&obs[l][part]) / scale;
                    let e = f(&sig[g * NL + l][part]) / scale;
                    let m = f(&pre[l][part]) / scale;
                    stored.extend([z, x, part as f64, y, e, m]);
                    if e > 1e10 {
                        continue;
                    }
                    lo = lo.min(y - e).min(m);
                    hi = hi.max(y + e).max(m);
                    data.push([x, y]);
                    errors.push([y - e, y + e]);
                    model.push([x, m]);
                }
                let r = (hi - lo).max(0.1);
                let mut ax = Axes::new(
                    [0., 630.],
                    [lo - 0.08 * r, hi + 0.08 * r],
                    if row == 3 { r"Lag ($\mu$s)" } else { "" },
                    if part == 0 { r"Re" } else { r"Im" },
                );
                ax.xticks = vec![0., 200., 400., 600.];
                ax.show_x_axis = row == 3;
                let rect = Rect::new(18. + part as f64 * 88., 4. + row as f64 * 35., 70., 27.);
                let mut p = Panel::new(rect, ax);
                let line = Line::series(model, 0);
                if row == 0 && part == 0 {
                    p.legend = Some(Legend::new(vec![line.legend("Joint prediction")]));
                }
                p.push(Layer::Line(line));
                p.errorbars(&data, None, Some(&errors), "black", 0.4, 0.8, 0.4)?;
                p.markers(&mut fig, &data, &MarkerStyle { shape: MarkerShape::Circle, size_pt: 1.5, color: [0., 0., 0.] })?;
                fig.panels.push(p);
                if part == 1 {
                    fig.labels.push(Label::new(format!(r"{z:.0} km, {w:.0} km gate"), 97., rect.y - 2.));
                }
            }
            fig.labels.push(Label::new(format!(r"${})$", ["a", "b", "c", "d"][row]), 4., 4. + row as f64 * 35.));
        }
        put("fit_rows_alt_lag_part_obs_sigma_pred", &stored, &[stored.len() / 6, 6])?;
        for ext in ["png", "svg"] {
            fig.save(out.join(format!("fit.{ext}")))?;
        }
    }

    // --------------------------------------------------------------- residuals
    {
        let mut sum = vec![[0f64; 2]; NL];
        let mut sum2 = vec![[0f64; 2]; NL];
        let mut n = vec![[0usize; 2]; NL];
        let mut h50 = vec![];
        let mut paths: Vec<_> = std::fs::read_dir(dir)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "h5")).collect();
        paths.sort();
        let mut t0 = f64::NAN;
        for p in &paths {
            let v = load(p)?;
            let start = f(&v["job"]["start"]);
            if t0.is_nan() {
                t0 = start;
            }
            let tr = &v["h_transition"];
            h50.push([(start - t0) / 3600. + 0.25, f(&tr["crossing50_altitude_km"]), f(&tr["local_scale_width_km"])]);
            let sig = v["product_sigma"].as_array().unwrap();
            for (g, gate) in v["gates"].as_array().unwrap().iter().enumerate() {
                let z = f(&gate["altitude_km"]);
                if !(200. ..500.).contains(&z) {
                    continue;
                }
                for l in 0..NL {
                    for k in 0..2 {
                        let s = f(&sig[g * NL + l][k]);
                        if !(s < 1e10) {
                            continue;
                        }
                        let r = (f(&gate["observed"][l][k]) - f(&gate["prediction"][l][k])) / s;
                        sum[l][k] += r;
                        sum2[l][k] += r * r;
                        n[l][k] += 1;
                    }
                }
            }
        }
        let mut stored = vec![];
        let mut fig = Figure::new(IntendedUse::ArticleWide);
        fig.height_mm = 64.;
        let mut ax = Axes::new([0., 630.], [-0.9, 0.9], r"Lag ($\mu$s)", r"Mean residual ($\sigma$)");
        ax.xticks = vec![0., 200., 400., 600.];
        ax.yticks = vec![-0.8, -0.4, 0., 0.4, 0.8];
        let mut p = Panel::new(Rect::new(16., 4., 70., 46.), ax);
        let mut entries = vec![];
        for (k, name) in [(0, "Real"), (1, "Imaginary")] {
            let mut pts = vec![];
            let mut errs = vec![];
            for l in 0..NL {
                let m = sum[l][k] / n[l][k] as f64;
                let sd = (sum2[l][k] / n[l][k] as f64 - m * m).max(0.).sqrt();
                let se = sd / (n[l][k] as f64).sqrt();
                stored.extend([(l + 1) as f64 * 10., k as f64, m, se, n[l][k] as f64]);
                pts.push([(l + 1) as f64 * 10., m]);
                errs.push([m - se, m + se]);
            }
            let mut line = Line::series(pts.clone(), k);
            line.width_pt = 0.8;
            entries.push(line.legend(name));
            p.push(Layer::Line(line));
        }
        let mut zero = Line::new(vec![[0., 0.], [630., 0.]], "#888888");
        zero.width_pt = 0.5;
        p.push(Layer::Line(zero));
        p.legend = Some(Legend::new(entries));
        fig.panels.push(p);
        fig.labels.push(Label::new(r"$a)$", 4., 2.));
        put("residual_lag_part_mean_se_count", &stored, &[stored.len() / 5, 5])?;
        let tmax = (h50.last().unwrap()[0] + 0.5).ceil();
        let mut ax = Axes::new([0., tmax], [500., 2600.], r"Hours after 07:30 local time", r"$h_{50}$ (km)");
        ax.yticks = vec![500., 1000., 1500., 2000.];
        let mut p = Panel::new(Rect::new(110., 4., 64., 46.), ax);
        let free: Vec<_> = h50.iter().filter(|v| v[2] < 299.).map(|v| [v[0], v[1]]).collect();
        let bound: Vec<_> = h50.iter().filter(|v| v[2] >= 299.).map(|v| [v[0], v[1]]).collect();
        let c0 = LineStyle::for_series(0).line(vec![]).color;
        let rgb = |hex: &str| {
            let h = hex.trim_start_matches('#');
            let c = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).unwrap_or(0) as f64 / 255.;
            [c(0), c(2), c(4)]
        };
        p.markers(&mut fig, &free, &MarkerStyle { shape: MarkerShape::Circle, size_pt: 2.6, color: rgb(&c0) })?;
        p.markers(&mut fig, &bound, &MarkerStyle { shape: MarkerShape::Square, size_pt: 2.6, color: [0.55, 0.55, 0.55] })?;
        let mut legend = Legend::new(vec![
            LegendEntry::marker(r"$w$ free", MarkerShape::Circle, c0.clone()),
            LegendEntry::marker(r"$w$ at 300 km bound", MarkerShape::Square, "#8c8c8c"),
        ]);
        legend.columns = 2;
        p.legend = Some(legend);
        fig.panels.push(p);
        fig.labels.push(Label::new(r"$b)$", 98., 2.));
        let flat: Vec<f64> = h50.iter().flatten().copied().collect();
        put("h50_hours_km_width_km", &flat, &[h50.len(), 3])?;
        for ext in ["png", "svg"] {
            fig.save(out.join(format!("residuals.{ext}")))?;
        }
        println!("{} profiles; free width {}, width at upper bound {}", h50.len(), free.len(), bound.len());
    }
    Ok(())
}
