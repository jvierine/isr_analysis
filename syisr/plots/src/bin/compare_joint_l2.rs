//! compare_joint_l2 JOINT_MAP.h5 OUT_PREFIX MAX_DT_S L2_FILE...
//!
//! Vertical-beam comparison of syisr_joint profiles (a `storm_joint` HDF5
//! product) with SYISR L2 alternating-code fits. Each joint profile is paired
//! with the L2 vertical-beam record nearest its start time, within MAX_DT_S.
//! Comparison points are the L2 gates (median GEO altitude per gate): the
//! joint value is taken from the joint gate whose altitude cell contains the
//! L2 gate centre (no interpolation). L2 values are used only with
//! Fitstate == 0; L2 Ne also needs Ne > 1e8 m^-3 and relative error <= 0.5.
//! Differences: Ne as 10 log10(joint/L2) dB, Te, Ti and Vi as joint - L2.
//! The joint Ne is empirically calibrated to L2 density, so the Ne comparison
//! is not independent; temperatures and velocities are. Velocity sign
//! conventions are not reconciled here (joint: toward radar positive).
//! Side-by-side figure: L2 (left) and joint (right) on their own gates and
//! times with shared colour scales. Profile figure: median (solid), quartiles (dashed), zero (dotted); gates
//! with fewer than 20 pairs are omitted.
use anyhow::{ensure, Context, Result};
use chrono::{DateTime, NaiveDateTime};
use hdf5::types::FixedAscii;
use rustplotlib::*;

const LOCAL_S: f64 = 8. * 3600.;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}
fn quantile(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v[((v.len() - 1) as f64 * q).round() as usize]
}

struct L2Rec {
    t: f64,
    ne: Vec<f64>,
    te: Vec<f64>,
    ti: Vec<f64>,
    vi: Vec<f64>,
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 5, "compare_joint_l2 JOINT_MAP.h5 OUT_PREFIX MAX_DT_S L2_FILE...");
    let out = &a[2];
    let max_dt: f64 = a[3].parse()?;
    let j = hdf5::File::open(&a[1])?;
    let jt: Vec<f64> = j.dataset("profile_start_utc_unix_s")?.read_raw()?;
    let jedges: Vec<f64> = j.dataset("altitude_edges_km")?.read_raw()?;
    let read = |n: &str| -> Result<Vec<f64>> { Ok(j.dataset(n)?.read_raw()?) };
    let (jne, jte, jti, jvi) = (read("ne_m3")?, read("te_k")?, read("ti_k")?, read("velocity_m_s")?);
    // Fitted H+ fraction (fixed to zero at and below 500 km by the model).
    let jh = read("h_fraction")?;
    let jalt = read("altitude_km")?;
    let np = jt.len();
    let ngj = jedges.len() - 1;

    // L2 vertical beam.
    let mut l2: Vec<L2Rec> = vec![];
    let mut gz: Vec<Vec<f64>> = vec![];
    for path in &a[4..] {
        let f = hdf5::File::open(path)?;
        let sh = f.dataset("Fittedparameter")?.shape();
        ensure!(sh.len() == 4 && sh[3] == 4, "{path}: L2 dimensions");
        let (nb, nt, nr) = (sh[0], sh[1], sh[2]);
        let p = f.dataset("Fittedparameter")?.read_raw::<f64>()?;
        let e = f.dataset("Error")?.read_raw::<f64>()?;
        let st = f.dataset("Fitstate")?.read_raw::<f64>()?;
        let geo = f.dataset("GEO")?.read_raw::<f64>()?;
        let dirs = f.dataset("Beamdir")?.read_raw::<f64>()?;
        let times = f.dataset("Time")?.read_raw::<FixedAscii<20>>()?;
        let b = (0..nb).find(|&b| dirs[2 * b + 1] > 89.5).context("no vertical beam")?;
        if gz.is_empty() {
            gz.resize(nr, vec![]);
        }
        ensure!(gz.len() == nr, "{path}: gate count differs");
        for t in 0..nt {
            let Ok(time) = NaiveDateTime::parse_from_str(times[b * nt + t].as_str().trim(), "%d-%b-%Y %H:%M:%S") else {
                continue;
            };
            let mut r = L2Rec {
                t: time.and_utc().timestamp() as f64,
                ne: vec![f64::NAN; nr],
                te: vec![f64::NAN; nr],
                ti: vec![f64::NAN; nr],
                vi: vec![f64::NAN; nr],
            };
            for g in 0..nr {
                let i = (b * nt + t) * nr + g;
                if geo[3 * i + 2].is_finite() {
                    gz[g].push(geo[3 * i + 2]);
                }
                if st[i] != 0. {
                    continue;
                }
                let (ne, ti, te, vi) = (p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]);
                if ne.is_finite() && ne > 1e8 && e[4 * i].is_finite() && e[4 * i] / ne <= 0.5 {
                    r.ne[g] = ne;
                }
                if ti.is_finite() && (50. ..6000.).contains(&ti) {
                    r.ti[g] = ti;
                }
                if te.is_finite() && (50. ..10000.).contains(&te) {
                    r.te[g] = te;
                }
                if vi.is_finite() && vi.abs() < 2000. {
                    r.vi[g] = vi;
                }
            }
            l2.push(r);
        }
    }
    ensure!(!l2.is_empty(), "no L2 records");
    l2.sort_by(|x, y| x.t.total_cmp(&y.t));
    l2.dedup_by(|x, y| (x.t - y.t).abs() < 1.);
    let lz: Vec<f64> = gz.iter_mut().map(|v| median(v)).collect();
    let nr = lz.len();
    // L2 gate -> joint gate containing it.
    let map: Vec<Option<usize>> = lz
        .iter()
        .map(|z| (0..ngj).find(|&k| jedges[k] <= *z && *z < jedges[k + 1]))
        .collect();

    // Pairs.
    let mut pairs: Vec<(usize, usize, f64)> = vec![];
    for (i, &t) in jt.iter().enumerate() {
        let k = l2.partition_point(|r| r.t < t);
        let best = [k.saturating_sub(1), k.min(l2.len() - 1)]
            .into_iter()
            .min_by(|&x, &y| (l2[x].t - t).abs().total_cmp(&(l2[y].t - t).abs()))
            .unwrap();
        let dt = l2[best].t - t;
        if dt.abs() <= max_dt {
            pairs.push((i, best, dt));
        }
    }
    ensure!(!pairs.is_empty(), "no joint/L2 pairs within {max_dt} s");
    let n = pairs.len();
    // Difference arrays [l2 gate, pair].
    let mut d = vec![vec![f64::NAN; nr * n]; 4];
    for (c, &(i, r, _)) in pairs.iter().enumerate() {
        for g in 0..nr {
            let Some(k) = map[g] else { continue };
            let ji = k * np + i;
            let l = &l2[r];
            let idx = g * n + c;
            if jne[ji] > 0. && l.ne[g] > 0. {
                d[0][idx] = 10. * (jne[ji] / l.ne[g]).log10();
            }
            d[1][idx] = jte[ji] - l.te[g];
            d[2][idx] = jti[ji] - l.ti[g];
            d[3][idx] = jvi[ji] - l.vi[g];
        }
    }
    // Median and quartiles per gate, all pairs and storm-day split.
    let stats = |v: &[f64], sel: &dyn Fn(usize) -> bool| -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let (mut m, mut q1, mut q3, mut cnt) = (vec![], vec![], vec![], vec![]);
        for g in 0..nr {
            let mut x: Vec<f64> = (0..n).filter(|&c| sel(c)).map(|c| v[g * n + c]).filter(|x| x.is_finite()).collect();
            x.sort_by(|a, b| a.total_cmp(b));
            cnt.push(x.len() as f64);
            q1.push(quantile(&x, 0.25));
            q3.push(quantile(&x, 0.75));
            m.push(median(&mut x));
        }
        (m, q1, q3, cnt)
    };

    let h = hdf5::File::create(format!("{out}.h5"))?;
    let w = |name: &str, v: &[f64]| -> Result<()> {
        h.new_dataset_builder().with_data(v).create(name)?;
        Ok(())
    };
    let pt: Vec<f64> = pairs.iter().map(|p| jt[p.0]).collect();
    let pdt: Vec<f64> = pairs.iter().map(|p| p.2).collect();
    w("pair_joint_start_utc_unix_s", &pt)?;
    w("pair_l2_minus_joint_time_s", &pdt)?;
    w("l2_gate_altitude_km", &lz)?;
    let names = ["ne_db", "te_k", "ti_k", "vi_m_s"];
    for (k, nm) in names.iter().enumerate() {
        h.new_dataset::<f64>().shape((nr, n)).create(&*format!("joint_minus_l2_{nm}"))?.write_raw(&d[k])?;
        let (m, q1, q3, c) = stats(&d[k], &|_| true);
        w(&format!("median_{nm}"), &m)?;
        w(&format!("q25_{nm}"), &q1)?;
        w(&format!("q75_{nm}"), &q3)?;
        w(&format!("count_{nm}"), &c)?;
    }
    h.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("description")?.write_scalar(
        &"syisr_joint minus SYISR L2 (vertical beam) at L2 gate centres; Ne as 10 log10(joint/L2) dB. Pairs: nearest L2 record to each joint profile start within the stated time tolerance. Joint Ne is calibrated to L2 density (not independent). Velocity sign conventions not reconciled."
            .parse::<hdf5::types::VarLenUnicode>()?,
    )?;
    h.new_attr::<f64>().shape(()).create("max_time_difference_s")?.write_scalar(&max_dt)?;

    // Figure 1: difference maps over time (local time, days from first local midnight).
    let t0 = ((pt[0] + LOCAL_S) / 86400.).floor() * 86400. - LOCAL_S;
    // Axis to the next whole hour after the last profile.
    let ndays = ((pt[n - 1] - t0) / 3600.).ceil().max(24.) / 24.;
    let xd = |t: f64| (t - t0) / 86400.;
    let mut xe = vec![xd(pt[0])];
    let mut cols: Vec<Option<usize>> = vec![];
    for c in 0..n {
        if xd(pt[c]) > *xe.last().unwrap() + 1e-9 {
            cols.push(None);
            xe.push(xd(pt[c]));
        }
        let next = if c + 1 < n { pt[c + 1] } else { f64::INFINITY };
        cols.push(Some(c));
        xe.push(xd(next.min(pt[c] + 720.)));
    }
    let nc = cols.len();
    // Display top: the joint fit extent, at most 1400 km.
    let top = 1400f64.min(*jedges.last().unwrap()).max(1000.);
    let yt: Vec<f64> = (1..).map(|k| 200. * k as f64).take_while(|z| *z <= top).collect();
    let gsel: Vec<usize> = (0..nr).filter(|&g| lz[g] >= 100. && lz[g] <= top && map[g].is_some()).collect();
    let mut ye = vec![];
    for (k, &g) in gsel.iter().enumerate() {
        let lo = if k == 0 { lz[g] - 0.5 * (lz[gsel[1]] - lz[g]) } else { 0.5 * (lz[gsel[k - 1]] + lz[g]) };
        ye.push(lo);
    }
    let gl = *gsel.last().unwrap();
    ye.push(lz[gl] + 0.5 * (lz[gl] - lz[gsel[gsel.len() - 2]]));
    // Noon ticks are labelled up to five days; longer spans show them as minor ticks.
    let half_day = ndays <= 5.;
    let ticks: Vec<f64> = (0..=(2. * ndays).floor() as i64).map(|i| i as f64 * 0.5).filter(|d| half_day || d.fract() == 0.).collect();
    let noon: Vec<f64> = if half_day { vec![] } else { (0..ndays.ceil() as i64).map(|i| i as f64 + 0.5).filter(|d| *d <= ndays).collect() };
    let labels: Vec<String> = ticks
        .iter()
        .map(|dd| {
            let t = DateTime::from_timestamp((t0 + LOCAL_S + dd * 86400.) as i64, 0).unwrap();
            if dd.fract() == 0. {
                format!(r"$\text{{{}}}$", t.format("%d %b"))
            } else {
                r"$\text{12:00}$".to_string()
            }
        })
        .collect();
    let panels: [(&str, f64, Vec<f64>); 4] = [
        (r"$\Delta N_e\;[\mathrm{dB}]$", 3., vec![-3., 0., 3.]),
        (r"$\Delta T_e\;[\mathrm{K}]$", 500., vec![-500., 0., 500.]),
        (r"$\Delta T_i\;[\mathrm{K}]$", 300., vec![-300., 0., 300.]),
        (r"$\Delta v_i\;[\mathrm{m\,s^{-1}}]$", 50., vec![-50., 0., 50.]),
    ];
    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.height_mm = 182.;
    let (y0, hgt, gap) = (6., 30., 11.);
    for (k, (label, lim, cticks)) in panels.into_iter().enumerate() {
        let scale = f.scale(Scale::new([-lim, lim], Normalization::Linear, ColorMap::diverging())?);
        let y = y0 + k as f64 * (hgt + gap);
        let mut cells = vec![f64::NAN; gsel.len() * nc];
        for (row, &g) in gsel.iter().enumerate() {
            for (cc, col) in cols.iter().enumerate() {
                if let Some(c) = col {
                    let v = d[k][g * n + c];
                    if v.is_finite() {
                        cells[row * nc + cc] = v.clamp(-lim, lim);
                    }
                }
            }
        }
        let mut ax = Axes::new(
            [0., ndays],
            [ye[0], ye[ye.len() - 1]],
            if k == 3 { r"$\text{China local time (UTC+8)}$" } else { "" },
            r"$h\;[\mathrm{km}]$",
        );
        ax.xticks = ticks.clone();
        ax.xminor_ticks = noon.clone();
        ax.xticklabels = Some(labels.clone());
        let mut p = Panel::new(Rect::new(20., y, 130., hgt), ax);
        p.push(Layer::Pcolormesh(Field::new(xe.clone(), ye.clone(), cells, scale)?));
        f.panels.push(p);
        let mut bar = Colorbar::new(Rect::new(154., y, 2.5, hgt), scale, label, cticks);
        bar.horizontal = false;
        f.colorbars.push(bar);
        f.labels.push(Label::new(format!(r"${})$", ["a", "b", "c", "d"][k]), 6., y - 2.));
    }
    for ext in ["png", "svg"] {
        f.save(format!("{out}_maps.{ext}"))?;
    }

    // Figure 2: median and quartile profiles of the differences.
    let mut g2 = Figure::new(IntendedUse::ArticleWide);
    g2.height_mm = 80.;
    let xlims = [[-4., 4.], [-800., 800.], [-500., 500.], [-80., 80.]];
    let xlabels = [
        r"$\Delta N_e\;[\mathrm{dB}]$",
        r"$\Delta T_e\;[\mathrm{K}]$",
        r"$\Delta T_i\;[\mathrm{K}]$",
        r"$\Delta v_i\;[\mathrm{m\,s^{-1}}]$",
    ];
    for k in 0..4 {
        let (m, q1, q3, c) = stats(&d[k], &|_| true);
        let line = |v: &[f64]| -> Vec<[f64; 2]> {
            gsel.iter().filter(|&&g| v[g].is_finite() && c[g] >= 20.).map(|&g| [v[g], lz[g]]).collect()
        };
        let x0 = 20. + k as f64 * 39.;
        let mut ax = Axes::new(xlims[k], [100., top], xlabels[k], if k == 0 { r"$h\;[\mathrm{km}]$" } else { "" });
        ax.xticks = vec![xlims[k][0] / 2., 0., xlims[k][1] / 2.];
        // Shared altitude axis: tick labels only on the first panel.
        ax.yticks = if k == 0 { yt.clone() } else { vec![] };
        let mut p = Panel::new(Rect::new(x0, 6., 32., 58.), ax);
        p.push(Layer::Line(Line::series(vec![[0., 100.], [0., top]], 2)));
        p.push(Layer::Line(Line::series(line(&q1), 1)));
        p.push(Layer::Line(Line::series(line(&q3), 1)));
        p.push(Layer::Line(Line::series(line(&m), 0)));
        g2.panels.push(p);
        g2.labels.push(Label::new(format!(r"${})$", ["a", "b", "c", "d"][k]), if k == 0 { 6. } else { x0 + 2. }, 3.));
    }
    for ext in ["png", "svg"] {
        g2.save(format!("{out}_profiles.{ext}"))?;
    }

    // Figure 3: the two fits side by side (each on its own gates and times,
    // shared colour scales), over the joint profiles' time span.
    let cols_of = |times: &[f64], tmax: f64| -> (Vec<f64>, Vec<Option<usize>>) {
        let sel: Vec<usize> = (0..times.len()).filter(|&i| times[i] >= t0 && times[i] < tmax).collect();
        let mut xe = vec![];
        let mut cols = vec![];
        for (k, &i) in sel.iter().enumerate() {
            if xe.is_empty() {
                xe.push(xd(times[i]));
            } else if xd(times[i]) > *xe.last().unwrap() + 1e-9 {
                cols.push(None);
                xe.push(xd(times[i]));
            }
            let next = sel.get(k + 1).map_or(f64::INFINITY, |&q| times[q]);
            cols.push(Some(i));
            xe.push(xd(next.min(times[i] + 720.).min(tmax)));
        }
        (xe, cols)
    };
    let tmax = t0 + ndays * 86400.;
    let (jxe, jcols) = cols_of(&jt, tmax);
    let lt: Vec<f64> = l2.iter().map(|r| r.t).collect();
    let (lxe, lcols) = cols_of(&lt, tmax);
    // Joint altitude cells up to the display top; L2 cells from gate centres.
    let jtop = jedges.iter().position(|z| *z >= top).map_or(ngj, |i| i);
    let jye: Vec<f64> = jedges[..=jtop].to_vec();
    let lsel: Vec<usize> = (0..nr).filter(|&g| lz[g] >= 100. && lz[g] <= top).collect();
    let mut lye = vec![];
    for (k, &g) in lsel.iter().enumerate() {
        lye.push(if k == 0 { lz[g] - 0.5 * (lz[lsel[1]] - lz[g]) } else { 0.5 * (lz[lsel[k - 1]] + lz[g]) });
    }
    let ll = *lsel.last().unwrap();
    lye.push(lz[ll] + 0.5 * (lz[ll] - lz[lsel[lsel.len() - 2]]));
    let quantities: [(&str, [f64; 2], ColorMap, Vec<f64>); 5] = [
        (r"$\log_{10} N_e\;[\mathrm{m^{-3}}]$", [10., 12.5], ColorMap::storm(), vec![10., 11., 12.]),
        (r"$T_e\;[\mathrm{K}]$", [500., 4000.], ColorMap::storm(), vec![1000., 2000., 3000., 4000.]),
        (r"$T_i\;[\mathrm{K}]$", [500., 2500.], ColorMap::storm(), vec![500., 1500., 2500.]),
        (r"$v_i\;[\mathrm{m\,s^{-1}}]$", [-100., 100.], ColorMap::diverging(), vec![-100., 0., 100.]),
        (r"$\mathrm{H^+}$ fraction", [0., 1.], ColorMap::storm(), vec![0., 0.5, 1.]),
    ];
    // Interior day ticks only, so neighbouring panels' edge labels cannot collide.
    // Narrow panels: every second day labelled beyond four days, the rest minor.
    let step = if ndays > 4. { 2 } else { 1 };
    let dticks: Vec<f64> = (1..ndays.ceil() as i64).filter(|i| i % step == 0).map(|i| i as f64).filter(|d| *d < ndays).collect();
    let dminor: Vec<f64> = (1..(2. * ndays).ceil() as i64)
        .map(|i| i as f64 * 0.5)
        .filter(|v| *v < ndays && if step == 1 { v.fract() != 0. } else { v.fract() == 0. && !dticks.contains(v) })
        .collect();
    let dlabels: Vec<String> = dticks
        .iter()
        .map(|dd| format!(r"$\text{{{}}}$", DateTime::from_timestamp((t0 + LOCAL_S + dd * 86400.) as i64, 0).unwrap().format("%d %b")))
        .collect();
    let mut g3 = Figure::new(IntendedUse::ArticleWide);
    g3.height_mm = 220.;
    let (y0, hgt, gap) = (10., 31., 11.);
    for (k, (label, lim, cmap, cticks)) in quantities.into_iter().enumerate() {
        let scale = g3.scale(Scale::new(lim, Normalization::Linear, cmap)?);
        let y = y0 + k as f64 * (hgt + gap);
        for side in 0..2 {
            // L2 has no H+ fraction: only the joint panel in that row.
            if k == 4 && side == 0 {
                continue;
            }
            let (xe, cols, ye) = if side == 0 { (&lxe, &lcols, &lye) } else { (&jxe, &jcols, &jye) };
            let nrow = ye.len() - 1;
            let nc = cols.len();
            let mut cells = vec![f64::NAN; nrow * nc];
            for (cc, col) in cols.iter().enumerate() {
                let Some(i) = col else { continue };
                for row in 0..nrow {
                    let v = if side == 0 {
                        let g = lsel[row];
                        let r = &l2[*i];
                        [r.ne[g].log10(), r.te[g], r.ti[g], r.vi[g], f64::NAN][k]
                    } else {
                        let ji = row * np + *i;
                        let h = if jalt[row] <= 500. { 0. } else { jh[ji] };
                        [if jne[ji] > 0. { jne[ji].log10() } else { f64::NAN }, jte[ji], jti[ji], jvi[ji], h][k]
                    };
                    if v.is_finite() {
                        cells[row * nc + cc] = v.clamp(lim[0], lim[1]);
                    }
                }
            }
            let mut ax = Axes::new(
                [0., ndays],
                [100., top],
                if (k == 3 && side == 0) || k == 4 { r"$\text{China local time (UTC+8)}$" } else { "" },
                if side == 0 || k == 4 { r"$h\;[\mathrm{km}]$" } else { "" },
            );
            ax.xticks = dticks.clone();
            ax.xminor_ticks = dminor.clone();
            ax.xticklabels = Some(dlabels.clone());
            ax.yticks = if side == 0 || k == 4 { yt.clone() } else { vec![] };
            let x = if side == 0 { 17. } else { 86. };
            let mut p = Panel::new(Rect::new(x, y, 64., hgt), ax);
            p.push(Layer::Pcolormesh(Field::new(xe.clone(), ye.clone(), cells, scale)?));
            g3.panels.push(p);
        }
        let mut bar = Colorbar::new(Rect::new(154., y, 2.5, hgt), scale, label, cticks);
        bar.horizontal = false;
        g3.colorbars.push(bar);
        g3.labels.push(Label::new(format!(r"${})$", ["a", "b", "c", "d", "e"][k]), 4., y - 2.));
    }
    g3.labels.push(Label::new(r"$\text{L2}$", 46., 4.));
    g3.labels.push(Label::new(r"$\text{joint full-profile inversion}$", 100., 4.));
    for ext in ["png", "svg"] {
        g3.save(format!("{out}_side.{ext}"))?;
    }
    let mut dts: Vec<f64> = pdt.iter().map(|x| x.abs()).collect();
    println!("{n} pairs of {np} joint profiles; median |dt| {:.0} s", median(&mut dts));
    for (k, nm) in names.iter().enumerate() {
        let (m, _, _, _) = stats(&d[k], &|_| true);
        let at = |z: f64| {
            let g = (0..nr).min_by(|&x, &y| (lz[x] - z).abs().total_cmp(&(lz[y] - z).abs())).unwrap();
            (lz[g], m[g])
        };
        let s: Vec<String> = [250., 350., 500., 700., 900.].iter().map(|z| { let (zz, v) = at(*z); format!("{zz:.0} km {v:.1}") }).collect();
        println!("median {nm}: {}", s.join(", "));
    }
    Ok(())
}
