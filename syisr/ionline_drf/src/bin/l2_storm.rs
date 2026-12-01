//! l2_storm OUT_PREFIX QUIET_DAYS SPAN_START SPAN_DAYS L2_FILE...
//!
//! Storm overview from SYISR L2 alternating-code fits (vertical beam).
//! QUIET_DAYS is a comma-separated list of YYYYMMDD UTC days whose per-gate,
//! per-UT-bin median Ne (and NmF2, hmF2) forms the quiet reference.
//! SPAN_START (YYYYMMDD) and SPAN_DAYS set the displayed interval.
//!
//! L2 `Fittedparameter` is [Ne m^-3, Ti K, Te K, Vi m/s] per beam, record and
//! gate. Only `Fitstate == 0` values are used; Ne also needs Ne > 1e8 m^-3 and
//! a relative Ne error <= 0.5. Ti, Te and Vi are taken as published (their
//! L2 error columns are not documented here). The vertical beam is the
//! elevation > 89.5 deg beam; gate altitudes are the per-gate median of `GEO`.
//! Display cells are 10 min: each takes the nearest record within 8 min,
//! otherwise blank. NmF2/hmF2: maximum valid Ne over 150-600 km and its
//! altitude, per record, without profile fitting.
include!("../glibc217.rs");
use anyhow::{ensure, Context, Result};
use chrono::{NaiveDate, NaiveDateTime};
use hdf5::types::FixedAscii;
use rustplotlib::*;
use std::collections::BTreeMap;

const BIN_S: i64 = 600;

struct Rec {
    t: i64,
    ne: Vec<f64>,
    ti: Vec<f64>,
    te: Vec<f64>,
    vi: Vec<f64>,
}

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

fn day_start(s: &str) -> Result<i64> {
    Ok(NaiveDate::parse_from_str(s, "%Y%m%d")?
        .and_hms_opt(0, 0, 0)
        .unwrap()
        .and_utc()
        .timestamp())
}

fn read(path: &str, recs: &mut BTreeMap<i64, Rec>, gate_z: &mut Vec<Vec<f64>>) -> Result<()> {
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
    let b = (0..nb)
        .find(|&b| dirs[2 * b + 1] > 89.5)
        .context("no vertical beam")?;
    if gate_z.is_empty() {
        gate_z.resize(nr, vec![]);
    }
    ensure!(gate_z.len() == nr, "{path}: gate count differs");
    for t in 0..nt {
        let Ok(time) =
            NaiveDateTime::parse_from_str(times[b * nt + t].as_str().trim(), "%d-%b-%Y %H:%M:%S")
        else {
            continue;
        };
        let ts = time.and_utc().timestamp();
        let mut r = Rec {
            t: ts,
            ne: vec![f64::NAN; nr],
            ti: vec![f64::NAN; nr],
            te: vec![f64::NAN; nr],
            vi: vec![f64::NAN; nr],
        };
        for g in 0..nr {
            let i = (b * nt + t) * nr + g;
            let z = geo[3 * i + 2];
            if z.is_finite() {
                gate_z[g].push(z);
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
        recs.insert(ts, r);
    }
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(
        a.len() >= 6,
        "l2_storm OUT_PREFIX QUIET_DAYS SPAN_START SPAN_DAYS L2_FILE..."
    );
    let out = &a[1];
    let quiet: Vec<i64> = a[2].split(',').map(day_start).collect::<Result<_>>()?;
    let t0 = day_start(&a[3])?;
    let ndays: i64 = a[4].parse()?;
    let t1 = t0 + ndays * 86400;
    let mut recs = BTreeMap::new();
    let mut gz = vec![];
    for f in &a[5..] {
        read(f, &mut recs, &mut gz)?;
    }
    let z: Vec<f64> = gz.iter_mut().map(|v| median(v)).collect();
    let nr = z.len();
    let f2: Vec<usize> = (0..nr).filter(|&g| (150. ..=600.).contains(&z[g])).collect();
    let peak = |r: &Rec| -> (f64, f64) {
        f2.iter()
            .filter(|&&g| r.ne[g].is_finite())
            .map(|&g| (r.ne[g], z[g]))
            .fold((f64::NAN, f64::NAN), |m, x| if m.0.is_nan() || x.0 > m.0 { x } else { m })
    };

    // Quiet reference per UT bin: median over quiet-day records within +-15 min.
    let nbin = (86400 / BIN_S) as usize;
    let mut qne = vec![vec![]; nbin * nr];
    let mut qpk = vec![(vec![], vec![]); nbin];
    let mut quiet_records = 0;
    for r in recs.values() {
        if !quiet.contains(&r.t.div_euclid(86400).wrapping_mul(86400)) {
            continue;
        }
        quiet_records += 1;
        let sod = r.t.rem_euclid(86400);
        for k in 0..nbin as i64 {
            let c = k * BIN_S + BIN_S / 2;
            let d = ((sod - c + 43200).rem_euclid(86400) - 43200).abs();
            if d > 900 {
                continue;
            }
            let k = k as usize;
            for g in 0..nr {
                if r.ne[g].is_finite() {
                    qne[k * nr + g].push(r.ne[g].log10());
                }
            }
            let (n, h) = peak(r);
            if n.is_finite() {
                qpk[k].0.push(n.log10());
                qpk[k].1.push(h);
            }
        }
    }
    ensure!(quiet_records > 0, "no quiet-day records");
    let qref: Vec<f64> = qne.iter_mut().map(|v| median(v)).collect();
    let qnm: Vec<f64> = qpk.iter_mut().map(|v| 10f64.powf(median(&mut v.0))).collect();
    let qhm: Vec<f64> = qpk.iter_mut().map(|v| median(&mut v.1)).collect();

    // Display grid.
    let nc = ((t1 - t0) / BIN_S) as usize;
    let centers: Vec<i64> = (0..nc).map(|c| t0 + c as i64 * BIN_S + BIN_S / 2).collect();
    let nearest = |tc: i64| -> Option<&Rec> {
        let lo = recs.range(tc - 480..=tc + 480);
        lo.min_by_key(|(t, _)| (**t - tc).abs()).map(|(_, r)| r)
    };
    let mut grid = [
        vec![f64::NAN; nc * nr],
        vec![f64::NAN; nc * nr],
        vec![f64::NAN; nc * nr],
        vec![f64::NAN; nc * nr],
        vec![f64::NAN; nc * nr],
    ];
    for (c, &tc) in centers.iter().enumerate() {
        let Some(r) = nearest(tc) else { continue };
        let k = (tc.rem_euclid(86400) / BIN_S) as usize;
        for g in 0..nr {
            let i = g * nc + c;
            grid[0][i] = r.ne[g];
            grid[1][i] = 10. * (r.ne[g].log10() - qref[k * nr + g]);
            grid[2][i] = r.te[g];
            grid[3][i] = r.ti[g];
            grid[4][i] = r.vi[g];
        }
    }
    let span: Vec<&Rec> = recs.range(t0..t1).map(|(_, r)| r).collect();
    let pt: Vec<f64> = span.iter().map(|r| r.t as f64).collect();
    let (pn, ph): (Vec<f64>, Vec<f64>) = span.iter().map(|r| peak(r)).unzip();
    let ref_at = |t: i64, v: &[f64]| v[(t.rem_euclid(86400) / BIN_S) as usize];
    let rn: Vec<f64> = span.iter().map(|r| ref_at(r.t, &qnm)).collect();
    let rh: Vec<f64> = span.iter().map(|r| ref_at(r.t, &qhm)).collect();

    // HDF5 product.
    let h = hdf5::File::create(format!("{out}.h5"))?;
    let w = |n: &str, v: &[f64]| -> Result<()> {
        h.new_dataset_builder().with_data(v).create(n)?;
        Ok(())
    };
    let cs: Vec<f64> = centers.iter().map(|&t| t as f64).collect();
    w("grid_utc_unix_s", &cs)?;
    w("altitude_km", &z)?;
    for (n, g) in ["ne_m3", "ne_relative_to_quiet_db", "te_k", "ti_k", "vi_m_s"]
        .iter()
        .zip(&grid)
    {
        h.new_dataset::<f64>()
            .shape((nr, nc))
            .create(*n)?
            .write_raw(g)?;
    }
    w("record_utc_unix_s", &pt)?;
    w("nmf2_m3", &pn)?;
    w("hmf2_km", &ph)?;
    w("quiet_nmf2_m3", &rn)?;
    w("quiet_hmf2_km", &rh)?;
    let qd: Vec<f64> = quiet.iter().map(|&d| d as f64).collect();
    w("quiet_day_start_utc_unix_s", &qd)?;
    let note = "SYISR L2 alternating-code fits, vertical beam. Values with Fitstate == 0 only; Ne also requires Ne > 1e8 m^-3 and relative error <= 0.5. Grids: 10 min cells, nearest record within 8 min. Quiet reference: per gate and 10 min UT bin, median log10 Ne over quiet-day records within +-15 min. NmF2/hmF2: maximum valid Ne over 150-600 km and its gate altitude, no profile fit.";
    h.new_attr::<hdf5::types::VarLenUnicode>()
        .shape(())
        .create("description")?
        .write_scalar(&note.parse::<hdf5::types::VarLenUnicode>()?)?;

    // Figures. Time axis in days from SPAN_START.
    let xd = |t: f64| (t - t0 as f64) / 86400.;
    let xe: Vec<f64> = (0..=nc).map(|c| c as f64 * BIN_S as f64 / 86400.).collect();
    let mut ze = vec![z[0] - 0.5 * (z[1] - z[0])];
    ze.extend(z.windows(2).map(|v| 0.5 * (v[0] + v[1])));
    ze.push(z[nr - 1] + 0.5 * (z[nr - 1] - z[nr - 2]));
    let ticks: Vec<f64> = (0..=2 * ndays).map(|i| i as f64 * 0.5).collect();
    let labels: Vec<String> = ticks
        .iter()
        .map(|d| {
            let t = chrono::DateTime::from_timestamp(t0 + (d * 86400.) as i64, 0).unwrap();
            if d.fract() == 0. {
                format!(r"$\text{{{}}}$", t.format("%d %b"))
            } else {
                r"$\text{12:00}$".to_string()
            }
        })
        .collect();
    let time_axes = |ylim: [f64; 2], ylabel: &str, last: bool| {
        let mut ax = Axes::new(
            [0., ndays as f64],
            ylim,
            if last { r"$\text{UTC}$" } else { "" },
            ylabel,
        );
        ax.xticks = ticks.clone();
        ax.xminor_ticks = vec![];
        ax.xticklabels = Some(labels.clone());
        ax
    };
    let zlabel = r"$h\;[\mathrm{km}]$";
    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.height_mm = 222.;
    let maps: [(&str, [f64; 2], Normalization, ColorMap, Vec<f64>); 5] = [
        (
            r"$\log_{10} N_e\;[\mathrm{m^{-3}}]$",
            [10., 12.5],
            Normalization::Linear,
            ColorMap::storm(),
            vec![10., 11., 12.],
        ),
        (
            r"$N_e/N_e^\mathrm{quiet}\;[\mathrm{dB}]$",
            [-10., 10.],
            Normalization::Linear,
            ColorMap::diverging(),
            vec![-10., -5., 0., 5., 10.],
        ),
        (
            r"$T_e\;[\mathrm{K}]$",
            [500., 4000.],
            Normalization::Linear,
            ColorMap::storm(),
            vec![1000., 2000., 3000., 4000.],
        ),
        (
            r"$T_i\;[\mathrm{K}]$",
            [500., 2500.],
            Normalization::Linear,
            ColorMap::storm(),
            vec![500., 1500., 2500.],
        ),
        (
            r"$v_i\;[\mathrm{m\,s^{-1}}]$",
            [-100., 100.],
            Normalization::Linear,
            ColorMap::diverging(),
            vec![-100., 0., 100.],
        ),
    ];
    let (top, hgt, gapy) = (6., 30., 11.);
    for (k, (label, lim, norm, cmap, cticks)) in maps.into_iter().enumerate() {
        let scale = f.scale(Scale::new(lim, norm, cmap)?);
        let y = top + k as f64 * (hgt + gapy);
        let mut cells = grid[k].clone();
        if k == 0 {
            cells.iter_mut().for_each(|v| *v = v.log10());
        }
        for v in cells.iter_mut() {
            if v.is_finite() {
                *v = v.clamp(lim[0], lim[1]);
            }
        }
        let mut p = Panel::new(
            Rect::new(20., y, 130., hgt),
            time_axes([ze[0].max(80.), 1000f64.min(ze[nr])], zlabel, k == 4),
        );
        p.push(Layer::Pcolormesh(Field::new(xe.clone(), ze.clone(), cells, scale)?));
        f.panels.push(p);
        let mut bar = Colorbar::new(Rect::new(154., y, 2.5, hgt), scale, label, cticks);
        bar.horizontal = false;
        f.colorbars.push(bar);
        let letter = ["a", "b", "c", "d", "e"][k];
        f.labels.push(Label::new(format!(r"${letter})$"), 6., y - 2.));
    }
    for ext in ["png", "svg"] {
        f.save(format!("{out}_maps.{ext}"))?;
    }

    // Peak series against the quiet reference; lines break across gaps > 30 min.
    let segs = |t: &[f64], v: &[f64], scale: f64| -> Vec<Vec<[f64; 2]>> {
        let mut out: Vec<Vec<[f64; 2]>> = vec![vec![]];
        for i in 0..t.len() {
            if !v[i].is_finite() {
                continue;
            }
            if let Some(l) = out.last().and_then(|s| s.last()) {
                if (xd(t[i]) - l[0]) * 86400. > 1800. {
                    out.push(vec![]);
                }
            }
            out.last_mut().unwrap().push([xd(t[i]), v[i] * scale]);
        }
        out
    };
    let mut g = Figure::new(IntendedUse::ArticleWide);
    g.height_mm = 100.;
    let series: [(&[f64], &[f64], &str, [f64; 2], f64); 2] = [
        (&pn, &rn, r"$N_mF_2\;[10^{12}\,\mathrm{m^{-3}}]$", [0., 4.5], 1e-12),
        (&ph, &rh, r"$h_mF_2\;[\mathrm{km}]$", [150., 800.], 1.),
    ];
    for (k, (v, r, ylabel, lim, s)) in series.into_iter().enumerate() {
        let y = 6. + k as f64 * 46.;
        let mut p = Panel::new(Rect::new(20., y, 150., 36.), time_axes(lim, ylabel, k == 1));
        for (j, (vals, name)) in [(r, "quiet median"), (v, "observed")].into_iter().enumerate() {
            for (n, seg) in segs(&pt, vals, s).into_iter().enumerate() {
                if seg.is_empty() {
                    continue;
                }
                let line = Line::series(seg, j);
                if n == 0 {
                    let key = line.legend(name);
                    match &mut p.legend {
                        Some(l) => l.entries.push(key),
                        None => p.legend = Some(Legend::new(vec![key])),
                    }
                }
                p.push(Layer::Line(line));
            }
        }
        g.panels.push(p);
        let letter = ["a", "b"][k];
        g.labels.push(Label::new(format!(r"${letter})$"), 6., y - 2.));
    }
    for ext in ["png", "svg"] {
        g.save(format!("{out}_peak.{ext}"))?;
    }
    println!(
        "{} records ({} in span, {quiet_records} quiet), {nr} gates {:.0}-{:.0} km",
        recs.len(),
        span.len(),
        z[0],
        z[nr - 1]
    );
    Ok(())
}
