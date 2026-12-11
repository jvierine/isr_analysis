//! LP480 vector drifts and meridional wind against the SYISR standard L3 products.
//!
//! Usage: drift_l3_compare SUMMARY.h5 L3.h5 START_YYYY-MM-DD NDAYS OUTPUT_PREFIX
//!
//! SUMMARY.h5 is written by lp480_year_summary (30-minute windows; nine-beam
//! regional inversion, 250-400 km median). L3.h5 holds 250-400 km medians of
//! the standard L3 Uexb and U full-profile files on their native time grid
//! (about 5.5 min, UTC). Compared components:
//!   E x B east: summary exb_east vs L3 Uexb_e (geographic east)
//!   E x B up:   summary exb_up   vs L3 Uexb_v (geographic up)
//!   wind north: summary meridional_wind_north vs L3 U_n
//! The L3 magnetic components Uexb_pe and Uexb_pn carry the opposite sign to
//! the summary's perpendicular-east and perpendicular-up axes, so geographic
//! components are compared. Only supported summary windows are drawn and used.
//! L3 is averaged over each 30-minute window for both the curves and the
//! statistics; values outside the axis range are left out, not clipped.
//! Writes PNG, PDF and an HDF5 file with the window-matched L3 means.
use anyhow::{Context, Result, ensure};
use chrono::{Duration, NaiveDate};
use rustplotlib::*;

fn read(f: &hdf5::File, name: &str) -> Result<Vec<f64>> {
    let d = f.dataset(name).with_context(|| name.to_string())?;
    Ok(if d.dtype()?.is::<f32>() {
        d.read_raw::<f32>()?.into_iter().map(f64::from).collect()
    } else if d.dtype()?.is::<i64>() {
        d.read_raw::<i64>()?.into_iter().map(|v| v as f64).collect()
    } else {
        d.read_raw::<f64>()?
    })
}

fn read_bool(f: &hdf5::File, name: &str) -> Result<Vec<bool>> {
    Ok(f.dataset(name)?.read_raw::<u8>()?.into_iter().map(|v| v != 0).collect())
}

/// Lines broken wherever consecutive samples are more than `gap` days apart.
fn segments(x: &[f64], y: &[f64], gap: f64) -> Vec<Vec<[f64; 2]>> {
    let mut out: Vec<Vec<[f64; 2]>> = vec![];
    let mut last = f64::NEG_INFINITY;
    for (a, b) in x.iter().zip(y) {
        if a - last > gap || out.is_empty() {
            out.push(vec![]);
        }
        out.last_mut().unwrap().push([*a, *b]);
        last = *a;
    }
    out
}

/// Pairs within [lo, hi): count, correlation, mean (L3 - LP480), rms of difference about its mean.
fn stats(tw: &[f64], ok: &[bool], mine: &[f64], l3: &[f64], lo: f64, hi: f64) -> (usize, f64, f64, f64) {
    let d: Vec<(f64, f64)> = (0..tw.len())
        .filter(|&i| tw[i] >= lo && tw[i] < hi && ok[i] && mine[i].is_finite() && l3[i].is_finite())
        .map(|i| (mine[i], l3[i]))
        .collect();
    let m = d.len() as f64;
    let (mx, my) = (d.iter().map(|p| p.0).sum::<f64>() / m, d.iter().map(|p| p.1).sum::<f64>() / m);
    let (sxx, syy, sxy) = d.iter().fold((0., 0., 0.), |a, p| {
        (a.0 + (p.0 - mx).powi(2), a.1 + (p.1 - my).powi(2), a.2 + (p.0 - mx) * (p.1 - my))
    });
    let bias = my - mx;
    let rms = (d.iter().map(|p| (p.1 - p.0 - bias).powi(2)).sum::<f64>() / m).sqrt();
    (d.len(), sxy / (sxx * syy).sqrt(), bias, rms)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 6, "drift_l3_compare SUMMARY.h5 L3.h5 START_YYYY-MM-DD NDAYS OUTPUT_PREFIX");
    let start = NaiveDate::parse_from_str(&a[3], "%Y-%m-%d")?;
    let ndays: i64 = a[4].parse()?;
    let out = &a[5];
    let t0 = start.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp() as f64;
    let t1 = t0 + ndays as f64 * 86400.;

    let s = hdf5::File::open(&a[1])?;
    let tw = read(&s, "window_start_utc_s")?;
    let l3 = hdf5::File::open(&a[2])?;

    // (label, summary field, L3 group, L3 component, limits, ticks)
    let rows = [
        (r"$\mathbf{E}\times\mathbf{B}$ east (m/s)", "exb_east_m_s", "Uexb", "e", [-200., 200.], vec![-200., -100., 0., 100., 200.]),
        (r"$\mathbf{E}\times\mathbf{B}$ up (m/s)", "exb_up_m_s", "Uexb", "v", [-80., 80.], vec![-80., -40., 0., 40., 80.]),
        (r"Wind north (m/s)", "meridional_wind_north_m_s", "U", "n", [-200., 200.], vec![-200., -100., 0., 100., 200.]),
    ];

    let xd = |t: f64| (t - t0) / 86400.;
    let inspan = |t: f64| t >= t0 && t < t1;
    let ticks: Vec<f64> = (0..=ndays).map(|d| d as f64).collect();
    let labels: Vec<String> = (0..=ndays).map(|d| (start + Duration::days(d)).format("%m-%d").to_string()).collect();

    let mut fig = Figure::new(IntendedUse::ArticleWide);
    fig.width_mm = 190.;
    let (left, width, top, h, gap) = (22., 156., 24., 34., 8.);
    fig.height_mm = top + rows.len() as f64 * (h + gap) + 6.;
    fig.labels.push(Label::new(
        format!("SYISR {}--{}, 250--400 km median",
            start.format("%-d"), (start + Duration::days(ndays - 1)).format("%-d %B %Y")),
        95., 4.,
    ));
    let h5 = hdf5::File::create(format!("{out}.h5"))?;
    h5.new_dataset_builder().with_data(&tw.iter().map(|t| *t as i64).collect::<Vec<_>>()).create("window_start_utc_s")?;

    for (row, (label, field, grp, comp, lim, yt)) in rows.iter().enumerate() {
        let mine = read(&s, field)?;
        let ok = read_bool(&s, &format!("{field}_supported"))?;
        let lt = read(&l3, &format!("{grp}/time_utc_s"))?;
        let lv = read(&l3, &format!("{grp}/median_250_400_{comp}_m_s"))?;
        let mut sum = vec![0.; tw.len()];
        let mut n = vec![0usize; tw.len()];
        for (t, v) in lt.iter().zip(&lv) {
            let i = ((t - tw[0]) / 1800.).floor();
            if v.is_finite() && v.abs() < 1000. && i >= 0. && (i as usize) < tw.len() {
                sum[i as usize] += v;
                n[i as usize] += 1;
            }
        }
        let l3w: Vec<f64> = sum.iter().zip(&n).map(|(s, n)| if *n > 0 { s / *n as f64 } else { f64::NAN }).collect();
        h5.new_dataset_builder().with_data(&l3w).create(format!("l3_{grp}_{comp}_window_mean_m_s").as_str())?;

        let (ns, rs, bs, ss) = stats(&tw, &ok, &mine, &l3w, t0, t1);
        let (ny, ry, by, sy) = stats(&tw, &ok, &mine, &l3w, f64::NEG_INFINITY, f64::INFINITY);
        println!("{field} vs L3 {grp}_{comp}: span n={ns} r={rs:.3} bias(L3-LP480)={bs:+.1} rms={ss:.1} | all n={ny} r={ry:.3} bias={by:+.1} rms={sy:.1}");

        let last = row + 1 == rows.len();
        let y0 = top + row as f64 * (h + gap);
        let mut ax = Axes::new([0., ndays as f64], *lim, if last { "Date (UTC)" } else { "" }, *label);
        ax.xticks = ticks.clone();
        ax.xticklabels = Some(labels.clone());
        ax.show_x_axis = last;
        ax.yticks = yt.clone();
        let mut p = Panel::new(Rect::new(left, y0, width, h), ax);
        p.push(Layer::Line(Line::new(vec![[0., 0.], [ndays as f64, 0.]], "#999999")));

        let inside = |v: f64| v.is_finite() && v >= lim[0] && v <= lim[1];
        let pick = |vals: &[f64], use_ok: bool| -> (Vec<f64>, Vec<f64>) {
            (0..tw.len())
                .filter(|&i| inspan(tw[i]) && (!use_ok || ok[i]) && inside(vals[i]))
                .map(|i| (xd(tw[i] + 900.), vals[i]))
                .unzip()
        };
        let (mx, my) = pick(&mine, true);
        let (lx, ly) = pick(&l3w, false);
        let mut entries = vec![];
        for (k, (x, y, name)) in [(mx, my, "LP480 inversion"), (lx, ly, "Standard L3")].into_iter().enumerate() {
            let style = LineStyle::for_series(k);
            for seg in segments(&x, &y, 0.03) {
                p.push(Layer::Line(style.line(seg)));
            }
            entries.push(style.line(vec![]).legend(name));
        }
        if row == 0 {
            let mut l = Legend::new(entries);
            l.columns = 2;
            l.position = LegendPosition::OutsideAboveCenter;
            p.legend = Some(l);
        }
        fig.panels.push(p);
        fig.labels.push(Label::new(format!("$r={rs:.3}$, rms difference {ss:.0} m/s"), left + width - 22., y0 - 2.5));
    }
    fig.save(format!("{out}.png"))?;
    fig.save(format!("{out}.pdf"))?;
    Ok(())
}
