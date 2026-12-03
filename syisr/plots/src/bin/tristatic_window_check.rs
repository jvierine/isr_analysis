//! tristatic_window_check OUT_PREFIX DWELL.h5...
//!
//! Does the tri-static common-volume window contain all range gates with
//! information about the scatter? For each `tristatic fit` dwell dump
//! (TRISTATIC_DUMP) and site, the lag 1-3 power over noise is examined along
//! range (Sanya slant range, remote half bistatic path). The noise scatter of
//! the profile is the 1.4826 MAD of gates more than 150 km from the window; a
//! gate is significant above 3 sigma. The significant echo region is the
//! contiguous run of significant gates (allowing single-gate dips) around the
//! window. Captured fraction = power inside the window / power in the
//! significant region. Figure: one row per listed dwell (at most 6), one panel
//! per site: profile, window (shaded) and the 3-sigma level. HDF5: per dwell
//! and site the captured fraction, gates in window and significant gates
//! outside it.
use anyhow::{ensure, Result};
use chrono::DateTime;
use rustplotlib::*;

struct Site {
    r: Vec<f64>,
    p: Vec<f64>,
    win: [f64; 2],
}

fn analyse(s: &Site) -> (f64, usize, usize, f64, [f64; 2]) {
    let n = s.r.len();
    let c = 0.5 * (s.win[0] + s.win[1]);
    let mut far: Vec<f64> = (0..n).filter(|&g| (s.r[g] - c).abs() > 150.).map(|g| s.p[g]).collect();
    far.sort_by(f64::total_cmp);
    let med = if far.is_empty() { 0. } else { far[far.len() / 2] };
    let mut dev: Vec<f64> = far.iter().map(|x| (x - med).abs()).collect();
    dev.sort_by(f64::total_cmp);
    let sig = if dev.is_empty() { f64::NAN } else { 1.4826 * dev[dev.len() / 2] };
    let thr = med + 3. * sig;
    let inw = |g: usize| s.r[g] >= s.win[0] - 1e-6 && s.r[g] <= s.win[1] + 1e-6;
    let wg: Vec<usize> = (0..n).filter(|&g| inw(g)).collect();
    if wg.is_empty() {
        return (f64::NAN, 0, 0, thr, [f64::NAN; 2]);
    }
    // Grow the significant region from the window while gates stay above
    // threshold (one sub-threshold gate is bridged).
    let (mut lo, mut hi) = (wg[0], *wg.last().unwrap());
    let sig_at = |g: usize| s.p[g] > thr;
    while lo > 0 && (sig_at(lo - 1) || (lo > 1 && sig_at(lo - 2))) {
        lo -= 1;
    }
    while hi + 1 < n && (sig_at(hi + 1) || (hi + 2 < n && sig_at(hi + 2))) {
        hi += 1;
    }
    let excess = |g: usize| (s.p[g] - med).max(0.);
    let tot: f64 = (lo..=hi).map(excess).sum();
    let got: f64 = wg.iter().map(|&g| excess(g)).sum();
    let outside = (lo..=hi).filter(|&g| !inw(g) && sig_at(g)).count();
    (got / tot.max(1e-300), wg.len(), outside, thr, [s.r[lo], s.r[hi]])
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 3, "tristatic_window_check OUT_PREFIX DWELL.h5...");
    let names = [("sanya", "Sanya"), ("dz", "Danzhou"), ("wc", "Wenchang")];
    let colors = ["#D55E00", "#0072B2", "#009E73"];
    let mut rows = vec![];
    for path in &a[2..] {
        let f = hdf5::File::open(path)?;
        let t: f64 = f.attr("utc_unix_s")?.read_scalar()?;
        let az: f64 = f.attr("tx_azimuth_deg")?.read_scalar()?;
        let el: f64 = f.attr("tx_elevation_deg")?.read_scalar()?;
        let mut sites = vec![];
        for (k, _) in names {
            let g = f.group(k)?;
            let Ok(r) = g.dataset("profile_range_km") else { sites.push(None); continue };
            let w: Vec<f64> = g.dataset("window_range_km")?.read_raw()?;
            sites.push(Some(Site { r: r.read_raw()?, p: g.dataset("profile_lag_power_over_noise")?.read_raw()?, win: [w[0], w[1]] }));
        }
        rows.push((t, az, el, sites));
    }
    rows.sort_by(|x, y| x.0.total_cmp(&y.0));
    // Statistics over all dwells.
    let out = hdf5::File::create(format!("{}.h5", a[1]))?;
    let mut summary = vec![];
    for (si, (k, label)) in names.iter().enumerate() {
        let mut frac = vec![];
        let mut inside = vec![];
        let mut outside = vec![];
        for (_, _, _, sites) in &rows {
            let (fr, ni, no) = sites[si].as_ref().map_or((f64::NAN, 0, 0), |s| {
                let (fr, ni, no, _, _) = analyse(s);
                (fr, ni, no)
            });
            frac.push(fr);
            inside.push(ni as f64);
            outside.push(no as f64);
        }
        let mut fs: Vec<f64> = frac.iter().copied().filter(|x| x.is_finite()).collect();
        fs.sort_by(f64::total_cmp);
        let q = |p: f64| if fs.is_empty() { f64::NAN } else { fs[((fs.len() - 1) as f64 * p) as usize] };
        let mut os: Vec<f64> = outside.clone();
        os.sort_by(f64::total_cmp);
        println!("{label:9}: captured fraction median {:.3} (10th pct {:.3}, min {:.3}); significant gates outside window median {:.0}, max {:.0}; gates in window median {:.0}", q(0.5), q(0.1), q(0.), os[os.len() / 2], os[os.len() - 1], { let mut v = inside.clone(); v.sort_by(f64::total_cmp); v[v.len() / 2] });
        summary.push(q(0.5));
        let g = out.create_group(k)?;
        g.new_dataset_builder().with_data(&frac).create("captured_fraction")?;
        g.new_dataset_builder().with_data(&inside).create("gates_in_window")?;
        g.new_dataset_builder().with_data(&outside).create("significant_gates_outside_window")?;
    }
    out.new_dataset_builder().with_data(&rows.iter().map(|r| r.0).collect::<Vec<_>>()).create("utc_unix_s")?;
    // Figure: up to 6 dwells spread over the list.
    let pick: Vec<usize> = if rows.len() <= 6 { (0..rows.len()).collect() } else { (0..6).map(|i| i * (rows.len() - 1) / 5).collect() };
    let mut fig = Figure::new(IntendedUse::ArticleWide);
    fig.width_mm = 205.;
    let (top, h, gap) = (16., 26., 15.);
    fig.height_mm = top + pick.len() as f64 * (h + gap) + 4.;
    for (row, &i) in pick.iter().enumerate() {
        let (t, az, el, sites) = &rows[i];
        let y = top + row as f64 * (h + gap);
        let last = row + 1 == pick.len();
        let lt = DateTime::from_timestamp(*t as i64 + 8 * 3600, 0).unwrap();
        fig.labels.push(Label::new(format!(r"$\text{{{} LT, beam az {:.0}, el {:.0}}}$", lt.format("%d %b %H:%M"), az, el), 100., y - 7.));
        for (si, site) in sites.iter().enumerate() {
            let Some(s) = site else { continue };
            let (fr, ni, no, thr, reg) = analyse(s);
            let c = 0.5 * (s.win[0] + s.win[1]);
            let xl = [c - 120., c + 120.];
            let pmax = s.p.iter().zip(&s.r).filter(|(_, r)| (xl[0]..=xl[1]).contains(*r)).map(|(p, _)| *p).fold(0.5f64, f64::max) * 1.15;
            let mut ax = Axes::new(xl, [-0.1 * pmax, pmax], if last { r"$\text{range [km]}$" } else { "" }, if si == 0 { r"$\text{lag 1--3 power / noise}$" } else { "" });
            ax.show_x_axis = true;
            let mut p = Panel::new(Rect::new(22. + si as f64 * 58., y, 48., h), ax);
            p.push(Layer::Line(Line::new(vec![[s.win[0], -0.1 * pmax], [s.win[0], pmax]], "#bbbbbb")));
            p.push(Layer::Line(Line::new(vec![[s.win[1], -0.1 * pmax], [s.win[1], pmax]], "#bbbbbb")));
            let mut tl = Line::new(vec![[xl[0], thr], [xl[1], thr]], "#777777");
            tl.dash = Some("1.0 0.8".into());
            tl.width_pt = 0.6;
            p.push(Layer::Line(tl));
            if reg[0].is_finite() {
                let mut rl = Line::new(vec![[reg[0], -0.05 * pmax], [reg[1], -0.05 * pmax]], "#000000");
                rl.width_pt = 1.6;
                p.push(Layer::Line(rl));
            }
            let pts: Vec<[f64; 2]> = s.r.iter().zip(&s.p).filter(|(r, _)| (xl[0]..=xl[1]).contains(*r)).map(|(r, p)| [*r, *p]).collect();
            let mut l = Line::new(pts, colors[si]);
            l.width_pt = 1.1;
            p.push(Layer::Line(l));
            fig.panels.push(p);
            // Sanya sees scatter along its whole beam: its window is the
            // transmit-range interval of the remote common volumes.
            let text = if si == 0 {
                format!(r"$\text{{Sanya, {ni} gates}}$")
            } else {
                format!(r"$\text{{{}: {:.0}\%, {} out}}$", names[si].1, 100. * fr, no)
            };
            fig.labels.push(Label::new(text, 46. + si as f64 * 58., y - 2.5));
        }
    }
    for ext in ["png", "svg"] {
        fig.save(format!("{}.{ext}", a[1]))?;
    }
    let _ = summary;
    Ok(())
}
