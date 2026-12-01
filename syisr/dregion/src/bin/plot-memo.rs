//! Figures for the D/E-region echo-range memo.
//!
//!   plot-memo cal CAL.h5 OUT.pdf
//!       (a) catalogue range minus aliased observed range for identified
//!       satellite passes against time, with the fitted offset; (b) measured
//!       against predicted range rate.
//!   plot-memo prof RD.h5 OUT.pdf --offset KM [--bg-fmin HZ]
//!       Time-averaged Doppler-integrated SNR against calibrated altitude for
//!       each beam, split into a Doppler-confined part (spectrum minus its
//!       median beyond --bg-fmin) and the broad part (that median).
use anyhow::{bail, ensure, Result};
use rustplotlib::*;
use std::env;

fn nice_ticks(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    let raw = (hi - lo) / n as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1., 2., 2.5, 5., 10.].iter().map(|m| m * mag).find(|s| *s >= raw).unwrap();
    ((lo / step).ceil() as i64..=(hi / step).floor() as i64).map(|k| k as f64 * step).collect()
}

fn rgb(index: usize) -> [f64; 3] {
    let c = Line::series(vec![], index).color;
    let h = c.trim_start_matches('#');
    let v = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).unwrap_or(0) as f64 / 255.;
    [v(0), v(2), v(4)]
}

fn altitude(range_km: f64, el_deg: f64) -> f64 {
    const RE: f64 = 6371.;
    (RE * RE + range_km * range_km + 2. * RE * range_km * el_deg.to_radians().sin()).sqrt() - RE
}

fn cal(input: &str, out: &str) -> Result<()> {
    let h = hdf5::File::open(input)?;
    let rd = |k: &str| -> Result<Vec<f64>> { Ok(h.dataset(k)?.read_raw::<f64>()?) };
    let ri = |k: &str| -> Result<Vec<i8>> { Ok(h.dataset(k)?.read_raw::<i8>()?) };
    let (t, res, vert, rate, rpred) = (rd("t")?, rd("residual_km")?, rd("vertical")?, rd("rate")?, rd("rate_pred")?);
    let (cand, core, low) = (ri("candidate")?, ri("core")?, ri("low_orbit")?);
    let delta: f64 = h.attr("range_offset_km")?.read_scalar()?;
    let t0 = (t.iter().cloned().fold(f64::INFINITY, f64::min) / 86400.).floor() * 86400.;
    let hours = |i: usize| (t[i] - t0) / 3600.;
    let sel = |f: &dyn Fn(usize) -> bool| -> Vec<usize> { (0..t.len()).filter(|&i| f(i)).collect() };
    let core_v = sel(&|i| core[i] == 1 && vert[i] == 1.);
    let core_o = sel(&|i| core[i] == 1 && vert[i] != 1.);
    let lowo = sel(&|i| low[i] == 1);
    let rej = sel(&|i| cand[i] == 1 && core[i] == 0);
    let layout = ArticleLayout::new(179.324, 11.)?;
    let mut fig = layout.figure(1., 82.)?;
    // (a) residual against time
    let all: Vec<usize> = [&core_v, &core_o, &lowo, &rej].iter().flat_map(|v| v.iter().copied()).collect();
    let (x0, x1) = all.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, &i| (a.0.min(hours(i)), a.1.max(hours(i))));
    let (x0, x1) = ((x0 * 4.).floor() / 4., (x1 * 4.).ceil() / 4.);
    let mut ax = Axes::new([x0, x1], [-3., 2.], "Time (UTC h)", r"$R - nU - r_{\mathrm{obs}}$ (km)");
    ax.xticks = nice_ticks(x0, x1, 4);
    ax.yticks = vec![-3., -2., -1., 0., 1., 2.];
    let mut p = Panel::new(Rect::new(18., 22., 66., 46.), ax);
    let mut l = Line::new(vec![[x0, delta], [x1, delta]], "#555555");
    l.dash = Some("4 2".into());
    l.width_pt = 0.8;
    p.push(Layer::Line(l));
    let pts = |ix: &[usize], f: &dyn Fn(usize) -> [f64; 2]| -> Vec<[f64; 2]> { ix.iter().map(|&i| f(i)).collect() };
    let a_v = pts(&core_v, &|i| [hours(i), res[i]]);
    let a_o = pts(&core_o, &|i| [hours(i), res[i]]);
    let a_l = pts(&lowo, &|i| [hours(i), res[i]]);
    let a_r = pts(&rej, &|i| [hours(i), res[i]]);
    let mut groups = vec![
        MarkerGroup { label: "vertical", points: &a_v, style: MarkerStyle { shape: MarkerShape::Circle, size_pt: 5., color: rgb(0) } },
        MarkerGroup { label: r"$75^\circ$ beam", points: &a_o, style: MarkerStyle { shape: MarkerShape::Diamond, size_pt: 5., color: rgb(1) } },
        MarkerGroup { label: "below 450 km", points: &a_l, style: MarkerStyle { shape: MarkerShape::Triangle, size_pt: 5., color: rgb(2) } },
    ];
    if !a_r.is_empty() {
        groups.push(MarkerGroup { label: "outliers", points: &a_r, style: MarkerStyle { shape: MarkerShape::Square, size_pt: 4.5, color: rgb(3) } });
    }
    let mut leg = p.marker_groups(&groups)?;
    leg.position = LegendPosition::OutsideAboveCenter;
    leg.columns = 2;
    p.legend = Some(leg);
    fig.panels.push(p);
    // (b) range rate
    let both: Vec<usize> = [&core_v, &core_o, &lowo].iter().flat_map(|v| v.iter().copied()).collect();
    let m = both.iter().map(|&i| rate[i].abs().max(rpred[i].abs())).fold(0., f64::max);
    let lim = ((m * 1.1) * 2.).ceil() / 2.;
    let mut ax = Axes::new([-lim, lim], [-lim, lim], r"Predicted $\dot R$ (km/s)", r"Measured $\dot r$ (km/s)");
    ax.xticks = nice_ticks(-lim, lim, 4);
    ax.yticks = ax.xticks.clone();
    let mut p = Panel::new(Rect::new(108., 22., 46., 46.), ax);
    let mut l = Line::new(vec![[-lim, -lim], [lim, lim]], "#555555");
    l.dash = Some("4 2".into());
    l.width_pt = 0.8;
    p.push(Layer::Line(l));
    let b_v = pts(&core_v, &|i| [rpred[i], rate[i]]);
    let b_o = pts(&core_o, &|i| [rpred[i], rate[i]]);
    let b_l = pts(&lowo, &|i| [rpred[i], rate[i]]);
    p.marker_groups(&[
        MarkerGroup { label: "vertical", points: &b_v, style: MarkerStyle { shape: MarkerShape::Circle, size_pt: 5., color: rgb(0) } },
        MarkerGroup { label: r"$75^\circ$ beam", points: &b_o, style: MarkerStyle { shape: MarkerShape::Diamond, size_pt: 5., color: rgb(1) } },
        MarkerGroup { label: "below 450 km", points: &b_l, style: MarkerStyle { shape: MarkerShape::Triangle, size_pt: 5., color: rgb(2) } },
    ])?;
    fig.panels.push(p);
    fig.labels.push(Label::new("(a)", 6., 20.));
    fig.labels.push(Label::new("(b)", 96., 20.));
    fig.save(out)?;
    Ok(())
}

fn prof(input: &str, out: &str, offset: f64, bg_fmin: f64) -> Result<()> {
    let h = hdf5::File::open(input)?;
    let s = h.dataset("normalized_spectrum")?.read_raw::<f32>()?;
    let r = h.dataset("range_km")?.read_raw::<f64>()?;
    let f = h.dataset("doppler_hz")?.read_raw::<f64>()?;
    let bel = h.dataset("beam_elevation_deg")?.read_raw::<f64>()?;
    let nw = h.dataset("time_unix_s")?.read_raw::<f64>()?.len();
    let (nb, ng, nf) = (bel.len(), r.len(), f.len());
    ensure!(s.len() == nb * nw * ng * nf, "shape");
    let out_bins: Vec<usize> = (0..nf).filter(|&k| f[k].abs() > bg_fmin).collect();
    ensure!(out_bins.len() >= 4, "too few bins beyond --bg-fmin");
    let layout = ArticleLayout::new(179.324, 11.)?;
    let mut fig = layout.figure(1., 68.)?;
    let (amin, amax) = (60., 170.);
    // Profiles per beam.
    let mut curves = vec![];
    let mut xmax = 0f64;
    for b in 0..nb {
        let (mut narrow, mut broad) = (vec![], vec![]);
        for g in 0..ng {
            let (mut sn, mut sb, mut n) = (0., 0., 0.);
            for w in 0..nw {
                let cell = &s[((b * nw + w) * ng + g) * nf..((b * nw + w) * ng + g + 1) * nf];
                if !cell[0].is_finite() {
                    continue;
                }
                let mut v: Vec<f64> = out_bins.iter().map(|&k| cell[k] as f64).collect();
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let m = v[v.len() / 2];
                let mean = cell.iter().map(|&x| x as f64).sum::<f64>() / nf as f64;
                sn += mean - m;
                sb += m;
                n += 1.;
            }
            let a = altitude(r[g] + offset, bel[b]);
            if n > 0. && a >= amin && a <= amax {
                // The Doppler-confined part is shown ten times enlarged.
                narrow.push([10. * sn / n, a]);
                broad.push([sb / n, a]);
                xmax = xmax.max(10. * sn / n).max(sb / n);
            }
        }
        curves.push((narrow, broad));
    }
    let xmax = (xmax * 1.1 * 20.).ceil() / 20.;
    for b in 0..nb {
        let x = 18. + b as f64 * 74.;
        let xl = if bel[b] > 89. { "SNR, vertical beam".to_string() } else { format!(r"SNR, ${:.0}^\circ$ elevation beam", bel[b]) };
        let mut ax = Axes::new([-0.02, xmax], [amin, amax], xl, if b == 0 { "Altitude (km)" } else { "" });
        ax.xticks = nice_ticks(0., xmax, 3);
        ax.yticks = if b == 0 { nice_ticks(amin, amax, 5) } else { vec![] };
        let mut p = Panel::new(Rect::new(x, 18., 62., 36.), ax);
        let (n, br) = &curves[b];
        p.plot(n.clone(), r"Doppler-confined $\times 10$");
        p.plot(br.clone(), "broad");
        if b > 0 {
            p.legend = None;
        } else if let Some(l) = p.legend.as_mut() {
            l.position = LegendPosition::OutsideAboveCenter;
            l.columns = 2;
        }
        fig.panels.push(p);
        fig.labels.push(Label::new(if b == 0 { "(a)" } else { "(b)" }, x - 12., 16.));
    }
    fig.save(out)?;
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = env::args().collect();
    ensure!(a.len() >= 4, "plot-memo cal CAL.h5 OUT | plot-memo prof RD.h5 OUT --offset KM [--bg-fmin HZ]");
    match a[1].as_str() {
        "cal" => cal(&a[2], &a[3]),
        "prof" => {
            let (mut offset, mut bg) = (f64::NAN, 250.);
            let mut i = 4;
            while i + 1 < a.len() {
                let v: f64 = a[i + 1].parse()?;
                match a[i].as_str() {
                    "--offset" => offset = v,
                    "--bg-fmin" => bg = v,
                    o => bail!("unknown option {o}"),
                }
                i += 2;
            }
            ensure!(offset.is_finite(), "--offset is required");
            prof(&a[2], &a[3], offset, bg)
        }
        o => bail!("unknown figure {o}"),
    }
}
