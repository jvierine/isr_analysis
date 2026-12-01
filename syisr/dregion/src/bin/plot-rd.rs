//! Range-Doppler animation of background-removed spectra from syisr-dregion-rd.
//!
//!   plot-rd IN.h5 OUT_PREFIX [--rmin KM] [--rmax KM] [--fmax HZ] [--vmax X]
//!           [--fps F] [--frame J] [--stills 1] [--bg-fmin HZ] [--beam B]
//!
//! Left: (S - N(f)) / mean N per range gate and Doppler bin, minus a per-gate
//! baseline: the median over Doppler bins with |f| > --bg-fmin (default 250 Hz;
//! 0 disables). This removes anything flat across the Doppler window, including
//! broad E-region incoherent scatter near 100 km; use --bg-fmin 0 to keep it. Right: the
//! Doppler-integrated SNR profile. One frame per averaging window. Writes
//! OUT_PREFIX.mp4 and OUT_PREFIX-frameJ.png for one frame (default the first);
//! with --stills 1, writes a PNG for every frame and no movie. The vertical
//! axis is altitude over a spherical Earth from the beam elevation (--alt 0
//! plots range instead); --rmin/--rmax apply to that axis. --db 1 shows both
//! panels in dB (floor --vmin dB, default -20), for ranges that include the
//! much stronger tropospheric echoes. --beam selects the pointing direction
//! (index into beam_azimuth_deg/beam_elevation_deg, default 0); windows
//! without data for that beam are skipped. --range-offset KM is added to all
//! ranges before the altitude conversion (calibration); --label 0 omits the
//! time/pointing line for figures embedded in documents. An OUT_PREFIX ending
//! in .pdf, .png or .svg writes only the --frame still to that file.
use anyhow::{bail, ensure, Result};
use chrono::DateTime;
use rustplotlib::*;
use std::env;

fn edges(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    (0..=n)
        .map(|i| match i {
            0 => x[0] - (x[1] - x[0]) / 2.,
            i if i == n => x[n - 1] + (x[n - 1] - x[n - 2]) / 2.,
            i => (x[i - 1] + x[i]) / 2.,
        })
        .collect()
}

fn nice_ticks(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    let raw = (hi - lo) / n as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1., 2., 2.5, 5., 10.].iter().map(|m| m * mag).find(|s| *s >= raw).unwrap();
    ((lo / step).ceil() as i64..=(hi / step).floor() as i64).map(|k| k as f64 * step).collect()
}

fn main() -> Result<()> {
    let a: Vec<String> = env::args().collect();
    ensure!(a.len() >= 3, "plot-rd IN.h5 OUT_PREFIX [--rmin KM] [--rmax KM] [--fmax HZ] [--vmax X] [--fps F] [--frame J]");
    let (mut rmin, mut rmax, mut fmax, mut vmax, mut fps, mut still) = (50., 130., f64::INFINITY, f64::NAN, 4., 0usize);
    let mut stills = false;
    let mut bg_fmin = 250.;
    let mut alt = true;
    let mut db = false;
    let mut vmin = -20.;
    let mut beam = 0usize;
    let mut range_offset = 0.;
    let mut label = true;
    let mut i = 3;
    while i + 1 < a.len() {
        let v: f64 = a[i + 1].parse()?;
        match a[i].as_str() {
            "--rmin" => rmin = v,
            "--rmax" => rmax = v,
            "--fmax" => fmax = v,
            "--vmax" => vmax = v,
            "--fps" => fps = v,
            "--frame" => still = v as usize,
            "--stills" => stills = v != 0.,
            "--bg-fmin" => bg_fmin = v,
            "--alt" => alt = v != 0.,
            "--db" => db = v != 0.,
            "--vmin" => vmin = v,
            "--beam" => beam = v as usize,
            "--range-offset" => range_offset = v,
            "--label" => label = v != 0.,
            o => bail!("unknown option {o}"),
        }
        i += 2;
    }
    let h = hdf5::File::open(&a[1])?;
    let all = h.dataset("normalized_spectrum")?.read_raw::<f32>()?;
    let t_all = h.dataset("time_unix_s")?.read_raw::<f64>()?;
    let baz = h.dataset("beam_azimuth_deg")?.read_raw::<f64>()?;
    let bel = h.dataset("beam_elevation_deg")?.read_raw::<f64>()?;
    ensure!(beam < baz.len(), "beam {beam} not in file ({} beams)", baz.len());
    let (az, el) = (baz[beam], bel[beam]);
    let mut r = h.dataset("range_km")?.read_raw::<f64>()?;
    r.iter_mut().for_each(|x| *x += range_offset);
    if alt {
        const RE: f64 = 6371.;
        let se = el.to_radians().sin();
        r.iter_mut().for_each(|x| *x = (RE * RE + *x * *x + 2. * RE * *x * se).sqrt() - RE);
    }
    let ylabel = if alt { "Altitude (km)" } else { "Range (km)" };
    let f = h.dataset("doppler_hz")?.read_raw::<f64>()?;
    let avg: f64 = h.attr("average_s")?.read_scalar()?;
    let (ng, nf) = (r.len(), f.len());
    let nw_all = t_all.len();
    ensure!(all.len() == baz.len() * nw_all * ng * nf, "shape");
    let cube = &all[beam * nw_all * ng * nf..(beam + 1) * nw_all * ng * nf];
    // Keep only windows that have data for this beam.
    let keep: Vec<usize> = (0..nw_all).filter(|&w| cube[w * ng * nf..(w + 1) * ng * nf].iter().any(|x| x.is_finite())).collect();
    ensure!(!keep.is_empty(), "no data for beam {beam}");
    let t: Vec<f64> = keep.iter().map(|&w| t_all[w]).collect();
    let mut s: Vec<f32> = keep.iter().flat_map(|&w| cube[w * ng * nf..(w + 1) * ng * nf].iter().copied()).collect();
    let nw = t.len();
    if bg_fmin > 0. {
        let out: Vec<usize> = (0..nf).filter(|&k| f[k].abs() > bg_fmin).collect();
        ensure!(out.len() >= 4, "too few Doppler bins beyond --bg-fmin");
        for cell in s.chunks_mut(nf) {
            let mut v: Vec<f32> = out.iter().map(|&k| cell[k]).filter(|x| x.is_finite()).collect();
            if v.is_empty() {
                continue;
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let m = v[v.len() / 2];
            cell.iter_mut().for_each(|x| *x -= m);
        }
    }
    let rows: Vec<usize> = (0..ng).filter(|&g| r[g] >= rmin && r[g] <= rmax).collect();
    let cols: Vec<usize> = (0..nf).filter(|&k| f[k].abs() <= fmax).collect();
    ensure!(rows.len() > 1 && cols.len() > 1, "empty plot domain");
    let rr: Vec<f64> = rows.iter().map(|&g| r[g]).collect();
    let ff: Vec<f64> = cols.iter().map(|&k| f[k]).collect();
    // Doppler-integrated SNR uses the full band, not only the displayed part.
    let prof = |w: usize, g: usize| {
        let p = s[(w * ng + g) * nf..(w * ng + g + 1) * nf].iter().map(|&v| v as f64).sum::<f64>() / nf as f64;
        if db { 10. * p.max(1e-12).log10() } else { p }
    };
    let cval = |x: f32| -> f64 {
        let x = x as f64;
        if !db { x } else if x.is_finite() { 10. * x.max(1e-12).log10() } else { f64::NAN }
    };
    if vmax.is_nan() {
        let mut all = vec![];
        for w in 0..nw {
            for &g in &rows {
                for &k in &cols {
                    let v = cval(s[(w * ng + g) * nf + k]);
                    if v.is_finite() {
                        all.push(v);
                    }
                }
            }
        }
        all.sort_by(|a, b| a.partial_cmp(b).unwrap());
        vmax = all[(all.len() as f64 * 0.995) as usize];
    }
    let lo = if db { vmin } else { 0. };
    let rng = [lo, vmax];
    let mut pmax = f64::NEG_INFINITY;
    for w in 0..nw {
        for &g in &rows {
            let p = prof(w, g);
            if p.is_finite() {
                pmax = pmax.max(p);
            }
        }
    }
    let pmax = if db { pmax + 2. } else { pmax * 1.05 };
    let build = |w: usize| -> Result<Figure> {
        let layout = ArticleLayout::new(179.324, 11.)?;
        let mut fig = layout.figure(1., 124.)?;
        let sc = fig.scale(Scale::new(rng, Normalization::Linear, ColorMap::sequential())?);
        let mut v = Vec::with_capacity(rows.len() * cols.len());
        for &g in &rows {
            for &k in &cols {
                let x = cval(s[(w * ng + g) * nf + k]);
                v.push(if x.is_finite() { x.max(lo) } else { f64::NAN });
            }
        }
        let mut ax = Axes::new([ff[0], ff[ff.len() - 1]], [rr[0], rr[rr.len() - 1]], "Doppler (Hz)", ylabel);
        ax.xticks = nice_ticks(ff[0], ff[ff.len() - 1], 5);
        ax.yticks = nice_ticks(rr[0], rr[rr.len() - 1], 5);
        let mut p = Panel::new(Rect::new(19., 10., 105., 80.), ax);
        p.push(Layer::Pcolormesh(Field::new(edges(&ff), edges(&rr), v, sc)?));
        fig.panels.push(p);
        let pts: Vec<[f64; 2]> = rows.iter().map(|&g| [prof(w, g).max(lo), r[g]]).filter(|q| q[0].is_finite()).collect();
        let mut ax2 = Axes::new([lo, pmax], [rr[0], rr[rr.len() - 1]], if db { "SNR (dB)" } else { "SNR" }, "");
        ax2.xticks = nice_ticks(lo, pmax, 2);
        ax2.yticks = vec![];
        let mut p2 = Panel::new(Rect::new(130., 10., 30., 80.), ax2);
        p2.push(Layer::Line(Line::series(pts, 0)));
        fig.panels.push(p2);
        let mut cb = Colorbar::new(Rect::new(22., 104., 99., 2.), sc, if db { "SNR per Doppler bin (dB)" } else { "SNR per Doppler bin" }, nice_ticks(lo, vmax, 4));
        cb.horizontal = true;
        fig.colorbars.push(cb);
        let t0 = DateTime::from_timestamp((t[w] - avg / 2.) as i64, 0).unwrap();
        let t1 = DateTime::from_timestamp((t[w] + avg / 2.) as i64, 0).unwrap();
        if label { fig.labels.push(Label::new(
            format!("{}--{} UTC, {}", t0.format("%Y-%m-%d %H:%M"), t1.format("%H:%M"), if el > 89. { "vertical".to_string() } else { format!("az {az:.0}°, el {el:.0}°") }),
            72.,
            4.,
        )); }
        Ok(fig)
    };
    // OUT_PREFIX ending in .pdf/.png/.svg: write only the --frame still there.
    if [".pdf", ".png", ".svg"].iter().any(|e| a[2].ends_with(e)) {
        build(still.min(nw - 1))?.save(&a[2])?;
        return Ok(());
    }
    if stills {
        for w in 0..nw {
            build(w)?.save(&format!("{}-frame{w:03}.png", a[2]))?;
        }
        return Ok(());
    }
    let still = still.min(nw - 1);
    let fig = build(still)?;
    fig.save(&format!("{}-frame{still}.png", a[2]))?;
    let mut anim = AnimationWriter::new(
        format!("{}.mp4", a[2]),
        AnimationOptions { width_px: 1920, height_px: 1200, input_fps: fps, output_fps: 24., ..Default::default() },
    )?;
    for w in 0..nw {
        anim.push(&build(w)?)?;
    }
    anim.finish()?;
    eprintln!("{} frames", nw);
    Ok(())
}
