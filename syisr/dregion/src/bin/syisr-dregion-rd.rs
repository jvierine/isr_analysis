//! Pulse-to-pulse range-Doppler spectra of SYISR D-region recordings.
//!
//!   syisr-dregion-rd OUT.h5 --pw US [--nfft N] [--avg S] [--gate-us US]
//!       [--clean-from KM] [--noise KM KM] [--thresh SIGMA] FILE...
//!
//! Only frames whose pulse width equals --pw are used (interleaved long-pulse
//! frames are skipped). Each pulse is matched filtered with the Barker (or
//! uncoded) code implied by the header at every sample lag. Runs of N
//! consecutive pulses with spacing equal to the IPP (25 us clock tolerance)
//! form one Doppler block; a gap restarts the block. Each lag is Hann
//! windowed and Fourier transformed over pulses; spectra of the lags inside a
//! --gate-us range gate are averaged.
//!
//! Hard-target rejection (meteors, satellites, aliased space objects): for
//! each file and gate beyond --clean-from, block powers are compared with the
//! gate's median plus --thresh robust standard deviations (1.4826 MAD).
//! Flagged cells are dilated by +-2 gates and +-1 block; cells exceeding 100
//! sigma are dilated by the full code length to cover range sidelobes. A block
//! with more than 20 percent of its gates flagged is dropped entirely.
//!
//! Beams: frames are grouped by pointing direction (all elevations above 89
//! degrees count as vertical). A pointing change restarts the Doppler block,
//! rejection statistics are computed per beam, and every output array has a
//! leading beam dimension; windows with no data for a beam are NaN.
//!
//! Background: the per-window noise spectrum N(f) is the median over gates in
//! the --noise range window; the stored normalized spectrum is
//! (S(r,f) - N(f)) / mean_f N(f). No hardware delay, Doppler-sign or absolute
//! calibration is applied.
use anyhow::{bail, ensure, Result};
use num_complex::Complex32;
use rayon::prelude::*;
use rustfft::FftPlanner;
use std::collections::BTreeMap;
use std::{env, fs::File};
use syisr_dregion::*;

const C: f64 = 299_792_458.;

struct Cfg {
    pw: f64,
    nfft: usize,
    avg: f64,
    gate_us: f64,
    clean_from_km: f64,
    thresh: f64,
}

#[derive(Clone)]
struct Acc {
    spec: Vec<f64>, // gate-major [g][f]
    n: Vec<u64>,    // accepted blocks per gate
    blocks: u64,
    t_sum: f64,
}

struct Geometry {
    h: Header,
    taps: Vec<f32>,
    sub: usize,
    ngate: usize,
}

struct FileOut {
    windows: BTreeMap<(Beam, i64), Acc>,
    geom: Option<(Header, usize, usize)>,
    blocks: u64,
    rejected_cells: u64,
    rejected_blocks: u64,
    gaps: u64,
    frames: u64,
    skipped_frames: u64,
    lost_bytes: u64,
}

/// Pointing key in 0.1 degree units; vertical beams share one key.
type Beam = (i32, i32);
fn beam_of(h: &Header) -> Beam {
    if h.elevation_deg > 89. {
        (0, 900)
    } else {
        ((h.azimuth_deg * 10.).round() as i32, (h.elevation_deg * 10.).round() as i32)
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn process(path: &str, c: &Cfg) -> Result<FileOut> {
    let mut w = FrameWalker::new(File::open(path)?);
    let mut fft = FftPlanner::<f32>::new();
    let fwd = fft.plan_fft_forward(c.nfft);
    let hann: Vec<f32> = (0..c.nfft)
        .map(|i| (0.5 - 0.5 * (2. * std::f64::consts::PI * i as f64 / c.nfft as f64).cos()) as f32)
        .collect();
    let mut geom: Option<Geometry> = None;
    let (mut pulses, mut y) = (vec![], vec![]);
    let mut block: Vec<Vec<Complex32>> = vec![]; // [pulse][lag]
    let mut block_t0 = 0.;
    let mut last_t = f64::NAN;
    // Per-block spectra kept for the whole file so thresholds use file statistics.
    let mut specs: Vec<(Beam, f64, Vec<f32>)> = vec![];
    let mut cur_beam: Option<Beam> = None;
    let (mut gaps, mut skipped) = (0u64, 0u64);
    while let Some((h, _spp)) = w.next(&mut pulses)? {
        if (h.pulse_width_us - c.pw).abs() > 0.5 {
            skipped += 1;
            continue;
        }
        if geom.is_none() {
            let taps = taps(&phase_code(h.chips())?, h.samples_per_baud());
            let sub = (c.gate_us * 1e-6 * h.sample_rate_hz).round().max(1.) as usize;
            ensure!(h.samples >= taps.len(), "pulse shorter than code");
            let ngate = (h.samples + 1 - taps.len()) / sub;
            geom = Some(Geometry { h: h.clone(), taps, sub, ngate });
        }
        let g = geom.as_ref().unwrap();
        ensure!(
            h.samples == g.h.samples && h.sample_rate_hz == g.h.sample_rate_hz && h.ipp_us == g.h.ipp_us,
            "{path}: D-region mode changed inside file"
        );
        let beam = beam_of(&h);
        if cur_beam != Some(beam) {
            block.clear();
            cur_beam = Some(beam);
        }
        for (k, p) in pulses.iter().enumerate() {
            let t = h.time_unix_s + k as f64 * h.ipp_us * 1e-6;
            if !block.is_empty() && ((t - last_t) * 1e6 - h.ipp_us).abs() > 30. {
                block.clear();
                gaps += 1;
            }
            last_t = t;
            matched_filter(p, &g.taps, &mut y);
            y.truncate(g.ngate * g.sub);
            if block.is_empty() {
                block_t0 = t;
            }
            block.push(y.clone());
            if block.len() == c.nfft {
                let mut s = vec![0f32; g.ngate * c.nfft];
                let mut col = vec![Complex32::new(0., 0.); c.nfft];
                for lag in 0..g.ngate * g.sub {
                    for (i, b) in block.iter().enumerate() {
                        col[i] = b[lag] * hann[i];
                    }
                    fwd.process(&mut col);
                    let gi = lag / g.sub;
                    for f in 0..c.nfft {
                        // fftshift: index 0 is the most negative frequency.
                        s[gi * c.nfft + (f + c.nfft / 2) % c.nfft] += col[f].norm_sqr() / g.sub as f32;
                    }
                }
                specs.push((beam, block_t0 + c.nfft as f64 * h.ipp_us * 0.5e-6, s));
                block.clear();
            }
        }
    }
    let mut out = FileOut {
        windows: BTreeMap::new(),
        geom: geom.as_ref().map(|g| (g.h.clone(), g.sub, g.ngate)),
        blocks: specs.len() as u64,
        rejected_cells: 0,
        rejected_blocks: 0,
        gaps,
        frames: w.frames,
        skipped_frames: skipped,
        lost_bytes: w.lost_bytes,
    };
    let Some(g) = geom else { return Ok(out) };
    let nb = specs.len();
    if nb == 0 {
        return Ok(out);
    }
    let nf = c.nfft;
    let range_km = |gi: usize| C / 2. * (g.h.gate_front_us * 1e-6 + (gi * g.sub) as f64 / g.h.sample_rate_hz) / 1e3;
    let power: Vec<Vec<f64>> = specs
        .iter()
        .map(|(_, _, s)| (0..g.ngate).map(|gi| s[gi * nf..(gi + 1) * nf].iter().map(|&v| v as f64).sum()).collect())
        .collect();
    let mut flag = vec![vec![false; g.ngate]; nb];
    let code_gates = (g.taps.len() + g.sub - 1) / g.sub;
    let mut beams: Vec<Beam> = specs.iter().map(|x| x.0).collect();
    beams.sort();
    beams.dedup();
    for beam in beams {
        // Blocks of this beam, in time order; dilation in time stays within the beam.
        let idx: Vec<usize> = (0..nb).filter(|&b| specs[b].0 == beam).collect();
        let n = idx.len();
        for gi in (0..g.ngate).filter(|&gi| range_km(gi) >= c.clean_from_km) {
            let mut col: Vec<f64> = idx.iter().map(|&b| power[b][gi]).collect();
            let m = median(&mut col);
            let mut dev: Vec<f64> = idx.iter().map(|&b| (power[b][gi] - m).abs()).collect();
            let sig = 1.4826 * median(&mut dev);
            for j in 0..n {
                let z = (power[idx[j]][gi] - m) / sig.max(1e-30);
                if z > c.thresh {
                    let dg = if z > 100. { code_gates } else { 2 };
                    for jj in j.saturating_sub(1)..=(j + 1).min(n - 1) {
                        for gg in gi.saturating_sub(dg)..=(gi + dg).min(g.ngate - 1) {
                            flag[idx[jj]][gg] = true;
                        }
                    }
                }
            }
        }
    }
    for (b, (beam, t, s)) in specs.iter().enumerate() {
        let nflag = flag[b].iter().filter(|&&x| x).count();
        if nflag as f64 > 0.2 * g.ngate as f64 {
            out.rejected_blocks += 1;
            continue;
        }
        out.rejected_cells += nflag as u64;
        let key = (*beam, (t / c.avg).floor() as i64);
        let a = out.windows.entry(key).or_insert_with(|| Acc {
            spec: vec![0.; g.ngate * nf],
            n: vec![0; g.ngate],
            blocks: 0,
            t_sum: 0.,
        });
        a.blocks += 1;
        a.t_sum += t;
        for gi in 0..g.ngate {
            if flag[b][gi] {
                continue;
            }
            a.n[gi] += 1;
            for f in 0..nf {
                a.spec[gi * nf + f] += s[gi * nf + f] as f64;
            }
        }
    }
    Ok(out)
}

fn main() -> Result<()> {
    let a: Vec<String> = env::args().collect();
    ensure!(a.len() >= 4, "syisr-dregion-rd OUT.h5 --pw US [options] FILE...");
    let mut c = Cfg { pw: f64::NAN, nfft: 128, avg: 300., gate_us: f64::NAN, clean_from_km: 40., thresh: 6. };
    let (mut nlo, mut nhi) = (30., 50.);
    let mut files = vec![];
    let mut i = 2;
    while i < a.len() {
        let v = |j: usize| -> Result<f64> { Ok(a.get(i + j).ok_or_else(|| anyhow::anyhow!("missing value"))?.parse()?) };
        match a[i].as_str() {
            "--pw" => (c.pw, i) = (v(1)?, i + 1),
            "--nfft" => (c.nfft, i) = (v(1)? as usize, i + 1),
            "--avg" => (c.avg, i) = (v(1)?, i + 1),
            "--gate-us" => (c.gate_us, i) = (v(1)?, i + 1),
            "--clean-from" => (c.clean_from_km, i) = (v(1)?, i + 1),
            "--thresh" => (c.thresh, i) = (v(1)?, i + 1),
            "--noise" => {
                (nlo, nhi) = (v(1)?, v(2)?);
                i += 2
            }
            s if s.starts_with("--") => bail!("unknown option {s}"),
            s => files.push(s.to_string()),
        }
        i += 1;
    }
    ensure!(c.pw.is_finite() && c.gate_us.is_finite(), "--pw and --gate-us are required");
    let outs: Vec<FileOut> = files
        .par_iter()
        .map(|p| {
            let r = process(p, &c);
            match &r {
                Ok(o) => eprintln!(
                    "{p}: {} frames ({} other mode), {} blocks, {} gaps, {} rejected blocks, {} rejected cells, {} lost bytes",
                    o.frames, o.skipped_frames, o.blocks, o.gaps, o.rejected_blocks, o.rejected_cells, o.lost_bytes
                ),
                Err(e) => eprintln!("{p}: ERROR {e:#}"),
            }
            r
        })
        .collect::<Result<_>>()?;
    let (h0, sub, ngate) = outs
        .iter()
        .find_map(|o| o.geom.clone())
        .ok_or_else(|| anyhow::anyhow!("no frames with pulse width {}", c.pw))?;
    let mut merged: BTreeMap<(Beam, i64), Acc> = BTreeMap::new();
    for o in &outs {
        if let Some((h, s, n)) = &o.geom {
            ensure!(h.samples == h0.samples && *s == sub && *n == ngate, "files mix configurations");
        }
        for (k, w) in &o.windows {
            let m = merged.entry(*k).or_insert_with(|| Acc {
                spec: vec![0.; w.spec.len()],
                n: vec![0; ngate],
                blocks: 0,
                t_sum: 0.,
            });
            m.spec.iter_mut().zip(&w.spec).for_each(|(a, b)| *a += b);
            m.n.iter_mut().zip(&w.n).for_each(|(a, b)| *a += b);
            m.blocks += w.blocks;
            m.t_sum += w.t_sum;
        }
    }
    let nf = c.nfft;
    let ipp = h0.ipp_us * 1e-6;
    let freq: Vec<f64> = (0..nf).map(|f| (f as f64 - (nf / 2) as f64) / (nf as f64 * ipp)).collect();
    let range_km: Vec<f64> = (0..ngate)
        .map(|g| C / 2. * (h0.gate_front_us * 1e-6 + ((g * sub) as f64 + (sub as f64 - 1.) / 2.) / h0.sample_rate_hz) / 1e3)
        .collect();
    let noise_gates: Vec<usize> = (0..ngate).filter(|&g| range_km[g] >= nlo && range_km[g] <= nhi).collect();
    ensure!(!noise_gates.is_empty(), "no gates in noise window");
    let mut beams: Vec<Beam> = merged.keys().map(|k| k.0).collect();
    beams.sort();
    beams.dedup();
    let mut wins: Vec<i64> = merged.keys().map(|k| k.1).collect();
    wins.sort();
    wins.dedup();
    let (nbeam, nw) = (beams.len(), wins.len());
    let (mut spec, mut norm, mut noise, mut tc, mut nacc, mut nblk) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    let t: Vec<f64> = wins.iter().map(|&k| (k as f64 + 0.5) * c.avg).collect();
    let empty = Acc { spec: vec![0.; ngate * nf], n: vec![0; ngate], blocks: 0, t_sum: 0. };
    for (beam, k) in beams.iter().flat_map(|b| wins.iter().map(move |k| (*b, *k))) {
        let w = merged.get(&(beam, k)).unwrap_or(&empty);
        let mut s = vec![f32::NAN; ngate * nf];
        for g in 0..ngate {
            if w.n[g] > 0 {
                for f in 0..nf {
                    s[g * nf + f] = (w.spec[g * nf + f] / w.n[g] as f64) as f32;
                }
            }
        }
        let nz: Vec<f64> = (0..nf)
            .map(|f| {
                let mut v: Vec<f64> = noise_gates.iter().map(|&g| s[g * nf + f] as f64).filter(|x| x.is_finite()).collect();
                if v.is_empty() { f64::NAN } else { median(&mut v) }
            })
            .collect();
        let nmean = nz.iter().sum::<f64>() / nf as f64;
        norm.extend((0..ngate * nf).map(|i| ((s[i] as f64 - nz[i % nf]) / nmean) as f32));
        spec.extend(s);
        noise.extend(nz.iter().map(|&x| x as f32));
        tc.push(if w.blocks > 0 { w.t_sum / w.blocks as f64 } else { f64::NAN });
        nacc.extend(w.n.iter().copied());
        nblk.push(w.blocks);
    }
    let o = hdf5::File::create(&a[1])?;
    o.new_dataset::<f32>().shape([nbeam, nw, ngate, nf]).create("spectrum")?.write_raw(&spec)?;
    o.new_dataset::<f32>().shape([nbeam, nw, ngate, nf]).create("normalized_spectrum")?.write_raw(&norm)?;
    o.new_dataset::<f32>().shape([nbeam, nw, nf]).create("noise_spectrum")?.write_raw(&noise)?;
    o.new_dataset::<f64>().shape([nw]).create("time_unix_s")?.write_raw(&t)?;
    o.new_dataset::<f64>().shape([nbeam, nw]).create("mean_block_time_unix_s")?.write_raw(&tc)?;
    o.new_dataset::<u64>().shape([nbeam, nw, ngate]).create("accepted_blocks")?.write_raw(&nacc)?;
    o.new_dataset::<u64>().shape([nbeam, nw]).create("blocks")?.write_raw(&nblk)?;
    let baz: Vec<f64> = beams.iter().map(|b| b.0 as f64 / 10.).collect();
    let bel: Vec<f64> = beams.iter().map(|b| b.1 as f64 / 10.).collect();
    o.new_dataset::<f64>().shape([nbeam]).create("beam_azimuth_deg")?.write_raw(&baz)?;
    o.new_dataset::<f64>().shape([nbeam]).create("beam_elevation_deg")?.write_raw(&bel)?;
    o.new_dataset::<f64>().shape([ngate]).create("range_km")?.write_raw(&range_km)?;
    o.new_dataset::<f64>().shape([nf]).create("doppler_hz")?.write_raw(&freq)?;
    for (name, v) in [
        ("average_s", c.avg),
        ("nfft", nf as f64),
        ("ipp_us", h0.ipp_us),
        ("pulse_width_us", h0.pulse_width_us),
        ("baud_us", h0.baud_us),
        ("sample_rate_hz", h0.sample_rate_hz),
        ("gate_us", sub as f64 / h0.sample_rate_hz * 1e6),
        ("gate_front_us", h0.gate_front_us),
        ("samples_per_pulse", h0.samples as f64),
        ("reject_threshold_sigma", c.thresh),
        ("reject_from_km", c.clean_from_km),
        ("noise_from_km", nlo),
        ("noise_to_km", nhi),
    ] {
        o.new_attr::<f64>().create(name)?.write_scalar(&v)?;
    }
    let tot = |f: &dyn Fn(&FileOut) -> u64| outs.iter().map(f).sum::<u64>() as f64;
    for (name, v) in [
        ("total_frames", tot(&|o| o.frames)),
        ("other_mode_frames", tot(&|o| o.skipped_frames)),
        ("total_blocks", tot(&|o| o.blocks)),
        ("pulse_gaps", tot(&|o| o.gaps)),
        ("rejected_blocks", tot(&|o| o.rejected_blocks)),
        ("rejected_cells", tot(&|o| o.rejected_cells)),
        ("lost_bytes", tot(&|o| o.lost_bytes)),
    ] {
        o.new_attr::<f64>().create(name)?.write_scalar(&v)?;
    }
    eprintln!("wrote {nbeam} beams x {nw} windows x {ngate} gates x {nf} Doppler bins to {}", a[1]);
    Ok(())
}
