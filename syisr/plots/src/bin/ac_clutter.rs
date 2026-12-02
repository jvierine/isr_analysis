//! ac_clutter CAMPAIGN_ROOT OUT_PREFIX DWELL_ID...
//!
//! Ground-clutter check for alternating-code dwells. From the raw receive
//! windows of complete 64-code cycles (the decoder's selection), per sample
//! delay: the total power <|x|^2>, the coherent (stationary) power
//! |<x>_code|^2 averaged over the 64 code phases, and the same coherent power
//! after removing the per-code mean over the dwell (expected at the
//! 1/(N per code) noise level). Powers are averaged over the listed dwells.
//! The decoder's flagged clutter samples (`ground_samples` in each decoded
//! dwell, plus its 10-sample margin) and the delay of the first decoded gate
//! cell are marked. Delay is from transmission start; equivalent one-way range
//! is c t / 2 (the 640 us coded pulse spreads each sample over 96 km).
use anyhow::{ensure, Context, Result};
use rustplotlib::*;
use std::io::{BufReader, Seek, SeekFrom};
use std::path::Path;
use syisr_ac::campaign::{self, Campaign};

const SAMPLE_S: f64 = 1e-5;
const FIRST_S: f64 = 667e-6;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 4, "ac_clutter CAMPAIGN_ROOT OUT_PREFIX DWELL_ID...");
    let root = Path::new(&a[1]);
    let out = &a[2];
    let c: Campaign = campaign::load(&root.join("campaign.h5"))?;
    let ids: Vec<usize> = a[3..].iter().map(|s| s.parse()).collect::<Result<_, _>>()?;
    let mut total: Vec<f64> = vec![];
    let mut coherent: Vec<f64> = vec![];
    let mut floor: Vec<f64> = vec![];
    let mut ground: Vec<usize> = vec![];
    let mut used = 0usize;
    let mut first_gate_delay = f64::NAN;
    for id in &ids {
        let d = c.dwells.get(*id).context("dwell id")?;
        let mut frames = vec![];
        for s in &d.spans {
            let mut f = BufReader::new(std::fs::File::open(&s.file)?);
            f.seek(SeekFrom::Start(s.offset))?;
            for _ in 0..s.pulses {
                frames.push(syisr_ac::reader::read_frame(&mut f)?.context("EOF")?);
            }
        }
        let Some(first) = frames.iter().position(|f| f.header.little_code == 0) else { continue };
        let np = (frames.len() - first) / 64 * 64;
        if np < 64 * 4 {
            continue;
        }
        let frames = &frames[first..first + np];
        let n = frames[0].iq.len();
        if total.is_empty() {
            total = vec![0.; n];
            coherent = vec![0.; n];
            floor = vec![0.; n];
        }
        ensure!(total.len() == n, "receive window length differs");
        let per = (np / 64) as f64;
        for k in 0..n {
            let mut t = 0.;
            let (mut coh, mut res) = (0., 0.);
            for code in 0..64 {
                let mut sum = num_complex::Complex64::default();
                let mut e = 0.;
                for p in (code..np).step_by(64) {
                    let x = frames[p].iq[k];
                    let v = num_complex::Complex64::new(x.re as f64, x.im as f64);
                    sum += v;
                    e += v.norm_sqr();
                }
                t += e;
                let mean = sum / per;
                coh += mean.norm_sqr();
                // Expected |mean|^2 of pure noise is variance / N per code.
                res += (e / per - mean.norm_sqr()).max(0.) / per;
            }
            total[k] += t / np as f64;
            coherent[k] += coh / 64.;
            floor[k] += res / 64.;
        }
        let decoded = root.join("decoded").join(format!("{id:06}.h5"));
        if let Ok(p) = campaign::load::<syisr_ac::decode::ProductDwell>(&decoded) {
            for g in p.ground_samples {
                if !ground.contains(&g) {
                    ground.push(g);
                }
            }
            if first_gate_delay.is_nan() {
                first_gate_delay = 2. * p.ranges[0] / 299792.458;
            }
        }
        used += 1;
    }
    ensure!(used > 0, "no usable dwells");
    for v in [&mut total, &mut coherent, &mut floor] {
        for x in v.iter_mut() {
            *x /= used as f64;
        }
    }
    ground.sort();
    let n = total.len();
    let delay_us: Vec<f64> = (0..n).map(|k| (FIRST_S + k as f64 * SAMPLE_S) * 1e6).collect();
    let reference = {
        let mut q: Vec<f64> = total[1200..1250.min(n)].to_vec();
        q.sort_by(|x, y| x.total_cmp(y));
        q[q.len() / 2]
    };
    let db = |v: &[f64]| -> Vec<[f64; 2]> {
        delay_us.iter().zip(v).filter(|(_, y)| **y > 0.).map(|(x, y)| [*x, 10. * (y / reference).log10()]).collect()
    };
    let h = hdf5::File::create(format!("{out}.h5"))?;
    let w = |name: &str, v: &[f64]| -> Result<()> {
        h.new_dataset_builder().with_data(v).create(name)?;
        Ok(())
    };
    w("delay_us", &delay_us)?;
    w("total_power_adu2", &total)?;
    w("coherent_power_adu2", &coherent)?;
    w("coherent_noise_expectation_adu2", &floor)?;
    let gs: Vec<f64> = ground.iter().map(|g| *g as f64).collect();
    w("decoder_ground_samples", &gs)?;
    h.new_attr::<f64>().shape(()).create("first_decoded_gate_delay_us")?.write_scalar(&(first_gate_delay * 1e6))?;
    h.new_attr::<f64>().shape(()).create("dwells")?.write_scalar(&(used as f64))?;

    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.height_mm = 90.;
    let xmax = delay_us[n - 1];
    let mut ax = Axes::new(
        [600., 3500f64.min(xmax)],
        [-30., 70.],
        r"$\text{delay from transmission}\;[\mu\mathrm{s}]$",
        r"$\text{power relative to far-range noise}\;[\mathrm{dB}]$",
    );
    ax.secondary_x = None;
    let mut p = Panel::new(Rect::new(22., 6., 150., 62.), ax);
    p.plot(db(&total), "total power");
    p.plot(db(&coherent), "coherent (stationary) power");
    p.plot(db(&floor), "noise expectation of the coherent estimate");
    // Excluded samples = flagged samples + SYISR_CLUTTER_MARGIN (default 2, as
    // in syisr_joint); a native gate cell i uses samples 2i .. 2i+63.
    let margin: usize = std::env::var("SYISR_CLUTTER_MARGIN").ok().map(|v| v.parse().expect("integer")).unwrap_or(2);
    if let Some(hi) = ground.last() {
        let last = (*hi + margin).min(n - 1);
        p.plot(vec![[delay_us[last], -30.], [delay_us[last], 70.]], &format!("end of clutter samples (+{margin} margin)"));
        let clean_cell = last / 2 + 1;
        let x = (FIRST_S + 2. * clean_cell as f64 * SAMPLE_S) * 1e6;
        p.plot(vec![[x, -30.], [x, 70.]], "first gate cell clear of clutter samples");
        h.new_attr::<f64>().shape(()).create("first_clutter_free_gate_cell")?.write_scalar(&(clean_cell as f64))?;
    }
    f.panels.push(p);
    for ext in ["png", "svg"] {
        f.save(format!("{out}.{ext}"))?;
    }
    println!(
        "{used} dwells; decoder clutter samples {:?}; first gate delay {:.1} us",
        ground,
        first_gate_delay * 1e6
    );
    Ok(())
}
