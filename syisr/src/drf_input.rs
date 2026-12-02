//! Receive windows from the 200 kHz complex64 `ionline-430` Digital RF channel
//! written by `ionline_drf` (430 MHz line of the wideband plasma-line receiver).
//!
//! Each pulse has a Digital Metadata record keyed by its UTC pulse sample
//! (200 kHz index) holding the raw 1024-byte header and the first/count of its
//! filtered output samples. Windows are cut to a common length starting at a
//! common delay after transmission, so the decoder sees fixed two-sample bauds
//! for the 10 us-baud, 320 us code (5 us sampling). Raw headers are parsed by
//! the ordinary SYISR parser; only the sample rate and count are replaced.
use crate::campaign::Dwell;
use crate::decode::{Layout, NL};
use crate::reader::{Frame, Header};
use anyhow::{ensure, Context, Result};
use chrono::{DateTime, Utc};
use num_complex::Complex32;
use std::path::{Path, PathBuf};

pub const OUTPUT_RATE: f64 = 200_000.;
pub const CHANNEL: &str = "ionline-430";

struct Record {
    pulse: u64,
    first: u64,
    count: u64,
    header: [u8; 1024],
}

fn channel_dir(root: &Path) -> PathBuf {
    if root.join("drf_properties.h5").is_file() {
        root.to_path_buf()
    } else {
        root.join(CHANNEL)
    }
}

fn records(meta: &Path, start: u64, end: u64) -> Result<Vec<Record>> {
    let rate = OUTPUT_RATE as u64;
    let mut out = Vec::new();
    let mut minute = start / rate / 60 * 60;
    while minute * rate < end {
        let hour = DateTime::<Utc>::from_timestamp((minute / 3600 * 3600) as i64, 0)
            .context("time outside calendar")?;
        let path = meta
            .join(hour.format("%Y-%m-%dT%H-%M-%S").to_string())
            .join(format!("pulse@{minute}.h5"));
        if path.is_file() {
            let f = hdf5::File::open(&path)?;
            for name in f.member_names()? {
                let pulse: u64 = name.parse()?;
                if !(start..end).contains(&pulse) {
                    continue;
                }
                let g = f.group(&name)?;
                let raw = g.dataset("raw_header")?.read_raw::<u8>()?;
                ensure!(raw.len() == 1024, "raw header length");
                out.push(Record {
                    pulse,
                    first: g.dataset("first_output_sample")?.read_scalar::<u64>()?,
                    count: g.dataset("output_samples")?.read_scalar::<u64>()?,
                    header: raw.try_into().unwrap(),
                });
            }
        }
        minute += 60;
    }
    out.sort_by_key(|r| r.pulse);
    Ok(out)
}

/// Runs of pulses with consecutive code phases at a constant spacing; the
/// decoder requires an unbroken 0..63 phase sequence.
pub struct Run {
    pub frames: Vec<Frame>,
    pub dwell: Dwell,
}

/// Read [start_unix, end_unix) and return the layout plus every consistent run,
/// each with its DC offset removed (`remove_dc_offset`).
pub fn read(root: &Path, start_unix: f64, end_unix: f64) -> Result<(Layout, Vec<Run>)> {
    read_cycle(root, start_unix, end_unix, 64)
}
/// As `read`, for a code cycle of `cycle` phases (64 strong, 32 weak subset).
pub fn read_cycle(root: &Path, start_unix: f64, end_unix: f64, cycle: u64) -> Result<(Layout, Vec<Run>)> {
    let ch = channel_dir(root);
    let start = (start_unix * OUTPUT_RATE).round() as u64;
    let end = (end_unix * OUTPUT_RATE).round() as u64;
    let recs = records(&ch.join("metadata"), start, end)?;
    ensure!(!recs.is_empty(), "no pulse metadata in the interval");
    let delay = recs[0].first - recs[0].pulse;
    ensure!(
        recs.iter().all(|r| r.first - r.pulse == delay),
        "receive-window delay changes within the interval"
    );
    let n = recs.iter().map(|r| r.count).min().unwrap() as usize;
    // Lag-product background from the last 50 lag-complete samples (far range).
    let layout = Layout {
        samples: n,
        sample_period_s: 1. / OUTPUT_RATE,
        first_sample_delay_s: delay as f64 / OUTPUT_RATE,
        quiet: (n - NL - 51, n - NL - 1),
    };
    let mut reader = rdigital_rf::Reader::open([&ch])?;
    let name = ch.file_name().unwrap().to_str().unwrap().to_owned();
    let mut runs: Vec<Run> = Vec::new();
    let mut current: Vec<Frame> = Vec::new();
    let mut last: Option<(u64, u64, u16)> = None; // pulse, spacing, phase
    let mut beam: Option<(u16, u16)> = None; // azimuth, elevation (raw)
    let flush = |frames: &mut Vec<Frame>, runs: &mut Vec<Run>| {
        if frames.is_empty() {
            return;
        }
        let h = &frames[0].header;
        let first_t = h.header_clock_unix_s - 28800.;
        let last_t = frames.last().unwrap().header.header_clock_unix_s - 28800.;
        runs.push(Run {
            dwell: Dwell {
                id: runs.len(),
                start: first_t,
                end: last_t,
                az: h.azimuth_deg(),
                el: h.elevation_deg(),
                az_raw: h.azimuth_raw,
                el_raw: h.elevation_raw,
                pulses: frames.len(),
                first_code: h.little_code,
                spans: vec![],
            },
            frames: std::mem::take(frames),
        });
    };
    for r in &recs {
        let mut header = Header::parse(&r.header)?;
        let block = reader
            .read_as::<Complex32>(&name, r.first..r.first + n as u64, 0)?
            .into_contiguous()
            .with_context(|| format!("incomplete window at sample {}", r.pulse))?;
        header.sample_rate_hz = OUTPUT_RATE;
        header.samples = n;
        let phase = header.little_code;
        // A run never spans a beam change (beam-swinging experiments).
        let this_beam = (header.azimuth_raw, header.elevation_raw);
        let consistent = beam.map_or(true, |b| b == this_beam)
            && match last {
                None => true,
                Some((p, spacing, ph)) => {
                    (phase as u64 == (ph as u64 + 1) % cycle) && (spacing == 0 || r.pulse - p == spacing)
                }
            };
        beam = Some(this_beam);
        if !consistent {
            flush(&mut current, &mut runs);
            last = None;
        }
        let spacing = match last {
            Some((p, 0, _)) => r.pulse - p,
            Some((_, s, _)) => s,
            None => 0,
        };
        last = Some((r.pulse, spacing, phase));
        current.push(Frame { header, iq: block });
    }
    flush(&mut current, &mut runs);
    for run in &mut runs {
        remove_dc_offset(&mut run.frames, DC_HALF_WIDTH_PULSES);
    }
    Ok((layout, runs))
}

/// Half width (pulses) of the running mean used for DC-offset removal: 0.5 s.
pub const DC_HALF_WIDTH_PULSES: usize = 50;

/// Subtract a constant complex offset at the channel centre (observed
/// 2026-12-02: phase-coherent from pulse to pulse within 0.05 Hz, equal at all
/// ranges, about -23 dB of the noise). For each pulse the offset is the mean
/// over all receive-window samples of the pulses within +-`half` of it in the
/// same run. Incoherent scatter averages to zero over these alternating-code
/// pulses, so the estimate removes the offset, not the ion line; its own noise
/// is about 1/(samples x pulses) of the noise power.
pub fn remove_dc_offset(frames: &mut [Frame], half: usize) {
    let mut iq: Vec<&mut Vec<Complex32>> = frames.iter_mut().map(|f| &mut f.iq).collect();
    subtract_running_mean(&mut iq, half);
}

fn subtract_running_mean(pulses: &mut [&mut Vec<Complex32>], half: usize) {
    use num_complex::Complex64;
    let np = pulses.len();
    let means: Vec<Complex64> = pulses
        .iter()
        .map(|x| {
            x.iter()
                .map(|v| Complex64::new(v.re as f64, v.im as f64))
                .sum::<Complex64>()
                / x.len().max(1) as f64
        })
        .collect();
    let mut prefix = vec![Complex64::default(); np + 1];
    for p in 0..np {
        prefix[p + 1] = prefix[p] + means[p];
    }
    for (p, x) in pulses.iter_mut().enumerate() {
        let (lo, hi) = (p.saturating_sub(half), (p + half + 1).min(np));
        let m = (prefix[hi] - prefix[lo]) / (hi - lo) as f64;
        let m = Complex32::new(m.re as f32, m.im as f32);
        for v in x.iter_mut() {
            *v -= m;
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn running_mean_removes_offset_and_keeps_noise_power() {
        let mut s = 12345u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f64 / (1u64 << 31) as f64 - 0.5) as f32
        };
        let offset = Complex32::new(0.03, -0.02);
        let mut iq: Vec<Vec<Complex32>> = (0..200)
            .map(|_| (0..1000).map(|_| Complex32::new(rnd(), rnd()) + offset).collect())
            .collect();
        let power = |x: &Vec<Vec<Complex32>>| x.iter().flatten().map(|v| v.norm_sqr()).sum::<f32>();
        let mean = |x: &Vec<Vec<Complex32>>| {
            x.iter().flatten().sum::<Complex32>() / (x.len() * x[0].len()) as f32
        };
        let noise = power(&iq) - (iq.len() * iq[0].len()) as f32 * offset.norm_sqr();
        let mut refs: Vec<&mut Vec<Complex32>> = iq.iter_mut().collect();
        subtract_running_mean(&mut refs, DC_HALF_WIDTH_PULSES);
        assert!(mean(&iq).norm() < 1e-3);
        assert!((power(&iq) - noise).abs() / noise < 0.01);
    }
}
