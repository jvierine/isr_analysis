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

/// Read [start_unix, end_unix) and return the layout plus every consistent run.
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
    Ok((layout, runs))
}
