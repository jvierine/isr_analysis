//! Per-pulse Digital Metadata records of the ionline-430 channel.
use anyhow::{ensure, Context, Result};
use chrono::{DateTime, Utc};
use std::path::Path;

pub struct PulseRecord {
    pub pulse_sample: u64,
    pub first_output: u64,
    pub outputs: u64,
}

/// Records with pulse sample in [start, end) (200 kHz indices), sorted.
pub fn read(channel: &Path, start: u64, end: u64) -> Result<Vec<PulseRecord>> {
    let rate = crate::convert::OUTPUT_RATE;
    let meta = channel.join("metadata");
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
                let pulse_sample: u64 = name.parse()?;
                if !(start..end).contains(&pulse_sample) {
                    continue;
                }
                let g = f.group(&name)?;
                out.push(PulseRecord {
                    pulse_sample,
                    first_output: g.dataset("first_output_sample")?.read_scalar::<u64>()?,
                    outputs: g.dataset("output_samples")?.read_scalar::<u64>()?,
                });
            }
        }
        minute += 60;
    }
    out.sort_by_key(|r| r.pulse_sample);
    ensure!(!out.is_empty(), "no pulse records in the interval");
    Ok(out)
}
