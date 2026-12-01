//! SYISR 1024-byte raw-echo header, frame stride and file catalogue.
//!
//! Header clock is Beijing time (UTC+8) with 25 us ticks; times are kept as
//! integer 25 us UTC ticks so that 16 MHz and 200 kHz sample indices are exact.
//! Payload is signed little-endian int32 (Q, I) pairs; samples are I + jQ.
use anyhow::{bail, ensure, Context, Result};
use chrono::NaiveDate;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub const HEADER_BYTES: usize = 1024;
pub const TICKS_PER_SECOND: i64 = 40_000;
const BEIJING_OFFSET_S: i64 = 8 * 3600;

#[derive(Clone, Debug, PartialEq)]
pub struct Header {
    /// UTC pulse time in 25 us ticks since 1970-01-01.
    pub utc_ticks: i64,
    pub sample_rate_hz: u64,
    pub waveform: u8,
    pub bandwidth_code: u8,
    pub tx_frequency_hz: f64,
    pub rx_center_frequency_hz: f64,
    pub samples: usize,
    pub gate_front_us: u16,
    pub pulse_width_us: u16,
    pub ipp_us: u16,
    pub code_width_raw: u16,
    pub big_code: u16,
    pub code_phase: u16,
    pub azimuth_raw: u16,
    pub elevation_raw: u16,
    pub beam_count: u8,
    pub mode: u16,
}

impl Header {
    pub fn parse(b: &[u8]) -> Result<Self> {
        ensure!(b.len() == HEADER_BYTES, "header must be 1024 bytes");
        let u16at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
        let u32at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        ensure!(
            u32at(0) == 0xaaaa5555 && u32at(1020) == 0xaa5555aa,
            "invalid frame sentinels"
        );
        let date = NaiveDate::from_ymd_opt(2000 + b[13] as i32, b[12] as u32, b[15] as u32)
            .context("invalid frame date")?;
        let time = date
            .and_hms_opt(b[14] as u32, b[17] as u32, b[16] as u32)
            .context("invalid frame clock")?;
        let ticks = u16at(18) as i64;
        ensure!(ticks < TICKS_PER_SECOND, "invalid 25 us clock ticks");
        let sample_rate_hz = match b[36] & 15 {
            0 => 4_000_000,
            1 => 100_000,
            2 => 200_000,
            3 => 400_000,
            4 => 20_000_000,
            5 => 16_000_000,
            x => bail!("unknown sample-rate code {x}"),
        };
        let samples = u32at(768) as usize;
        ensure!((1..=4_000_000).contains(&samples), "invalid sample count");
        Ok(Self {
            utc_ticks: (time.and_utc().timestamp() - BEIJING_OFFSET_S) * TICKS_PER_SECOND + ticks,
            sample_rate_hz,
            waveform: b[36] >> 4,
            bandwidth_code: b[37] >> 4,
            tx_frequency_hz: (430. + b[32] as f64 * 0.2) * 1e6,
            rx_center_frequency_hz: (430. + b[34] as f64 * 0.2) * 1e6,
            samples,
            gate_front_us: u16at(766),
            pulse_width_us: u16at(988),
            ipp_us: u16at(980),
            code_width_raw: u16at(668),
            big_code: u16at(936),
            code_phase: u16at(942),
            azimuth_raw: u16at(856),
            elevation_raw: u16at(858),
            beam_count: b[764],
            mode: u16at(40),
        })
    }
    pub fn ipp_ticks(&self) -> i64 {
        self.ipp_us as i64 / 25
    }
    pub fn azimuth_deg(&self) -> f64 {
        self.azimuth_raw as f64 * 360. / 65536.
    }
    pub fn elevation_deg(&self) -> f64 {
        self.elevation_raw as f64 * 360. / 65536.
    }
    /// Fields that must not change within a converted recording.
    pub fn layout_key(&self) -> (u64, u8, usize, u16, u16, u16, u16, u16, u8) {
        (
            self.sample_rate_hz,
            self.waveform,
            self.samples,
            self.gate_front_us,
            self.pulse_width_us,
            self.ipp_us,
            self.code_width_raw,
            self.big_code,
            self.beam_count,
        )
    }
}

/// Header clocks may disagree with the frame cadence by this many 25 us ticks
/// (established SYISR reader tolerance, 100 us; observed periodic +1 tick jitter).
pub const CLOCK_TOLERANCE_TICKS: i64 = 4;

/// Per-file framing: stride from the first two headers, and a cadence anchor
/// (pulse time of frame 0) that is the median of header - j * IPP over sampled
/// frames, so a jittered first header cannot shift the whole file.
#[derive(Clone, Debug)]
pub struct FileLayout {
    pub first: Header,
    pub stride: u64,
    /// Stored minus declared complex pairs per frame (may be negative).
    pub extra_complex_samples: i64,
    pub frames: u64,
    /// Cadence time of frame 0 (25 us UTC ticks).
    pub anchor_ticks: i64,
    /// Cadence time of the last frame.
    pub last_ticks: i64,
}

impl FileLayout {
    /// Complex pairs present and used: declared, or fewer when the stride is short.
    pub fn payload_samples(&self) -> usize {
        (self.first.samples as i64 + self.extra_complex_samples.min(0)) as usize
    }
}

pub fn read_header_at(f: &mut File, offset: u64) -> Result<(Header, [u8; HEADER_BYTES])> {
    let mut b = [0u8; HEADER_BYTES];
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(&mut b)?;
    Ok((Header::parse(&b)?, b))
}

/// Stride = header + (declared + extra) complex pairs, with extra in -8..=8 chosen
/// uniquely by the following header's cadence. Sampled headers (first three,
/// 16 evenly spaced, last) must all agree with the anchored cadence within
/// CLOCK_TOLERANCE_TICKS, otherwise the whole file is excluded.
/// (2026-11-25 frames store 4 pairs more than declared; 2026-11-21 one fewer.)
pub fn layout(path: &Path) -> Result<FileLayout> {
    let mut f = File::open(path)?;
    let size = f.metadata()?.len();
    let (first, _) = read_header_at(&mut f, 0)?;
    ensure!(
        first.ipp_us % 25 == 0,
        "IPP is not a whole number of 25 us ticks"
    );
    let ipp = first.ipp_ticks();
    let mut matches = Vec::new();
    for extra in -8..=8i64 {
        let stride = HEADER_BYTES as u64 + 8 * (first.samples as i64 + extra) as u64;
        if stride + HEADER_BYTES as u64 > size {
            continue;
        }
        if let Ok((h, _)) = read_header_at(&mut f, stride) {
            if (h.utc_ticks - first.utc_ticks - ipp).abs() <= CLOCK_TOLERANCE_TICKS {
                matches.push(extra);
            }
        }
    }
    ensure!(
        matches.len() == 1,
        "unsupported stride candidates {matches:?}"
    );
    let extra = matches[0];
    let stride = HEADER_BYTES as u64 + 8 * (first.samples as i64 + extra) as u64;
    let frames = size / stride;
    let mut sample: Vec<u64> = (0..3.min(frames)).collect();
    sample.extend((0..16).map(|i| i * (frames - 1) / 15));
    sample.push(frames - 1);
    sample.sort();
    sample.dedup();
    let mut offsets = Vec::new();
    for &j in &sample {
        let (h, _) = read_header_at(&mut f, j * stride)
            .map_err(|e| anyhow::anyhow!("sampled frame {j}: {e}"))?;
        offsets.push(h.utc_ticks - j as i64 * ipp);
    }
    let mut sorted = offsets.clone();
    sorted.sort();
    let anchor = sorted[sorted.len() / 2];
    ensure!(
        offsets
            .iter()
            .all(|o| (o - anchor).abs() <= CLOCK_TOLERANCE_TICKS),
        "unstable endpoint clock anchor"
    );
    Ok(FileLayout {
        anchor_ticks: anchor,
        last_ticks: anchor + (frames as i64 - 1) * ipp,
        first,
        stride,
        extra_complex_samples: extra,
        frames,
    })
}

/// Recording files sorted by name sequence: PREFIX-<n>.
pub fn recording_files(dir: &Path, prefix: &str) -> Result<Vec<std::path::PathBuf>> {
    let mut v: Vec<(u64, std::path::PathBuf)> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter_map(|p| {
            let name = p.file_name()?.to_str()?.to_owned();
            let rest = name.strip_prefix(prefix)?.strip_prefix('-')?;
            Some((rest.parse().ok()?, p))
        })
        .collect();
    v.sort();
    Ok(v.into_iter().map(|x| x.1).collect())
}

#[cfg(test)]
pub(crate) fn synthetic_header(
    beijing: (i32, u32, u32, u32, u32, u32),
    ticks: u16,
    rx_byte: u8,
    samples: u32,
    phase: u16,
) -> [u8; HEADER_BYTES] {
    let mut b = [0u8; HEADER_BYTES];
    b[0..4].copy_from_slice(&0xaaaa5555u32.to_le_bytes());
    b[1020..1024].copy_from_slice(&0xaa5555aau32.to_le_bytes());
    let (y, mo, d, h, mi, s) = beijing;
    b[13] = (y - 2000) as u8;
    b[12] = mo as u8;
    b[15] = d as u8;
    b[14] = h as u8;
    b[17] = mi as u8;
    b[16] = s as u8;
    b[18..20].copy_from_slice(&ticks.to_le_bytes());
    b[36] = (3 << 4) | 5;
    b[37] = 5 << 4;
    b[34] = rx_byte;
    b[764] = 1;
    b[766..768].copy_from_slice(&400u16.to_le_bytes());
    b[768..772].copy_from_slice(&samples.to_le_bytes());
    b[936..938].copy_from_slice(&50u16.to_le_bytes());
    b[942..944].copy_from_slice(&phase.to_le_bytes());
    b[980..982].copy_from_slice(&10000u16.to_le_bytes());
    b[988..990].copy_from_slice(&320u16.to_le_bytes());
    b[858..860].copy_from_slice(&16384u16.to_le_bytes());
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn beijing_clock_becomes_utc_ticks() {
        let b = synthetic_header((2026, 11, 21, 7, 0, 1), 3, 30, 10, 0);
        let h = Header::parse(&b).unwrap();
        // 2026-11-20T23:00:01Z
        assert_eq!(h.utc_ticks, 1_795_215_601 * TICKS_PER_SECOND + 3);
        assert_eq!(h.rx_center_frequency_hz, 436e6);
        assert_eq!(h.sample_rate_hz, 16_000_000);
        assert_eq!(h.elevation_deg(), 90.);
    }
}
