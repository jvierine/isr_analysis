//! SYISR raw-echo frames for D-region and troposphere experiments.
//!
//! Header layout follows `syisr/src/reader.rs` (1024-byte header, signed int32
//! Q,I sample pairs). Additional fields used here were identified empirically
//! from the 2024-06-01 five-beam recording and the operator's description of
//! that experiment (5 us baud, 65 us pulse, 0.4 MHz, IPP 1625 us):
//!   byte 772        beam index (0..4 in five-beam mode)
//!   byte 778        pulses per frame K (1 except some 2025 recordings)
//!   u16 at 668      baud length minus one, in microseconds
//! Frame stride is measured from the next sentinel, not assumed, because some
//! recordings carry two extra samples per pulse.
use anyhow::{bail, ensure, Result};
use chrono::NaiveDate;
use num_complex::Complex32;
use std::io::{Read, Seek, SeekFrom};

pub const HEADER: usize = 1024;
const SENTINEL: [u8; 4] = [0x55, 0x55, 0xaa, 0xaa];

#[derive(Debug, Clone, PartialEq)]
pub struct Header {
    pub time_unix_s: f64,
    pub sample_rate_hz: f64,
    pub waveform: u8,
    pub bandwidth_code: u8,
    pub radar_frequency_hz: f64,
    pub baud_us: f64,
    pub gate_front_us: f64,
    pub samples: usize,
    pub pulses_per_frame: usize,
    pub beam: u8,
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    pub ipp_us: f64,
    pub pulse_width_us: f64,
    pub mode: u16,
}

impl Header {
    pub fn parse(b: &[u8]) -> Result<Self> {
        ensure!(b.len() >= HEADER, "short header");
        let u16at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
        let u32at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        ensure!(
            u32at(0) == 0xaaaa5555 && u32at(1020) == 0xaa5555aa,
            "invalid frame sentinels"
        );
        let date = NaiveDate::from_ymd_opt(2000 + b[13] as i32, b[12] as u32, b[15] as u32)
            .ok_or_else(|| anyhow::anyhow!("invalid frame date"))?;
        let time = date
            .and_hms_opt(b[14] as u32, b[17] as u32, b[16] as u32)
            .ok_or_else(|| anyhow::anyhow!("invalid frame clock"))?;
        let sample_rate_hz = match b[36] & 15 {
            0 => 4e6,
            1 => 1e5,
            2 => 2e5,
            3 => 4e5,
            4 => 20e6,
            5 => 16e6,
            x => bail!("unknown sample-rate code {x}"),
        };
        let samples = u32at(768) as usize;
        ensure!((1..=2_000_000).contains(&samples), "invalid sample count");
        Ok(Self {
            time_unix_s: time.and_utc().timestamp() as f64 + u16at(18) as f64 * 25e-6,
            sample_rate_hz,
            waveform: b[36] >> 4,
            bandwidth_code: b[37] >> 4,
            radar_frequency_hz: (430. + b[32] as f64 * 0.2) * 1e6,
            baud_us: u16at(668) as f64 + 1.,
            gate_front_us: u16at(766) as f64,
            samples,
            pulses_per_frame: b[778].max(1) as usize,
            beam: b[772],
            azimuth_deg: u16at(856) as f64 * 360. / 65536.,
            elevation_deg: u16at(858) as f64 * 360. / 65536.,
            ipp_us: u16at(980) as f64,
            pulse_width_us: u16at(988) as f64,
            mode: u16at(40),
        })
    }
    /// Samples per baud at the recorded sample rate.
    pub fn samples_per_baud(&self) -> usize {
        (self.baud_us * 1e-6 * self.sample_rate_hz).round().max(1.) as usize
    }
    pub fn chips(&self) -> usize {
        (self.pulse_width_us / self.baud_us).round() as usize
    }
}

/// Binary phase code implied by the chip count (Barker codes; one chip = uncoded).
pub fn phase_code(chips: usize) -> Result<Vec<f32>> {
    let c: &[i8] = match chips {
        1 => &[1],
        2 => &[1, -1],
        3 => &[1, 1, -1],
        4 => &[1, 1, -1, 1],
        5 => &[1, 1, 1, -1, 1],
        7 => &[1, 1, 1, -1, -1, 1, -1],
        11 => &[1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1],
        13 => &[1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1],
        n => bail!("no Barker code of length {n}"),
    };
    Ok(c.iter().map(|&x| x as f32).collect())
}

/// Matched filter taps: each chip held for `spb` samples.
pub fn taps(code: &[f32], spb: usize) -> Vec<f32> {
    code.iter().flat_map(|&c| std::iter::repeat(c).take(spb)).collect()
}

/// y[r] = sum_k x[r+k] h[k] for all fully overlapped lags r (real code).
pub fn matched_filter(x: &[Complex32], h: &[f32], out: &mut Vec<Complex32>) {
    out.clear();
    if x.len() < h.len() {
        return;
    }
    for r in 0..=x.len() - h.len() {
        let mut acc = Complex32::new(0., 0.);
        for (k, &hk) in h.iter().enumerate() {
            acc += x[r + k] * hk;
        }
        out.push(acc);
    }
}

/// Raw file with a fixed frame stride measured from the first two sentinels.
pub struct RawFile<R: Read + Seek> {
    r: R,
    pub first: Header,
    pub stride: usize,
    pub samples_per_pulse: usize,
    buf: Vec<u8>,
    pub resyncs: usize,
}

impl<R: Read + Seek> RawFile<R> {
    pub fn open(mut r: R) -> Result<Self> {
        let mut probe = vec![0u8; 8 << 20];
        let n = read_full(&mut r, &mut probe)?;
        probe.truncate(n);
        let first = Header::parse(&probe)?;
        let next = find(&probe, 1).ok_or_else(|| anyhow::anyhow!("second frame not found"))?;
        // A sentinel pattern can occur in samples; require the candidate to parse.
        let mut stride = next;
        let mut p = next;
        while Header::parse(&probe[stride..]).is_err() {
            p = find(&probe, p + 1).ok_or_else(|| anyhow::anyhow!("second frame not found"))?;
            stride = p;
        }
        let k = first.pulses_per_frame;
        ensure!((stride - HEADER) % (8 * k) == 0, "frame payload not divisible into pulses");
        let spp = (stride - HEADER) / (8 * k);
        ensure!(spp >= first.samples, "frame payload shorter than sample count");
        r.seek(SeekFrom::Start(0))?;
        Ok(Self { r, first, stride, samples_per_pulse: spp, buf: vec![0; stride], resyncs: 0 })
    }

    /// Next frame: header and its K pulses (each `samples` long).
    pub fn next(&mut self, pulses: &mut Vec<Vec<Complex32>>) -> Result<Option<Header>> {
        loop {
            let n = read_full(&mut self.r, &mut self.buf)?;
            if n < self.stride {
                return Ok(None);
            }
            match Header::parse(&self.buf) {
                Ok(h) if h.samples == self.first.samples && h.pulses_per_frame == self.first.pulses_per_frame => {
                    pulses.resize(h.pulses_per_frame, vec![]);
                    for (k, p) in pulses.iter_mut().enumerate() {
                        let o = HEADER + k * self.samples_per_pulse * 8;
                        p.clear();
                        p.extend(self.buf[o..o + h.samples * 8].chunks_exact(8).map(|b| {
                            let q = i32::from_le_bytes(b[..4].try_into().unwrap());
                            let i = i32::from_le_bytes(b[4..].try_into().unwrap());
                            Complex32::new(i as f32, q as f32)
                        }));
                    }
                    return Ok(Some(h));
                }
                _ => {
                    // Resynchronise on the next parsable header inside this block.
                    self.resyncs += 1;
                    match (1..self.stride).find(|&i| self.buf[i..].starts_with(&SENTINEL)) {
                        Some(i) => {
                            self.r.seek(SeekFrom::Current(i as i64 - self.stride as i64))?;
                        }
                        None => {
                            self.r.seek(SeekFrom::Current(-3))?;
                        }
                    }
                }
            }
        }
    }
}

fn find(b: &[u8], from: usize) -> Option<usize> {
    (from..b.len().saturating_sub(4)).find(|&i| b[i..i + 4] == SENTINEL)
}

fn read_full(r: &mut impl Read, buf: &mut [u8]) -> Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        let m = r.read(&mut buf[n..])?;
        if m == 0 {
            break;
        }
        n += m;
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn barker13_peak() {
        let h = taps(&phase_code(13).unwrap(), 2);
        let x: Vec<Complex32> = (0..60)
            .map(|i| if (10..36).contains(&i) { Complex32::new(h[i - 10], 0.) } else { Complex32::new(0., 0.) })
            .collect();
        let mut y = vec![];
        matched_filter(&x, &h, &mut y);
        let (imax, _) = y.iter().enumerate().max_by(|a, b| a.1.norm().partial_cmp(&b.1.norm()).unwrap()).unwrap();
        assert_eq!(imax, 10);
        assert_eq!(y[10].re, 26.);
        // Main lobe spans one sample either side at two samples per chip.
        assert!(y.iter().enumerate().all(|(i, v)| (9..=11).contains(&i) || v.norm() <= 2.));
    }
}

/// Walks frames whose pulse count K (and therefore size) changes from frame to
/// frame, as in the 2025 recordings. The next frame is located by searching for
/// a parsable header within a few samples of 1024 + K*ns*8 bytes, so per-pulse
/// padding (observed -2..+2 samples) is measured rather than assumed. Pulses
/// are returned with the header sample count, starting at each pulse slot.
pub struct FrameWalker<R: Read + Seek> {
    r: R,
    buf: Vec<u8>,
    pub frames: u64,
    pub lost_bytes: u64,
    last_spp: Option<usize>,
}

impl<R: Read + Seek> FrameWalker<R> {
    pub fn new(r: R) -> Self {
        Self { r, buf: vec![], frames: 0, lost_bytes: 0, last_spp: None }
    }

    fn resync(&mut self) -> Result<bool> {
        let start = self.r.stream_position()?;
        let mut block = vec![0u8; 8 << 20];
        loop {
            let pos = self.r.stream_position()?;
            let n = read_full(&mut self.r, &mut block)?;
            if n < HEADER {
                return Ok(false);
            }
            let mut i = 0;
            while let Some(j) = find(&block[..n], i) {
                if j + HEADER <= n && Header::parse(&block[j..j + HEADER]).is_ok() {
                    self.r.seek(SeekFrom::Start(pos + j as u64))?;
                    self.lost_bytes += pos + j as u64 - start;
                    return Ok(true);
                }
                i = j + 1;
            }
            if n < block.len() {
                return Ok(false);
            }
            self.r.seek(SeekFrom::Start(pos + n as u64 - 3))?;
        }
    }

    /// Next frame header, its K pulses and the measured samples per pulse slot.
    pub fn next(&mut self, pulses: &mut Vec<Vec<Complex32>>) -> Result<Option<(Header, usize)>> {
        loop {
            let pos = self.r.stream_position()?;
            let mut hb = [0u8; HEADER];
            if read_full(&mut self.r, &mut hb)? < HEADER {
                return Ok(None);
            }
            let h = match Header::parse(&hb) {
                Ok(h) => h,
                Err(_) => {
                    self.r.seek(SeekFrom::Start(pos + 1))?;
                    if !self.resync()? {
                        return Ok(None);
                    }
                    continue;
                }
            };
            let k = h.pulses_per_frame;
            let slack = 8 * 8 * k; // +-8 samples per pulse
            let nominal = k * h.samples * 8;
            let want = nominal + slack + HEADER;
            self.buf.resize(want, 0);
            let n = read_full(&mut self.r, &mut self.buf)?;
            // Candidate payload sizes in whole samples per pulse, nearest first.
            let mut spp = None;
            for d in [0i64, 2, 1, -2, -1, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8] {
                let s = h.samples as i64 + d;
                if s <= 0 {
                    continue;
                }
                let o = (s as usize) * 8 * k;
                if o + HEADER <= n && Header::parse(&self.buf[o..o + HEADER]).is_ok() {
                    spp = Some(s as usize);
                    break;
                }
            }
            let spp = match spp.or(if n < want { self.last_spp } else { None }) {
                Some(s) if s * 8 * k <= n => s,
                _ => {
                    self.r.seek(SeekFrom::Start(pos + 1))?;
                    if !self.resync()? {
                        return Ok(None);
                    }
                    continue;
                }
            };
            self.last_spp = Some(spp);
            self.r.seek(SeekFrom::Start(pos + (HEADER + spp * 8 * k) as u64))?;
            let ns = h.samples.min(spp);
            pulses.resize(k, vec![]);
            for (j, p) in pulses.iter_mut().enumerate() {
                let o = j * spp * 8;
                p.clear();
                p.extend(self.buf[o..o + ns * 8].chunks_exact(8).map(|b| {
                    let q = i32::from_le_bytes(b[..4].try_into().unwrap());
                    let i = i32::from_le_bytes(b[4..].try_into().unwrap());
                    Complex32::new(i as f32, q as f32)
                }));
            }
            self.frames += 1;
            return Ok(Some((h, spp)));
        }
    }
}
