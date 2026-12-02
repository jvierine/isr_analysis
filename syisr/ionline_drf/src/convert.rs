//! Catalogue, per-minute conversion units and processing record.
//!
//! Work is split into 60 s UTC units of the 200 kHz output index. A unit owns
//! every output sample, Digital RF file (1 s cadence) and Digital Metadata file
//! (60 s cadence) in its interval, so independent Slurm tasks never write the
//! same file. A unit is complete once its summary HDF5 has been renamed into
//! place; interrupted units are cleaned and recomputed.
use crate::fir::{Decimator, Design, Mixer};
use crate::raw::{self, FileLayout, Header, HEADER_BYTES, TICKS_PER_SECOND};
use anyhow::{bail, ensure, Context, Result};
use chrono::{DateTime, Utc};
use hdf5::types::VarLenUnicode;
use num_complex::Complex32;
use rayon::prelude::*;
use rdigital_rf::{MetadataOptions, MetadataWriter, Value, Writer, WriterOptions};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::str::FromStr;

/// Channel name kept from the first (430 MHz) conversions so existing readers
/// work; the actual centre is `target_frequency_hz` in processing.h5.
pub const CHANNEL: &str = "ionline-430";
pub const OUTPUT_RATE: u64 = 200_000;
pub const UNIT_SECONDS: i64 = 60;
/// Last outputs of each receive window used for the per-pulse noise estimate.
pub const TAIL_OUTPUTS: usize = 400;

#[derive(Clone, Debug)]
pub struct Config {
    pub target_frequency_hz: f64,
    pub receiver_center_hz: f64,
    pub input_rate_hz: u64,
}
impl Config {
    pub fn shift_hz(&self) -> f64 {
        self.receiver_center_hz - self.target_frequency_hz
    }
    pub fn design(&self) -> Design {
        Design::kaiser(
            self.input_rate_hz,
            self.input_rate_hz / OUTPUT_RATE,
            80e3,
            120e3,
            90.,
        )
    }
    pub fn decimator(&self) -> Decimator {
        Decimator::new(
            self.design(),
            Mixer::new(self.shift_hz(), self.input_rate_hz),
        )
    }
}

pub struct CatalogueEntry {
    pub path: PathBuf,
    pub layout: Option<FileLayout>,
    pub reason: String,
}

pub fn catalogue(dir: &Path, prefixes: &[String]) -> Result<Vec<CatalogueEntry>> {
    let mut paths = Vec::new();
    for p in prefixes {
        paths.extend(raw::recording_files(dir, p)?);
    }
    ensure!(!paths.is_empty(), "no recording files");
    Ok(paths
        .into_par_iter()
        .map(|path| match raw::layout(&path) {
            Ok(l) => CatalogueEntry {
                path,
                layout: Some(l),
                reason: String::new(),
            },
            Err(e) => CatalogueEntry {
                path,
                layout: None,
                reason: format!("entire file excluded: {e:#}"),
            },
        })
        .collect())
}

fn text(s: &str) -> Result<VarLenUnicode> {
    Ok(VarLenUnicode::from_str(s)?)
}
fn str_attr(loc: &hdf5::Location, n: &str, v: &str) -> Result<()> {
    loc.new_attr::<VarLenUnicode>()
        .shape(())
        .create(n)?
        .write_scalar(&text(v)?)?;
    Ok(())
}
fn f64_attr(loc: &hdf5::Location, n: &str, v: f64) -> Result<()> {
    loc.new_attr::<f64>()
        .shape(())
        .create(n)?
        .write_scalar(&v)?;
    Ok(())
}

pub fn write_catalogue(entries: &[CatalogueEntry], raw_dir: &Path, out: &Path) -> Result<()> {
    let tmp = out.with_extension("h5.partial");
    {
        let f = hdf5::File::create(&tmp)?;
        str_attr(&f, "raw_directory", &raw_dir.display().to_string())?;
        str_attr(
            &f,
            "time_convention",
            "Header clock is Beijing time (UTC+8); ticks are 25 us UTC ticks since 1970-01-01. first_utc_ticks is the cadence anchor: median of header - j*IPP over sampled frames; every sampled header must agree within 4 ticks, else the file is excluded, never repaired.",
        )?;
        let names: Vec<_> = entries
            .iter()
            .map(|e| text(e.path.file_name().unwrap().to_str().unwrap()))
            .collect::<Result<_>>()?;
        f.new_dataset_builder()
            .with_data(&names)
            .create("file_name")?;
        let reasons: Vec<_> = entries
            .iter()
            .map(|e| text(&e.reason))
            .collect::<Result<_>>()?;
        f.new_dataset_builder()
            .with_data(&reasons)
            .create("exclusion_reason")?;
        let col = |g: &dyn Fn(&FileLayout) -> i64| -> Vec<i64> {
            entries
                .iter()
                .map(|e| e.layout.as_ref().map_or(-1, g))
                .collect()
        };
        for (name, v) in [
            ("first_utc_ticks", col(&|l| l.anchor_ticks)),
            ("first_header_utc_ticks", col(&|l| l.first.utc_ticks)),
            ("last_utc_ticks", col(&|l| l.last_ticks)),
            ("stride_bytes", col(&|l| l.stride as i64)),
            ("extra_complex_samples", col(&|l| l.extra_complex_samples)),
            ("payload_samples_used", col(&|l| l.payload_samples() as i64)),
            ("frames", col(&|l| l.frames as i64)),
            ("declared_samples", col(&|l| l.first.samples as i64)),
            ("sample_rate_hz", col(&|l| l.first.sample_rate_hz as i64)),
            ("gate_front_us", col(&|l| l.first.gate_front_us as i64)),
            ("pulse_width_us", col(&|l| l.first.pulse_width_us as i64)),
            ("ipp_us", col(&|l| l.first.ipp_us as i64)),
            ("code_id", col(&|l| l.first.big_code as i64)),
            (
                "first_rx_center_frequency_hz",
                col(&|l| l.first.rx_center_frequency_hz as i64),
            ),
        ] {
            f.new_dataset_builder().with_data(&v).create(name)?;
        }
    }
    fs::rename(tmp, out)?;
    Ok(())
}

pub type CatalogueFile = (PathBuf, i64, i64, u64, u64, usize);

pub fn read_catalogue(path: &Path, raw_dir: &Path) -> Result<Vec<CatalogueFile>> {
    let f = hdf5::File::open(path)?;
    let names = f.dataset("file_name")?.read_raw::<VarLenUnicode>()?;
    let first = f.dataset("first_utc_ticks")?.read_raw::<i64>()?;
    let last = f.dataset("last_utc_ticks")?.read_raw::<i64>()?;
    let stride = f.dataset("stride_bytes")?.read_raw::<i64>()?;
    let frames = f.dataset("frames")?.read_raw::<i64>()?;
    let used = f.dataset("payload_samples_used")?.read_raw::<i64>()?;
    Ok((0..names.len())
        .filter(|&i| first[i] >= 0)
        .map(|i| {
            (
                raw_dir.join(names[i].as_str()),
                first[i],
                last[i],
                stride[i] as u64,
                frames[i] as u64,
                used[i] as usize,
            )
        })
        .collect())
}

/// Processing record: filter taps and response, mixing, timing conventions.
pub fn write_processing(
    out_root: &Path,
    cfg: &Config,
    reference: &Header,
    provenance: &str,
) -> Result<()> {
    let dec = cfg.decimator();
    let d = &dec.design;
    let path = out_root.join("processing.h5");
    let tmp = out_root.join("processing.h5.partial");
    {
        let f = hdf5::File::create(&tmp)?;
        f.new_dataset_builder()
            .with_data(&d.taps)
            .create("fir_taps")?;
        let grid: Vec<f64> = (-1500..=1500).map(|i| i as f64 * 100.).collect();
        let fine: Vec<f64> = grid.iter().map(|&x| d.response(x)).collect();
        let wide_grid: Vec<f64> = (-800..=800).map(|i| i as f64 * 1e4).collect();
        let wide: Vec<f64> = wide_grid.iter().map(|&x| d.response(x)).collect();
        f.new_dataset_builder()
            .with_data(&grid)
            .create("response_frequency_hz")?;
        f.new_dataset_builder()
            .with_data(&fine)
            .create("response_amplitude")?;
        f.new_dataset_builder()
            .with_data(&wide_grid)
            .create("wide_response_frequency_hz")?;
        f.new_dataset_builder()
            .with_data(&wide)
            .create("wide_response_amplitude")?;
        for (n, v) in [
            ("input_sample_rate_hz", d.input_rate_hz as f64),
            ("output_sample_rate_hz", OUTPUT_RATE as f64),
            ("decimation", d.decimation as f64),
            ("passband_edge_hz", d.passband_edge_hz),
            ("stopband_edge_hz", d.stopband_edge_hz),
            ("design_stopband_attenuation_db", d.stopband_attenuation_db),
            ("kaiser_beta", d.kaiser_beta),
            ("taps", d.taps.len() as f64),
            ("filter_delay_input_samples", d.half_length() as f64),
            (
                "filter_delay_s",
                d.half_length() as f64 / d.input_rate_hz as f64,
            ),
            (
                "applied_delay_correction_s",
                d.half_length() as f64 / d.input_rate_hz as f64,
            ),
            ("noise_power_gain_sum_taps_squared", d.noise_power_gain()),
            ("equivalent_noise_bandwidth_hz", d.enbw_hz()),
            (
                "minus6db_bandwidth_hz",
                2. * 0.5 * (d.passband_edge_hz + d.stopband_edge_hz),
            ),
            ("target_frequency_hz", cfg.target_frequency_hz),
            ("receiver_center_frequency_hz", cfg.receiver_center_hz),
            ("mixing_frequency_hz", cfg.shift_hz()),
            ("tail_noise_outputs", TAIL_OUTPUTS as f64),
            ("reference_gate_front_us", reference.gate_front_us as f64),
            ("reference_declared_samples", reference.samples as f64),
            ("reference_pulse_width_us", reference.pulse_width_us as f64),
            ("reference_ipp_us", reference.ipp_us as f64),
            ("reference_code_id", reference.big_code as f64),
            ("reference_tx_frequency_hz", reference.tx_frequency_hz),
        ] {
            f64_attr(&f, n, v)?;
        }
        for (n, v) in [
            ("channel", CHANNEL),
            ("sample_format", "complex64: float32 real/imaginary, Digital RF compound (r, i)"),
            ("filter", "Kaiser-window linear-phase lowpass, unit DC gain, single-stage centred decimation"),
            ("iq_convention", "Raw int32 pairs are (Q, I); complex input = I + jQ, the convention under which the transmitter carrier appears at (tx - receiver centre), e.g. -6 MHz."),
            ("mixing", "y_in[m] = x[m] * exp(+j 2 pi f_mix m / f_in), m = absolute 16 MHz sample index since the Unix epoch (UTC), f_mix = receiver centre - target_frequency_hz (the transmitter frequency). f_mix/f_in = 3/8 makes the table exact and phase continuous across pulses."),
            ("timing", "Pulse time utc_ticks is the endpoint-verified file cadence (first header + j * IPP, 25 us ticks, UTC = Beijing header clock - 8 h); header clocks within 4 ticks are kept with the deviation recorded, larger ones excluded. Raw sample n of a pulse has absolute 16 MHz index 400*utc_ticks + 16*gate_front_us + n. Output k is the filter centred on input index 80k, so output time is k / 200 kHz exactly; the filter delay is removed. No receiver hardware delay is corrected."),
            ("support", "Only outputs whose full filter support lies inside one receive window are written; window edges lose filter_delay_s; gaps between pulses are Digital RF gaps, never zero filled."),
            ("passband", "Amplitude flat within 1e-4 for |f| <= 80 kHz; -6 dB at +-100 kHz (200 kHz bandwidth); >= 90 dB attenuation for |f| >= 120 kHz. |f| <= 80 kHz is alias free; 80-100 kHz contains attenuated aliases of 100-120 kHz."),
            ("matched_vs_inverse", "Anti-alias lowpass only: no matched filtering or regularized inverse filtering of the transmitted code is applied here."),
            ("noise_estimate", "Per pulse mean and median |y|^2 over the last tail_noise_outputs outputs of the receive window (ADU^2 after unit-DC-gain filtering)."),
            ("provenance", provenance),
        ] {
            str_attr(&f, n, v)?;
        }
    }
    fs::rename(tmp, path)?;
    Ok(())
}

pub fn unit_of_ticks(t: i64) -> i64 {
    t.div_euclid(UNIT_SECONDS * TICKS_PER_SECOND)
}

fn rf_options() -> WriterOptions {
    WriterOptions {
        sample_rate_numerator: OUTPUT_RATE,
        sample_rate_denominator: 1,
        num_subchannels: 1,
        file_cadence_millisecs: 1000,
        subdir_cadence_secs: 3600,
        is_continuous: false,
        compression_level: 0,
        chunk_rows: 0,
        uuid: "syisr-ionline-430".into(),
    }
}
fn meta_options() -> MetadataOptions {
    MetadataOptions {
        sample_rate_numerator: OUTPUT_RATE,
        sample_rate_denominator: 1,
        subdir_cadence_secs: 3600,
        file_cadence_secs: UNIT_SECONDS as u64,
        file_name: "pulse".into(),
    }
}
pub const META_FIELDS: [&str; 19] = [
    "azimuth_deg",
    "code_id",
    "code_phase",
    "elevation_deg",
    "first_output_sample",
    "gate_front_us",
    "header_clock_deviation_ticks",
    "ipp_us",
    "output_samples",
    "pulse_width_us",
    "raw_header",
    "rx_center_frequency_hz",
    "source_file",
    "source_offset_bytes",
    "tail_mean_power",
    "tail_median_power",
    "tx_frequency_hz",
    "utc_ticks_25us",
    "wideband_mean_power_adu2",
];

fn hour_dir(root: &Path, second: i64) -> Result<PathBuf> {
    let h = second.div_euclid(3600) * 3600;
    let date = DateTime::<Utc>::from_timestamp(h, 0).context("bad time")?;
    Ok(root.join(date.format("%Y-%m-%dT%H-%M-%S").to_string()))
}

/// Remove any published or partial output of an incomplete unit.
fn clean_unit(channel: &Path, unit: i64) -> Result<()> {
    let s0 = unit * UNIT_SECONDS;
    for s in s0..s0 + UNIT_SECONDS {
        let d = hour_dir(channel, s)?;
        for name in [format!("rf@{s}.000.h5"), format!("tmp.rf@{s}.000.h5")] {
            let p = d.join(name);
            if p.exists() {
                fs::remove_file(p)?;
            }
        }
    }
    let d = hour_dir(&channel.join("metadata"), s0)?;
    for name in [format!("pulse@{s0}.h5"), format!("tmp.pulse@{s0}.h5")] {
        let p = d.join(name);
        if p.exists() {
            fs::remove_file(p)?;
        }
    }
    Ok(())
}

#[derive(Default)]
struct PulseRow {
    utc_ticks: i64,
    clock_deviation: i64,
    code_phase: i64,
    first_output: i64,
    outputs: i64,
    wideband: f64,
    tail_mean: f64,
    tail_median: f64,
    file: i64,
    offset: i64,
}

pub struct UnitStats {
    pub pulses: usize,
    pub excluded: usize,
    pub other_tuning: usize,
}

/// Convert one 60 s unit. `files`: (path, first, last ticks, stride, frames, used pairs).
pub fn process_unit(
    files: &[CatalogueFile],
    reference: &Header,
    cfg: &Config,
    dec: &Decimator,
    out_root: &Path,
    unit: i64,
) -> Result<UnitStats> {
    let summary = out_root.join("units").join(format!("unit-{unit}.h5"));
    if summary.exists() {
        return Ok(UnitStats {
            pulses: 0,
            excluded: 0,
            other_tuning: 0,
        });
    }
    let channel = out_root.join(CHANNEL);
    clean_unit(&channel, unit)?;
    let t0 = unit * UNIT_SECONDS * TICKS_PER_SECOND;
    let t1 = t0 + UNIT_SECONDS * TICKS_PER_SECOND;
    let k0 = (t0 * 5) as u64; // 200 kHz output index = 5 per 25 us tick
    let k1 = (t1 * 5) as u64;
    let ipp = reference.ipp_ticks();
    let mut writer = Writer::<Complex32>::create(&channel, rf_options())?;
    let mut meta = MetadataWriter::create(channel.join("metadata"), meta_options(), &META_FIELDS)?;
    let mut rows: Vec<PulseRow> = Vec::new();
    let mut exclusions: Vec<(i64, i64, i64, String)> = Vec::new();
    let mut other_tuning = 0usize;
    let mut profile_sum: Vec<f64> = Vec::new();
    let mut profile_count = 0usize;
    let mut last_ticks = i64::MIN;
    let mut payload = Vec::new();
    let mut iq: Vec<Complex32> = Vec::new();
    let mut work = Vec::new();
    for (fi, (path, first, last, stride, frames, used)) in files.iter().enumerate() {
        // A pulse's samples end within one IPP of its header time.
        if *last < t0 - ipp || *first >= t1 {
            continue;
        }
        let mut f = File::open(path)?;
        let j_lo = ((t0 - ipp - first).max(0) + ipp - 1) / ipp;
        let j_hi = (((t1 - 1 - first) / ipp) + 1).min(*frames as i64);
        let mut j = j_lo;
        while j < j_hi {
            let offset = j as u64 * stride;
            let expected = first + j * ipp;
            let mut hb = [0u8; HEADER_BYTES];
            f.seek(SeekFrom::Start(offset))?;
            f.read_exact(&mut hb)?;
            let fname = path.file_name().unwrap().to_str().unwrap().to_owned();
            let h = match Header::parse(&hb) {
                Ok(h) => h,
                Err(e) => {
                    exclusions.push((
                        fi as i64,
                        offset as i64,
                        expected,
                        format!("file tail excluded: invalid header: {e}"),
                    ));
                    break;
                }
            };
            if h.layout_key() != reference.layout_key() {
                // A pulse of another waveform with unchanged framing (e.g. 32
                // interleaved 130 us pulses on 2026-12-02) is excluded and
                // recorded; a framing change is still fatal.
                if h.samples != reference.samples || h.sample_rate_hz != reference.sample_rate_hz {
                    bail!("recording framing changed in {fname} at byte {offset}");
                }
                exclusions.push((
                    fi as i64,
                    offset as i64,
                    expected,
                    format!(
                        "pulse excluded: other waveform (pulse {} us, code {}, waveform {})",
                        h.pulse_width_us, h.big_code, h.waveform
                    ),
                ));
                j += 1;
                continue;
            }
            if h.rx_center_frequency_hz != cfg.receiver_center_hz {
                other_tuning += 1;
                j += 1;
                continue;
            }
            // Pulse time is the endpoint-verified cadence. Header clocks within
            // raw::CLOCK_TOLERANCE_TICKS (the established SYISR reader tolerance;
            // observed: periodic +1 tick latch jitter) are kept with the deviation
            // recorded; larger disagreements are excluded, never repaired.
            let deviation = h.utc_ticks - expected;
            if deviation.abs() > raw::CLOCK_TOLERANCE_TICKS {
                exclusions.push((
                    fi as i64,
                    offset as i64,
                    h.utc_ticks,
                    "header clock disagrees with endpoint-verified cadence; excluded, not repaired"
                        .into(),
                ));
                j += 1;
                continue;
            }
            let mut h = h;
            h.utc_ticks = expected;
            if h.utc_ticks <= last_ticks {
                exclusions.push((
                    fi as i64,
                    offset as i64,
                    h.utc_ticks,
                    "duplicate/backward header clock; excluded".into(),
                ));
                j += 1;
                continue;
            }
            // The following boundary must parse before this payload is trusted.
            if (j as u64) + 1 < *frames {
                let mut nb = [0u8; HEADER_BYTES];
                f.seek(SeekFrom::Start(offset + stride))?;
                f.read_exact(&mut nb)?;
                if Header::parse(&nb).is_err() {
                    exclusions.push((
                        fi as i64,
                        offset as i64,
                        h.utc_ticks,
                        "file tail excluded: broken following frame boundary".into(),
                    ));
                    break;
                }
            }
            let n = h.samples.min(*used);
            let g0 = (h.utc_ticks as u64) * 400 + h.gate_front_us as u64 * 16;
            let valid = dec.valid_outputs(g0, n);
            let pulse_k = (h.utc_ticks * 5) as u64;
            let owns_pulse = (k0..k1).contains(&pulse_k);
            let lo = valid.start.max(k0);
            let hi = valid.end.min(k1);
            if lo >= hi && !owns_pulse {
                j += 1;
                continue;
            }
            payload.resize(n * 8, 0);
            f.seek(SeekFrom::Start(offset + HEADER_BYTES as u64))?;
            f.read_exact(&mut payload)?;
            iq.clear();
            iq.extend(payload.chunks_exact(8).map(|c| {
                let q = i32::from_le_bytes(c[0..4].try_into().unwrap());
                let i = i32::from_le_bytes(c[4..8].try_into().unwrap());
                Complex32::new(i as f32, q as f32)
            }));
            last_ticks = h.utc_ticks;
            // Owner computes the full window for noise statistics.
            let range = if owns_pulse { valid.clone() } else { lo..hi };
            let y = dec.run(g0, &iq, range.clone(), &mut work);
            let wlo = (lo.max(range.start) - range.start) as usize;
            let whi = (hi.min(range.end).saturating_sub(range.start)) as usize;
            if lo < hi {
                if let Some(next) = writer.next_sample() {
                    if lo < next {
                        bail!("overlapping receive windows at {fname} byte {offset}");
                    }
                }
                writer.write(lo, &y[wlo..whi])?;
            }
            if owns_pulse {
                let wide = iq.iter().map(|v| v.norm_sqr() as f64).sum::<f64>() / n as f64;
                let tail = &y[y.len().saturating_sub(TAIL_OUTPUTS)..];
                let mut p: Vec<f64> = tail.iter().map(|v| v.norm_sqr() as f64).collect();
                let tail_mean = p.iter().sum::<f64>() / p.len().max(1) as f64;
                p.sort_by(|a, b| a.total_cmp(b));
                let tail_median = if p.is_empty() {
                    f64::NAN
                } else {
                    p[p.len() / 2]
                };
                if profile_sum.is_empty() {
                    profile_sum = vec![0.; y.len()];
                }
                if profile_sum.len() == y.len() {
                    for (s, v) in profile_sum.iter_mut().zip(&y) {
                        *s += v.norm_sqr() as f64;
                    }
                    profile_count += 1;
                }
                meta.write(
                    pulse_k,
                    &[
                        ("azimuth_deg", Value::F64(h.azimuth_deg())),
                        ("code_id", Value::I32(h.big_code as i32)),
                        ("code_phase", Value::I32(h.code_phase as i32)),
                        ("elevation_deg", Value::F64(h.elevation_deg())),
                        ("first_output_sample", Value::U64(valid.start)),
                        ("gate_front_us", Value::I32(h.gate_front_us as i32)),
                        ("ipp_us", Value::I32(h.ipp_us as i32)),
                        ("header_clock_deviation_ticks", Value::I32(deviation as i32)),
                        ("output_samples", Value::U64(valid.end - valid.start)),
                        ("pulse_width_us", Value::I32(h.pulse_width_us as i32)),
                        ("raw_header", Value::U8s(hb.to_vec())),
                        (
                            "rx_center_frequency_hz",
                            Value::F64(h.rx_center_frequency_hz),
                        ),
                        ("source_file", Value::Text(fname.clone())),
                        ("source_offset_bytes", Value::U64(offset)),
                        ("tail_mean_power", Value::F64(tail_mean)),
                        ("tail_median_power", Value::F64(tail_median)),
                        ("tx_frequency_hz", Value::F64(h.tx_frequency_hz)),
                        ("utc_ticks_25us", Value::I64(h.utc_ticks)),
                        ("wideband_mean_power_adu2", Value::F64(wide)),
                    ],
                )?;
                rows.push(PulseRow {
                    utc_ticks: h.utc_ticks,
                    clock_deviation: deviation,
                    code_phase: h.code_phase as i64,
                    first_output: valid.start as i64,
                    outputs: (valid.end - valid.start) as i64,
                    wideband: wide,
                    tail_mean,
                    tail_median,
                    file: fi as i64,
                    offset: offset as i64,
                });
            }
            j += 1;
        }
    }
    writer.close()?;
    meta.close()?;
    fs::create_dir_all(out_root.join("units"))?;
    let tmp = summary.with_extension("h5.partial");
    {
        let f = hdf5::File::create(&tmp)?;
        macro_rules! col {
            ($name:expr, $field:ident) => {
                let v: Vec<_> = rows.iter().map(|r| r.$field).collect();
                f.new_dataset_builder().with_data(&v).create($name)?;
            };
        }
        col!("utc_ticks_25us", utc_ticks);
        col!("header_clock_deviation_ticks", clock_deviation);
        col!("code_phase", code_phase);
        col!("first_output_sample", first_output);
        col!("output_samples", outputs);
        col!("wideband_mean_power_adu2", wideband);
        col!("tail_mean_power", tail_mean);
        col!("tail_median_power", tail_median);
        col!("catalogue_file_index", file);
        col!("source_offset_bytes", offset);
        let prof: Vec<f64> = profile_sum
            .iter()
            .map(|s| s / profile_count.max(1) as f64)
            .collect();
        f.new_dataset_builder()
            .with_data(&prof)
            .create("mean_power_profile")?;
        f64_attr(&f, "profile_pulses", profile_count as f64)?;
        f64_attr(&f, "unit_start_unix_s", (unit * UNIT_SECONDS) as f64)?;
        f64_attr(&f, "other_tuning_records", other_tuning as f64)?;
        let ex_file: Vec<i64> = exclusions.iter().map(|e| e.0).collect();
        let ex_off: Vec<i64> = exclusions.iter().map(|e| e.1).collect();
        let ex_t: Vec<i64> = exclusions.iter().map(|e| e.2).collect();
        let ex_r: Vec<VarLenUnicode> = exclusions
            .iter()
            .map(|e| text(&e.3))
            .collect::<Result<_>>()?;
        f.new_dataset_builder()
            .with_data(&ex_file)
            .create("excluded_catalogue_file_index")?;
        f.new_dataset_builder()
            .with_data(&ex_off)
            .create("excluded_offset_bytes")?;
        f.new_dataset_builder()
            .with_data(&ex_t)
            .create("excluded_utc_ticks_25us")?;
        f.new_dataset_builder()
            .with_data(&ex_r)
            .create("excluded_reason")?;
    }
    fs::rename(tmp, &summary)?;
    Ok(UnitStats {
        pulses: rows.len(),
        excluded: exclusions.len(),
        other_tuning,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::synthetic_header;
    use std::f64::consts::PI;
    use std::io::Write;

    /// Two synthetic files of 16 MHz frames, alternating 436/444 MHz tuning,
    /// spanning a unit boundary, carrying a 430 MHz + 5 kHz tone.
    fn recording(dir: &Path, n: u32, stored: u32) -> Vec<(i64, u8)> {
        let mut frames = Vec::new();
        let mut file = 0;
        let mut out = File::create(dir.join(format!("SY_test.dat1-2-{file}"))).unwrap();
        // Beijing 2026-11-21 06:59:59.950 -> UTC 2026-11-20T22:59:59.950
        for p in 0..12i64 {
            if p == 6 {
                file += 1;
                out = File::create(dir.join(format!("SY_test.dat1-2-{file}"))).unwrap();
            }
            let ticks = 38_000 + p * 400;
            let (sec, tick) = (59 + ticks / 40_000, ticks % 40_000);
            let (min, sec) = if sec >= 60 {
                (0u32, (sec - 60) as u32)
            } else {
                (59u32, sec as u32)
            };
            let hour = if min == 0 { 7 } else { 6 };
            let rx = if p % 2 == 0 { 30 } else { 70 };
            // Frame 2 carries the observed +1 tick header-latch jitter.
            let jitter = u16::from(p == 2);
            let hb = synthetic_header(
                (2026, 11, 21, hour, min, sec),
                tick as u16 + jitter,
                rx,
                n,
                (p % 64) as u16,
            );
            let mut h = Header::parse(&hb).unwrap();
            h.utc_ticks -= jitter as i64;
            frames.push((h.utc_ticks, rx));
            out.write_all(&hb).unwrap();
            let g0 = h.utc_ticks as u64 * 400 + 400 * 16;
            for j in 0..stored as u64 {
                // Integer-referenced time keeps the f64 phase exact.
                let m = (g0 + j) as i64 - 1_795_215_600 * 16_000_000;
                let ph = 2. * PI * (-6e6 + 5e3) * m as f64 / 16e6;
                let (i, q) = (
                    (1000. * ph.cos()).round() as i32,
                    (1000. * ph.sin()).round() as i32,
                );
                out.write_all(&q.to_le_bytes()).unwrap();
                out.write_all(&i.to_le_bytes()).unwrap();
            }
        }
        frames
    }

    #[test]
    fn synthetic_recording_round_trips_through_digital_rf() {
        round_trip(12_000, 12_000);
    }

    #[test]
    fn short_stride_frames_use_only_stored_pairs() {
        // 2026-11-21 frames store one pair fewer than the header declares.
        round_trip(12_000, 11_999);
    }

    fn round_trip(n: u32, stored: u32) {
        let dir = tempfile::tempdir().unwrap();
        let raw_dir = dir.path().join("raw");
        let out = dir.path().join("out");
        fs::create_dir_all(&raw_dir).unwrap();
        fs::create_dir_all(&out).unwrap();
        let frames = recording(&raw_dir, n, stored);
        let entries = catalogue(&raw_dir, &["SY_test.dat1-2".into()]).unwrap();
        assert!(
            entries.iter().all(|e| e.layout.is_some()),
            "{}",
            entries[0].reason
        );
        write_catalogue(&entries, &raw_dir, &out.join("catalogue.h5")).unwrap();
        let reference = entries[0].layout.as_ref().unwrap().first.clone();
        let cfg = Config {
            target_frequency_hz: 430e6,
            receiver_center_hz: 436e6,
            input_rate_hz: 16_000_000,
        };
        write_processing(&out, &cfg, &reference, "test").unwrap();
        let files = read_catalogue(&out.join("catalogue.h5"), &raw_dir).unwrap();
        let dec = cfg.decimator();
        let first_unit = unit_of_ticks(frames[0].0);
        for u in [first_unit, first_unit + 1] {
            process_unit(&files, &reference, &cfg, &dec, &out, u).unwrap();
        }
        let mut r = rdigital_rf::Reader::open([&out]).unwrap();
        let (a, b) = r.bounds(CHANNEL).unwrap().unwrap();
        let got = r.read_as::<Complex32>(CHANNEL, a..b + 1, 0).unwrap();
        // Only 436 MHz frames: six windows, each one contiguous block.
        let expected: Vec<_> = frames
            .iter()
            .filter(|f| f.1 == 30)
            .map(|f| dec.valid_outputs(f.0 as u64 * 400 + 6400, stored as usize))
            .collect();
        let mut blocks: Vec<std::ops::Range<u64>> = Vec::new();
        for blk in &got.blocks {
            let end = blk.start + blk.data.len() as u64;
            match blocks.last_mut() {
                Some(l) if l.end == blk.start => l.end = end,
                _ => blocks.push(blk.start..end),
            }
            for (i, v) in blk.data.iter().enumerate() {
                let k = blk.start + i as u64;
                let t = (k as i64 - 1_795_215_600 * 200_000) as f64 / 200e3;
                let e = num_complex::Complex64::from_polar(1000., 2. * PI * 5e3 * t);
                assert!(
                    (v.re as f64 - e.re).abs() < 0.6 && (v.im as f64 - e.im).abs() < 0.6,
                    "sample {k}: {v} vs {e}"
                );
            }
        }
        assert_eq!(blocks, expected);
        // Per-pulse metadata through the upstream-compatible writer.
        let unit_files: Vec<_> = fs::read_dir(out.join("units")).unwrap().collect();
        assert_eq!(unit_files.len(), 2);
        let mut pulses = 0;
        for u in [first_unit, first_unit + 1] {
            let s = hdf5::File::open(out.join("units").join(format!("unit-{u}.h5"))).unwrap();
            let t = s
                .dataset("utc_ticks_25us")
                .unwrap()
                .read_raw::<i64>()
                .unwrap();
            assert!(t.iter().all(|&x| unit_of_ticks(x) == u));
            pulses += t.len();
            let tail = s
                .dataset("tail_mean_power")
                .unwrap()
                .read_raw::<f64>()
                .unwrap();
            assert!(tail.iter().all(|&p| (p - 1e6).abs() < 2e3), "{tail:?}");
        }
        assert_eq!(pulses, 6);
        // Re-running a complete unit is a no-op; an incomplete one is rebuilt.
        fs::remove_file(out.join("units").join(format!("unit-{first_unit}.h5"))).unwrap();
        process_unit(&files, &reference, &cfg, &dec, &out, first_unit).unwrap();
    }
}
