//! Native voltage decoding and exact2023 frame timing. Scientific arrays HDF5.
use anyhow::{ensure, Result};
use barker88::{Decoder, CODE, NS};
use chrono::{Duration, FixedOffset, NaiveDate, TimeZone};
use hdf5::File as H5;
use num_complex::Complex64 as C;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufReader, Read},
    path::Path,
};
const RANGE_KM_PER_US: f64 = 0.149896229;
fn vector(h: &H5, key: &str, v: &[f64]) -> Result<()> {
    h.new_dataset_builder().with_data(v).create(key)?;
    Ok(())
}
fn matrix(h: &H5, key: &str, v: &[f64], n: usize, m: usize) -> Result<()> {
    h.new_dataset::<f64>()
        .shape((n, m))
        .create(key)?
        .write_raw(v)?;
    Ok(())
}
fn metadata(h: &H5, v: serde_json::Value) -> Result<()> {
    h.new_dataset_builder()
        .with_data(&serde_json::to_vec(&v)?)
        .create("metadata_json")?;
    Ok(())
}
fn header(b: &[u8; 1024]) -> Result<(f64, f64, f64, usize, f64)> {
    let u16at = |o| u16::from_le_bytes([b[o], b[o + 1]]);
    let u32at = |o| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    ensure!(
        u32at(0) == 0xaaaa5555 && u32at(1020) == 0xaa5555aa,
        "bad frame sentinels"
    );
    ensure!(
        b[36] == 0x21 && b[37] >> 4 == 2 && b[764] == 1,
        "unsupported waveform/sampling/bandwidth/DBF"
    );
    ensure!(
        u16at(988) == 390 && u16at(668) + 1 == 30 && u16at(980) == 14000,
        "unsupported timing"
    );
    let date = NaiveDate::from_ymd_opt(2000 + b[13] as i32, b[12] as u32, b[15] as u32)
        .ok_or_else(|| anyhow::anyhow!("invalid civil date"))?;
    // Archive audit: 52 consecutive 14-ms frames retain the previous date
    // and hour 24 at midnight. Accept this specific counter carry only.
    let dt = if b[14] == 24 && b[17] == 0 && b[16] == 0 {
        date.and_hms_opt(0, 0, 0).unwrap() + Duration::days(1)
    } else {
        date.and_hms_opt(b[14] as u32, b[17] as u32, b[16] as u32)
            .ok_or_else(|| anyhow::anyhow!("invalid civil clock"))?
    };
    let utc = FixedOffset::east_opt(8 * 3600)
        .unwrap()
        .from_local_datetime(&dt)
        .single()
        .unwrap()
        .timestamp() as f64
        + u16at(18) as f64 * 25e-6;
    let count = u32at(768) as usize + 1;
    ensure!(
        count == 1321 && u16at(18) < 40000,
        "unsupported2023 gate layout/clock"
    );
    Ok((
        utc,
        u16at(856) as f64 * 360. / 65536.,
        u16at(858) as f64 * 360. / 65536.,
        count,
        u16at(766) as f64,
    ))
}
struct Bin {
    sum: Vec<f64>,
    sum2: Vec<f64>,
    max: Vec<f64>,
    noise: f64,
    count: usize,
    min_t: f64,
    max_t: f64,
    sum_t: f64,
    pulse_times: Vec<f64>,
}
fn reduce(
    input: &Path,
    out: &Path,
    start: f64,
    stop: f64,
    delay: f64,
    all_beams: bool,
    template_path: Option<&Path>,
) -> Result<()> {
    let mut f = BufReader::with_capacity(1024 * 1024, File::open(input)?);
    let mut decoder = Decoder::new();
    let template = template_path
        .map(|p| -> Result<Vec<f64>> {
            Ok(H5::open(p)?
                .dataset("unit_partial_voltage_template")?
                .read_raw::<f64>()?)
        })
        .transpose()?;
    if let Some(v) = &template {
        ensure!(
            v.len() == 1321
                && v.iter().all(|x| x.is_finite())
                && v.iter().map(|x| x * x).sum::<f64>() > 0.,
            "invalid coherent partial-pulse template"
        );
    }

    let mut bins: BTreeMap<(i32, i32, i64), Bin> = BTreeMap::new();
    let mut header_bytes = [0u8; 1024];
    let mut frames = 0usize;
    let mut zenith = 0usize;
    let mut ranges = vec![];
    let mut boundary = vec![];
    loop {
        if f.read(&mut header_bytes[..1])? == 0 {
            break;
        }
        f.read_exact(&mut header_bytes[1..])?;
        let (t, az, el, n, gate) = header(&header_bytes)?;
        frames += 1;
        if (!all_beams && el < 89.9) || t < start || t >= stop {
            f.seek_relative((n * 8) as i64)?;
            continue;
        }
        if ranges.is_empty() {
            ranges = (0..n)
                .map(|j| (gate + j as f64 * 10. - delay) * RANGE_KM_PER_US)
                .collect();
            boundary = decoder.boundary_l1(n);
        }
        let mut raw = vec![0u8; n * 8];
        f.read_exact(&mut raw)?;
        let mut iq: Vec<_> = raw
            .chunks_exact(8)
            .map(|b| {
                C::new(
                    i32::from_le_bytes(b[4..].try_into().unwrap()) as f64,
                    i32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
                )
            })
            .collect();
        if let Some(v) = &template {
            // Fit and remove only the physically modeled partial coded pulse.
            // Complex amplitude is estimated independently for every pulse.
            let norm: f64 = v.iter().map(|x| x * x).sum();
            let amplitude: C = iq.iter().zip(v).map(|(y, h)| *y * *h).sum::<C>() / norm;
            for (y, h) in iq.iter_mut().zip(v) {
                *y -= amplitude * *h;
            }
        }
        let y = decoder.apply(&iq);
        let power: Vec<_> = y.iter().map(|c| c.norm_sqr()).collect();
        let mut far: Vec<_> = power
            .iter()
            .zip(&ranges)
            .zip(&boundary)
            .filter(|((_, r), edge)| **r >= 1750. && **r <= 1900. && **edge < 1e-3)
            .map(|((v, _), _)| *v)
            .collect();
        ensure!(far.len() >= 30, "insufficient noise-reference gates");
        far.sort_by(f64::total_cmp);
        let noise = far[far.len() / 2] / std::f64::consts::LN_2;
        let key = (
            (az * 65536. / 360.).round() as i32,
            (el * 65536. / 360.).round() as i32,
            (t / 60.).floor() as i64,
        );
        let bin = bins.entry(key).or_insert_with(|| Bin {
            sum: vec![0.; n],
            sum2: vec![0.; n],
            max: vec![0.; n],
            noise: 0.,
            count: 0,
            min_t: t,
            max_t: t,
            sum_t: 0.,
            pulse_times: vec![],
        });
        for (j, p) in power.into_iter().enumerate() {
            bin.sum[j] += p;
            bin.sum2[j] += p * p;
            bin.max[j] = bin.max[j].max(p);
        }
        bin.noise += noise;
        bin.count += 1;
        bin.max_t = t;
        bin.sum_t += t;
        bin.pulse_times.push(t);
        zenith += 1;
    }
    let tmp = out.with_extension("tmp.h5");
    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p)?;
    }
    let h = H5::create(&tmp)?;
    let nr = ranges.len();
    let nt = bins.len();
    vector(&h, "range_km", &ranges)?;
    vector(&h, "boundary_missing_kernel_l1_fraction", &boundary)?;
    let mut total = vec![];
    let mut signal = vec![];
    let mut sem = vec![];
    let mut maxima = vec![];
    let mut times = vec![];
    let mut counts = vec![];
    let mut noises = vec![];
    let mut spans = vec![];
    let mut angles = vec![];
    let mut mean_times = vec![];
    let mut pulse_times = vec![];
    for ((az, el, key), b) in &bins {
        times.push(*key as f64 * 60. + 30.);
        angles.extend([*az as f64 * 360. / 65536., *el as f64 * 360. / 65536.]);
        mean_times.push(b.sum_t / b.count as f64);
        pulse_times.push(hdf5::types::VarLenArray::from_slice(&b.pulse_times));
        counts.push(b.count as f64);
        let noise = b.noise / b.count as f64;
        noises.push(noise);
        spans.extend([b.min_t, b.max_t]);
        for j in 0..nr {
            let p = b.sum[j] / b.count as f64;
            total.push(p);
            signal.push(p - noise);
            sem.push(if b.count > 1 {
                ((b.sum2[j] / b.count as f64 - p * p).max(0.) / (b.count - 1) as f64).sqrt()
            } else {
                f64::NAN
            });
            maxima.push(b.max[j]);
        }
    }
    vector(&h, "time_unix_UTC_s", &times)?;
    vector(&h, "pulse_count", &counts)?;
    vector(&h, "actual_mean_pulse_time_utc", &mean_times)?;
    matrix(&h, "beam_az_el_deg", &angles, nt, 2)?;
    h.new_dataset_builder()
        .with_data(&pulse_times)
        .create("actual_pulse_times_utc")?;
    vector(&h, "decoded_noise_power", &noises)?;
    matrix(&h, "actual_pulse_time_bounds_utc", &spans, nt, 2)?;
    if nt > 0 {
        matrix(&h, "mean_total_power", &total, nt, nr)?;
        matrix(&h, "signed_signal", &signal, nt, nr)?;
        matrix(&h, "empirical_pulse_mean_sem", &sem, nt, nr)?;
        matrix(&h, "maximum_pulse_power", &maxima, nt, nr)?;
    }
    metadata(
        &h,
        serde_json::json!({"source":input,"method":"Lehtinen2004 sparse-code inverse then chip matched filter; linear convolution","coherent_partial_pulse_template":template_path,"raw_frame_complex_samples":1321,"sampling_hz":100000,"kernel_half_samples":barker88::HALF,"kernel_tail_l1_fraction":decoder.truncation_l1,"nominal_receiver_and_decoder_delay_us":delay,"absolute_range_calibrated":false,"range_convention":"decoded sample times relative to transmit leading edge, minus explicit adopted delay; no pulse-duration subtraction","clock":"BeijingUTC+8 raw header converted toUTC; audited hour24 minute0 second0 carry advances date by one day","units":"arbitrary squared voltage, signed noise subtraction","noise":"per-pulse decoded marginal median/log2 over1750--1900km, then minute mean; contamination can bias reference","beam":if all_beams {"all pointings"}else{"zenith >=89.9deg"},"frames_scanned":frames,"processed_pulses":zenith,"code":CODE,"subsamples_per_baud":NS}),
    )?;
    h.flush()?;
    drop(h);
    std::fs::rename(tmp, out)?;
    println!(
        "REDUCED {} frames={} zenith={} bins={}",
        input.display(),
        frames,
        zenith,
        nt
    );
    Ok(())
}
fn validate(out: &Path) -> Result<()> {
    barker88::validate()?;
    let mut d = Decoder::new();
    let h = H5::create(out)?;
    vector(
        &h,
        "inverse_offsets_samples",
        &d.offsets.iter().map(|k| *k as f64).collect::<Vec<_>>(),
    )?;
    vector(&h, "inverse_kernel", &d.kernel)?;
    let mut x = vec![C::new(0., 0.); 1321];
    x[600..639].copy_from_slice(&barker88::waveform());
    let y = d.apply(&x);
    vector(
        &h,
        "ideal_range_offset_us",
        &(0..1321)
            .map(|i| (i as f64 - 600.) * 10.)
            .collect::<Vec<_>>(),
    )?;
    vector(
        &h,
        "ideal_inverse_amplitude",
        &y.iter().map(|v| v.re).collect::<Vec<_>>(),
    )?;
    let matched: Vec<_> = (0..1321)
        .map(|j| {
            barker88::waveform()
                .iter()
                .enumerate()
                .filter_map(|(k, c)| x.get(j + k).map(|x| (*x * c.conj()).re / 39.))
                .sum()
        })
        .collect();
    vector(&h, "ideal_matched_amplitude", &matched)?;
    vector(
        &h,
        "boundary_missing_kernel_l1_fraction",
        &d.boundary_l1(1321),
    )?;
    metadata(
        &h,
        serde_json::json!({"paper":"doi:10.5194/angeo-22-1623-2004","minimum_sparse_code_spectrum":d.minimum_code_spectrum,"inverse_noise_gain_white_input":d.gain,"matched_noise_gain_white_input":1./39.,"inverse_to_matched_noise_ratio":d.gain*39.,"discarded_tail_l1_fraction":d.truncation_l1,"tests":"point response equals chip triangle; direct vs FFT linear convolution; end-target wraparound; boundary support"}),
    )?;
    Ok(())
}
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("validate") => validate(Path::new(&a[2])),
        Some("reduce") => reduce(
            Path::new(&a[2]),
            Path::new(&a[3]),
            a[4].parse()?,
            a[5].parse()?,
            a[6].parse()?,
            a.get(7).map(|s| s == "all").unwrap_or(false),
            a.get(8).map(|s| Path::new(s)),
        ),
        _ => anyhow::bail!(
            "validate OUT | reduce RAW OUT START_UTC_UNIX STOP_UTC_UNIX EXPLICIT_DELAY_US"
        ),
    }
}
