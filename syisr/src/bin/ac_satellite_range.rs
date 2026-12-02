//! ac_satellite_range CROSSINGS.h5 OUT.h5 MAX_SEPARATION_DEG MAX_CROSSINGS CAMPAIGN_ROOT...
//!
//! Range check of the alternating-code chain against catalogued satellites.
//! CROSSINGS.h5 is written by operations/ac_satellite_crossings.py (SGP4
//! predictions: utc_s, range_km, range_rate_km_s, separation_deg, beam az/el).
//! For each predicted crossing within MAX_SEPARATION_DEG of a beam, the dwell of
//! that beam containing the crossing (the MAX_CROSSINGS smallest separations)
//! is decoded through the production lag-
//! product chain with the satellite screen disabled (SYISR_NO_SCREEN). In the
//! complete code cycle containing the crossing (native 3 km gates at all
//! altitudes, SYISR_NATIVE_GATES; fit extent 1500 km), the target power per gate is
//! the sum of |decoded lag product| over lags 2..12 (whole and half baud). The
//! peak native gate within +-100 km of the predicted range, refined by a
//! three-point parabola in slant range, is the measured range. The predicted
//! range is evaluated at the cycle midpoint using the predicted range rate.
//! Offset = measured - predicted slant range; the implied receiver delay is
//! 2 offset / c (positive: echoes recorded late). A crossing is accepted when
//! the peak exceeds the median of the +-100 km window by 15 dB and the peak gate
//! is at least two gates inside the window.
include!("../glibc217.rs");
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::io::{BufReader, Seek, SeekFrom};
use std::path::Path;
use syisr_ac::{
    campaign::{self, Campaign},
    decode::{self, ProductDwell, NL},
};

fn read(f: &hdf5::File, n: &str) -> Result<Vec<f64>> {
    Ok(f.dataset(n)?.read_raw::<f64>()?)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 6, "ac_satellite_range CROSSINGS.h5 OUT.h5 MAX_SEPARATION_DEG MAX_CROSSINGS CAMPAIGN_ROOT...");
    std::env::set_var("SYISR_NO_SCREEN", "1");
    std::env::set_var("SYISR_NATIVE_GATES", "1");
    std::env::set_var("SYISR_MAX_ALTITUDE_KM", "1500");
    let cr = hdf5::File::open(&a[1])?;
    let t = read(&cr, "utc_s")?;
    let rng = read(&cr, "range_km")?;
    let rr = read(&cr, "range_rate_km_s")?;
    let sep = read(&cr, "separation_deg")?;
    let baz = read(&cr, "beam_azimuth_deg")?;
    let bel = read(&cr, "beam_elevation_deg")?;
    let norad = read(&cr, "norad_id")?;
    let max_sep: f64 = a[3].parse()?;
    let max_n: usize = a[4].parse()?;
    let roots: Vec<&String> = a[5..].iter().collect();
    let campaigns: Vec<Campaign> = roots
        .iter()
        .map(|r| campaign::load(&Path::new(r).join("campaign.h5")))
        .collect::<Result<_>>()?;
    let codes = decode::phase(Path::new(&format!("{}/m32-reference.bc", roots[0])))?;
    // Candidate crossings inside a dwell of their beam, processed in parallel.
    let mut candidates: Vec<(usize, &syisr_ac::campaign::Dwell)> = (0..t.len())
        .filter(|&i| sep[i] <= max_sep)
        .filter_map(|i| {
            campaigns
                .iter()
                .flat_map(|c| c.dwells.iter())
                .find(|d| (d.az - baz[i]).abs() < 0.05 && (d.el - bel[i]).abs() < 0.05 && d.start <= t[i] && t[i] <= d.end)
                .map(|d| (i, d))
        })
        .collect();
    eprintln!("{} crossings within {max_sep} deg fall inside a dwell of their beam", candidates.len());
    candidates.sort_by(|x, y| sep[x.0].total_cmp(&sep[y.0]));
    candidates.truncate(max_n);
    let mut rows: Vec<[f64; 12]> = candidates
        .par_iter()
        .filter_map(|&(i, d)| -> Option<[f64; 12]> {
            let r: Result<Option<[f64; 12]>> = (|| {
        let tmp = std::env::temp_dir().join(format!("ac-satellite-{}-{i}.h5", std::process::id()));
        let mut frames = vec![];
        for s in &d.spans {
            let mut f = BufReader::new(std::fs::File::open(&s.file)?);
            f.seek(SeekFrom::Start(s.offset))?;
            for _ in 0..s.pulses {
                frames.push(syisr_ac::reader::read_frame(&mut f)?.context("EOF")?);
            }
        }
        let p: ProductDwell = decode::decode_frames(d, frames, &decode::Layout::ac_100khz(), &codes, &tmp, false)?;
        let _ = std::fs::remove_file(&tmp);
        let ng = p.heights.len();
        // Cycle containing the crossing; cycle length from consecutive starts.
        let dur = if p.cycle_time.len() > 1 { p.cycle_time[1] - p.cycle_time[0] } else { 1.365 };
        let Some(cy) = (0..p.cycles).find(|&c| p.cycle_time[c] <= t[i] && t[i] < p.cycle_time[c] + dur) else {
            return Ok(None);
        };
        let mid = p.cycle_time[cy] + 0.5 * dur;
        let predicted = rng[i] + rr[i] * (mid - t[i]);
        let mut power = vec![0f64; ng];
        for g in 0..ng {
            for lag in 2..=12usize {
                let idx = cy * ng * NL + g * NL + (lag - 1);
                if p.valid[idx] {
                    power[g] += (p.values[idx][0].powi(2) + p.values[idx][1].powi(2)).sqrt();
                }
            }
        }
        let window: Vec<usize> = (0..ng).filter(|&g| (p.ranges[g] - predicted).abs() <= 100.).collect();
        if window.len() < 7 {
            return Ok(None);
        }
        let k = *window.iter().max_by(|x, y| power[**x].total_cmp(&power[**y])).unwrap();
        let mut w: Vec<f64> = window.iter().map(|g| power[*g]).collect();
        w.sort_by(|x, y| x.total_cmp(y));
        let background = w[w.len() / 2].max(1e-30);
        let snr_db = 10. * (power[k] / background).log10();
        let inside = k >= window[0] + 2 && k + 2 <= *window.last().unwrap();
        if k == 0 || k + 1 >= ng {
            return Ok(None);
        }
        let (y0, y1, y2) = (power[k - 1], power[k], power[k + 1]);
        let den = y0 - 2. * y1 + y2;
        let frac = if den < 0. { (0.5 * (y0 - y2) / den).clamp(-0.5, 0.5) } else { 0. };
        let step = p.ranges[k + 1] - p.ranges[k];
        let measured = p.ranges[k] + frac * step;
        let offset = measured - predicted;
        let accepted = snr_db >= 15. && inside;
        println!(
            "NORAD {:.0} t {:.1} beam {:.1}/{:.1} sep {:.2} predicted {:.2} measured {:.2} offset {:+.2} km (delay {:+.1} us) SNR {:.1} dB {}",
            norad[i], mid, baz[i], bel[i], sep[i], predicted, measured, offset, 2. * offset / 299792.458 * 1e6, snr_db,
            if accepted { "accepted" } else { "rejected" }
        );
        Ok(Some([norad[i], mid, baz[i], bel[i], sep[i], predicted, measured, offset, snr_db, f64::from(u8::from(accepted)), rr[i], d.id as f64]))
            })();
            match r {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("crossing {} (NORAD {}): {e:#}", t[i], norad[i]);
                    None
                }
            }
        })
        .collect();
    rows.sort_by(|x, y| x[1].total_cmp(&y[1]));
    ensure!(!rows.is_empty(), "no decodable crossings");
    let h = hdf5::File::create(&a[2])?;
    let names = [
        "norad_id", "cycle_mid_utc_s", "beam_azimuth_deg", "beam_elevation_deg", "separation_deg",
        "predicted_range_km", "measured_range_km", "offset_km", "peak_snr_db", "accepted", "range_rate_km_s", "dwell_id",
    ];
    for (j, n) in names.iter().enumerate() {
        let v: Vec<f64> = rows.iter().map(|r| r[j]).collect();
        h.new_dataset_builder().with_data(&v).create(*n)?;
    }
    let mut off: Vec<f64> = rows.iter().filter(|r| r[9] > 0.).map(|r| r[7]).collect();
    off.sort_by(|x, y| x.total_cmp(y));
    if !off.is_empty() {
        let med = off[off.len() / 2];
        let mut dev: Vec<f64> = off.iter().map(|x| (x - med).abs()).collect();
        dev.sort_by(|x, y| x.total_cmp(y));
        let mad = 1.4826 * dev[dev.len() / 2];
        h.new_attr::<f64>().shape(()).create("median_offset_km")?.write_scalar(&med)?;
        h.new_attr::<f64>().shape(()).create("offset_robust_sd_km")?.write_scalar(&mad)?;
        h.new_attr::<f64>().shape(()).create("accepted_crossings")?.write_scalar(&(off.len() as f64))?;
        println!(
            "{} accepted of {} decoded: median offset {:+.2} km (robust sd {:.2} km, s.e. {:.2} km) = delay {:+.1} us",
            off.len(), rows.len(), med, mad, 1.2533 * mad / (off.len() as f64).sqrt(), 2. * med / 299792.458 * 1e6
        );
    }
    h.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("method")?.write_scalar(
        &"Production AC lag-product decoding with the screen disabled; per gate sum of |lag product| over lags 2..12 in the code cycle containing the predicted crossing; three-point parabolic peak in slant range within +-100 km of the SGP4 prediction (at cycle midpoint, linear in range rate); accepted if peak >= 15 dB above the window median and >= 2 gates inside the window. Slant ranges use the decoder gate geometry (gate front 667 us minus SYISR_RANGE_DELAY_US)."
            .parse::<hdf5::types::VarLenUnicode>()?,
    )?;
    Ok(())
}
