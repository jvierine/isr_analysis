//! ionline_drf catalogue RAW_DIR OUT_ROOT RX_CENTER_HZ PREFIX...   (centre = header tx frequency)
//! ionline_drf worker RAW_DIR OUT_ROOT           (SLURM_PROCID / SLURM_NTASKS)
//! ionline_drf status OUT_ROOT
include!("../glibc217.rs");
use anyhow::{ensure, Context, Result};
use std::path::PathBuf;
use syisr_ionline_drf::convert::{self, Config};
use syisr_ionline_drf::raw;

fn env_usize(n: &str, default: usize) -> usize {
    std::env::var(n)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn config(out_root: &std::path::Path) -> Result<Config> {
    let f = hdf5::File::open(out_root.join("processing.h5"))?;
    let a = |n: &str| -> Result<f64> { Ok(f.attr(n)?.read_scalar::<f64>()?) };
    Ok(Config {
        target_frequency_hz: a("target_frequency_hz")?,
        receiver_center_hz: a("receiver_center_frequency_hz")?,
        input_rate_hz: a("input_sample_rate_hz")? as u64,
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("catalogue") => {
            ensure!(
                args.len() >= 6,
                "catalogue RAW_DIR OUT_ROOT RX_CENTER_HZ PREFIX..."
            );
            let raw_dir = PathBuf::from(&args[2]);
            let out = PathBuf::from(&args[3]);
            let rx: f64 = args[4].parse()?;
            std::fs::create_dir_all(&out)?;
            let entries = convert::catalogue(&raw_dir, &args[5..])?;
            let reference = entries
                .iter()
                .find_map(|e| e.layout.as_ref().map(|l| l.first.clone()))
                .context("no readable recording file")?;
            let good = entries.iter().filter(|e| e.layout.is_some()).count();
            convert::write_catalogue(&entries, &raw_dir, &out.join("catalogue.h5"))?;
            // The ion line is centred on the transmitter frequency of the
            // recording (430 MHz in 2026-11; 432 MHz on 2026-12-02).
            let cfg = Config {
                target_frequency_hz: reference.tx_frequency_hz,
                receiver_center_hz: rx,
                input_rate_hz: reference.sample_rate_hz,
            };
            ensure!(
                (cfg.shift_hz().abs() + 100e3) < reference.sample_rate_hz as f64 / 2.,
                "transmitter frequency +-100 kHz is outside the receiver passband"
            );
            let provenance = format!(
                "syisr-ionline-drf {} source commit {}",
                env!("CARGO_PKG_VERSION"),
                std::env::var("SOURCE_GIT_COMMIT").unwrap_or_else(|_| "unrecorded".into())
            );
            convert::write_processing(&out, &cfg, &reference, &provenance)?;
            println!(
                "{} files, {good} readable; reference {:?}",
                entries.len(),
                reference
            );
        }
        Some("worker") => {
            ensure!(args.len() == 4, "worker RAW_DIR OUT_ROOT");
            let raw_dir = PathBuf::from(&args[2]);
            let out = PathBuf::from(&args[3]);
            let rank = env_usize("SLURM_PROCID", 0);
            let ranks = env_usize("SLURM_NTASKS", 1);
            let cfg = config(&out)?;
            let dec = cfg.decimator();
            let files = convert::read_catalogue(&out.join("catalogue.h5"), &raw_dir)?;
            let reference = raw::layout(&files[0].0)?.first;
            let lo = convert::unit_of_ticks(files.iter().map(|f| f.1).min().unwrap());
            let hi = convert::unit_of_ticks(files.iter().map(|f| f.2).max().unwrap());
            let units: Vec<i64> = (lo..=hi).collect();
            for (i, &u) in units.iter().enumerate() {
                if i % ranks != rank {
                    continue;
                }
                let t = std::time::Instant::now();
                match convert::process_unit(&files, &reference, &cfg, &dec, &out, u) {
                    Ok(s) => println!(
                        "rank {rank} unit {u} pulses {} excluded {} other-tuning {} {:.1}s",
                        s.pulses,
                        s.excluded,
                        s.other_tuning,
                        t.elapsed().as_secs_f64()
                    ),
                    Err(e) => {
                        eprintln!("rank {rank} unit {u} FAILED: {e:#}");
                        return Err(e);
                    }
                }
            }
        }
        Some("status") => {
            let out = PathBuf::from(&args[2]);
            let done = std::fs::read_dir(out.join("units"))
                .map(|d| {
                    d.filter_map(|e| e.ok())
                        .filter(|e| e.file_name().to_string_lossy().ends_with(".h5"))
                        .count()
                })
                .unwrap_or(0);
            println!("{done} units complete");
        }
        _ => anyhow::bail!("usage: ionline_drf catalogue|worker|status ..."),
    }
    Ok(())
}
