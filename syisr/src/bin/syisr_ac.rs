include!("../glibc217.rs");
use anyhow::{ensure, Result};
use rayon::prelude::*;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};
use syisr_ac::{
    campaign::{self, Campaign},
    decode, fitting,
};
fn rank() -> (usize, usize) {
    let get = |a: &str, b: &str| {
        std::env::var(a)
            .or_else(|_| std::env::var(b))
            .ok()
            .and_then(|v| v.parse().ok())
    };
    (
        get("OMPI_COMM_WORLD_RANK", "PMI_RANK")
            .or_else(|| get("SLURM_PROCID", "SLURM_PROCID"))
            .unwrap_or(0),
        get("OMPI_COMM_WORLD_SIZE", "PMI_SIZE")
            .or_else(|| get("SLURM_NTASKS", "SLURM_NTASKS"))
            .unwrap_or(1),
    )
}
fn reference(
    path: &Path,
    d: &campaign::Dwell,
    heights: &[f64],
) -> Result<(Vec<Option<f64>>, Vec<Option<f64>>)> {
    use chrono::NaiveDateTime;
    use hdf5::types::FixedAscii;
    let f = hdf5::File::open(path)?;
    let ds = f.dataset("Fittedparameter")?;
    let shape = ds.shape();
    ensure!(shape.len() == 4 && shape[3] == 4, "unsupported L2 layout");
    let (nb, nt, nr) = (shape[0], shape[1], shape[2]);
    let dirs = f.dataset("Beamdir")?.read_raw::<f64>()?;
    let times = f.dataset("Time")?.read_raw::<FixedAscii<20>>()?;
    let beam = (0..nb)
        .min_by(|a, b| {
            ((dirs[*a * 2] - d.az).abs() + (dirs[*a * 2 + 1] - d.el).abs())
                .total_cmp(&((dirs[*b * 2] - d.az).abs() + (dirs[*b * 2 + 1] - d.el).abs()))
        })
        .unwrap();
    ensure!(
        (dirs[beam * 2] - d.az).abs() < 0.2 && (dirs[beam * 2 + 1] - d.el).abs() < 0.2,
        "no matching L2 beam"
    );
    let time = (0..nt)
        .filter_map(|j| {
            NaiveDateTime::parse_from_str(times[beam * nt + j].as_str().trim(), "%d-%b-%Y %H:%M:%S")
                .ok()
                .map(|t| (j, (t.and_utc().timestamp() as f64 - d.start).abs()))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .ok_or_else(|| anyhow::anyhow!("L2 clock"))?;
    ensure!(time.1 < 90., "L2 timestamp not matched");
    let p = ds.read_raw::<f32>()?;
    let error = f.dataset("Error")?.read_raw::<f32>()?;
    let state = f.dataset("Fitstate")?.read_raw::<f32>()?;
    let geo = f.dataset("GEO")?.read_raw::<f64>()?;
    let base = (beam * nt + time.0) * nr;
    let mut ne = vec![];
    let mut se = vec![];
    for h in heights {
        let mut values: Vec<_> = (0..nr)
            .filter(|j| {
                state[base + j] == 0. && p[(base + j) * 4].is_finite() && p[(base + j) * 4] > 1e7
            })
            .map(|j| {
                (
                    (geo[(base + j) * 3 + 2] - h).abs(),
                    p[(base + j) * 4] as f64,
                    error[(base + j) * 4] as f64,
                )
            })
            .collect();
        values.sort_by(|a, b| a.0.total_cmp(&b.0));
        if let Some(v) = values.first().filter(|v| v.0 < 40.) {
            ne.push(Some(v.1));
            se.push(if v.2.is_finite() && v.2 >= 0. {
                Some(v.2)
            } else {
                None
            });
        } else {
            ne.push(None);
            se.push(None);
        }
    }
    Ok((ne, se))
}
fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len()>=3,"syisr_ac index RAW PHASE L2 OUT | decode ROOT [THREADS] | fit ROOT [BOOTSTRAPS] | rejob INPUT_ROOT OUT_ROOT [JOB_ID_SUBSTRING] [visit|keep] | status ROOT");
    match a[1].as_str() {
        "index" => {
            ensure!(a.len() == 6, "index rawdir phase l2-or-none campaignroot");
            let root = Path::new(&a[5]);
            fs::create_dir_all(root)?;
            let c = campaign::index(
                Path::new(&a[2]),
                Path::new(&a[3]),
                if a[4] == "none" {
                    None
                } else {
                    Some(a[4].clone())
                },
                &root.join("campaign.h5"),
            )?;
            println!(
                "{} files,{} dwells,{} time/beam jobs",
                c.files.len(),
                c.dwells.len(),
                c.jobs.len()
            );
        }
        "decode" => {
            let root = Path::new(&a[2]);
            let c: Campaign = campaign::load(&root.join("campaign.h5"))?;
            let codes = decode::phase(
                if root.join("m32-reference.bc").exists() {
                    root.join("m32-reference.bc")
                } else {
                    PathBuf::from(&c.phase_table)
                }
                .as_path(),
            )?;
            let threads = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(4);
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build_global()?;
            fs::create_dir_all(root.join("decoded"))?;
            fs::create_dir_all(root.join("decode-failures"))?;
            // Only dwells used by some job (e.g. a beam-filtered campaign).
            let needed: std::collections::HashSet<usize> =
                c.jobs.iter().flat_map(|j| j.dwells.iter().copied()).collect();
            c.dwells.par_iter().filter(|d| needed.contains(&d.id)).for_each(|d| {
                let path = root.join("decoded").join(format!("{:06}.h5", d.id));
                if path.exists() {
                    return;
                }
                let result = (|| -> Result<()> {
                    let mut p = decode::decode(d, &codes, &path, true)?;
                    if let Some(l2) = &c.l2 {
                        match reference(Path::new(l2), d, &p.heights) {
                            Ok((ne, se)) => {
                                p.reference_ne = ne;
                                p.reference_ne_error = se;
                                let temporary = root
                                    .join("decoded")
                                    .join(format!("{:06}.reference.h5", d.id));
                                campaign::save(&temporary, &p)?;
                                let old = hdf5::File::open(&path)?;
                                let mask = old.dataset("voltage_mask")?.read_raw::<u8>()?;
                                drop(old);
                                let f = hdf5::File::open_rw(&temporary)?;
                                f.new_dataset::<u8>()
                                    .shape((p.pulses, 1334))
                                    .deflate(4)
                                    .create("voltage_mask")?
                                    .write_raw(&mask)?;
                                drop(f);
                                fs::rename(temporary, &path)?;
                            }
                            Err(e) => eprintln!("dwell{} L2 unavailable:{e}", d.id),
                        }
                    }
                    println!(
                        "DECODE {} pulses{} mask{:0.6}",
                        d.id,
                        p.pulses,
                        p.mask_summary.masked as f64 / p.mask_summary.total as f64
                    );
                    Ok(())
                })();
                if let Err(e) = result {
                    let _ = fs::remove_file(&path);
                    let _ = fs::write(
                        root.join("decode-failures")
                            .join(format!("{:06}.txt", d.id)),
                        format!("{e:#}"),
                    );
                    eprintln!("FAILED dwell{}:{e:#}", d.id);
                }
            });
            fs::write(
                root.join("DECODE_COMPLETE"),
                "all manifest dwells attempted\n",
            )?;
        }
        "fit" => {
            let root = Path::new(&a[2]);
            let c: Campaign = campaign::load(&root.join("campaign.h5"))?;
            let codes = decode::phase(
                if root.join("m32-reference.bc").exists() {
                    root.join("m32-reference.bc")
                } else {
                    PathBuf::from(&c.phase_table)
                }
                .as_path(),
            )?;
            let nboot = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(48);
            ensure!(nboot >= 32, "at least32 bootstrap draws required");
            let (rank, size) = rank();
            fs::create_dir_all(root.join("fits"))?;
            fs::create_dir_all(root.join("fit-failures"))?;
            let jobs: Vec<_> = c
                .jobs
                .iter()
                .enumerate()
                .filter(|(i, _)| i % size == rank)
                .map(|(_, j)| j)
                .collect();
            loop {
                let mut pending = 0;
                for j in &jobs {
                    let out = root.join("fits").join(format!("{}.h5", j.id));
                    let fail = root.join("fit-failures").join(format!("{}.txt", j.id));
                    if out.exists() || fail.exists() {
                        continue;
                    }
                    if !j
                        .dwells
                        .iter()
                        .all(|d| root.join("decoded").join(format!("{d:06}.h5")).exists())
                    {
                        if root.join("DECODE_COMPLETE").exists() {
                            fs::write(
                                fail,
                                "One or more raw dwell products failed or were unavailable\n",
                            )?;
                        } else {
                            pending += 1;
                        }
                        continue;
                    }
                    match fitting::fit(&c, j, root, &codes, nboot) {
                        Ok(p) => println!(
                            "FIT rank{rank}/{size} {} gates{} exposure{:0.1}",
                            j.id,
                            p.gates.len(),
                            p.exposure_s
                        ),
                        Err(e) => {
                            fs::write(fail, format!("{e:#}"))?;
                            eprintln!("FAILED {}:{e:#}", j.id);
                        }
                    }
                }
                if pending == 0 {
                    break;
                }
                std::thread::sleep(Duration::from_secs(15));
            }
            fs::write(
                root.join(format!("MPI_RANK_{rank:03}_COMPLETE")),
                format!("{size} ranks\n"),
            )?;
        }
        // Decode the Digital RF channel in fixed UTC windows; each consistent
        // 64-phase run of at least 512 pulses becomes one dwell, id = window*16+run.
        "decode-drf-campaign" => {
            ensure!(a.len() == 8, "decode-drf-campaign DRF_ROOT START_UNIX END_UNIX ROOT WINDOW_S PHASE_TABLE");
            let drf = Path::new(&a[2]);
            let (t0, t1): (f64, f64) = (a[3].parse()?, a[4].parse()?);
            let root = Path::new(&a[5]);
            let window: f64 = a[6].parse()?;
            let codes = decode::phase(Path::new(&a[7]))?;
            let (rank, size) = rank();
            fs::create_dir_all(root.join("decoded"))?;
            fs::create_dir_all(root.join("decode-failures"))?;
            let nw = ((t1 - t0) / window).ceil() as usize;
            for w in (0..nw).filter(|w| w % size == rank) {
                let done = root.join("decoded").join(format!("window-{w:06}.done"));
                if done.exists() {
                    continue;
                }
                let ws = t0 + w as f64 * window;
                let result = (|| -> Result<usize> {
                    let (layout, mut runs) =
                        syisr_ac::drf_input::read_cycle(drf, ws, ws + window, codes.len() as u64)?;
                    runs.sort_by_key(|r| std::cmp::Reverse(r.frames.len()));
                    let mut n = 0;
                    for (k, mut run) in runs.into_iter().take(16).enumerate() {
                        if run.frames.len() < 512 {
                            continue;
                        }
                        run.dwell.id = w * 16 + k;
                        let path = root.join("decoded").join(format!("{:06}.h5", run.dwell.id));
                        if decode::decode_frames(&run.dwell, run.frames, &layout, &codes, &path, false).is_ok() {
                            n += 1;
                        }
                    }
                    Ok(n)
                })();
                match result {
                    Ok(n) => {
                        fs::write(&done, format!("{n}\n"))?;
                        println!("rank {rank} window {w} dwells {n}");
                    }
                    Err(e) => {
                        fs::write(root.join("decode-failures").join(format!("window-{w:06}.txt")), format!("{e:#}\n"))?;
                        fs::write(&done, "0\n")?;
                    }
                }
            }
        }
        // Build campaign.h5 for `fit`. Without INTEGRATION_S: one job per decode
        // window. With it: one job per (UTC slot of INTEGRATION_S, beam), id
        // `{slot}_az{az_raw}_el{el_raw}` as in the raw-data campaigns.
        "assemble-drf" => {
            ensure!(
                (5..=6).contains(&a.len()),
                "assemble-drf ROOT DRF_ROOT PHASE_TABLE [INTEGRATION_S]"
            );
            let integration: Option<f64> = a.get(5).map(|v| v.parse()).transpose()?;
            let root = Path::new(&a[2]);
            let mut dwells = vec![];
            for e in fs::read_dir(root.join("decoded"))? {
                let p = e?.path();
                let name = p.file_name().unwrap().to_string_lossy().to_string();
                if name.len() == 9 && name.ends_with(".h5") {
                    let d: decode::ProductDwell = campaign::load(&p)?;
                    dwells.push(d.dwell);
                }
            }
            dwells.sort_by_key(|d| d.id);
            let key = |d: &syisr_ac::campaign::Dwell| match integration {
                None => format!("w{:06}", d.id / 16),
                Some(s) => format!(
                    "{}_az{}_el{}",
                    (d.start / s).floor() as i64 * s as i64,
                    d.az_raw,
                    d.el_raw
                ),
            };
            let mut jobs: Vec<campaign::Job> = vec![];
            for d in &dwells {
                let id = key(d);
                match jobs.iter_mut().find(|j| j.id == id) {
                    Some(j) => {
                        j.dwells.push(d.id);
                        j.start = j.start.min(d.start);
                        j.end = j.end.max(d.end);
                    }
                    None => jobs.push(campaign::Job {
                        id,
                        start: d.start,
                        end: d.end,
                        az: d.az,
                        el: d.el,
                        dwells: vec![d.id],
                    }),
                }
            }
            let c = Campaign {
                schema: "syisr-ac-drf-campaign-v1".into(),
                raw_root: a[3].clone(),
                phase_table: a[4].clone(),
                l2: None,
                dwells,
                jobs,
                files: vec![],
                quarantined: vec![],
            };
            campaign::save(&root.join("campaign.h5"), &c)?;
            fs::write(root.join("DECODE_COMPLETE"), "")?;
            println!("{} dwells, {} jobs", c.dwells.len(), c.jobs.len());
        }
        "decode-drf" => {
            ensure!(
                (6..=7).contains(&a.len()),
                "decode-drf DRF_ROOT START_UNIX END_UNIX OUT.h5 PHASE_TABLE [all]"
            );
            let codes = decode::phase(Path::new(&a[6]))?;
            let (layout, runs) =
                syisr_ac::drf_input::read(Path::new(&a[2]), a[3].parse()?, a[4].parse()?)?;
            println!("layout {layout:?}; {} consistent runs", runs.len());
            let out = Path::new(&a[5]);
            let run = runs
                .into_iter()
                .max_by_key(|r| r.frames.len())
                .ok_or_else(|| anyhow::anyhow!("no runs"))?;
            println!(
                "decoding {} pulses from {:.3} to {:.3} UTC unix s, az {:.2} el {:.2}",
                run.frames.len(),
                run.dwell.start,
                run.dwell.end,
                run.dwell.az,
                run.dwell.el
            );
            let p = decode::decode_frames(&run.dwell, run.frames, &layout, &codes, out, false)?;
            println!(
                "{} cycles, {} gates, masked fraction {:.4}",
                p.cycles,
                p.heights.len(),
                p.mask_summary.masked as f64 / p.mask_summary.total as f64
            );
        }
        "rejob" => {
            // One job per beam visit (consecutive dwells of one beam, gaps
            // < 1 s, e.g. split at a 30 min boundary): the L2 cadence. The
            // decoded products are shared through a symlinked decoded/.
            ensure!(
                (4..=6).contains(&a.len()),
                "rejob INPUT_ROOT OUT_ROOT [JOB_ID_SUBSTRING] [visit|keep]"
            );
            // keep: retain the input jobs (e.g. 30 min windows), only filtered.
            let keep = a.get(5).is_some_and(|m| m == "keep");
            let input = fs::canonicalize(&a[2])?;
            let out = Path::new(&a[3]);
            fs::create_dir_all(out)?;
            let mut c: Campaign = campaign::load(&input.join("campaign.h5"))?;
            let usable = |d: &syisr_ac::campaign::Dwell| {
                d.pulses >= (64 - d.first_code as usize) % 64 + 64
            };
            let mut jobs: Vec<syisr_ac::campaign::Job> = vec![];
            let mut last: Option<usize> = None;
            for d in &c.dwells {
                let joined = last.is_some_and(|l| {
                    let p = &c.dwells[l];
                    p.az_raw == d.az_raw && p.el_raw == d.el_raw && d.start - p.end < 1.
                });
                if !joined {
                    jobs.push(syisr_ac::campaign::Job {
                        id: format!("{:.0}_az{}_el{}", d.start.floor(), d.az_raw, d.el_raw),
                        start: d.start,
                        end: d.end,
                        az: d.az,
                        el: d.el,
                        dwells: vec![],
                    });
                }
                let j = jobs.last_mut().unwrap();
                j.end = d.end;
                if usable(d) {
                    j.dwells.push(d.id);
                }
                last = Some(d.id);
            }
            if keep {
                jobs = c.jobs.clone();
            }
            jobs.retain(|j| !j.dwells.is_empty());
            // Optional beam selection, e.g. "el16384" keeps vertical visits.
            if let Some(f) = a.get(4) {
                jobs.retain(|j| j.id.contains(f.as_str()));
            }
            println!(
                "{} {} jobs (from {} input jobs)",
                jobs.len(),
                if keep { "kept" } else { "visit" },
                c.jobs.len()
            );
            c.jobs = jobs;
            if !keep {
                c.schema = format!("{}; jobs per beam visit", c.schema);
            }
            campaign::save(&out.join("campaign.h5"), &c)?;
            let link = out.join("decoded");
            if !link.exists() {
                std::os::unix::fs::symlink(input.join("decoded"), &link)?;
            }
            if input.join("DECODE_COMPLETE").exists() {
                fs::copy(input.join("DECODE_COMPLETE"), out.join("DECODE_COMPLETE"))?;
            }
            if input.join("m32-reference.bc").exists() {
                fs::copy(input.join("m32-reference.bc"), out.join("m32-reference.bc"))?;
            }
        }
        "status" => {
            let root = Path::new(&a[2]);
            let c: Campaign = campaign::load(&root.join("campaign.h5"))?;
            let count = |sub: &str| -> usize {
                fs::read_dir(root.join(sub))
                    .map(|d| {
                        d.filter_map(|v| v.ok())
                            .filter(|v| {
                                v.path()
                                    .extension()
                                    .is_some_and(|e| e == "h5" || e == "txt")
                            })
                            .count()
                    })
                    .unwrap_or(0)
            };
            println!(
                "dwells {}/{}; profiles {}/{}; decode failures{}; fit failures{}",
                count("decoded"),
                c.dwells.len(),
                count("fits"),
                c.jobs.len(),
                count("decode-failures"),
                count("fit-failures")
            );
        }
        _ => anyhow::bail!("unknown mode"),
    };
    Ok(())
}
