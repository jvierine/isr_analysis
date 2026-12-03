use anyhow::{ensure, Result};
use rayon::prelude::*;
use std::path::Path;
use syisr_ac::{campaign, lp480};
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    ensure!(
        a.len() >= 4 || (a.len() == 3 && a[1] == "calibrate"),
        "index RAW OUT_H5 | prepare INDEX_H5 OUTPUT_DIR"
    );
    match a[1].as_str() {
        "uncertainty-normal" => {
            ensure!(a.len() == 5, "uncertainty-normal INPUT FIT_H5 OUTPUT_H5");
            syisr_ac::lp480_fit::uncertainty_normal(
                Path::new(&a[2]), Path::new(&a[3]), Path::new(&a[4]),
            )?;
        }
        "receiver-raw-tail" => {syisr_ac::lp480_receiver::raw_tail(Path::new(&a[2]),Path::new(&a[3]))?;}
        "receiver-stored-tail" => {syisr_ac::lp480_receiver::stored_tail(Path::new(&a[2]),Path::new(&a[3]))?;}
        "receiver-copy-covariance" => {syisr_ac::lp480_receiver::copy_covariance(Path::new(&a[2]),Path::new(&a[3]))?;}
        "receiver-affine-reference" => {ensure!(a.len()==5,"receiver-affine-reference QUIET_COVARIANCE VARIATION_AUDIT OUTPUT");syisr_ac::lp480_receiver::affine_reference(Path::new(&a[2]),Path::new(&a[3]),Path::new(&a[4]))?;}
        "receiver-report" => {ensure!(a.len()==6||a.len()==7,"receiver-report COVARIANCE ORIGINAL_INPUT QUIET_COVARIANCE OUTPUT [CALIBRATION_H5]");syisr_ac::lp480_receiver::report(Path::new(&a[2]),Path::new(&a[3]),Path::new(&a[4]),Path::new(&a[5]),a.get(6).map(|s|Path::new(s)))?;}
        "cached-index" => {syisr_ac::lp480_extend::cached_index(Path::new(&a[2]),Path::new(&a[3]))?;}
        "daily-index" => {
            ensure!(a.len()>=6,"daily-index OUTPUT START_UTC END_UTC INDEX...");
            syisr_ac::lp480_extend::daily_index(&a[5..].iter().map(std::path::PathBuf::from).collect::<Vec<_>>(),a[3].parse()?,a[4].parse()?,Path::new(&a[2]))?;
        }
        "noise-covariance-inputs" => {
            ensure!(a.len()==6,"noise-covariance-inputs ORIGINAL_DECODED CAMPAIGN_INPUT DIAGNOSTIC_H5 OUTPUT");
            syisr_ac::lp480_fit::noise_covariance_inputs(Path::new(&a[2]),Path::new(&a[3]),Path::new(&a[4]),Path::new(&a[5]))?;
        }
        "noise-coherence" => {
            ensure!(a.len()>=5,"noise-coherence DECODED_ROOT OUTPUT_H5 TIME...");
            let times=a[4..].iter().map(|t|t.parse::<i64>()).collect::<std::result::Result<Vec<_>,_>>()?;
            syisr_ac::lp480_fit::noise_coherence(Path::new(&a[2]),Path::new(&a[3]),&times)?;
        }
        "noise-pilot-inputs" => {
            ensure!(a.len()==6,"noise-pilot-inputs COMPACT_INPUT DIAGNOSTIC_H5 OUTPUT mean|anchored");
            syisr_ac::lp480_fit::noise_pilot_inputs(Path::new(&a[2]),Path::new(&a[3]),Path::new(&a[4]),&a[5])?;
        }
        "noise-sensitivity" => {
            ensure!(a.len()>=6,"noise-sensitivity DECODED_ROOT RESPONSE_H5 OUTPUT_H5 TIME...");
            let times=a[5..].iter().map(|t|t.parse::<i64>()).collect::<std::result::Result<Vec<_>,_>>()?;
            syisr_ac::lp480_fit::noise_sensitivity(Path::new(&a[2]),Path::new(&a[3]),Path::new(&a[4]),&times)?;
        }
        "noise-refine" => {syisr_ac::lp480_fit::noise_refine(Path::new(&a[2]),Path::new(&a[3]))?;}
        "profile-h-refine" => {
            ensure!(a.len()>=7,"profile-h-refine INPUT FIT_DIR COARSE_DIR OUTPUT TIME...");
            let(rank,size)=lp480::worker()?;
            std::env::set_var("SYISR_FIX_HELIUM_ZERO","1");std::env::set_var("SYISR_AUTODIFF_JOINT","1");
            std::env::remove_var("SYISR_TEMPORAL_ROBUST_DELTA");
            for(i,t)in a[6..].iter().enumerate(){for target in 0..6{if(i*6+target)%size!=rank{continue;}
                syisr_ac::lp480_profile::refine(Path::new(&a[2]),&Path::new(&a[3]).join(format!("{t}.h5")),Path::new(&a[4]),Path::new(&a[5]),target)?;
            }}
        }
        "noise-audit" => {
            ensure!(a.len()>=5,"noise-audit DECODED_ROOT OUTPUT_H5 TIME...");
            let times=a[4..].iter().map(|t|t.parse::<i64>()).collect::<std::result::Result<Vec<_>,_>>()?;
            syisr_ac::lp480_fit::noise_audit(Path::new(&a[2]),Path::new(&a[3]),&times)?;
        }
        "profile-h" => {
            ensure!(a.len()>=6,"profile-h INPUT FIT_DIRECTORY OUTPUT TIME...");
            let(rank,size)=lp480::worker()?;
            std::env::set_var("SYISR_FIX_HELIUM_ZERO","1");
            std::env::set_var("SYISR_AUTODIFF_JOINT","1");
            for(i,t)in a[5..].iter().enumerate(){for case in 0..19{
                if(i*19+case)%size!=rank{continue;}
                syisr_ac::lp480_fit::profile_h_case(Path::new(&a[2]),&Path::new(&a[3]).join(format!("{t}.h5")),Path::new(&a[4]),case)?;
            }}
        }
        "geometry" => {
            let az: f64 = a[2].parse()?;
            let el: f64 = a[3].parse()?;
            for range in [300., 400., 500., 600., 700.] {
                let (b, aspect) = syisr_ac::theory::Theory::beam_field_at_year(
                    range,
                    az,
                    el,
                    2023. + 319. / 365.25,
                )?;
                let electron =
                    1.602176634e-19 * b * 1e-9 / (std::f64::consts::TAU * 9.1093837139e-31);
                let oxygen =
                    1.602176634e-19 * b * 1e-9 / (std::f64::consts::TAU * 16. * 1.66053906892e-27);
                println!(
                    "{}",
                    serde_json::json!({"slant_range_km":range,"altitude_km":lp480::altitude(range,el),"field_nT":b,"aspect_from_perpendicular_deg":aspect,"cold_dense_O_lower_hybrid_Hz":(electron*oxygen).sqrt(),"qualification":"Cold, dense, pure O+ perpendicular reference scale; not a warm finite-aspect gyroline prediction"})
                );
            }
        }
        "index" => {
            lp480::index(Path::new(&a[2]), Path::new(&a[3]))?;
        }
        "extend" => {
            ensure!(a.len() == 5, "extend BASE_RUN ADDITIONAL_RAW OUTPUT_RUN");
            syisr_ac::lp480_extend::extend(Path::new(&a[2]), Path::new(&a[3]), Path::new(&a[4]))?;
        }
        "support" => {
            let m: lp480::Manifest = campaign::load(Path::new(&a[2]))?;
            let mut rows = std::collections::BTreeMap::new();
            for j in &m.jobs {
                rows.entry((j.az.to_bits(), j.el.to_bits(), j.front_us.to_bits()))
                    .or_insert_with(|| lp480::range_support(j));
            }
            let rows = rows.into_values().collect::<Vec<_>>();
            campaign::save(Path::new(&a[3]), &rows)?;
            for row in rows {
                println!("{}", row);
            }
        }
        "deduplicate" => {
            syisr_ac::lp480_extend::deduplicate(Path::new(&a[2]), Path::new(&a[3]))?;
        }
        "repair-index" => {
            lp480::repair_index(Path::new(&a[2]))?;
        }
        "prepare" => {
            let m: lp480::Manifest = campaign::load(Path::new(&a[2]))?;
            std::fs::create_dir_all(&a[3])?;
            let (rank, size) = lp480::worker()?;
            m.jobs
                .par_iter()
                .enumerate()
                .filter(|(i, j)| {
                    i % size == rank
                        && std::env::var("SYISR_PREPARE_ONLY").map_or(true, |id| id == j.id)
                })
                .map(|(_, j)| lp480::decode(j, &Path::new(&a[3]).join(format!("{}.h5", j.id))))
                .collect::<Result<Vec<_>>>()?;
        }
        "audit" => {
            let good = syisr_ac::lp480_fit::audit(
                Path::new(&a[2]),
                if a[3] == "none" {
                    None
                } else {
                    Some(Path::new(&a[3]))
                },
            )?;
            if !good {
                std::process::exit(2);
            }
        }
        "snapshot" => {
            std::fs::create_dir_all(&a[3])?;
            let mut count = 0;
            for p in std::fs::read_dir(&a[2])? {
                let p = p?.path();
                if !p
                    .file_stem()
                    .is_some_and(|x| x.to_str().is_some_and(|s| s.parse::<i64>().is_ok()))
                {
                    continue;
                }
                let mut w: syisr_ac::lp480_fit::WindowFit = campaign::load(&p)?;
                for b in &mut w.beams {
                    b.measurement_gate.clear();
                    b.measurement_lag.clear();
                    b.observed.clear();
                    b.predicted.clear();
                    b.residual.clear();
                    b.assigned_sigma.clear();
                }
                w.metadata["compact_snapshot"]=serde_json::json!("Completed fits only; full lag residuals retained in original result, not transferred in this display snapshot");
                campaign::save(&Path::new(&a[3]).join(p.file_name().unwrap()), &w)?;
                count += 1;
            }
            println!("SNAPSHOT_WINDOWS={count}");
        }
        "compact" => {
            syisr_ac::lp480_fit::compact(Path::new(&a[2]), Path::new(&a[3]))?;
        }
        "background" => {
            syisr_ac::lp480_fit::background(Path::new(&a[2]), Path::new(&a[3]))?;
        }
        "calibrate" => {
            syisr_ac::lp480_fit::calibrate(Path::new(&a[2]))?;
        }
        "import-l2" => {
            syisr_ac::lp480_l2::import(Path::new(&a[2]), &a[3..])?;
        }
        "fit" => {
            ensure!(a.len() == 7, "fit ROOT TIME|all OUT PREVIOUS|none ITER");
            let m: lp480::Manifest = campaign::load(&Path::new(&a[2]).join("index.h5"))?;
            let times: std::collections::BTreeSet<_> = m.jobs.iter().map(|j| j.start).collect();
            let (rank, size) = lp480::worker()?;
            let fit_helium = std::env::var_os("SYISR_LP480_FIT_HELIUM").is_some();
            std::env::set_var("SYISR_FIX_HELIUM_ZERO", if fit_helium { "0" } else { "1" });
            std::env::set_var("SYISR_AUTODIFF_JOINT", "1");
            std::env::set_var("SYISR_TEMPORAL_ROBUST_DELTA", "1.5");
            let mut selected: Vec<_> = times
                .into_iter()
                .enumerate()
                .filter(|(i, t)| match a[3].as_str() {
                    "all" => true,
                    "even" => i % 2 == 0,
                    "odd" => i % 2 == 1,
                    _ => a[3] == t.to_string(),
                })
                .map(|(_, t)| t)
                .collect();
            // Scheduling only: timestamps, parity and the objective stay fixed.
            if std::env::var_os("SYISR_LP480_LATEST_FIRST").is_some() {
                selected.reverse();
            }
            for (i, t) in selected.into_iter().enumerate() {
                if i % size != rank {
                    continue;
                }
                if Path::new(&a[4]).join(format!("{t}.h5")).exists() {
                    continue;
                }
                let result = syisr_ac::lp480_fit::fit(
                    Path::new(&a[2]),
                    t,
                    Path::new(&a[4]),
                    if a[5] == "none" {
                        None
                    } else {
                        Some(Path::new(&a[5]))
                    },
                    a[6].parse()?,
                );
                match result {
                    Err(error) if matches!(a[3].as_str(), "all" | "even" | "odd")
                        && error.is::<syisr_ac::lp480_fit::NoSupportedBeamFits>() =>
                    {
                        eprintln!("FIT_SKIPPED {error}");
                    }
                    other => other?,
                }
            }
        }
        _ => anyhow::bail!("unsupported command"),
    };
    Ok(())
}
