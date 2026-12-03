//! One versioned JSON document selects a waveform, fit and scattering model.
//! All paths in an operation are resolved from the configuration directory.
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{path::PathBuf, process::Command};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Brownian {
    pub beam_fwhm_deg: f64,
    pub angle_samples: usize,
    pub step_hz: f64,
    pub electron_parallel_s: f64,
    pub electron_perp_s: f64,
    pub proton_collision_s: f64,
    pub heavy_collision_s: f64,
}
impl Brownian {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (0.05..=5.).contains(&self.beam_fwhm_deg) && (4..=128).contains(&self.angle_samples),
            "invalid effective beam FWHM or angular sample count"
        );
        ensure!(
            (1.0..=100.).contains(&self.step_hz),
            "rest-frame frequency step must be 1 to 100 Hz"
        );
        for rate in [
            self.electron_parallel_s,
            self.electron_perp_s,
            self.proton_collision_s,
            self.heavy_collision_s,
        ] {
            ensure!(
                (0.1..=100000.).contains(&rate),
                "collision rates must be finite, positive and in the supported numerical range"
            );
        }
        Ok(())
    }
}
pub const MODEL_ENV: &str = "SYISR_BROWNIAN_CONFIG";
pub fn configured_model() -> Result<Option<Brownian>> {
    std::env::var_os(MODEL_ENV)
        .map(|s| {
            let model: Brownian =
                serde_json::from_str(s.to_str().context("invalid model encoding")?)?;
            model.validate()?;
            Ok(model)
        })
        .transpose()
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Analysis {
    pub version: u32,
    pub radar_hz: f64,
    pub brownian: Option<Brownian>,
    pub operation: Operation,
}
#[derive(Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    AcGated {
        input: PathBuf,
        bootstrap_draws: usize,
    },
    AcDecode {
        input: PathBuf,
        raw_delay_us: f64,
        top_km: usize,
        threads: usize,
    },
    Lp480Index {
        raw: PathBuf,
        index: PathBuf,
        raw_delay_us: f64,
        header_utc_offset_s: i64,
    },
    AcJoint {
        input: PathBuf,
        output: PathBuf,
        jobs: String,
        bootstrap_draws: usize,
        raw_delay_us: f64,
        top_km: usize,
    },
    Lp480Prepare {
        index: PathBuf,
        output: PathBuf,
        pulse_covariance: bool,
    },
    AcShared {
        raw_delay_us: f64,
        top_km: usize,
        input: PathBuf,
        output: PathBuf,
        window: String,
        previous: Option<PathBuf>,
        iterations: usize,
    },
    Lp480Calibration {
        input: PathBuf,
        require_l2: bool,
    },
    Lp480Profile {
        input: PathBuf,
        output: PathBuf,
        window: String,
        previous: Option<PathBuf>,
        iterations: usize,
        top_km: usize,
        coarse_topside: bool,
        #[serde(default)]
        profile_curvature: bool,
    },
    Tristatic {
        output: PathBuf,
        sanya: PathBuf,
        joint: PathBuf,
        danzhou: PathBuf,
        wenchang: PathBuf,
        table_hz: f64,
        danzhou_raw_delay_us: f64,
        wenchang_raw_delay_us: f64,
        search_half_width_km: f64,
        last_lag: usize,
        peak_fraction: f64,
        min_snr: f64,
    },
}
impl Analysis {
    pub fn command(&self) -> Result<Command> {
        use Operation::*;
        ensure!(
            self.version == 1,
            "unsupported Sanya analysis version {}",
            self.version
        );
        ensure!(
            (400e6..=460e6).contains(&self.radar_hz),
            "invalid radar frequency in Hz"
        );
        let bin = match self.operation {
            AcGated { .. } | AcDecode { .. } => "syisr_ac",
            AcJoint { .. } => "syisr_joint",
            AcShared { .. } => "syisr_shared",
            Lp480Prepare { .. }
            | Lp480Index { .. }
            | Lp480Calibration { .. }
            | Lp480Profile { .. } => "syisr_lp480",
            Tristatic { .. } => "tristatic",
        };
        let mut cmd = Command::new(std::env::current_exe()?.with_file_name(bin));
        // The named recipe owns the scientific settings. Keep scheduler and
        // library settings, but never inherit a previous experiment's priors.
        for (key, _) in std::env::vars_os() {
            if key
                .to_str()
                .is_some_and(|k| k.starts_with("SYISR_") || k.starts_with("TRISTATIC_"))
            {
                cmd.env_remove(key);
            }
        }
        cmd.env("SYISR_ANALYSIS_RECIPE_JSON", serde_json::to_string(self)?);
        cmd.env("SYISR_RADAR_FREQUENCY_HZ", self.radar_hz.to_string());
        if let Some(m) = &self.brownian {
            m.validate()?;
            cmd.env(MODEL_ENV, serde_json::to_string(m)?);
        }
        match &self.operation {
            AcJoint {
                input,
                output,
                jobs,
                bootstrap_draws,
                raw_delay_us,
                top_km,
            } => {
                ac_grid(&mut cmd, *raw_delay_us, *top_km)?;
                ensure!(
                    input != output
                        && !jobs.is_empty()
                        && (*bootstrap_draws == 0 || *bootstrap_draws >= 32),
                    "expected separate paths, job selection and zero or at least 32 draws"
                );
                cmd.env("SYISR_H_MODEL", "iri_sigmoid")
                    .env("SYISR_NO_HELIUM", "1")
                    .env("SYISR_FIX_HELIUM_ZERO", "1")
                    .env("SYISR_AUTODIFF_JOINT", "1")
                    .arg(input)
                    .arg(jobs)
                    .arg(bootstrap_draws.to_string())
                    .arg(output);
            }
            Lp480Prepare {
                index,
                output,
                pulse_covariance,
            } => {
                cmd.arg("prepare").arg(index).arg(output);
                if *pulse_covariance {
                    cmd.env("SYISR_LP480_PULSE_COVARIANCE", "1");
                }
            }
            AcDecode {
                input,
                raw_delay_us,
                top_km,
                threads,
            } => {
                ensure!(*threads > 0, "decoder needs at least one thread");
                ac_grid(&mut cmd, *raw_delay_us, *top_km)?;
                cmd.arg("decode").arg(input).arg(threads.to_string());
            }
            Lp480Index {
                raw,
                index,
                raw_delay_us,
                header_utc_offset_s,
            } => {
                ensure!(
                    raw_delay_us.abs() < 200. && (-86400..=86400).contains(header_utc_offset_s),
                    "invalid receiver delay or clock offset"
                );
                cmd.arg("index")
                    .arg(raw)
                    .arg(index)
                    .env("SYISR_LP480_RAW_DELAY_US", raw_delay_us.to_string())
                    .env("SYISR_HEADER_UTC_OFFSET_S", header_utc_offset_s.to_string());
            }
            AcGated {
                input,
                bootstrap_draws,
            } => {
                ensure!(*bootstrap_draws >= 32, "use at least 32 draws");
                cmd.arg("fit").arg(input).arg(bootstrap_draws.to_string());
            }
            AcShared {
                input,
                output,
                window,
                previous,
                iterations,
                ..
            }
            | Lp480Profile {
                input,
                output,
                window,
                previous,
                iterations,
                ..
            } => {
                ensure!(
                    *iterations > 0 && (window == "all" || window.parse::<i64>().is_ok()),
                    "expected all or a Unix UTC window and positive iteration count"
                );
                ensure!(
                    input != output && previous.as_ref() != Some(output),
                    "use a distinct output directory for each fit stage"
                );
                cmd.env("SYISR_H_MODEL", "iri_sigmoid")
                    .env("SYISR_FIX_HELIUM_ZERO", "1")
                    .env("SYISR_AUTODIFF_JOINT", "1");
                if let AcShared {
                    raw_delay_us,
                    top_km,
                    ..
                } = &self.operation
                {
                    ac_grid(&mut cmd, *raw_delay_us, *top_km)?;
                    cmd.env("SYISR_NO_HELIUM", "1");
                }
                if let Lp480Profile {
                    top_km,
                    coarse_topside,
                    profile_curvature,
                    ..
                } = &self.operation
                {
                    ensure!(
                        (1000..=2000).contains(top_km) && top_km % 5 == 0,
                        "invalid LP480 spline upper boundary"
                    );
                    cmd.arg("fit").env("SYISR_LP480_TOP_KM", top_km.to_string());
                    if *profile_curvature {
                        cmd.env("SYISR_LP480_PROFILE_CURVATURE", "1");
                    }
                    if *coarse_topside {
                        cmd.env("SYISR_SPLINE_TOPSIDE", "coarse");
                    }
                }
                cmd.arg(input)
                    .arg(window)
                    .arg(output)
                    .arg(previous.as_deref().unwrap_or(std::path::Path::new("none")))
                    .arg(iterations.to_string());
            }
            Lp480Calibration { input, require_l2 } => {
                if *require_l2 {
                    cmd.env("SYISR_REQUIRE_L2_DENSITY", "1");
                }
                cmd.arg("calibrate").arg(input);
            }
            Tristatic {
                output,
                sanya,
                joint,
                danzhou,
                wenchang,
                table_hz,
                danzhou_raw_delay_us,
                wenchang_raw_delay_us,
                search_half_width_km,
                last_lag,
                peak_fraction,
                min_snr,
            } => {
                ensure!(
                    (400e6..=460e6).contains(table_hz)
                        && danzhou_raw_delay_us.is_finite()
                        && wenchang_raw_delay_us.is_finite(),
                    "invalid pointing-table frequency or raw receiver delay"
                );
                ensure!(
                    (1..=crate::decode::NL).contains(last_lag)
                        && (0.0..1.).contains(peak_fraction)
                        && *search_half_width_km > 0.
                        && *min_snr > 0.,
                    "invalid common-volume fit limits"
                );
                cmd.arg("fit")
                    .arg(output)
                    .arg((table_hz / self.radar_hz).to_string())
                    .arg(format!("{danzhou_raw_delay_us},{wenchang_raw_delay_us}"))
                    .arg(sanya)
                    .arg(joint)
                    .arg(danzhou)
                    .arg(wenchang)
                    .arg(search_half_width_km.to_string())
                    .arg(last_lag.to_string())
                    .arg(peak_fraction.to_string())
                    .env("TRISTATIC_MIN_SNR", min_snr.to_string());
            }
        }
        Ok(cmd)
    }
}
fn ac_grid(cmd: &mut Command, delay: f64, top: usize) -> Result<()> {
    ensure!(
        delay.abs() < 200. && (1000..=1500).contains(&top),
        "AC shared spline supports 1000 to 1500 km and raw delays within 200 microseconds"
    );
    cmd.env("SYISR_RANGE_DELAY_US", delay.to_string())
        .env("SYISR_MAX_ALTITUDE_KM", top.to_string());
    Ok(())
}

/// Keep the recipe alongside the original datasets so existing HDF5 readers
/// continue to work and a result can be traced to its exact model settings.
pub fn write_recipe(file: &hdf5::File) -> Result<()> {
    if let Ok(recipe) = std::env::var("SYISR_ANALYSIS_RECIPE_JSON") {
        file.new_dataset_builder()
            .with_data(recipe.as_bytes())
            .create("sanya_analysis_json_utf8")?;
    }
    Ok(())
}

impl Analysis {
    /// Several native fitters resume by skipping completed HDF5 files. Bind
    /// their output directory to one recipe before allowing that shortcut.
    pub fn bind_output(&self, base: &std::path::Path) -> Result<()> {
        use Operation::*;
        let relative = match &self.operation {
            AcDecode { input, .. } => input.join("decoded"),
            AcGated { input, .. } => input.join("fits"),
            AcJoint { output, .. }
            | AcShared { output, .. }
            | Lp480Profile { output, .. }
            | Lp480Prepare { output, .. } => output.clone(),
            _ => return Ok(()),
        };
        let dir = base.join(relative);
        std::fs::create_dir_all(&dir)?;
        let marker = dir.join(".sanya-recipe-v1.json");
        let bytes = serde_json::to_vec_pretty(self)?;
        if !marker.exists() {
            // Leave untracked pre-existing products intact. Atomic linking also
            // permits several MPI ranks to enter the same stage simultaneously.
            let mut entries = std::fs::read_dir(&dir)?;
            ensure!(
                entries.all(|e| e
                    .is_ok_and(|v| v.file_name().to_string_lossy().starts_with(".sanya-recipe")))
                    || marker.exists(),
                "unversioned results in {}; choose a fresh result directory",
                dir.display()
            );
            let tmp = tempfile::NamedTempFile::with_prefix_in(".sanya-recipe", &dir)?;
            std::fs::write(tmp.path(), &bytes)?;
            match std::fs::hard_link(tmp.path(), &marker) {
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
                result => result?,
            }
        }
        ensure!(
            std::fs::read(&marker)? == bytes,
            "recipe differs from existing results in {}; choose a separate output directory",
            dir.display()
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn example_recipes_build_their_native_commands() -> Result<()> {
        for entry in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/sanya/config"))? {
            let bytes = std::fs::read(entry?.path())?;
            let recipe: Analysis = serde_json::from_slice(&bytes)?;
            let cmd = recipe.command()?;
            assert!(cmd.get_args().next().is_some());
        }
        Ok(())
    }
    #[test]
    fn changed_profile_settings_require_separate_outputs() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut recipe: Analysis =
            serde_json::from_str(include_str!("../../sanya/config/lp480-profile.json"))?;
        recipe.bind_output(dir.path())?;
        recipe.bind_output(dir.path())?;
        recipe.brownian.as_mut().unwrap().beam_fwhm_deg = 1.5;
        assert!(recipe.bind_output(dir.path()).is_err());
        Ok(())
    }
}
