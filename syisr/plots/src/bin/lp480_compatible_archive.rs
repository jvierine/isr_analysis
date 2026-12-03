//! Export fitted LP480 profiles in the SYISR 30-minute beam-major convention.
use anyhow::{Context, Result, ensure};
use hdf5::{File, Group, H5Type, types::VarLenUnicode};
use serde_json::Value;
use std::{collections::BTreeMap, path::Path, str::FromStr};
use syisr_ac::lp480::range;

const FIELDS: [(&str, &str, &str, &str); 5] = [
    ("ne_m3", "ne_std_m3", "ne_sigma_m3", "m^-3"),
    ("ti_k", "ti_std_k", "ti_sigma_k", "K"),
    ("te_k", "te_std_k", "te_sigma_k", "K"),
    (
        "velocity_m_s",
        "velocity_los_std_m_s",
        "velocity_sigma_m_s",
        "m/s",
    ),
    ("h_fraction", "h_fraction_std", "h_fraction_sigma", "1"),
];

fn attr(g: &hdf5::Location, key: &str, value: &str) -> Result<()> {
    g.new_attr::<VarLenUnicode>()
        .create(key)?
        .write_scalar(&VarLenUnicode::from_str(value)?)?;
    Ok(())
}

fn write<T: H5Type>(g: &Group, name: &str, data: &[T], shape: &[usize], units: &str) -> Result<()> {
    let d = g.new_dataset::<T>().shape(shape).create(name)?;
    d.write_raw(data)?;
    attr(&d, "units", units)
}

fn numbers(value: &Value) -> Result<Vec<f64>> {
    Ok(value
        .as_array()
        .context("expected profile array")?
        .iter()
        .map(|x| x.as_f64().unwrap_or(f64::NAN))
        .collect())
}

struct Profile {
    az: f64,
    el: f64,
    start: i64,
    end: i64,
    z: Vec<f64>,
    values: Vec<Vec<f64>>,
    prescribed: Vec<u8>,
    chi: f64,
    converged: u8,
    status: VarLenUnicode,
    h_bound: u8,
}

fn write_window(input: &Path, output: &Path, profiles: Vec<((u16, u16), Profile)>) -> Result<()> {
    ensure!(profiles.len() == 9, "unexpected window beam count");
    let dest = output.join(input.file_name().context("input filename")?);
    let temp = dest.with_extension("partial.h5");
    std::fs::copy(input, &temp)?;
    let file = File::open_rw(&temp)?;
    attr(&file, "profile_schema", "syisr-per-window-beams-v1")?;
    attr(&file, "velocity_sign", "Positive toward radar")?;
    attr(
        &file,
        "uncertainty_method",
        "Provisional local data-only Huber-weighted Jacobian; fixed gain and background; correlated errors not calibrated.",
    )?;
    for ((az, el), p) in profiles {
        let g = file.create_group(&format!(
            "beam_az{}_el{}",
            (100. * p.az).round() as i32,
            (100. * p.el).round() as i32
        ))?;
        for (key, value) in [
            ("azimuth_deg", p.az),
            ("elevation_deg", p.el),
            ("profile_start_utc_unix_s", p.start as f64),
            ("profile_end_utc_unix_s", p.end as f64),
        ] {
            g.new_attr::<f64>().create(key)?.write_scalar(&value)?;
        }
        attr(&g, "header_angle_codes", &format!("az{az}_el{el}"))?;
        attr(&g, "fit_status", p.status.as_str())?;
        let n = p.z.len();
        write(&g, "altitude_km", &p.z, &[n], "km")?;
        let slant: Vec<_> = p.z.iter().map(|h| range(*h, p.el)).collect();
        write(&g, "slant_range_km", &slant, &[n], "km")?;
        let edges: Vec<_> = std::iter::once(p.z[0] - (p.z[1] - p.z[0]) / 2.)
            .chain(p.z.windows(2).map(|w| (w[0] + w[1]) / 2.))
            .chain(std::iter::once(p.z[n - 1] + (p.z[n - 1] - p.z[n - 2]) / 2.))
            .collect();
        write(&g, "altitude_edges_km", &edges, &[n + 1], "km")?;
        for (name, value) in [
            ("reduced_chi_square", p.chi),
            ("converged", f64::from(p.converged)),
            ("h_fraction_bound_active", f64::from(p.h_bound)),
            ("density_gain", f64::NAN),
            (
                "transmit_power_failure",
                if (1715160600..1715171400).contains(&p.start) {
                    1.
                } else {
                    0.
                },
            ),
        ] {
            let dataset = g.new_dataset::<f64>().shape(()).create(name)?;
            dataset.write_scalar(&value)?;
            attr(&dataset, "units", "1")?;
        }
        let gain = g.dataset("density_gain")?;
        attr(
            &gain,
            "description",
            "Gain already applied; numerical coefficient unavailable in the archived fit snapshot.",
        )?;
        write(&g, "h_fraction_prescribed", &p.prescribed, &[n], "1")?;
        for (i, (param, _, sigma, unit)) in FIELDS.iter().enumerate() {
            for (offset, name) in [*param, *sigma].into_iter().enumerate() {
                let values = &p.values[2 * i + offset];
                write(&g, name, values, &[n], unit)?;
                let stored = g.dataset(name)?.read_raw::<f64>()?;
                ensure!(
                    stored
                        .iter()
                        .zip(values)
                        .all(|(a, b)| a == b || (a.is_nan() && b.is_nan())),
                    "round-trip mismatch for {name}"
                );
            }
        }
    }
    file.close()?;
    std::fs::rename(temp, dest)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    ensure!(
        args.len() == 3 || (args.len() == 4 && args[3] == "--per-window"),
        "usage: lp480_compatible_archive H5_DIRECTORY OUTPUT [--per-window]"
    );
    let out = Path::new(&args[2]);
    let per_window = args.len() == 4;
    if per_window {
        ensure!(
            Path::new(&args[1]).canonicalize()? != out.canonicalize()?,
            "use a separate output directory"
        );
    }
    let mut beams = BTreeMap::<(u16, u16), Vec<Profile>>::new();
    let mut n = 0;
    for entry in std::fs::read_dir(&args[1])? {
        let path = entry?.path();
        if path.extension().is_none_or(|x| x != "h5") {
            continue;
        }
        let f = File::open(&path)?;
        let fit: Value = serde_json::from_slice(&f.dataset("json_utf8")?.read_raw::<u8>()?)?;
        let start = fit["start_utc_s"].as_i64().context("start time")?;
        let end = fit["end_utc_s"].as_i64().context("end time")?;
        let status = fit["status"].as_str().context("fit status")?;
        ensure!(end - start == 1800 && start % 1800 == 0, "bad time window");
        let uncertainty = f.group("parameter_uncertainty")?;
        ensure!(
            uncertainty.attr("start_utc_s")?.read_scalar::<i64>()? == start,
            "uncertainty time mismatch"
        );
        let q = numbers(&fit["shared_parameters"])?;
        let h_bound = q[..2].iter().any(|x| *x <= 1e-8 || *x >= 1. - 1e-8) as u8;
        let mut window = Vec::new();
        for b in fit["beams"].as_array().context("beams array")? {
            let id = b["id"].as_str().context("beam ID")?;
            let az = b["azimuth_deg"].as_f64().context("azimuth")?;
            let el = b["elevation_deg"].as_f64().context("elevation")?;
            let codes: Vec<_> = id.split('-').collect();
            ensure!(codes.len() == 3, "invalid beam ID");
            let key = (codes[1].parse()?, codes[2].parse()?);
            let u = uncertainty.group(id)?;
            let z = numbers(&b["altitude_km"])?;
            let uncertainty_z = u.dataset("altitude_km")?.read_raw::<f64>()?;
            ensure!(
                z.len() == uncertainty_z.len()
                    && z.iter()
                        .zip(&uncertainty_z)
                        .all(|(a, b)| (a - b).abs() < 1e-8),
                "uncertainty altitude mismatch for {id}"
            );
            let prescribed = u
                .dataset("h_fraction_prescribed")?
                .read_raw::<bool>()?
                .into_iter()
                .map(u8::from)
                .collect();
            let mut values = Vec::new();
            for (param, sigma, _, _) in FIELDS {
                values.push(numbers(&b[param])?);
                values.push(u.dataset(sigma)?.read_raw::<f64>()?);
            }
            ensure!(
                values.iter().all(|x| x.len() == z.len()),
                "invalid profile length"
            );
            let profile = Profile {
                az,
                el,
                start,
                end,
                z,
                values,
                prescribed,
                chi: b["raw_reduced_chi_square"].as_f64().unwrap_or(f64::NAN),
                converged: (status == "converged") as u8,
                status: VarLenUnicode::from_str(status)?,
                h_bound,
            };
            if per_window {
                window.push((key, profile));
            } else {
                beams.entry(key).or_default().push(profile);
            }
        }
        if per_window {
            write_window(&path, out, window)?;
        }
        n += 1;
    }
    ensure!(
        n == 574 && (per_window || beams.len() == 9),
        "unexpected archive coverage {n}"
    );
    if per_window {
        println!("Verified {n} windows on the uniform per-window schema");
        return Ok(());
    }
    let temp = out.with_extension("partial.h5");
    let f = File::create(&temp)?;
    attr(&f, "schema", "syisr-beam-major-30min-v1")?;
    let root = f.create_group("sanya_fullprofile_30min")?;
    attr(
        &root,
        "description",
        "Sanya LP480, 5–17 May 2024 UTC. Arrays are indexed [altitude gate, profile].",
    )?;
    attr(&root, "velocity_sign", "Positive toward radar")?;
    attr(
        &root,
        "uncertainty_method",
        "Provisional local data-only Huber-weighted Jacobian; conditional on archived background and gain; correlated errors not calibrated.",
    )?;
    attr(
        &root,
        "range_correction",
        "Archived altitude grid after -162 us two-way range relabel; core estimates unchanged.",
    )?;
    for ((az, el), profiles) in &mut beams {
        profiles.sort_by_key(|p| p.start);
        let p = &profiles[0];
        let nt = profiles.len();
        let nz = profiles.iter().map(|p| p.z.len()).max().unwrap();
        let z = &profiles.iter().max_by_key(|p| p.z.len()).unwrap().z;
        ensure!(
            profiles.windows(2).all(|w| w[0].start < w[1].start),
            "duplicate profile"
        );
        ensure!(
            profiles
                .iter()
                .all(|p| p.z.iter().zip(z).all(|(a, b)| (a - b).abs() < 1e-8)),
            "beam {az} {el} has non-prefix altitude grids"
        );
        let g = root.create_group(&format!("beam_az{az}_el{el}"))?;
        attr(
            &g,
            "description",
            "Beam profile and provisional uncertainty on a corrected altitude grid.",
        )?;
        g.new_attr::<f64>()
            .create("azimuth_deg")?
            .write_scalar(&p.az)?;
        g.new_attr::<f64>()
            .create("elevation_deg")?
            .write_scalar(&p.el)?;
        write(&g, "altitude_km", z, &[nz], "km")?;
        let slant: Vec<_> = z.iter().map(|h| range(*h, p.el)).collect();
        write(&g, "slant_range_km", &slant, &[nz], "km")?;
        let edges: Vec<_> = std::iter::once(z[0] - (z[1] - z[0]) / 2.)
            .chain(z.windows(2).map(|w| (w[0] + w[1]) / 2.))
            .chain(std::iter::once(z[nz - 1] + (z[nz - 1] - z[nz - 2]) / 2.))
            .collect();
        write(&g, "altitude_edges_km", &edges, &[nz + 1], "km")?;
        write(
            &g,
            "profile_start_utc_unix_s",
            &profiles.iter().map(|p| p.start).collect::<Vec<_>>(),
            &[nt],
            "s since 1970-01-01 UTC",
        )?;
        write(
            &g,
            "profile_end_utc_unix_s",
            &profiles.iter().map(|p| p.end).collect::<Vec<_>>(),
            &[nt],
            "s since 1970-01-01 UTC",
        )?;
        write(
            &g,
            "converged",
            &profiles.iter().map(|p| p.converged).collect::<Vec<_>>(),
            &[nt],
            "1",
        )?;
        write(
            &g,
            "fit_status",
            &profiles
                .iter()
                .map(|p| p.status.clone())
                .collect::<Vec<_>>(),
            &[nt],
            "1",
        )?;
        write(
            &g,
            "reduced_chi_square",
            &profiles.iter().map(|p| p.chi).collect::<Vec<_>>(),
            &[nt],
            "1",
        )?;
        write(
            &g,
            "h_fraction_bound_active",
            &profiles.iter().map(|p| p.h_bound).collect::<Vec<_>>(),
            &[nt],
            "1",
        )?;
        let density_gain = vec![f64::NAN; nt];
        let outage: Vec<_> = profiles
            .iter()
            .map(|p| u8::from((1715160600..1715171400).contains(&p.start)))
            .collect();
        write(&g, "transmit_power_failure", &outage, &[nt], "1")?;
        write(&g, "density_gain", &density_gain, &[nt], "1")?;
        attr(
            &*g.dataset("density_gain")?,
            "description",
            "Gain was already applied in the archived density; numerical gain unavailable in the source snapshots.",
        )?;
        for (i, (param, _, sigma, unit)) in FIELDS.iter().enumerate() {
            for (offset, key) in [*param, *sigma].into_iter().enumerate() {
                let data: Vec<_> = (0..nz)
                    .flat_map(|gate| {
                        profiles.iter().map(move |p| {
                            p.values[2 * i + offset]
                                .get(gate)
                                .copied()
                                .unwrap_or(f64::NAN)
                        })
                    })
                    .collect();
                write(&g, key, &data, &[nz, nt], unit)?;
                let stored = g.dataset(key)?.read_raw::<f64>()?;
                for (column, profile) in profiles.iter().enumerate() {
                    for (gate, expected) in profile.values[2 * i + offset].iter().enumerate() {
                        let actual = stored[gate * nt + column];
                        ensure!(
                            actual == *expected || (actual.is_nan() && expected.is_nan()),
                            "round-trip mismatch for {key} at {gate}, {column}"
                        );
                    }
                }
            }
        }
        let flag: Vec<_> = (0..nz)
            .flat_map(|gate| {
                profiles
                    .iter()
                    .map(move |p| p.prescribed.get(gate).copied().unwrap_or(0))
            })
            .collect();
        write(&g, "h_fraction_prescribed", &flag, &[nz, nt], "1")?;
        println!("beam_az{az}_el{el}: {nz} altitude samples, {nt} profiles");
    }
    drop(root);
    f.close()?;
    std::fs::rename(temp, out)?;
    Ok(())
}
