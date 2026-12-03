//! export_joint_beams OUT.h5 H_SPLINE.h5|none JOINT_ROOT...
//!
//! One HDF5 file with the full-profile (syisr_joint) fits of every beam from
//! the given joint output roots (joint-fits/*.h5). One group per beam,
//! `beam_az{AZ}_el{EL}` (header codes), holding arrays [gate, profile]:
//! ne_m3, te_k, ti_k, velocity_m_s (toward radar positive), h_fraction, plus
//! profile start/end UTC, gate altitude, slant range and altitude edges, the
//! empirical density gain, and a per-profile convergence flag. Profiles of a
//! beam must share one gate grid. If H_SPLINE.h5 is given, the shared H+ time
//! spline nodes are stored in group `shared_h_spline`.
//!
//! With SYISR_GAIN_TABLE set, Ne is put on one constant gain per beam:
//! profiles fitted with another gain are rescaled by gain_beam/gain_profile
//! (Ne enters the model linearly apart from the Debye term, below 0.5 percent
//! for gain changes of 10 percent), and density_gain is the beam constant.
//! Beams missing from the table are left out.
//!
//! One-sigma errors ne_sigma_m3, te_sigma_k, ti_sigma_k, velocity_sigma_m_s
//! propagate each fit's stored control covariance (conditional Gauss-Newton
//! curvature with diagonal data weights, conditional on the fixed H+ profile)
//! through the cubic B-spline basis at the gate altitude; NaN when the fit
//! stored no covariance. They are formal errors, not scaled by the reduced
//! chi-square, which is stored per profile.
//!
//! h_fraction_sigma: fits from the syisr_shared covariance mode carry it per
//! gate (marginal Gauss-Newton; their Ne/Ti/Te/velocity covariance is then
//! marginal over the shared H+ coordinates too). Otherwise, with
//! SYISR_SHARED_COV_ROOTS (colon-separated covariance-mode roots), the shared
//! H+ covariance is interpolated linearly in time between neighbouring 30 min
//! window centres (the edge node within its own window) and propagated through the fit's H+ shape; those fits'
//! other errors stay conditional on the fixed H+ profile. Zero at and below
//! 500 km, where H+ is zero by construction.
include!("../glibc217.rs");
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;
use std::path::Path;
use syisr_ac::{campaign, fitting::Profile, gain_table::GainTable, h_time_spline::HTimeSpline, h_transition::Transition, spline::Spline};

/// Per-gate formal 1-sigma of (log Ne, Ti, Te, vi) from the control covariance
/// (control-major, 6 coordinates per control, column-major); None without one.
fn gate_sigmas(v: &serde_json::Value, alts: &[f64]) -> Option<Vec<[f64; 4]>> {
    let cov: Vec<f64> = serde_json::from_value(v["nominal_fit"]["transformed_covariance"].clone()).ok()?;
    let spline: Spline = serde_json::from_value(v["spline"].clone()).ok()?;
    let m = (cov.len() as f64).sqrt().round() as usize;
    if m * m != cov.len() || m % 6 != 0 {
        return None;
    }
    Some(
        alts.iter()
            .map(|&z| {
                let w = spline.weights(z);
                let var = |k: usize| -> f64 {
                    let mut s = 0.;
                    for &(i, a) in &w {
                        for &(j, b) in &w {
                            let (ii, jj) = (6 * i + k, 6 * j + k);
                            if ii < m && jj < m {
                                s += a * b * cov[ii + jj * m];
                            }
                        }
                    }
                    s.max(0.)
                };
                [var(0).sqrt(), var(1).sqrt(), var(2).sqrt(), var(3).sqrt()]
            })
            .collect(),
    )
}

/// Shared H+ covariance nodes (window centre UTC, 2x2 covariance) from
/// `syisr_shared` covariance-mode roots (shared-windows/*.h5).
fn shared_covariances(roots: &str) -> Result<Vec<(f64, [[f64; 2]; 2], bool)>> {
    let mut out = vec![];
    for root in roots.split(':').filter(|r| !r.is_empty()) {
        let dir = Path::new(root).join("shared-windows");
        for e in std::fs::read_dir(&dir).with_context(|| dir.display().to_string())? {
            let p = e?.path();
            if p.extension().is_none_or(|x| x != "h5") {
                continue;
            }
            let v: serde_json::Value = campaign::load(&p)?;
            if let (Some(t), Ok(c)) = (v["start"].as_f64(), serde_json::from_value::<[[f64; 2]; 2]>(v["shared_h_covariance"].clone())) {
                let active = v["shared_h_active_bounds"].as_array().is_some_and(|a| !a.is_empty());
                out.push((t + 900., c, active));
            }
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(out)
}
/// Per-gate H+ fraction sigma: stored by the covariance run, or propagated from
/// the shared covariance interpolated linearly in time to the profile centre
/// through the fit's own H+ shape.
fn h_sigmas(v: &serde_json::Value, alts: &[f64], cov: &[(f64, [[f64; 2]; 2], bool)]) -> Option<(Vec<f64>, bool)> {
    if let Some(s) = v["gate_h_fraction_sigma"].as_array() {
        let active = v["shared_h_active_bounds"].as_array().is_some_and(|a| !a.is_empty());
        return Some((s.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect(), active));
    }
    let tr: Transition = serde_json::from_value(v["h_transition"].clone()).ok()?;
    let t = 0.5 * (v["job"]["start"].as_f64()? + v["job"]["end"].as_f64()?);
    let i = cov.partition_point(|c| c.0 <= t);
    ensure_some(!cov.is_empty())?;
    // Interpolate between neighbouring 30 min nodes; within 900 s outside the
    // first or last node (the window it centres), use that node.
    let (a, b, w) = if i == 0 || i == cov.len() {
        let n = &cov[if i == 0 { 0 } else { cov.len() - 1 }];
        ensure_some((t - n.0).abs() <= 900.)?;
        (n, n, 0.)
    } else {
        let (a, b) = (&cov[i - 1], &cov[i]);
        ensure_some(b.0 - a.0 <= 1801.)?;
        (a, b, (t - a.0) / (b.0 - a.0))
    };
    let c = |r: usize, k: usize| a.1[r][k] * (1. - w) + b.1[r][k] * w;
    Some((alts.iter().map(|&z| {
        let (_, d) = tr.shape.evaluate(z, tr.normalized_parameters);
        let var: f64 = (0..2).map(|r| (0..2).map(|k| d[r] * c(r, k) * d[k]).sum::<f64>()).sum();
        var.max(0.).sqrt()
    }).collect(), a.2 || b.2))
}
fn ensure_some(c: bool) -> Option<()> {
    c.then_some(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 4, "export_joint_beams OUT.h5 H_SPLINE.h5|none JOINT_ROOT...");
    let mut beams: BTreeMap<(i64, i64), Vec<(Profile, bool, Option<Vec<[f64; 4]>>, f64, Option<(Vec<f64>, bool)>)>> = BTreeMap::new();
    let hcov = match std::env::var("SYISR_SHARED_COV_ROOTS") {
        Ok(r) => shared_covariances(&r)?,
        Err(_) => vec![],
    };
    for root in &a[3..] {
        let dir = Path::new(root).join("joint-fits");
        for e in std::fs::read_dir(&dir).with_context(|| dir.display().to_string())? {
            let p = e?.path();
            if p.extension().is_none_or(|x| x != "h5") {
                continue;
            }
            let v: serde_json::Value = campaign::load(&p)?;
            let converged = v["nominal_fit"]["status"].as_str().is_some_and(|s| s.starts_with("converged"));
            let rchi = v["nominal_fit"]["reduced_chi_square"].as_f64().unwrap_or(f64::NAN);
            let alts: Vec<f64> = v["gates"].as_array().map_or(vec![], |g| g.iter().map(|x| x["altitude_km"].as_f64().unwrap_or(f64::NAN)).collect());
            let sig = gate_sigmas(&v, &alts);
            let hsig = h_sigmas(&v, &alts, &hcov);
            let prof: Profile = serde_json::from_value(v)?;
            let key = (
                (prof.job.az * 65536. / 360.).round() as i64,
                (prof.job.el * 65536. / 360.).round() as i64,
            );
            beams.entry(key).or_default().push((prof, converged, sig, rchi, hsig));
        }
    }
    ensure!(!beams.is_empty(), "no joint profiles");
    let f = hdf5::File::create(&a[1])?;
    let text = |g: &hdf5::Location, n: &str, v: &str| -> Result<()> {
        g.new_attr::<hdf5::types::VarLenUnicode>()
            .shape(())
            .create(n)?
            .write_scalar(&v.parse::<hdf5::types::VarLenUnicode>()?)?;
        Ok(())
    };
    let table = GainTable::from_env()?;
    let mut total = 0;
    for ((az, el), mut list) in beams {
        let fixed = match &table {
            Some(t) => match t.lookup(list[0].0.job.az, list[0].0.job.el) {
                Some((g, _)) => Some(g),
                None => {
                    println!("beam az {:.1} el {:.1}: no constant gain, left out", list[0].0.job.az, list[0].0.job.el);
                    continue;
                }
            },
            None => None,
        };
        if let Some(g) = fixed {
            for (p, ..) in list.iter_mut() {
                let scale = p.calibration_gain.map_or(1., |b| g / b);
                for gate in p.gates.iter_mut() {
                    gate.ne_m3 = gate.ne_m3.map(|n| n * scale);
                }
                p.calibration_gain = Some(g);
            }
        }
        list.sort_by(|x, y| x.0.job.start.total_cmp(&y.0.job.start));
        list.dedup_by(|x, y| (x.0.job.start - y.0.job.start).abs() < 1.);
        let edges = list[0].0.altitude_edges_km.clone();
        let ng = list[0].0.gates.len();
        list.retain(|(p, ..)| {
            p.gates.len() == ng
                && p.altitude_edges_km.len() == edges.len()
                && p.altitude_edges_km.iter().zip(&edges).all(|(x, y)| (x - y).abs() < 1e-6)
        });
        let np = list.len();
        let g = f.create_group(&format!("beam_az{az}_el{el}"))?;
        let w = |n: &str, v: &[f64]| -> Result<()> {
            g.new_dataset_builder().with_data(v).create(n)?;
            Ok(())
        };
        let w2 = |n: &str, v: &[f64]| -> Result<()> {
            g.new_dataset::<f64>().shape((ng, np)).create(n)?.write_raw(v)?;
            Ok(())
        };
        g.new_attr::<f64>().shape(()).create("azimuth_deg")?.write_scalar(&list[0].0.job.az)?;
        g.new_attr::<f64>().shape(()).create("elevation_deg")?.write_scalar(&list[0].0.job.el)?;
        w("profile_start_utc_unix_s", &list.iter().map(|x| x.0.job.start).collect::<Vec<_>>())?;
        w("profile_end_utc_unix_s", &list.iter().map(|x| x.0.job.end).collect::<Vec<_>>())?;
        w("altitude_km", &list[0].0.gates.iter().map(|x| x.altitude_km).collect::<Vec<_>>())?;
        w("slant_range_km", &list[0].0.gates.iter().map(|x| x.range_km).collect::<Vec<_>>())?;
        w("altitude_edges_km", &edges)?;
        w("density_gain", &list.iter().map(|x| x.0.calibration_gain.unwrap_or(f64::NAN)).collect::<Vec<_>>())?;
        w("converged", &list.iter().map(|x| f64::from(u8::from(x.1))).collect::<Vec<_>>())?;
        w("reduced_chi_square", &list.iter().map(|x| x.3).collect::<Vec<_>>())?;
        let sigma = |k: usize| -> Vec<f64> {
            let mut out = vec![f64::NAN; ng * np];
            for (c, (p, _, s, ..)) in list.iter().enumerate() {
                let Some(s) = s else { continue };
                for (gi, gate) in p.gates.iter().enumerate() {
                    let v = match k {
                        0 => gate.ne_m3.map(|n| n * s[gi][0]),
                        1 => Some(1000. * s[gi][1] * gate.node.as_ref().map_or(f64::NAN, |n| n.ti_k / 1000.)),
                        2 => Some(1000. * s[gi][2] * gate.node.as_ref().map_or(f64::NAN, |n| n.te_k / 1000.)),
                        _ => Some(1000. * s[gi][3]),
                    };
                    if let Some(v) = v {
                        out[gi * np + c] = v;
                    }
                }
            }
            out
        };
        let field = |sel: &dyn Fn(&syisr_ac::fitting::Gate) -> Option<f64>| -> Vec<f64> {
            let mut out = vec![f64::NAN; ng * np];
            for (k, (p, ..)) in list.iter().enumerate() {
                for (gi, gate) in p.gates.iter().enumerate() {
                    if let Some(v) = sel(gate) {
                        out[gi * np + k] = v;
                    }
                }
            }
            out
        };
        w2("ne_m3", &field(&|g| g.ne_m3))?;
        w2("te_k", &field(&|g| g.node.as_ref().map(|n| n.te_k)))?;
        w2("ti_k", &field(&|g| g.node.as_ref().map(|n| n.ti_k)))?;
        w2("velocity_m_s", &field(&|g| g.node.as_ref().map(|n| n.velocity_m_s)))?;
        w2("h_fraction", &field(&|g| {
            g.node.as_ref().map(|n| if g.altitude_km <= 500. { 0. } else { n.h_fraction })
        }))?;
        let mut hs = vec![f64::NAN; ng * np];
        for (c, (p, .., h)) in list.iter().enumerate() {
            let Some((h, _)) = h else { continue };
            for (gi, gate) in p.gates.iter().enumerate() {
                if let Some(v) = h.get(gi) {
                    hs[gi * np + c] = if gate.altitude_km <= 500. { 0. } else { *v };
                }
            }
        }
        w2("h_fraction_sigma", &hs)?;
        // 1 where the shared H+ height or width sat on its bound in the window(s)
        // used: h_fraction_sigma then covers only the free coordinate (zero if
        // both are bound); the bound coordinate's uncertainty is one-sided.
        w("h_fraction_bound_active", &list.iter().map(|x| x.4.as_ref().map_or(f64::NAN, |h| f64::from(u8::from(h.1)))).collect::<Vec<_>>())?;
        w2("ne_sigma_m3", &sigma(0))?;
        w2("ti_sigma_k", &sigma(1))?;
        w2("te_sigma_k", &sigma(2))?;
        w2("velocity_sigma_m_s", &sigma(3))?;
        total += np;
        println!("beam az {:.1} el {:.1}: {np} profiles, {ng} gates", list[0].0.job.az, list[0].0.job.el);
    }
    if a[2] != "none" {
        let s: HTimeSpline = campaign::load(Path::new(&a[2]))?;
        let g = f.create_group("shared_h_spline")?;
        g.new_dataset_builder().with_data(&s.utc_s).create("node_utc_unix_s")?;
        g.new_dataset_builder().with_data(&s.q0).create("q0_normalized")?;
        g.new_dataset_builder().with_data(&s.q1).create("q1_normalized")?;
        text(&g, "description", &format!("Shared H+ sigmoid transition coordinates (h_transition normalized parameters) per 30 min window from all beams; natural cubic spline in time between nodes. {}", s.source))?;
    }
    text(&f, "description", "SYISR alternating-code full-profile inversion (syisr_joint), 2025 storm interval. Arrays [gate, profile] per beam group. Receiver delay 171 us corrected (satellite echoes). IRI NO+/O2+ below 500 km; H+ from a skew sigmoid in the IRI diffusive-height coordinate shared by all beams (30 min nodes, cubic spline in time), He+ zero; Ne, Te, Ti and velocity per beam visit. Velocity positive toward the radar. Nominal fits, no bootstrap intervals.")?;
    text(&f, "uncertainty", "One-sigma formal errors (_sigma_ datasets) from the Gauss-Newton covariance of each fit, propagated through the cubic B-spline at the gate altitude, not scaled by the reduced chi-square (stored per profile). For shared 30 min fits evaluated in covariance mode, Ne/Ti/Te/velocity errors are marginal over the shared H+ height and width and h_fraction_sigma is the marginal H+ error. For per-visit fits the H+ profile is fixed from the shared time spline: their Ne/Ti/Te/velocity errors are conditional on it, and h_fraction_sigma is the shared H+ covariance interpolated linearly in time between 30 min window centres. h_fraction_sigma is zero at and below 500 km by model construction. Where h_fraction_bound_active is 1, an H+ coordinate sat on its bound and h_fraction_sigma covers only the free coordinate.")?;
    text(&f, "density_calibration", if table.is_some() {
        "One constant density gain per beam: median of the L2-matched gains of the beam's 30 min gated fits over the interval."
    } else {
        "Per-profile empirical gain matched to L2 density."
    })?;
    println!("{total} profiles written");
    Ok(())
}
