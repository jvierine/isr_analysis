//! One MPI task per elapsed window. Checkpoints survive loss of the SSH client.
//! SYISR_SHARED_COVARIANCE_ONLY=1 with SYISR_JOINT_SEED_ROOT at an accepted
//! solution evaluates its marginal Gauss-Newton covariance instead of fitting.
use anyhow::{ensure, Result};
use std::{collections::BTreeMap, fs, path::Path, sync::Arc};
use syisr_ac::{
    campaign::{self, Campaign, Job},
    coupled::{self, Fit},
    decode, fullprofile,
    h_transition::{HeliumLayer, Shape, Transition},
    sharedcomposition::{self, Temporal, TimeNeighbor, SHARED},
};
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    ensure!(
        a.len() == 6,
        "INPUT_ROOT WINDOW-or-all OUTPUT_ROOT PREVIOUS_STAGE-or-none MAX_ITER"
    );
    let input = Path::new(&a[1]);
    let out = Path::new(&a[3]);
    let previous = if a[4] == "none" {
        None
    } else {
        Some(Path::new(&a[4]))
    };
    let maxiter = a[5].parse()?;
    ensure!(
        std::env::var("SYISR_H_MODEL").ok().as_deref() == Some("iri_sigmoid"),
        "shared fit requires sigmoid + He envelope"
    );
    let threads = std::env::var("RAYON_NUM_THREADS")
        .unwrap_or("5".into())
        .parse()?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let rank = std::env::var("OMPI_COMM_WORLD_RANK")
        .unwrap_or("0".into())
        .parse::<usize>()?;
    let size = std::env::var("OMPI_COMM_WORLD_SIZE")
        .unwrap_or("1".into())
        .parse::<usize>()?;
    let c: Campaign = campaign::load(&input.join("campaign.h5"))?;
    let codes = decode::phase(&input.join("m32-reference.bc"))?;
    let mut windows = BTreeMap::<i64, Vec<Job>>::new();
    for j in &c.jobs {
        windows.entry(j.start as i64).or_default().push(j.clone());
    }
    let times: Vec<_> = windows.keys().copied().collect();
    let mut failures = 0;
    for (wi, (&time, jobs)) in windows.iter().enumerate() {
        if (a[2] != "all" && a[2] != time.to_string()) || wi % size != rank {
            continue;
        }
        if out
            .join("shared-windows")
            .join(format!("{time}.h5"))
            .exists()
        {
            continue;
        }
        // A short boundary dwell can lack any gated calibration product. This is
        // an unsupported observation, not a numerical worker failure. Keep only
        // an explicitly inferred temporal edge state, and emit no beam fits.
        if jobs
            .iter()
            .all(|j| !input.join("fits").join(format!("{}.h5", j.id)).exists())
        {
            ensure!(
                wi == 0 || wi + 1 == times.len(),
                "missing all gated inputs inside campaign at {time}; refusing silent inference"
            );
            let previous = previous.ok_or_else(|| {
                anyhow::anyhow!("unsupported window requires a labeled temporal reference")
            })?;
            let neighbor = if wi + 1 < times.len() {
                times[wi + 1]
            } else if wi > 0 {
                times[wi - 1]
            } else {
                time
            };
            let prior: serde_json::Value = campaign::load(
                &previous
                    .join("shared-windows")
                    .join(format!("{neighbor}.h5")),
            )?;
            let row = serde_json::json!({"schema":"syisr-ac-shared-composition-window-v1","start":time,"end":jobs[0].end,"status":"no_supported_observation","model_inferred_only":true,"reason":"No input gated-fit/calibration product exists for any beam in this boundary window","h_transition":prior["h_transition"],"helium_layer":prior["helium_layer"],"temporal_reference_time":neighbor,"robust_objective":0.,"temporal_objective":0.,"iterations":0,"normalized_gradient":null,"beams":[],"excluded_beams":jobs.iter().map(|j|serde_json::json!({"job":j.id,"reason":"gated calibration product absent"})).collect::<Vec<_>>(),"uncertainty":"not a measured fit"});
            campaign::save(&out.join("shared-windows").join(format!("{time}.h5")), &row)?;
            campaign::save(
                &out.join("unsupported-windows").join(format!("{time}.h5")),
                &row,
            )?;
            let failure = out.join("failures").join(format!("{time}.txt"));
            if failure.exists() {
                fs::create_dir_all(out.join("resolved-failures"))?;
                fs::rename(
                    failure,
                    out.join("resolved-failures").join(format!("{time}.txt")),
                )?;
            }
            eprintln!("SHARED_UNSUPPORTED {time}: no gated input; temporal-only state labeled; no beam fits emitted");
            continue;
        }
        let result = (|| -> Result<()> {
            let mut prepared = vec![];
            let mut selected = vec![];
            let mut skipped = vec![];
            for j in jobs {
                match fullprofile::prepare(&c, j, input, &codes) {
                    Ok(p) => {
                        selected.push(j.clone());
                        prepared.push(p);
                    }
                    Err(e) => {
                        skipped.push(serde_json::json!({"job":j.id,"reason":format!("{e:#}")}));
                    }
                }
            }
            ensure!(!prepared.is_empty(), "no supported beams: {skipped:?}");
            let reference = selected.iter().position(|j| j.el > 89.).unwrap_or(0);
            let shape: Arc<Shape> = prepared[reference].shape.clone().unwrap();
            // One fixed shape for every beam is essential: equal parameters alone do not give equal fractions with beam-dependent shapes.
            for p in &mut prepared {
                p.shape = Some(shape.clone());
                for cell in &mut p.problem.cells {
                    if let Some((s, _)) = &mut cell.composition {
                        *s = shape.clone();
                    }
                }
            }
            let alt: Vec<_> = (600..=1300).step_by(100).map(|z| z as f64).collect();
            let mut neighbors = vec![];
            if let Some(previous) = previous {
                // H+ fraction profile of window index i in the previous sweep;
                // None where that sweep has no fit (no supported beam).
                let profile = |i: usize| -> Result<Option<Vec<f64>>> {
                    let path = previous.join("shared-windows").join(format!("{}.h5", times[i]));
                    if !path.exists() {
                        return Ok(None);
                    }
                    let v: serde_json::Value = campaign::load(&path)?;
                    let tr: Transition = serde_json::from_value(v["h_transition"].clone())?;
                    Ok(Some(alt.iter().map(|&z| tr.shape.evaluate(z, tr.normalized_parameters).0).collect()))
                };
                // Each neighbour enters as the per-altitude median of itself and
                // its own two neighbours in the previous sweep. A single window
                // stuck in another H+ minimum (this one or a neighbour) then
                // neither pulls the prior nor makes adjacent windows alternate.
                for n in [wi.checked_sub(1), (wi + 1 < times.len()).then_some(wi + 1)].into_iter().flatten() {
                    let Some(own) = profile(n)? else { continue };
                    let mut set = vec![own];
                    for k in [n.checked_sub(1), (n + 1 < times.len()).then_some(n + 1)].into_iter().flatten() {
                        if let Some(p) = profile(k)? {
                            set.push(p);
                        }
                    }
                    let h_fraction = (0..alt.len())
                        .map(|i| {
                            let mut v: Vec<f64> = set.iter().map(|p| p[i]).collect();
                            v.sort_by(|a, b| a.total_cmp(b));
                            if v.len() % 2 == 1 { v[v.len() / 2] } else { 0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2]) }
                        })
                        .collect();
                    neighbors.push(TimeNeighbor { separation_s: (time - times[n]) as f64, h_fraction });
                }
            }
            let temporal = Temporal {
                altitude_km: alt,
                sigma_per_30min: 0.15,
                neighbors,
            };
            let mut initial: Vec<_> = prepared.iter().map(|p| p.initial.clone()).collect();
            // Exact previous transformed controls are a warm start only, never substituted observations.
            let seedroot = previous.map(|p| p.join("joint-fits")).or_else(|| {
                std::env::var_os("SYISR_JOINT_SEED_ROOT").map(std::path::PathBuf::from)
            });
            let mut seeded = vec![false; selected.len()];
            for ((j, nodes), seeded) in selected.iter().zip(&mut initial).zip(&mut seeded) {
                if let Some(root) = &seedroot {
                    if let Ok(v) =
                        campaign::load::<serde_json::Value>(&root.join(format!("{}.h5", j.id)))
                    {
                        if let Some(ctrl) = v["control_nodes"]
                            .as_array()
                            .filter(|v| v.len() == nodes.len())
                        {
                            *seeded = true;
                            for (n, v) in nodes.iter_mut().zip(ctrl) {
                                n.power_adu2 = v["ne_m3"].as_f64().unwrap() / 1e11;
                                n.ti_k = v["ti_k"].as_f64().unwrap();
                                n.te_k = v["te_k"].as_f64().unwrap();
                                n.velocity_m_s = v["velocity_m_s"].as_f64().unwrap();
                            }
                            if let (Some(h), Some(he)) = (
                                v["h_transition"]["normalized_parameters"].as_array(),
                                v["helium_layer"]["normalized_parameters"].as_array(),
                            ) {
                                let q = [
                                    h[0].as_f64().unwrap(),
                                    h[1].as_f64().unwrap(),
                                    he[0].as_f64().unwrap(),
                                    he[1].as_f64().unwrap(),
                                    he[2].as_f64().unwrap(),
                                ];
                                let mut x = coupled::encode(nodes);
                                for (i, k) in SHARED.iter().enumerate() {
                                    x[*k] = q[i];
                                }
                                for (k, n) in nodes.iter_mut().enumerate() {
                                    n.h_fraction = x[6 * k + 4];
                                    n.he_fraction = (1. - n.h_fraction) * x[6 * k + 5];
                                    n.o_fraction = 1. - n.h_fraction - n.he_fraction;
                                }
                            }
                        }
                    }
                }
            }
            // Start the shared coordinates from the zenith reference, not the first beam in directory order.
            let seed = coupled::encode(&initial[reference]);
            for nodes in &mut initial {
                for k in 0..nodes.len() {
                    let h = if k == 0 {
                        seed[4]
                    } else if k == 1 {
                        seed[10]
                    } else {
                        0.
                    };
                    let he = if (2..5).contains(&k) {
                        seed[6 * k + 5]
                    } else {
                        0.
                    };
                    nodes[k].h_fraction = h;
                    nodes[k].he_fraction = (1. - h) * he;
                    nodes[k].o_fraction = 1. - h - nodes[k].he_fraction;
                }
            }
            eprintln!(
                "SHARED_START {time} beams={} skipped={} temporal_neighbors={}",
                prepared.len(),
                skipped.len(),
                temporal.neighbors.len()
            );
            let problems: Vec<_> = prepared.iter().map(|p| &p.problem).collect();
            // SYISR_SHARED_COVARIANCE_ONLY=1: no optimization. The seed root must
            // hold this window's accepted shared solution (control nodes and H+
            // coordinates of every beam); the marginal Gauss-Newton covariance is
            // evaluated there and written into copies of the seed fits.
            if std::env::var("SYISR_SHARED_COVARIANCE_ONLY").ok().as_deref() == Some("1") {
                let root = seedroot.clone().ok_or_else(|| anyhow::anyhow!("covariance mode needs SYISR_JOINT_SEED_ROOT"))?;
                ensure!(seeded.iter().all(|s| *s), "covariance mode: not every beam has a seed solution");
                let cov = sharedcomposition::shared_covariance(&problems, &initial)?;
                let x0 = coupled::encode(&initial[reference]);
                let q = [x0[SHARED[0]], x0[SHARED[1]]];
                let note = "Marginal Gauss-Newton covariance at the accepted shared solution: robust (Huber) weights, beams independent given the shared H+ height/width, local covariance marginal over those two coordinates; data only (no temporal prior); active H+ bounds held fixed.";
                for (j, (cols, c)) in selected.iter().zip(&cov.local) {
                    let mut v: serde_json::Value = campaign::load(&root.join(format!("{}.h5", j.id)))?;
                    let m = 6 * v["control_nodes"].as_array().map_or(0, |a| a.len());
                    ensure!(cols.iter().all(|&i| i < m), "covariance column beyond control nodes");
                    let mut full = vec![0f64; m * m];
                    for (a, &ia) in cols.iter().enumerate() {
                        for (b, &ib) in cols.iter().enumerate() {
                            full[ia + ib * m] = c[(a, b)];
                        }
                    }
                    v["nominal_fit"]["transformed_covariance"] = serde_json::json!(full);
                    v["nominal_fit"]["uncertainty"] = serde_json::json!(note);
                    v["shared_h_covariance"] = serde_json::json!(cov.shared);
                    v["shared_h_active_bounds"] = serde_json::json!(cov.active_bounds);
                    let sig: Vec<f64> = v["gates"].as_array().map_or(vec![], |g| g.iter().map(|g| {
                        let z = g["altitude_km"].as_f64().unwrap_or(f64::NAN);
                        let (_, d) = shape.evaluate(z, q);
                        let var: f64 = (0..2).map(|i| (0..2).map(|k| d[i] * cov.shared[i][k] * d[k]).sum::<f64>()).sum();
                        var.max(0.).sqrt()
                    }).collect());
                    v["gate_h_fraction_sigma"] = serde_json::json!(sig);
                    campaign::save(&out.join("joint-fits").join(format!("{}.h5", j.id)), &v)?;
                }
                let sw = root.parent().map(|r| r.join("shared-windows").join(format!("{time}.h5")));
                let mut w: serde_json::Value = match sw.filter(|p| p.exists()) {
                    Some(p) => campaign::load(&p)?,
                    None => serde_json::json!({"start":time}),
                };
                w["shared_h_covariance"] = serde_json::json!(cov.shared);
                w["shared_h_active_bounds"] = serde_json::json!(cov.active_bounds);
                w["uncertainty"] = serde_json::json!(note);
                campaign::save(&out.join("shared-windows").join(format!("{time}.h5")), &w)?;
                eprintln!("SHARED_COVARIANCE {time} beams={} q={q:?} sigma_q=[{:.4},{:.4}] active={:?}", selected.len(), cov.shared[0][0].sqrt(), cov.shared[1][1].sqrt(), cov.active_bounds);
                return Ok(());
            }
            let solver=if std::env::var_os("SYISR_LBFGS").is_some(){sharedcomposition::solve_lbfgs}else{sharedcomposition::solve_checkpointed};
            let optimize_started=std::time::Instant::now();
            let mut solution = solver(
                &problems,
                &initial,
                shape.clone(),
                Some(&temporal),
                maxiter,
                Some(&out.join("checkpoints").join(format!("{time}.h5"))),
            )?;
            // The H+ transition has separate local minima (for example no H+
            // at all against H+-dominated neighbours). With a previous sweep,
            // a window whose start departs from the mean of its neighbouring
            // H+ fraction profiles by more than 0.2 at any of the prior
            // altitudes is also solved from the transition (of this window's
            // shape) closest to that mean; the lower total objective (robust
            // data plus temporal) is kept.
            if !temporal.neighbors.is_empty() {
                let na = temporal.altitude_km.len();
                let mean: Vec<f64> = (0..na)
                    .map(|i| temporal.neighbors.iter().map(|n| n.h_fraction[i]).sum::<f64>() / temporal.neighbors.len() as f64)
                    .collect();
                let profile = |q: [f64; 2]| -> Vec<f64> { temporal.altitude_km.iter().map(|&z| shape.evaluate(z, q).0).collect() };
                let qa = [initial[reference][0].h_fraction, initial[reference][1].h_fraction];
                let qs = [solution.shared[0], solution.shared[1]];
                let departure = |q: [f64; 2]| profile(q).iter().zip(&mean).map(|(a, b)| (a - b).abs()).fold(0., f64::max);
                if departure(qa).max(departure(qs)) > 0.2 {
                    let mut best = (f64::INFINITY, qa);
                    for i in 0..=40 {
                        for k in 0..=40 {
                            let q = [i as f64 / 40., k as f64 / 40.];
                            let e: f64 = profile(q).iter().zip(&mean).map(|(a, b)| (a - b).powi(2)).sum();
                            if e < best.0 {
                                best = (e, q);
                            }
                        }
                    }
                    let mut alternative = initial.clone();
                    for nodes in &mut alternative {
                        for (k, q) in best.1.iter().enumerate() {
                            nodes[k].h_fraction = *q;
                            nodes[k].he_fraction = 0.;
                            nodes[k].o_fraction = 1. - q;
                        }
                    }
                    let other = solver(
                        &problems,
                        &alternative,
                        shape.clone(),
                        Some(&temporal),
                        maxiter,
                        Some(&out.join("checkpoints").join(format!("{time}-neighbour-start.h5"))),
                    )?;
                    let total = |s: &sharedcomposition::Solution| s.robust_objective + s.temporal_objective;
                    eprintln!(
                        "SHARED_RESTART {time} departure={:.2} own_start={:.6e} neighbour_start={:.6e} q={:?}",
                        departure(qa).max(departure(qs)),
                        total(&solution),
                        total(&other),
                        best.1
                    );
                    if total(&other) < total(&solution) {
                        solution = other;
                    }
                }
            }
            let optimizer_wall_s=optimize_started.elapsed().as_secs_f64();
            eprintln!("OPTIMIZER_WALL_SECONDS {optimizer_wall_s}");
            let mut beam_stats = vec![];
            for ((p, j), nodes) in prepared.iter().zip(&selected).zip(&solution.nodes) {
                let x = coupled::encode(nodes);
                let (r, _) = p.problem.evaluate(&x, false)?;
                let chi = r.norm_squared();
                let nfree = 4 * p.problem.knot_count;
                let dof = (p
                    .problem
                    .products
                    .iter()
                    .map(|p| p.sigma.iter().filter(|&&s| s < 1e20).count())
                    .sum::<usize>())
                .saturating_sub(nfree);
                let predicted = p
                    .problem
                    .products
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        [
                            r[2 * i] * p.sigma[0] + p.value[0],
                            r[2 * i + 1] * p.sigma[1] + p.value[1],
                        ]
                    })
                    .collect();
                let fit = Fit {
                    status: solution.status.clone(),
                    iterations: solution.iterations,
                    chi_square: chi,
                    degrees_of_freedom: dof,
                    reduced_chi_square: chi / dof.max(1) as f64,
                    nodes: nodes.clone(),
                    conditional_standard_error: vec![],
                    transformed_covariance: None,
                    predicted,
                    standardized_residual: r.as_slice()[..2 * p.problem.products.len()]
                        .chunks_exact(2)
                        .map(|r| [r[0], r[1]])
                        .collect(),
                    objective_history: solution.objective_history.clone(),
                    active_bounds: vec![],
                    normalized_gradient: solution.normalized_gradient,
                    uncertainty: "Disabled".into(),
                };
                let mut joint = fullprofile::report_shared(p, j, fit)?;
                let measured: Vec<f64> = p
                    .problem
                    .products
                    .iter()
                    .enumerate()
                    .flat_map(|(i, p)| {
                        (0..2).filter_map({
                            let r = &r;
                            move |k| {
                                if p.sigma[k] < 1e20 {
                                    Some(r[2 * i + k].abs())
                                } else {
                                    None
                                }
                            }
                        })
                    })
                    .collect();
                let excess = measured.iter().filter(|&&v| v > 3.).count() as f64
                    / measured.len().max(1) as f64;
                for (gi, gate) in joint.profile.gates.iter_mut().enumerate() {
                    let first = gi * decode::NL;
                    let mut q = 0.;
                    let mut count = 0;
                    let mut bad = 0;
                    for i in first..first + decode::NL {
                        for k in 0..2 {
                            if p.problem.products[i].sigma[k] < 1e20 {
                                let v = r[2 * i + k];
                                q += v * v;
                                count += 1;
                                if v.abs() > 3. {
                                    bad += 1;
                                }
                            }
                        }
                    }
                    gate.chi_square = Some(q);
                    if count > 0 && bad as f64 / count as f64 > 0.2 {
                        gate.flags.push("large_lag_residuals".into());
                    }
                }
                if solution.status=="data_stable_gradient_pending"{for g in &mut joint.profile.gates{g.flags.push("data_stable_gradient_pending".into());}}
                let mut v = serde_json::to_value(&joint)?;
                v["optimizer_derivative_backend"]=serde_json::json!(if std::env::var_os("SYISR_AUTODIFF_JOINT").is_some(){"six-direction forward-mode AD; analytic spline and composition chain rule"}else{"finite differences in six local spectrum coordinates; analytic spline and composition chain rule"});
                v["shared_composition"] = serde_json::json!({"window_start_utc":time,"number_of_beams":prepared.len(),"temporal":temporal,"common_reference_job":selected[reference].id,"robust_huber_threshold":3.,"global_robust_objective":solution.robust_objective,"global_temporal_objective":solution.temporal_objective,"independent_plasma_profiles":true});
                campaign::save(&out.join("joint-fits").join(format!("{}.h5", j.id)), &v)?;
                beam_stats.push(serde_json::json!({"job":j.id,"raw_chi_square":chi,"raw_reduced_chi_square":chi/dof.max(1)as f64,"fraction_residual_components_above_3sigma":excess,"exposure_s":p.exposure}));
            }
            let summary = serde_json::json!({"schema":"syisr-ac-shared-composition-window-v1","start":time,"end":selected[0].end,"status":solution.status,"normalized_gradient":solution.normalized_gradient,"iterations":solution.iterations,"objective_history":solution.objective_history,"robust_objective":solution.robust_objective,"diagonal_preconditioned_steps":solution.diagonal_steps,"data_stability":solution.data_stability,"optimizer_wall_s":optimizer_wall_s,"temporal_objective":solution.temporal_objective,"h_transition":Transition::new((*shape).clone(),[solution.shared[0],solution.shared[1]]),"helium_layer":HeliumLayer::new([solution.shared[2],solution.shared[3],solution.shared[4]]),"beams":beam_stats,"excluded_beams":skipped,"temporal":temporal,"uncertainty":"disabled","horizontal_assumption":"H+ and He+ depend on nominal altitude and elapsed window, identical across beams; Ne/Ti/Te/line-of-sight velocity independent per beam"});
            campaign::save(
                &out.join("shared-windows").join(format!("{time}.h5")),
                &summary,
            )?;
            eprintln!(
                "SHARED_COMPLETE {time} {} gradient={}",
                solution.status, solution.normalized_gradient
            );
            Ok(())
        })();
        if let Err(e) = result {
            failures += 1;
            fs::create_dir_all(out.join("failures"))?;
            fs::write(
                out.join("failures").join(format!("{time}.txt")),
                format!("{e:#}"),
            )?;
            eprintln!("SHARED_FAILED {time} {e:#}");
        }
    }
    ensure!(failures == 0, "{failures} shared windows failed");
    Ok(())
}
