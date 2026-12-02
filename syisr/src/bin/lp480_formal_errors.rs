//! Local data-only errors for a saved joint LP480 fit.
use anyhow::{ensure, Result};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use std::{collections::BTreeMap, path::Path};
use syisr_ac::{
    campaign, coupled, lp480,
    lp480_fit::{self, Background, Reference, WindowFit},
    spline,
};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(args.len() == 4, "lp480_formal_errors INPUT FIT OUTPUT");
    let root = Path::new(&args[1]);
    let fit: WindowFit = campaign::load(Path::new(&args[2]))?;
    ensure!(fit.status == "converged", "fit has not converged");
    std::env::set_var("SYISR_LP480_TOP_KM", "1800");
    std::env::set_var("SYISR_FIX_HELIUM_ZERO", "1");
    std::env::set_var("SYISR_AUTODIFF_JOINT", "1");
    let reference: Reference = campaign::load(
        &root
            .join("references")
            .join(format!("{}.h5", fit.start_utc_s)),
    )?;
    let background: Background = campaign::load(&root.join("background.h5"))?;
    let gains: BTreeMap<String, f64> = campaign::load(&root.join("calibration.h5"))?;
    let n = fit
        .beams
        .iter()
        .map(|b| 4 * b.controls.len())
        .sum::<usize>()
        + 2;
    let mut info = DMatrix::<f64>::zeros(n, n);
    let mut offset = 2;
    for beam in &fit.beams {
        let decoded: lp480::Decoded =
            campaign::load(&root.join("products").join(format!("{}.h5", beam.id)))?;
        let key = format!("{:.2}-{:.2}", beam.azimuth_deg, beam.elevation_deg);
        let prepared = lp480_fit::prepare(decoded, &reference, &background, gains[&key], &[])?;
        ensure!(
            prepared.spline.knots.len() == beam.spline.knots.len()
                && prepared
                    .spline
                    .knots
                    .iter()
                    .zip(&beam.spline.knots)
                    .all(|(a, b)| (a - b).abs() < 1e-8),
            "spline grid differs"
        );
        let x = coupled::encode(&beam.controls);
        let (residual, jac) = prepared.problem.evaluate(&x, true)?;
        let rows = 2 * prepared.problem.products.len();
        ensure!(
            prepared.gate == beam.measurement_gate && prepared.lag == beam.measurement_lag,
            "measurement indexing differs"
        );
        ensure!(
            beam.residual.len() * 2 == rows,
            "saved fit lacks signed data residuals"
        );
        let mismatch = beam
            .residual
            .iter()
            .flatten()
            .zip(residual.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0., f64::max);
        ensure!(
            mismatch < 1e-3,
            "saved ACF residuals differ from replay: {mismatch}"
        );
        ensure!(rows > 0 && rows <= residual.len(), "invalid data row count");
        let local = 4 * beam.controls.len();
        let cols: Vec<_> = (0..local)
            .map(|i| 6 * (i / 4) + i % 4)
            .chain([4, 10])
            .collect();
        let global: Vec<_> = (offset..offset + local).chain([0, 1]).collect();
        // Huber working weights approximate local information. Use only data rows.
        let j = DMatrix::from_fn(rows, cols.len(), |i, k| {
            let weight = (3. / residual[i].abs().max(3.)).sqrt();
            jac[(i, cols[k])] * weight
        });
        let normal = j.transpose() * j;
        for (i, &a) in global.iter().enumerate() {
            for (k, &b) in global.iter().enumerate() {
                info[(a, b)] += normal[(i, k)];
            }
        }
        offset += local;
    }
    let scale = info
        .diagonal()
        .map(|v| if v > 0. { v.sqrt().recip() } else { 1. });
    let standardized = DMatrix::from_fn(n, n, |i, j| scale[i] * info[(i, j)] * scale[j]);
    let eig = SymmetricEigen::new(standardized);
    let cutoff = 1e-10 * eig.eigenvalues.max();
    let retained = eig.eigenvalues.iter().filter(|&&x| x > cutoff).count();
    let invert = |g: DVector<f64>| {
        let projected = eig.eigenvectors.transpose() * g.component_mul(&scale);
        let mut variance = 0.;
        let mut null = 0.;
        for (&x, &v) in eig.eigenvalues.iter().zip(projected.iter()) {
            if x > cutoff {
                variance += v * v / x;
            } else {
                null += v * v;
            }
        }
        (null <= 1e-8 * projected.norm_squared()).then(|| variance.sqrt())
    };
    let mut output = Vec::new();
    offset = 2;
    let at_h_bound = fit.shared_parameters[..2]
        .iter()
        .any(|q| *q <= 1e-6 || *q >= 1. - 1e-6);
    for beam in &fit.beams {
        let mut errors = Vec::new();
        for &z in &beam.altitude_km {
            let p = lp480_fit::sample(
                &beam.spline,
                &beam.controls,
                &fit.shape,
                fit.shared_parameters,
                z,
            );
            let mut row = [None; 5];
            for field in 0..5 {
                let mut g = DVector::zeros(n);
                if field < 4 {
                    let factor = if field == 3 { 1000. } else { p[field] };
                    for (k, w) in beam.spline.weights(z) {
                        g[offset + 4 * k + field] = factor * w;
                    }
                } else {
                    let (_, d) = fit
                        .shape
                        .evaluate(z, [fit.shared_parameters[0], fit.shared_parameters[1]]);
                    for k in 0..2 {
                        g[k] = d[k] * spline::h_weight(z);
                    }
                    if at_h_bound && spline::h_weight(z) > 0. {
                        continue;
                    }
                }
                row[field] = invert(g);
            }
            errors.push(row);
        }
        output.push(serde_json::json!({"id":beam.id,"azimuth_deg":beam.azimuth_deg,"elevation_deg":beam.elevation_deg,"altitude_km":beam.altitude_km,"formal_standard_errors":errors}));
        offset += 4 * beam.controls.len();
    }
    campaign::save(
        Path::new(&args[3]),
        &serde_json::json!({
            "start_utc_s":fit.start_utc_s,"end_utc_s":fit.end_utc_s,
            "fields":["ne_m3","ti_k","te_k","velocity_m_s","h_fraction"],"joint_data_rank":retained,"coordinates":n,
            "h_transition_at_bound":at_h_bound,"beams":output,
            "method":"Data-only linearized joint ACF information at the saved fit. Huber working weights and diagonal lag SEMs. Null-sensitive and bound-limited H estimates are missing. Conditional on background, geometry and density gain. No calibrated coverage claim."
        }),
    )
}
