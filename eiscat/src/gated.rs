//! EISCAT adapter for the same one-cell solver used by Sanya AC.
use crate::mat4;
use anyhow::{ensure, Context, Result};
use bzip2::read::BzDecoder;
use hdf5::File;
use num_complex::Complex64 as C;
use std::{io::Read, sync::Arc};
use syisr_ac::{
    coupled::{Cell, Node, Problem, Product, Term},
    theory::Theory,
};

pub fn run(args: &[String]) -> Result<()> {
    ensure!(
        args.len() >= 7,
        "fit-gates LAYOUT OUTPUT BLOCK START_HHMMSS STOP_HHMMSS RECORD..."
    );
    let layout = File::open(&args[0])?;
    let block: usize = args[2].parse()?;
    let start: f64 = args[3].parse()?;
    let stop: f64 = args[4].parse()?;
    let col = |key| -> Result<Vec<f64>> { Ok(layout.dataset(key)?.read_raw()?) };
    let address = col("ra")?;
    let stride = col("ri")?;
    let count = col("nt")?;
    let range = col("h")?;
    let step = col("dt")?;
    let lag = col("lag_seconds")?;
    let kind = col("bcs")?;
    let code = col("code")?;
    let blocks = col("block")?;
    let accum = col("ND")?;
    let width = col("w")?;
    let response_r = col("response_real")?;
    let response_i = col("response_imag")?;
    let frequency = col("frequency_hz")?;
    let nf = layout.dataset("frequency_hz")?.shape()[1];
    ensure!(
        frequency
            .chunks_exact(nf)
            .all(|row| row == &frequency[..nf]),
        "Different response frequency axes require explicit channel selection"
    );
    let frequency = frequency[..nf].to_vec();
    let radar = col("radar_frequency_hz")?[0];
    let unit_km = layout.attr("range_unit_m")?.read_scalar::<f64>()? / 1000.;
    let expected = layout.attr("record_length")?.read_scalar::<usize>()?;
    let calibrated = layout.link_exists("inverse_receiver_ap0");
    let inverse_ap = if calibrated {
        col("inverse_receiver_ap0")?
    } else {
        vec![1.; address.len()]
    };
    let cal = if calibrated { col("cal")? } else { vec![] };
    let bac = if calibrated { col("bac")? } else { vec![] };
    let magic = if expected == 28946 { 1. } else { 0.70 };
    let efficiency = if expected == 28946 { 0.64 } else { 0.66 };
    let gain = if expected == 28946 {
        10_f64.powf(4.31)
    } else if calibrated {
        layout
            .dataset("transmit_gain_linear")?
            .read_scalar::<f64>()?
    } else {
        1.
    };
    let radar_base = (2.8179403262e-15_f64).powi(2)
        * gain
        * (299792458. / radar).powi(2)
        * 0.460
        * efficiency
        * unit_km
        * 1000.
        / (4. * std::f64::consts::PI * 1.380649e-23 * magic);
    let group_mean = |data: &[C], g: usize| {
        let mut values: Vec<_> = (0..count[g] as usize)
            .map(|j| data[address[g] as usize + j * stride[g] as usize].re / accum[g])
            .collect();
        values.sort_by(f64::total_cmp);
        (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.
    };
    let mut records = Vec::new();
    let mut geometry = None;
    let mut date = None;
    let mut timestamps = Vec::new();
    for path in &args[5..] {
        let mut bytes = Vec::new();
        BzDecoder::new(std::fs::File::open(path)?).read_to_end(&mut bytes)?;
        let dump = mat4::parse(&bytes)?;
        let p = &dump.get("d_parbl").context("parameter block")?.real;
        let time = p[3] * 10000. + p[4] * 100. + p[5];
        if time < start || time >= stop || p[7] <= 0. {
            continue;
        }
        let experiment = dump.get("d_ExpInfo").context("experiment name")?.text();
        ensure!(
            (expected == 28946 && experiment.contains("bella_lowel_1.0v"))
                || (expected == 321319 && experiment.contains("beata_fixed_2.3u")),
            "Unexpected recording mode {experiment}"
        );
        let data = dump.get("d_data").context("missing lag data")?.complex();
        ensure!(data.len() == expected, "Wrong lag vector length");
        let az = if expected == 28946 { 0. } else { p[9] };
        let el = if expected == 28946 && block == 1 {
            p[9]
        } else {
            p[8]
        };
        if let Some((azimuth, elevation)) = geometry {
            ensure!(
                f64::abs(azimuth - az) < 0.1 && f64::abs(elevation - el) < 0.1,
                "Beam changed within integration"
            );
        } else {
            geometry = Some((az, el));
        }
        if let Some(day) = &date {
            ensure!(day == &p[..3], "Mixed dates");
        } else {
            date = Some(p[..3].to_vec());
        }
        timestamps.push(p[3] * 3600. + p[4] * 60. + p[5]);
        let tx_w = if expected == 28946 {
            p[69] * 1000.
        } else {
            p[64] * 1000.
        };
        if calibrated && (!tx_w.is_finite() || tx_w <= 0. || p[20] <= 0.) {
            continue;
        }
        records.push((data, tx_w, p[20]));
    }
    ensure!(records.len() >= 4, "Need at least four transmitted records");
    let (azimuth, elevation) = geometry.unwrap();
    let block_groups: Vec<_> = (0..address.len())
        .filter(|&i| blocks[i] == block as f64 && kind[i] == 115. && code[i] == 1. && lag[i] > 0.)
        .collect();
    ensure!(
        !block_groups.is_empty(),
        "No ion-line groups for requested block"
    );
    let altitude = |r: f64| {
        (6371_f64.powi(2) + r * r + 2. * 6371. * r * elevation.to_radians().sin()).sqrt() - 6371.
    };
    // F-region pilot: O+ only. Keep native range geometry separate from altitude.
    let mut rows = Vec::new();
    let mut diagnostics = Vec::new();
    for center in (150..=500).step_by(25) {
        let mut products = Vec::new();
        let mut terms = Vec::new();
        let mut lags = Vec::new();
        let mut response_width: f64 = 0.;
        let mut ranges = Vec::new();
        let mut inlier_counts = Vec::new();
        for &g in &block_groups {
            let samples: Vec<_> = (0..count[g] as usize)
                .filter_map(|j| {
                    let r = (range[g] + j as f64 * step[g]) * unit_km;
                    (r > 0. && (altitude(r) - center as f64).abs() < 12.5)
                        .then_some((address[g] as usize + j * stride[g] as usize, r))
                })
                .collect();
            if samples.is_empty() || accum[g] <= 0. {
                continue;
            }
            let mut values: Vec<_> = records
                .iter()
                .filter_map(|(record, tx, cal_temp)| {
                    let factor = if calibrated {
                        if cal[g] < 0. || !inverse_ap[g].is_finite() || inverse_ap[g] <= 0. {
                            return None;
                        }
                        let cg = cal[g] as usize;
                        if bac[cg] < 0. {
                            return None;
                        }
                        let bg = bac[cg] as usize;
                        let delta = group_mean(record, cg) - group_mean(record, bg);
                        if !delta.is_finite() || delta <= 0. {
                            return None;
                        }
                        let dt_s = unit_km * 2000. / 299792458.;
                        cal_temp / delta * 1e6 / (radar_base * tx * dt_s * inverse_ap[g])
                    } else {
                        1.
                    };
                    Some(
                        samples
                            .iter()
                            .map(|&(a, r)| record[a] * (factor * r * r / accum[g]))
                            .sum::<C>()
                            / samples.len() as f64,
                    )
                })
                .collect();
            // The VHF receiver's archived quadrature has the opposite sign.
            // Apply the instrument convention before comparing to the response.
            if expected == 28946 {
                for v in &mut values {
                    *v = v.conj();
                }
            }
            values.retain(|v| v.re.is_finite() && v.im.is_finite());
            reject_transients(&mut values);
            if values.len() < 4 {
                continue;
            }
            let n = values.len() as f64;
            let mean = values.iter().sum::<C>() / n;
            let se = |imag| {
                (values
                    .iter()
                    .map(|v| {
                        let d = *v - mean;
                        if imag {
                            d.im * d.im
                        } else {
                            d.re * d.re
                        }
                    })
                    .sum::<f64>()
                    / (n * (n - 1.)))
                    .sqrt()
            };
            let sigma = [se(false), se(true)];
            if !sigma.iter().all(|v| v.is_finite() && *v > 0.) {
                continue;
            }
            let kernel: Vec<_> = (0..nf)
                .map(|j| {
                    let k = g * nf + j;
                    let df = (frequency[(j + 1).min(nf - 1)] - frequency[j.saturating_sub(1)]) / 2.;
                    C::new(response_r[k], response_i[k]) * (df / accum[g])
                })
                .collect();
            terms.push(Term {
                measurement: products.len(),
                reuse: None,
                kernel: kernel.into(),
            });
            products.push(Product {
                value: [mean.re, mean.im],
                sigma,
            });
            lags.push(lag[g]);
            inlier_counts.push(values.len() as u64);
            ranges.extend(samples.iter().map(|&(_, r)| r));
            response_width = response_width.max(width[g] * unit_km);
        }
        if products.len() < 8 {
            continue;
        }
        let scale = products
            .iter()
            .map(|p| p.value[0].hypot(p.value[1]))
            .fold(0., f64::max);
        if !scale.is_finite() || scale <= 0. {
            continue;
        }
        for p in &mut products {
            for c in 0..2 {
                p.value[c] /= scale;
                p.sigma[c] /= scale;
            }
        }
        let slant = ranges.iter().sum::<f64>() / ranges.len() as f64;
        let field = tromso_field(slant, azimuth, elevation)?;
        let mut theory = Theory::with_model(
            field.0,
            field.1,
            4. * std::f64::consts::PI * radar / 299792458.,
            500.,
            None,
        )?;
        theory.f = frequency.clone();
        let problem = Problem {
            coordinate_priors: vec![],
            frequency_hz: frequency.clone(),
            radar_frequency_hz: radar,
            shape_density_m3: 1e11,
            knot_count: 1,
            background_basis: vec![C::default(); products.len()],
            background_sigma: 1.,
            products,
            cells: vec![Cell {
                theory: Arc::new(theory),
                shape_density_m3: Some(1e11),
                density_calibration: calibrated.then_some((scale, 1., 1.)),
                knot_weights: vec![(0, 1.)],
                h_knot_weights: None,
                composition: None,
                terms,
            }],
        };
        let seed = Node {
            power_adu2: 1.,
            ti_k: 1000.,
            te_k: 1500.,
            velocity_m_s: 0.,
            h_fraction: 0.,
            he_fraction: 0.,
            o_fraction: 1.,
        };
        let fit = problem.solve_with_tolerance(&[seed], 100, &[(4, 0.), (5, 0.)], 0.005)?;
        let p = &fit.nodes[0];
        println!(
            "{center} km: Ti {:.0}, Te {:.0}, v {:.1}, {}",
            p.ti_k, p.te_k, p.velocity_m_s, fit.status
        );
        rows.extend([
            center as f64,
            ranges.iter().sum::<f64>() / ranges.len() as f64,
            response_width,
            if calibrated {
                p.power_adu2 * 1e11
            } else {
                p.power_adu2 * scale
            },
            p.ti_k,
            p.te_k,
            p.velocity_m_s,
            fit.reduced_chi_square,
            fit.active_bounds.iter().filter(|&&i| i < 4).count() as f64,
        ]);
        diagnostics.push((center, fit, problem.products, lags, inlier_counts));
    }
    ensure!(!diagnostics.is_empty(), "No fit gates");
    let out = File::create_excl(&args[1])?;
    if calibrated {
        out.new_attr::<f64>()
            .create("magic_constant")?
            .write_scalar(&magic)?;
        out.new_attr::<f64>()
            .create("antenna_efficiency")?
            .write_scalar(&efficiency)?;
    }
    let columns = [
        "altitude_km",
        "mean_slant_range_km",
        "response_width_km",
        if calibrated {
            "electron_density_m3"
        } else {
            "uncalibrated_amplitude"
        },
        "ion_temperature_k",
        "electron_temperature_k",
        "spectral_velocity_m_s",
        "reduced_chi_square",
        "active_bounds",
    ];
    for (i, name) in columns.iter().enumerate() {
        out.new_dataset_builder()
            .with_data(
                &rows
                    .iter()
                    .skip(i)
                    .step_by(columns.len())
                    .copied()
                    .collect::<Vec<_>>(),
            )
            .create(*name)?;
    }
    out.new_dataset_builder()
        .with_data(&timestamps)
        .create("record_utc_seconds_of_day")?;
    out.new_dataset_builder()
        .with_data(&date.unwrap())
        .create("utc_ymd")?;
    out.new_dataset_builder()
        .with_data(&[azimuth, elevation])
        .create("azimuth_elevation_deg")?;
    let gates = out.create_group("gates")?;
    for (center, fit, observed, lags, count) in diagnostics {
        let g = gates.create_group(&center.to_string())?;
        g.new_dataset_builder()
            .with_data(&count)
            .create("inlier_record_count")?;
        g.new_dataset_builder()
            .with_data(&lags)
            .create("lag_seconds")?;
        g.new_dataset_builder()
            .with_data(&fit.predicted)
            .create("predicted_re_im_scaled")?;
        g.new_dataset_builder()
            .with_data(&observed.iter().map(|p| p.value).collect::<Vec<_>>())
            .create("observed_re_im_scaled")?;
        g.new_dataset_builder()
            .with_data(&observed.iter().map(|p| p.sigma).collect::<Vec<_>>())
            .create("sigma_re_im_scaled")?;
        g.new_dataset_builder()
            .with_data(
                &fit.conditional_standard_error
                    .iter()
                    .map(|v| v.unwrap_or(f64::NAN))
                    .collect::<Vec<_>>(),
            )
            .create("conditional_standard_error_scaled_power_ti_te_v_h_he")?;
        g.new_dataset_builder()
            .with_data(fit.status.as_bytes())
            .create("status_utf8")?;
    }
    Ok(())
}

fn tromso_field(range_km: f64, azimuth: f64, elevation: f64) -> Result<(f64, f64)> {
    let (lat, lon) = (69.586_f64.to_radians(), 19.227_f64.to_radians());
    let (az, el) = (azimuth.to_radians(), elevation.to_radians());
    let up = [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
    let north = [-lat.sin() * lon.cos(), -lat.sin() * lon.sin(), lat.cos()];
    let east = [-lon.sin(), lon.cos(), 0.];
    let ray: [f64; 3] = std::array::from_fn(|i| {
        el.sin() * up[i] + el.cos() * (az.cos() * north[i] + az.sin() * east[i])
    });
    let p: [f64; 3] = std::array::from_fn(|i| 6371. * up[i] + range_km * ray[i]);
    let radius = p.iter().map(|v| v * v).sum::<f64>().sqrt();
    let phi = (p[2] / radius).asin();
    let lambda = p[1].atan2(p[0]);
    let [bn, be, bd] = syisr_ac::geomagnetic::igrf14(
        2026.925,
        phi.to_degrees(),
        lambda.to_degrees(),
        radius - 6371.,
    )?;
    let n = [
        -phi.sin() * lambda.cos(),
        -phi.sin() * lambda.sin(),
        phi.cos(),
    ];
    let e = [-lambda.sin(), lambda.cos(), 0.];
    let b = bn.hypot(be).hypot(bd);
    let dot = (0..3)
        .map(|i| ray[i] * (bn * n[i] + be * e[i] - bd * p[i] / radius))
        .sum::<f64>();
    Ok((b, (dot.abs() / b).min(1.).asin().to_degrees()))
}

// A conservative componentwise screen for impulsive interference. The
// output retains the number of records contributing to every lag estimate.
fn reject_transients(values: &mut Vec<C>) {
    if values.len() < 12 {
        return;
    }
    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        (v[(v.len() - 1) / 2] + v[v.len() / 2]) * 0.5
    }
    let re = median(values.iter().map(|v| v.re).collect());
    let im = median(values.iter().map(|v| v.im).collect());
    let sr = median(values.iter().map(|v| (v.re - re).abs()).collect()) * 1.4826;
    let si = median(values.iter().map(|v| (v.im - im).abs()).collect()) * 1.4826;
    values.retain(|v| {
        (sr == 0. || (v.re - re).abs() <= 6. * sr) && (si == 0. || (v.im - im).abs() <= 6. * si)
    });
}
