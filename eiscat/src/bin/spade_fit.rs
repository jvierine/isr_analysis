//! Fit conventional beam-park lag profiles with the shared EISCAT/SYISR solver.
use anyhow::{ensure, Result};
use chrono::Datelike;
use hdf5::File;
use num_complex::Complex64 as C;
use std::{
    f64::consts::{PI, TAU},
    fs,
    path::Path,
    sync::Arc,
};
use syisr_ac::{
    coupled::{Cell, Node, Problem, Product, Term},
    theory::Theory,
};

const RADAR_HZ: f64 = 927.2e6;
const BIN_S: f64 = 300.;
const MIN_RECORDS: usize = 8;
const FIELDS: usize = 10;
const INTEGRATIONS_S: [f64; 5] = [BIN_S, 600., 1200., 2400., 3600.];
const MIN_LAG_SCORE: f64 = 2.5;
const RECORD_S: f64 = 12.8;

fn lag_response(lag: f64, frequency: f64) -> C {
    let lag_us = (lag * 1e6).round() as i32;
    let taps: Vec<_> = (-40..=40)
        .map(|s| {
            let x = s as f64;
            let w = if s == 0 {
                0.1
            } else {
                (0.1 * PI * x).sin() / (PI * x)
            };
            C::from_polar(1., TAU * frequency * x * 1e-6) * w * (0.54 + 0.46 * (PI * x / 40.).cos())
        })
        .collect();
    let chip = |t: i32, b: i32| -> C {
        let lo = (30 * b - t + 40).clamp(0, 81) as usize;
        let hi = (30 * (b + 1) - t + 40).clamp(0, 81) as usize;
        taps[lo..hi].iter().sum()
    };
    let mut sum = C::default();
    let mut count = 0;
    for t in [5, 15, 25] {
        let b = (t + lag_us) / 30;
        if b == 0 {
            continue;
        }
        count += 1;
        // Integrate the unresolved range response for the addressed chip pair.
        for shift in -45..=45 {
            let x = t - shift;
            let y = x + lag_us;
            sum += chip(y, b) * chip(x, 0).conj() + chip(y, 0) * chip(x, b).conj();
        }
    }
    sum * C::from_polar(500. / (30. * f64::from(count)), TAU * frequency * lag)
}

#[derive(Default)]
struct Record {
    time: f64,
    power: f64,
    noise: f64,
    real: Vec<f32>,
    imag: Vec<f32>,
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        (2..=4).contains(&args.len()),
        "spade_fit DECODED.h5 OUTPUT_DIRECTORY [MSIS_DAILY_DRIVERS] [CONTAMINATED_RANGES]"
    );
    let mut drivers = std::collections::BTreeMap::new();
    if let Some(path) = args.get(2) {
        for line in fs::read_to_string(path)?.lines() {
            let cells: Vec<_> = line.split_whitespace().collect();
            if cells.is_empty() || cells[0].starts_with('#') {
                continue;
            }
            ensure!(
                cells.len() == 4,
                "Expected date, centered F10.7, prior F10.7 and Ap"
            );
            let date = chrono::NaiveDate::parse_from_str(cells[0], "%Y-%m-%d")?;
            let flux = [
                cells[1].parse::<f64>()?,
                cells[2].parse::<f64>()?,
                cells[3].parse::<f64>()?,
            ];
            ensure!(
                flux.iter().all(|f| f.is_finite()) && flux[0] > 0. && flux[1] > 0. && flux[2] >= 0.
            );
            drivers.insert(date, flux);
        }
    }
    let msis = (!drivers.is_empty()).then(rmsis::Model::new);
    let mut flagged_ranges = Vec::new();
    if let Some(path) = args.get(3) {
        for line in fs::read_to_string(path)?.lines() {
            let fields = line
                .split_whitespace()
                .take_while(|x| !x.starts_with('#'))
                .collect::<Vec<_>>();
            if fields.is_empty() {
                continue;
            }
            ensure!(
                fields.len() == 2,
                "Expected contaminated range bounds in km"
            );
            let lo = fields[0].parse::<f64>()?;
            let hi = fields[1].parse::<f64>()?;
            ensure!(lo.is_finite() && hi.is_finite() && lo < hi);
            flagged_ranges.push(lo..hi);
        }
    }
    let rank: usize = std::env::var("OMPI_COMM_WORLD_RANK")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let ranks: usize = std::env::var("OMPI_COMM_WORLD_SIZE")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    let output = Path::new(&args[1]);
    fs::create_dir_all(output)?;
    let src = File::open(&args[0])?;
    let ranges = src.dataset("slant_range_km")?.read_raw::<f64>()?;
    let widths = src.dataset("gate_width_km")?.read_raw::<f64>()?;
    let excluded: Vec<_> = ranges
        .iter()
        .map(|r| u8::from(flagged_ranges.iter().any(|band| band.contains(r))))
        .collect();
    let lags = src.dataset("lag_s")?.read_raw::<f64>()?;
    let nc = ranges.len() * lags.len();
    let mut records = vec![];
    for batch in src
        .member_names()?
        .into_iter()
        .filter(|s| s.starts_with("batch_"))
    {
        let group = src.group(&batch)?;
        let time = group.dataset("end_unix_s")?.read_raw::<f64>()?;
        let power = group.dataset("tx_power_w")?.read_raw::<f64>()?;
        let noise = group.dataset("receiver_power")?.read_raw::<f64>()?;
        let real = group.dataset("lag_real")?.read_raw::<f32>()?;
        let imag = group.dataset("lag_imag")?.read_raw::<f32>()?;
        for (i, &t) in time.iter().enumerate() {
            if power[i] > 0. && noise[i].is_finite() && noise[i] > 0. {
                records.push(Record {
                    time: t,
                    power: power[i],
                    noise: noise[i],
                    real: real[i * nc..(i + 1) * nc].to_vec(),
                    imag: imag[i * nc..(i + 1) * nc].to_vec(),
                });
            }
        }
    }
    ensure!(!records.is_empty());
    records.sort_by(|a, b| a.time.total_cmp(&b.time));
    let origin = (records[0].time / BIN_S).floor() * BIN_S;
    let n = ((records[records.len() - 1].time - origin) / BIN_S) as usize + 1;
    let start = std::time::Instant::now();
    let frequency: Vec<_> = (-60..=60).map(|i| i as f64 * 500.).collect();
    let kernels: Vec<_> = lags
        .iter()
        .map(|&tau| {
            Arc::<[C]>::from(
                frequency
                    .iter()
                    .map(|&f| lag_response(tau, f))
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let field: Vec<_> = ranges
        .iter()
        .map(|&r| {
            let [bn, be, bd] = syisr_ac::geomagnetic::igrf14(2023.71, 69.586, 19.227, r)?;
            let strength = bn.hypot(be).hypot(bd);
            let k = 2. * TAU * RADAR_HZ / 299_792_458.;
            let mut theory = Theory::with_lazy_maxwellian(
                strength,
                (bd.abs() / strength).asin().to_degrees(),
                k,
                500.,
            )?;
            theory.f = frequency.clone();
            let molecules = 1. / (1. + ((r - 170.) / 18.).exp());
            theory.heavy_ion_fractions = [1. - molecules, 0.7 * molecules, 0.3 * molecules, 0.];
            Ok(Arc::new(theory))
        })
        .collect::<Result<_>>()?;
    for k in (rank..n).step_by(ranks) {
        let left = origin + k as f64 * BIN_S;
        let a = records.partition_point(|r| r.time < left);
        let b = records.partition_point(|r| r.time < left + BIN_S);
        let rows = &records[a..b];
        if rows.len() < MIN_RECORDS {
            continue;
        }
        let center_time = left + 0.5 * BIN_S;
        let date = chrono::DateTime::from_timestamp(center_time as i64, 0)
            .unwrap()
            .date_naive();
        let flux = drivers.get(&date);
        ensure!(
            msis.is_none() || flux.is_some(),
            "No MSIS inputs for {date}"
        );
        let mut data = vec![[f64::NAN; FIELDS]; ranges.len()];
        let mut integration_s = vec![f64::NAN; ranges.len()];
        let mut fit_record_count = vec![0_u64; ranges.len()];
        let mut base_score = vec![f64::NAN; ranges.len()];
        let mut windows = vec![(BIN_S, rows)];
        for duration in INTEGRATIONS_S.into_iter().skip(1) {
            let start = center_time - duration / 2.;
            let end = center_time + duration / 2.;
            let first = records.partition_point(|r| r.time < start);
            let last = records.partition_point(|r| r.time < end);
            let window = &records[first..last];
            if window.len() as f64 * RECORD_S >= 0.8 * duration
                && window[0].time - start <= 2. * RECORD_S
                && end - window[window.len() - 1].time <= 2. * RECORD_S
                && window
                    .windows(2)
                    .all(|pair| pair[1].time - pair[0].time <= 3. * RECORD_S)
            {
                windows.push((duration, window));
            }
        }
        for (g, &r) in ranges.iter().enumerate() {
            if excluded[g] != 0 {
                continue;
            }
            let mut fit_window =
                |rows: &[Record], duration: f64, base_score: &mut f64| -> Result<bool> {
                    let mut products = vec![];
                    let mut terms = vec![];
                    let mut shortest_score = f64::NAN;
                    let mut scale = 0_f64;
                    for (l, response) in kernels.iter().enumerate() {
                        let mut values: Vec<_> = rows
                            .iter()
                            .filter_map(|row| {
                                let i = g * lags.len() + l;
                                let denominator = row.noise * (row.power / 1e6);
                                let z =
                                    C::new(row.real[i] as f64, row.imag[i] as f64) / denominator;
                                (z.re.is_finite() && z.im.is_finite()).then_some(z)
                            })
                            .collect();
                        if values.len() < MIN_RECORDS {
                            continue;
                        }
                        // Exclude extreme single-dump departures before estimating the lag errors.
                        values.sort_by(|a, b| a.norm_sqr().total_cmp(&b.norm_sqr()));
                        let limit = values[values.len() / 2].norm() * 12.;
                        values.retain(|x| x.norm() <= limit);
                        if values.len() < MIN_RECORDS {
                            continue;
                        }
                        let count = values.len() as f64;
                        let mean = values.iter().sum::<C>() / count;
                        let var = values.iter().fold([0., 0.], |[a, b], z| {
                            [a + (z.re - mean.re).powi(2), b + (z.im - mean.im).powi(2)]
                        });
                        let sigma = var.map(|v| (v / (count * (count - 1.))).sqrt().max(1e-12));
                        if l == 0 {
                            shortest_score = mean.re / sigma[0];
                        }
                        scale = scale.max(mean.norm());
                        terms.push(Term {
                            measurement: products.len(),
                            reuse: None,
                            kernel: response.clone(),
                        });
                        products.push(Product {
                            value: [mean.re, mean.im],
                            sigma,
                        });
                    }
                    if duration == BIN_S {
                        *base_score = shortest_score;
                    }
                    if products.len() < 5 || scale <= 0. || !(shortest_score >= MIN_LAG_SCORE) {
                        return Ok(false);
                    }

                    for p in &mut products {
                        for x in p.value.iter_mut().chain(p.sigma.iter_mut()) {
                            *x /= scale;
                        }
                    }
                    let mut theory = field[g].clone();
                    let mut temperature = if r < 150. { 400. } else { 1100. };
                    if let (Some(model), Some(a)) = (&msis, flux) {
                        if r < 300. {
                            let input = rmsis::Input::consistent(
                                date.ordinal() as i32,
                                center_time.rem_euclid(86400.),
                                r,
                                69.586,
                                19.227,
                                a[0],
                                a[1],
                                rmsis::MagneticActivity::Daily { ap: a[2] },
                            );
                            let neutral = model.gtd7::<f64>(&input);
                            let collision_rate = 1.63e-16 * neutral.atomic_oxygen
                                + 2.99e-16 * neutral.molecular_nitrogen
                                + 4.28e-16 * neutral.molecular_oxygen;
                            Arc::make_mut(&mut theory)
                                .set_ion_neutral_collision_rate(collision_rate)?;
                            if r < 150. {
                                temperature = neutral.temperature.max(150.);
                            }
                        }
                    }
                    let pair_count = products.len();
                    let problem = Problem {
                        coordinate_priors: vec![],
                        frequency_hz: frequency.clone(),
                        radar_frequency_hz: RADAR_HZ,
                        shape_density_m3: 1e11,
                        knot_count: 1,
                        background_basis: vec![C::default(); pair_count],
                        background_sigma: 1.,
                        products,
                        cells: vec![Cell {
                            theory,
                            shape_density_m3: Some(1e11),
                            density_calibration: None,
                            knot_weights: vec![(0, 1.)],
                            h_knot_weights: None,
                            composition: None,
                            terms,
                        }],
                    };
                    let seed = Node {
                        power_adu2: 1.,
                        ti_k: temperature,
                        te_k: if r < 150. { temperature } else { 1600. },
                        velocity_m_s: 0.,
                        h_fraction: 0.,
                        he_fraction: 0.,
                        o_fraction: 1.,
                    };
                    let fit = problem.solve_with_temperature_constraint(
                        &[seed],
                        40,
                        &[(4, 0.), (5, 0.)],
                        0.005,
                        r < 150.,
                    )?;
                    let p = &fit.nodes[0];
                    let chi = fit.reduced_chi_square;
                    if duration == BIN_S {
                        data[g][4] = chi;
                        data[g][9] = shortest_score;
                    }
                    if !chi.is_finite()
                        || chi > 8.
                        || fit.active_bounds.iter().any(|&i| i < 4)
                        || (duration > BIN_S
                            && !matches!(fit.status.as_str(), "converged" | "converged_small_step"))
                    {
                        return Ok(false);
                    }
                    data[g][4] = chi;
                    data[g][9] = shortest_score;
                    let gain = scale * (r / 300.).powi(2);
                    data[g][..4].copy_from_slice(&[
                        p.power_adu2 * gain,
                        p.te_k,
                        p.ti_k,
                        p.velocity_m_s,
                    ]);
                    let se = &fit.conditional_standard_error;
                    if se.len() >= 4 {
                        data[g][5..9].copy_from_slice(&[
                            se[0].unwrap_or(f64::NAN) * gain,
                            se[2].unwrap_or(f64::NAN),
                            se[1].unwrap_or(f64::NAN),
                            se[3].unwrap_or(f64::NAN),
                        ]);
                    }
                    Ok(true)
                };
            for &(duration, window) in &windows {
                if duration > BIN_S && !(base_score[g] >= MIN_LAG_SCORE) {
                    break;
                }
                if fit_window(window, duration, &mut base_score[g])? {
                    integration_s[g] = duration;
                    fit_record_count[g] = window.len() as u64;
                    break;
                }
            }
        }
        let file = File::create(output.join(format!("window-{k:04}.h5")))?;
        file.new_attr::<f64>()
            .create("utc_start_unix_s")?
            .write_scalar(&left)?;
        file.new_attr::<f64>()
            .create("utc_end_unix_s")?
            .write_scalar(&(left + BIN_S))?;
        file.new_attr::<u64>()
            .create("record_count")?
            .write_scalar(&(rows.len() as u64))?;
        if let Some(a) = flux {
            file.new_dataset_builder()
                .with_data(a)
                .create("msis_f107a_f107_ap")?;
        }
        file.new_dataset_builder()
            .with_data(&ranges)
            .create("slant_range_km")?;
        file.new_dataset_builder()
            .with_data(&widths)
            .create("gate_width_km")?;
        file.new_dataset_builder()
            .with_data(&excluded)
            .create("stationary_artifact_excluded")?;
        file.new_dataset_builder()
            .with_data(&integration_s)
            .create("fit_integration_s")?;
        file.new_dataset_builder()
            .with_data(&fit_record_count)
            .create("fit_record_count")?;
        file.new_dataset_builder()
            .with_data(&base_score)
            .create("base_shortest_lag_score")?;
        for (i, key) in [
            "relative_density",
            "te_k",
            "ti_k",
            "vi_m_s",
            "reduced_chi_square",
            "relative_density_se",
            "te_se_k",
            "ti_se_k",
            "vi_se_m_s",
            "shortest_lag_score",
        ]
        .into_iter()
        .enumerate()
        {
            let column: Vec<_> = data.iter().map(|x| x[i]).collect();
            file.new_dataset_builder().with_data(&column).create(key)?;
        }
        if rank == 0 {
            eprintln!(
                "rank {rank}/{ranks} · window {k}/{n} · {:.2} s",
                start.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}
