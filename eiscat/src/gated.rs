//! EISCAT adapter for the same one-cell solver used by Sanya AC.
use crate::mat4;
use anyhow::{ensure, Context, Result};
use bzip2::read::BzDecoder;
use chrono::Datelike;
use hdf5::File;
use nalgebra::DMatrix;
use num_complex::Complex64 as C;
use rayon::prelude::*;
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
    let decoded = args[5..]
        .par_iter()
        .map(|path| {
            let mut bytes = Vec::new();
            BzDecoder::new(std::fs::File::open(path)?).read_to_end(&mut bytes)?;
            let dump = mat4::parse(&bytes)?;
            let p = &dump.get("d_parbl").context("parameter block")?.real;
            let time = p[3] * 10000. + p[4] * 100. + p[5];
            if time < start || time >= stop || p[7] <= 0. {
                return Ok(None);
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
            let tx_w = p[if expected == 28946 { 69 } else { 64 }] * 1000.;
            Ok(Some((
                [p[0], p[1], p[2]],
                az,
                el,
                p[3] * 3600. + p[4] * 60. + p[5],
                tx_w,
                p[20],
                data,
            )))
        })
        .collect::<Result<Vec<_>>>()?;
    for (record_date, az, el, timestamp, tx_w, cal_temp, data) in decoded.into_iter().flatten() {
        if let Some((azimuth, elevation)) = geometry {
            ensure!(
                f64::abs(azimuth - az) < 0.1 && f64::abs(elevation - el) < 0.1,
                "Beam changed within integration"
            );
        } else {
            geometry = Some((az, el));
        }
        if let Some(day) = &date {
            ensure!(day == &record_date, "Mixed dates");
        } else {
            date = Some(record_date.to_vec());
        }
        timestamps.push(timestamp);
        if calibrated && (!tx_w.is_finite() || tx_w <= 0. || cal_temp <= 0.) {
            continue;
        }
        records.push((data, tx_w, cal_temp, timestamp));
    }
    ensure!(records.len() >= 4, "Need at least four transmitted records");
    records.sort_by(|a, b| a.3.total_cmp(&b.3));
    let (azimuth, elevation) = geometry.unwrap();
    let equal_below = std::env::var("EISCAT_EQUAL_TEMPERATURE_BELOW_KM")
        .unwrap_or_else(|_| "0".into())
        .parse::<f64>()?;
    ensure!(
        equal_below.is_finite() && equal_below >= 0.,
        "Invalid common-temperature cutoff"
    );
    let drivers = std::env::var("EISCAT_MSIS_DRIVERS")
        .ok()
        .map(|s| {
            s.split_whitespace()
                .map(str::parse::<f64>)
                .collect::<std::result::Result<Vec<_>, _>>()
        })
        .transpose()?;
    if let Some(a) = &drivers {
        ensure!(
            a.len() == 3 && a.iter().all(|v| v.is_finite()) && a[0] > 0. && a[1] > 0. && a[2] >= 0.,
            "MSIS drivers must be observed F10.7 81-day mean, previous-day F10.7 and daily Ap"
        );
    }
    let low_vhf = expected == 28946 && drivers.is_some();
    let day = date.as_ref().unwrap();
    let doy = chrono::NaiveDate::from_ymd_opt(day[0] as i32, day[1] as u32, day[2] as u32)
        .context("Invalid radar UTC date")?
        .ordinal();
    let mid_utc = (timestamps.iter().copied().reduce(f64::min).unwrap()
        + timestamps.iter().copied().reduce(f64::max).unwrap())
        * 0.5;
    let msis = drivers.as_ref().map(|_| rmsis::Model::new());
    let include_decoded_zero =
        expected == 28946 && std::env::var("EISCAT_BELLA_DECODED_ZERO_LAG").as_deref() == Ok("1");
    let beata = expected == 321319;
    let include_short_lags =
        beata && std::env::var("EISCAT_BEATA_SHORT_LAGS").as_deref() != Ok("0");
    let low_beata = beata && drivers.is_some();
    // The decoded BEATA 10 us product already sums the fourteen component
    // correlations at each physical range. Fit the sum once, with its measured
    // uncertainty and native response, alongside the longer decoded lags.
    let block_groups: Vec<_> = (0..address.len())
        .filter(|&i| {
            let omitted_beata_short =
                beata && !include_short_lags && (lag[i] - 10e-6).abs() < 1e-12;
            blocks[i] == block as f64
                && kind[i] == 115.
                && code[i] == 1.
                && !omitted_beata_short
                && (lag[i] > 0.
                    || (include_decoded_zero && lag[i] == 0. && bac.get(i) == Some(&-1.)))
        })
        .collect();
    ensure!(
        !block_groups.is_empty(),
        "No ion-line groups for requested block"
    );
    let altitude = |r: f64| {
        (6371_f64.powi(2) + r * r + 2. * 6371. * r * elevation.to_radians().sin()).sqrt() - 6371.
    };
    let iri = match std::env::var_os("EISCAT_IRI_DRIVER") {
        Some(driver) => Some(iri_profile(driver, day, &timestamps, low_vhf || low_beata)?),
        None => None,
    };
    ensure!(
        !(low_vhf || low_beata) || iri.is_some(),
        "Low-altitude fits require IRI ion composition"
    );
    let covariance_mode = std::env::var("EISCAT_LAG_COVARIANCE").unwrap_or_default();
    ensure!(
        matches!(covariance_mode.as_str(), "" | "estimate" | "fit"),
        "Unknown lag covariance mode"
    );
    let validate_holdout = std::env::var("EISCAT_VALIDATE_HOLDOUT").as_deref() == Ok("1");
    let topside_width = std::env::var("EISCAT_TOPSIDE_GATE_WIDTH_KM")
        .unwrap_or_else(|_| "25".into())
        .parse::<f64>()?;
    ensure!(
        (25. ..=75.).contains(&topside_width),
        "Topside gate width must be 25–75 km"
    );
    let held_out = |i: usize| validate_holdout && (records[i].3 as usize / 12) % 5 == 2;
    let mut initial = Vec::new();
    let adaptive_topside = std::env::var("EISCAT_ADAPTIVE_TOPSIDE").as_deref() == Ok("1");
    ensure!(
        !adaptive_topside || (covariance_mode == "fit" && topside_width == 25.),
        "Adaptive topside gates require covariance fit mode and a 25 km initial width"
    );
    let mut covariance_sources = Vec::new();
    for path in ["EISCAT_INITIAL_PROFILE", "EISCAT_INITIAL_PROFILE_RIGHT"]
        .into_iter()
        .filter_map(std::env::var_os)
    {
        let profile = File::open(path)?;
        ensure!(
            profile.dataset("utc_ymd")?.read_raw::<f64>()? == *date.as_ref().unwrap(),
            "Initial profile date differs from the fit"
        );
        let pointing = profile
            .dataset("azimuth_elevation_deg")?
            .read_raw::<f64>()?;
        ensure!(pointing.len() == 2, "Invalid seed pointing");
        let az_difference = (pointing[0] - azimuth + 180.).rem_euclid(360.) - 180.;
        if az_difference.abs() >= 0.1 || (pointing[1] - elevation).abs() >= 0.1 {
            continue;
        }
        let read = |name| profile.dataset(name)?.read_raw::<f64>();
        let heights = read("altitude_km")?;
        let ti = read("ion_temperature_k")?;
        let te = read("electron_temperature_k")?;
        let velocity = read("spectral_velocity_m_s")?;
        let power = read(if calibrated {
            "electron_density_m3"
        } else {
            "uncalibrated_amplitude"
        })?;
        let t = read("record_utc_seconds_of_day")?;
        let values = heights
            .into_iter()
            .enumerate()
            .filter_map(|(i, height)| {
                let value = [power[i], ti[i], te[i], velocity[i]];
                (value.iter().all(|x| x.is_finite()) && power[i] > 0. && ti[i] > 0. && te[i] > 0.)
                    .then_some(((4. * height).round() as i32, value))
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        let midpoint = (t
            .iter()
            .copied()
            .reduce(f64::min)
            .context("Empty seed time axis")?
            + t.iter().copied().reduce(f64::max).unwrap())
            * 0.5;
        initial.push((midpoint, values));
        if covariance_mode == "fit" {
            covariance_sources.push((midpoint, profile));
        }
    }
    let calibration_groups = block_groups
        .iter()
        .copied()
        .filter_map(|g| {
            let c = *cal.get(g)?;
            (c >= 0. && bac[c as usize] >= 0.).then_some(c as usize)
        })
        .collect::<std::collections::BTreeSet<_>>();
    let mut tsys = Vec::new();
    let calibration: Vec<_> = records
        .iter()
        .map(|(record, _, temperature, _)| {
            let mut factors = vec![f64::NAN; address.len()];
            let mut temperatures = Vec::new();
            for &c in &calibration_groups {
                let sky = group_mean(record, bac[c] as usize);
                let delta = group_mean(record, c) - sky;
                if delta > 0. && delta.is_finite() {
                    factors[c] = temperature / delta;
                    let system = sky * factors[c];
                    if system.is_finite() && system > 0. {
                        temperatures.push(system);
                    }
                }
            }
            if !temperatures.is_empty() {
                temperatures.sort_by(f64::total_cmp);
                tsys.push(temperatures[temperatures.len() / 2]);
            }
            factors
        })
        .collect();
    // Keep native range geometry separate from altitude.
    let mut rows = Vec::new();
    let mut diagnostics = Vec::new();
    let mut gates = Vec::new();
    if low_vhf {
        gates.extend([80., 100., 125.].map(|center| (center, None)));
    } else if low_beata {
        gates.extend([55., 65., 75.].map(|center| (center, Some((center - 5., center + 5.)))));
        gates.extend((0..47).map(|i| {
            let lo = 80. + 1.5 * f64::from(i);
            let hi = lo + 1.5;
            ((lo + hi) / 2., Some((lo, hi)))
        }));
        gates.push((156.5, Some((150.5, 162.5))));
    }
    gates.extend(
        ((if low_beata { 175 } else { 150 })..=if expected == 28946 { 750 } else { 600 })
            .step_by(25)
            .map(|center| (f64::from(center), None)),
    );
    let results = gates
        .into_par_iter()
        .map(|(center, native_bounds)| {
            let density_only = low_beata && center < 80.;
            let fit_width = |gate_width: f64| {
                // Resolve the narrow, collision-dominated 80 km line at any Doppler
                // shift admitted by the solver. Interpolate the measured complex
                // receiver response, then apply weights on the refined frequency grid.
                let mut frequency_nodes = Vec::new();
                for (i, pair) in frequency.windows(2).enumerate() {
                    let width = pair[1] - pair[0];
                    let splits =
                        if (center == 80. || density_only) && pair[0] < 3400. && pair[1] > -3400. {
                            (width / 7.5).ceil() as usize
                        } else {
                            1
                        };
                    for j in 0..splits {
                        let fraction = j as f64 / splits as f64;
                        frequency_nodes.push((i, fraction, pair[0] + width * fraction));
                    }
                }
                frequency_nodes.push((nf - 2, 1., frequency[nf - 1]));
                let fit_frequency: Vec<_> = frequency_nodes.iter().map(|node| node.2).collect();
                let mut products = Vec::new();
                let mut retained_records = Vec::new();
                let mut validation_records = Vec::new();
                let mut group_ids = Vec::new();
                let mut terms = Vec::new();
                let mut lags = Vec::new();
                let mut response_width: f64 = 0.;
                let mut ranges = Vec::new();
                let mut inlier_counts = Vec::new();
                let half_width = if expected == 28946 && center >= 450. {
                    gate_width * 0.5
                } else {
                    12.5
                };
                let inside = |r: f64, half: f64| {
                    if r <= 0. || (expected == 28946 && r > 1338.) {
                        return false;
                    }
                    let height = altitude(r);
                    if let Some((lo, hi)) = native_bounds {
                        return (lo..hi).contains(&height);
                    }
                    match center {
                        80. => (80. ..90.).contains(&height),
                        100. => (90. ..112.5).contains(&height),
                        750. if expected == 28946 => height >= 750. - half,
                        _ => (height - center).abs() < half,
                    }
                };
                for &g in &block_groups {
                    let samples: Vec<_> = (0..count[g] as usize)
                        .filter_map(|j| {
                            let r = (range[g] + j as f64 * step[g]) * unit_km;
                            inside(r, half_width)
                                .then_some((address[g] as usize + j * stride[g] as usize, r))
                        })
                        .collect();
                    if samples.is_empty() || accum[g] <= 0. {
                        continue;
                    }
                    let reference: Vec<_> = samples
                        .iter()
                        .copied()
                        .filter(|&(_, r)| inside(r, 12.5))
                        .collect();
                    let mut values: Vec<_> = records
                        .iter()
                        .enumerate()
                        .filter_map(|(i, (record, tx, _, _))| {
                            let samples = if held_out(i) { &reference } else { &samples };
                            if samples.is_empty() {
                                return None;
                            }
                            let factor = if calibrated {
                                if cal[g] < 0. || !inverse_ap[g].is_finite() || inverse_ap[g] <= 0.
                                {
                                    return None;
                                }
                                let ratio = calibration[i][cal[g] as usize];
                                if !ratio.is_finite() {
                                    return None;
                                }
                                let dt_s = unit_km * 2000. / 299792458.;
                                ratio * 1e6 / (radar_base * tx * dt_s * inverse_ap[g])
                            } else {
                                1.
                            };
                            Some((
                                i,
                                samples
                                    .iter()
                                    .map(|&(a, r)| record[a] * (factor * r * r / accum[g]))
                                    .sum::<C>()
                                    / samples.len() as f64,
                            ))
                        })
                        .collect();
                    // The VHF receiver's archived quadrature has the opposite sign.
                    // Apply the instrument convention before comparing to the response.
                    if expected == 28946 {
                        for (_, v) in &mut values {
                            *v = v.conj();
                        }
                    }
                    values.retain(|(_, v)| v.re.is_finite() && v.im.is_finite());
                    let mut validation = Vec::new();
                    if validate_holdout {
                        values.retain(|&(record, value)| {
                            if held_out(record) {
                                validation.push(value);
                                false
                            } else {
                                true
                            }
                        });
                    }
                    reject_transients(&mut values);
                    if values.len() < 4 {
                        continue;
                    }
                    let n = values.len() as f64;
                    let mean = values.iter().map(|(_, v)| v).sum::<C>() / n;
                    let se = |imag| {
                        (values
                            .iter()
                            .map(|(_, v)| {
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
                    // Zero lag is a real measurement. BELLA's narrow decoded
                    // group rejects the stationary noise term. The separate
                    // broad power profile has a background reference and a
                    // different range response, so it is not a narrow gate lag.
                    let sigma = [se(false), if lag[g] == 0. { 1e100 } else { se(true) }];
                    if !sigma.iter().all(|v| v.is_finite() && *v > 0.) {
                        continue;
                    }
                    let kernel: Vec<_> = frequency_nodes
                        .iter()
                        .enumerate()
                        .map(|(j, &(i, fraction, _))| {
                            let k = g * nf + i;
                            let df = (fit_frequency[(j + 1).min(fit_frequency.len() - 1)]
                                - fit_frequency[j.saturating_sub(1)])
                                / 2.;
                            let a = C::new(response_r[k], response_i[k]);
                            let b = C::new(response_r[k + 1], response_i[k + 1]);
                            (a + fraction * (b - a)) * (df / accum[g])
                        })
                        .collect();
                    terms.push(Term {
                        measurement: products.len(),
                        reuse: None,
                        kernel: kernel.into(),
                    });
                    products.push(Product {
                        value: [mean.re, if lag[g] == 0. { 0. } else { mean.im }],
                        sigma,
                    });
                    lags.push(lag[g]);
                    inlier_counts.push(values.len() as u64);
                    retained_records.push(values);
                    validation_records.push(validation);
                    group_ids.push(g as u64);
                    ranges.extend(samples.iter().map(|&(_, r)| r));
                    response_width = response_width.max(width[g] * unit_km);
                }
                if products.len() < 8 {
                    return Ok(None);
                }
                let scale = products
                    .iter()
                    .map(|p| p.value[0].hypot(p.value[1]))
                    .fold(0., f64::max);
                if !scale.is_finite() || scale <= 0. {
                    return Ok(None);
                }
                for p in &mut products {
                    for c in 0..2 {
                        p.value[c] /= scale;
                        p.sigma[c] /= scale;
                    }
                }
                let slant = ranges.iter().sum::<f64>() / ranges.len() as f64;
                let field = tromso_field(slant, azimuth, elevation)?;
                let k = 4. * std::f64::consts::PI * radar / 299792458.;
                let mut theory = if std::env::var_os("EISCAT_EAGER_ELECTRON_CACHE").is_some() {
                    Theory::with_model(field.0, field.1, k, 500., None)?
                } else {
                    Theory::with_lazy_maxwellian(field.0, field.1, k, 500.)?
                };
                theory.f = fit_frequency.clone();
                let mut neutral_temperature = 1000.;
                let mut collision_rate = 0.;
                if let (Some(a), Some(model)) = (&drivers, &msis) {
                    let input = rmsis::Input::consistent(
                        doy as i32,
                        mid_utc,
                        center,
                        69.586,
                        19.227,
                        a[0],
                        a[1],
                        rmsis::MagneticActivity::Daily { ap: a[2] },
                    );
                    let neutral = model.gtd7::<f64>(&input);
                    neutral_temperature = neutral.temperature;
                    collision_rate = 1.63e-16 * neutral.atomic_oxygen
                        + 2.99e-16 * neutral.molecular_nitrogen
                        + 4.28e-16 * neutral.molecular_oxygen;
                    theory.set_ion_neutral_collision_rate(collision_rate)?;
                }
                let fractions = if density_only {
                    [0., 1., 0., 0., 0., 0.]
                } else {
                    match &iri {
                        Some(profile) => {
                            let (&lo, a) = profile
                                .range(..=center.floor() as i32)
                                .next_back()
                                .context("IRI lower altitude missing")?;
                            let (&hi, b) = profile
                                .range(center.ceil() as i32..)
                                .next()
                                .context("IRI upper altitude missing")?;
                            let w = if lo == hi {
                                0.
                            } else {
                                (center - f64::from(lo)) / f64::from(hi - lo)
                            };
                            std::array::from_fn(|i| a[i] + w * (b[i] - a[i]))
                        }
                        None => [1., 0., 0., 0., 0., 0.],
                    }
                };
                let heavy = fractions[..4].iter().sum::<f64>();
                if heavy > 0. {
                    theory.heavy_ion_fractions = std::array::from_fn(|i| fractions[i] / heavy);
                }
                let problem = Problem {
                    coordinate_priors: vec![],
                    frequency_hz: fit_frequency,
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
                let mut candidates = initial.iter().filter_map(|(t, gates)| {
                    gates.get(&((4. * center).round() as i32)).map(|v| (*t, *v))
                });
                let [power, ti_k, te_k, velocity_m_s] = if let Some((left, a)) = candidates.next() {
                    if let Some((right, b)) = candidates.next().filter(|(right, _)| *right > left) {
                        let w = ((mid_utc - left) / (right - left)).clamp(0., 1.);
                        std::array::from_fn(|i| a[i] + w * (b[i] - a[i]))
                    } else {
                        a
                    }
                } else if center < 150. {
                    [f64::NAN, neutral_temperature, neutral_temperature, 0.]
                } else {
                    [f64::NAN, 1000., 1500., 0.]
                };
                let equal_temperatures = !density_only && (center) < equal_below;
                let seed = Node {
                    power_adu2: if power.is_finite() {
                        (power / if calibrated { 1e11 } else { scale })
                            .clamp((-24_f64).exp(), 24_f64.exp())
                    } else {
                        1.
                    },
                    ti_k,
                    te_k,
                    velocity_m_s,
                    h_fraction: fractions[4],
                    he_fraction: fractions[5],
                    o_fraction: heavy,
                };
                let correlation = if covariance_mode == "estimate" {
                    let mut samples = DMatrix::zeros(records.len(), 2 * group_ids.len());
                    for (lag, values) in retained_records.iter().enumerate() {
                        let observed = &problem.products[lag];
                        let n = ((values.len() - 1) as f64 * values.len() as f64).sqrt();
                        for &(record, value) in values {
                            samples[(record, 2 * lag)] =
                                (value.re / scale - observed.value[0]) / (n * observed.sigma[0]);
                            if lags[lag] != 0. {
                                samples[(record, 2 * lag + 1)] = (value.im / scale
                                    - observed.value[1])
                                    / (n * observed.sigma[1]);
                            }
                        }
                    }
                    Some(samples.transpose() * samples)
                } else {
                    None
                };
                let mut used_covariance = false;
                let whitening = if let Some((_, source)) = covariance_sources
                    .iter()
                    .filter(|(_, f)| f.link_exists(&format!("gates/{center}/lag_correlation")))
                    .min_by(|(a, _), (b, _)| (a - mid_utc).abs().total_cmp(&(b - mid_utc).abs()))
                {
                    let group = source.group(&format!("gates/{center}"))?;
                    let ids = group.dataset("lag_group_id")?.read_raw::<u64>()?;
                    let cols = group.dataset("lag_correlation")?.read_raw::<f64>()?;
                    let n = 2 * ids.len();
                    ensure!(cols.len() == n * n, "Invalid seed lag correlation");
                    let source = DMatrix::from_column_slice(n, n, &cols);
                    let indices: Vec<_> = group_ids
                        .iter()
                        .flat_map(|g| {
                            let i = ids.iter().position(|candidate| candidate == g);
                            [i.map(|i| 2 * i), i.map(|i| 2 * i + 1)]
                        })
                        .collect();
                    let m = indices.len();
                    // Shrink toward independent components before inversion.
                    // Missing groups retain their target-window diagonal weights.
                    let corr = DMatrix::from_fn(m, m, |i, j| {
                        if i == j {
                            1.
                        } else {
                            indices[i]
                                .zip(indices[j])
                                .map_or(0., |(a, b)| 0.7 * source[(a, b)])
                        }
                    });
                    let lower = corr
                        .cholesky()
                        .context("Lag correlation is not positive definite")?
                        .l();
                    let mut factor = lower
                        .try_inverse()
                        .context("Cannot whiten lag correlation")?;
                    // The last residual is the independent fitted-background regularizer.
                    factor = factor.insert_row(m, 0.).insert_column(m, 0.);
                    factor[(m, m)] = 1.;
                    used_covariance = true;
                    Some(factor)
                } else {
                    None
                };
                let mut fixed = [
                    (4, fractions[4]),
                    (5, fractions[5] / (1. - fractions[4]).max(1e-12)),
                ]
                .to_vec();
                if density_only {
                    let log_neutral_temperature = (neutral_temperature.max(150.) / 1000.).ln();
                    fixed.extend([
                        (1, log_neutral_temperature),
                        (2, log_neutral_temperature),
                        (3, 0.),
                    ]);
                }
                let fit = problem.solve_whitened(
                    &[seed],
                    100,
                    &fixed,
                    0.005,
                    equal_temperatures,
                    whitening.as_ref(),
                )?;
                let mut holdout_score = [0.; 3];
                if validate_holdout {
                    for (lag, values) in validation_records.iter().enumerate() {
                        for v in values {
                            for (component, value) in [v.re, v.im].into_iter().enumerate() {
                                if lags[lag] == 0. && component == 1 {
                                    continue;
                                }
                                let sigma = problem.products[lag].sigma[component]
                                    * (retained_records[lag].len() as f64).sqrt();
                                holdout_score[0] +=
                                    ((value / scale - fit.predicted[lag][component]) / sigma)
                                        .powi(2);
                                holdout_score[1] += 1.;
                                holdout_score[2] +=
                                    (value - scale * fit.predicted[lag][component]).powi(2);
                            }
                        }
                    }
                }
                let p = &fit.nodes[0];
                let mut covariance = [[f64::NAN; 4]; 4];
                if let Some(influence) =
                    problem.single_gate_influence(&fit, equal_temperatures, whitening.as_ref())?
                {
                    let mut scores = vec![[0.; 4]; records.len()];
                    for (lag, values) in retained_records.iter().enumerate() {
                        let product = &problem.products[lag];
                        let correction = (values.len() as f64 * (values.len() - 1) as f64).sqrt();
                        for &(record, value) in values {
                            let re = (value.re / scale - product.value[0])
                                / (product.sigma[0] * correction);
                            let im = (value.im / scale - product.value[1])
                                / (product.sigma[1] * correction);
                            for k in 0..4 {
                                scores[record][k] +=
                                    re * influence[2 * lag][k] + im * influence[2 * lag + 1][k];
                            }
                        }
                    }
                    let units = [if calibrated { 1e11 } else { scale }, 1., 1., 1.];
                    covariance = std::array::from_fn(|i| {
                        std::array::from_fn(|j| {
                            if fit.conditional_standard_error[i].is_none()
                                || fit.conditional_standard_error[j].is_none()
                            {
                                return f64::NAN;
                            }
                            let diagonal = scores.iter().map(|u| u[i] * u[j]).sum::<f64>();
                            // Bartlett lag-one correction. Do not couple records across gaps.
                            let adjacent = scores
                                .windows(2)
                                .zip(records.windows(2))
                                .filter(|(_, t)| (0. ..8.).contains(&(t[1].3 - t[0].3)))
                                .map(|(u, _)| 0.5 * (u[0][i] * u[1][j] + u[1][i] * u[0][j]))
                                .sum::<f64>();
                            (diagonal + adjacent) * units[i] * units[j]
                        })
                    });
                }
                println!(
                    "{center} km: Ti {:.0}, Te {:.0}, v {:.1}, {}",
                    p.ti_k, p.te_k, p.velocity_m_s, fit.status
                );
                let row = [
                    center,
                    ranges.iter().sum::<f64>() / ranges.len() as f64,
                    response_width,
                    if calibrated {
                        p.power_adu2 * 1e11
                    } else {
                        p.power_adu2 * scale
                    },
                    if density_only { f64::NAN } else { p.ti_k },
                    if density_only { f64::NAN } else { p.te_k },
                    if density_only {
                        f64::NAN
                    } else {
                        p.velocity_m_s
                    },
                    fit.reduced_chi_square,
                    fit.active_bounds.iter().filter(|&&i| i < 4).count() as f64,
                ];
                let diagnostic = (
                    center,
                    fit,
                    problem.products,
                    lags,
                    inlier_counts,
                    fractions,
                    collision_rate,
                    equal_temperatures,
                    covariance,
                    group_ids,
                    correlation,
                    used_covariance,
                    holdout_score,
                    gate_width,
                    [
                        ranges.iter().copied().fold(f64::INFINITY, f64::min),
                        ranges.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    ],
                    None,
                );
                Ok(Some((row, diagnostic)))
            };
            if !adaptive_topside || expected != 28946 || center < 450. {
                return fit_width(topside_width);
            }
            let mut last_fit = None;
            for width in [25., 50., 75., 100., 125., 150.] {
                let Some((mut row, mut diagnostic)) = fit_width(width)? else {
                    continue;
                };
                let covariance = &diagnostic.8;
                let accepted = diagnostic.1.status == "converged"
                    && row[3] > 0.
                    && covariance[0][0].sqrt() <= 0.25 * row[3]
                    && covariance[3][3].sqrt() <= 100.;
                diagnostic.15 = Some(accepted);
                if accepted {
                    return Ok(Some((row, diagnostic)));
                }
                row[3..7].fill(f64::NAN);
                last_fit = Some((row, diagnostic));
            }
            Ok(last_fit)
        })
        .collect::<Result<Vec<_>>>()?;
    for (row, diagnostic) in results.into_iter().flatten() {
        rows.extend(row);
        diagnostics.push(diagnostic);
    }
    ensure!(!diagnostics.is_empty(), "No fit gates");
    let out = File::create_excl(&args[1])?;
    let mut tx_power: Vec<_> = records
        .iter()
        .map(|record| record.1)
        .filter(|power| power.is_finite() && *power > 0.)
        .collect();
    if !tx_power.is_empty() {
        tx_power.sort_by(f64::total_cmp);
        let median = 0.5 * (tx_power[(tx_power.len() - 1) / 2] + tx_power[tx_power.len() / 2]);
        out.new_attr::<f64>()
            .create("median_transmit_power_w")?
            .write_scalar(&median)?;
    }

    out.new_attr::<f64>()
        .create("topside_altitude_gate_width_km")?
        .write_scalar(&topside_width)?;
    out.new_attr::<u8>()
        .create("adaptive_topside_altitude_gates")?
        .write_scalar(&u8::from(adaptive_topside))?;
    out.new_attr::<u8>()
        .create("includes_bella_decoded_zero_lag")?
        .write_scalar(&u8::from(include_decoded_zero))?;
    if beata {
        out.new_attr::<u8>()
            .create("includes_beata_short_lags")?
            .write_scalar(&u8::from(include_short_lags))?;
    }
    if include_decoded_zero || beata {
        for g in (0..address.len()).filter(|&g| {
            blocks[g] == block as f64
                && kind[g] == 115.
                && code[g] == 1.
                && lag[g] == 0.
                && bac[g] >= 0.
                && cal[g] >= 0.
        }) {
            let bg = bac[g] as usize;
            let cg = cal[g] as usize;
            let noise: Vec<_> = records
                .iter()
                .zip(&calibration)
                .enumerate()
                .filter_map(|(i, ((data, _, _, _), factors))| {
                    let kelvin = group_mean(data, bg) * factors[cg];
                    kelvin.is_finite().then_some((i, kelvin))
                })
                .collect();
            if noise.len() < 4 {
                continue;
            }
            let n = noise.len() as f64;
            let reference = noise.iter().map(|&(_, t)| t).sum::<f64>() / n;
            let reference_var = noise
                .iter()
                .map(|&(_, t)| (t - reference).powi(2))
                .sum::<f64>()
                / (n * (n - 1.));
            let mut range_km = Vec::new();
            let mut corrected = Vec::new();
            let mut corrected_se = Vec::new();
            let mut shared_cov = Vec::new();
            for j in 0..count[g] as usize {
                let addr = address[g] as usize + j * stride[g] as usize;
                let signal: Vec<_> = noise
                    .iter()
                    .map(|&(i, _)| records[i].0[addr].re * calibration[i][cg] / accum[g])
                    .collect();
                let mean = signal.iter().sum::<f64>() / n;
                let variance = signal
                    .iter()
                    .zip(&noise)
                    .map(|(&s, &(_, b))| ((s - mean) - (b - reference)).powi(2))
                    .sum::<f64>()
                    / (n * (n - 1.));
                let covariance = signal
                    .iter()
                    .zip(&noise)
                    .map(|(&s, &(_, b))| (s - mean) * (b - reference))
                    .sum::<f64>()
                    / (n * (n - 1.));
                range_km.push((range[g] + j as f64 * step[g]) * unit_km);
                corrected.push(mean - reference);
                corrected_se.push(variance.sqrt());
                shared_cov.push(covariance);
            }
            let diagnostic = out.create_group(&format!("broad_zero_lag_{g}"))?;
            diagnostic
                .new_attr::<f64>()
                .create("background_kelvin")?
                .write_scalar(&reference)?;
            diagnostic
                .new_attr::<f64>()
                .create("background_mean_variance_kelvin2")?
                .write_scalar(&reference_var)?;
            diagnostic
                .new_attr::<f64>()
                .create("response_width_km")?
                .write_scalar(&(width[g] * unit_km))?;
            diagnostic
                .new_dataset_builder()
                .with_data(&range_km)
                .create("slant_range_km")?;
            diagnostic
                .new_dataset_builder()
                .with_data(&corrected)
                .create("background_subtracted_kelvin")?;
            diagnostic
                .new_dataset_builder()
                .with_data(&corrected_se)
                .create("standard_error_kelvin")?;
            diagnostic
                .new_dataset_builder()
                .with_data(&shared_cov)
                .create("signal_background_mean_covariance_kelvin2")?;
        }
    }
    if !tsys.is_empty() {
        tsys.sort_by(f64::total_cmp);
        out.new_attr::<f64>()
            .create("system_temperature_k")?
            .write_scalar(&tsys[tsys.len() / 2])?;
    }
    if let Some(a) = &drivers {
        out.new_dataset_builder()
            .with_data(a)
            .create("msis_observed_f107_81day_previous_day_and_daily_ap")?;
    }
    if calibrated {
        out.new_attr::<f64>()
            .create("magic_constant")?
            .write_scalar(&magic)?;
        out.new_attr::<f64>()
            .create("antenna_efficiency")?
            .write_scalar(&efficiency)?;
    }
    if low_beata {
        out.new_attr::<u8>()
            .create("beata_native_e_region_150km")?
            .write_scalar(&1)?;
        out.new_attr::<u8>()
            .create("beata_density_only_below_80_km")?
            .write_scalar(&1)?;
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
    for (
        center,
        fit,
        observed,
        lags,
        count,
        fractions,
        collision_rate,
        equal_temperatures,
        covariance,
        group_ids,
        correlation,
        used_covariance,
        holdout_score,
        gate_width,
        range_bounds,
        adaptive_accepted,
    ) in diagnostics
    {
        let g = gates.create_group(&center.to_string())?;
        g.new_attr::<f64>()
            .create("requested_altitude_gate_width_km")?
            .write_scalar(&gate_width)?;
        g.new_dataset_builder()
            .with_data(&range_bounds)
            .create("sampled_slant_range_bounds_km")?;
        if let Some(accepted) = adaptive_accepted {
            g.new_attr::<u8>()
                .create("adaptive_gate_accepted")?
                .write_scalar(&u8::from(accepted))?;
        }
        g.new_dataset_builder()
            .with_data(&group_ids)
            .create("lag_group_id")?;
        g.new_dataset_builder()
            .with_data(
                &group_ids
                    .iter()
                    .map(|&id| code[id as usize] as u16)
                    .collect::<Vec<_>>(),
            )
            .create("lag_code")?;
        if let Some(correlation) = correlation {
            g.new_dataset_builder()
                .with_data(correlation.as_slice())
                .create("lag_correlation")?;
        }
        if covariance_mode == "fit" {
            g.new_attr::<u8>()
                .create("used_lag_covariance")?
                .write_scalar(&u8::from(used_covariance))?;
        }
        if validate_holdout {
            g.new_dataset_builder()
                .with_data(&holdout_score)
                .create("holdout_standardized_sse_count_and_native_sse")?;
        }
        g.new_dataset_builder()
            .with_data::<_, f64, _>(&covariance)
            .create("record_hac_covariance_power_or_ne_ti_te_v")?;
        g.new_dataset_builder()
            .with_data(&(0..4).map(|i| covariance[i][i].sqrt()).collect::<Vec<_>>())
            .create("record_hac_standard_error_power_or_ne_ti_te_v")?;
        g.new_attr::<f64>()
            .create("ion_neutral_bgk_rate_s")?
            .write_scalar(&collision_rate)?;
        g.new_attr::<u8>()
            .create("shared_electron_ion_temperature")?
            .write_scalar(&u8::from(equal_temperatures))?;
        g.new_dataset_builder()
            .with_data(&fractions)
            .create("prescribed_O_NO_O2_N_H_He_fractions")?;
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
fn reject_transients(values: &mut Vec<(usize, C)>) {
    if values.len() < 12 {
        return;
    }
    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        (v[(v.len() - 1) / 2] + v[v.len() / 2]) * 0.5
    }
    let re = median(values.iter().map(|(_, v)| v.re).collect());
    let im = median(values.iter().map(|(_, v)| v.im).collect());
    let sr = median(values.iter().map(|(_, v)| (v.re - re).abs()).collect()) * 1.4826;
    let si = median(values.iter().map(|(_, v)| (v.im - im).abs()).collect()) * 1.4826;
    values.retain(|(_, v)| {
        (sr == 0. || (v.re - re).abs() <= 6. * sr) && (si == 0. || (v.im - im).abs() <= 6. * si)
    });
}

fn iri_profile(
    driver: std::ffi::OsString,
    day: &[f64],
    times: &[f64],
    low_vhf: bool,
) -> Result<std::collections::BTreeMap<i32, [f64; 6]>> {
    let directory = std::env::var("EISCAT_IRI_DATA").context("Set EISCAT_IRI_DATA")?;
    let middle = ((times.iter().copied().fold(f64::INFINITY, f64::min)
        + times.iter().copied().fold(f64::NEG_INFINITY, f64::max))
        / 2.) as u32;
    let mut args: Vec<_> = day.iter().map(|x| format!("{x:.0}")).collect();
    args.extend([middle / 3600, middle / 60 % 60, middle % 60].map(|v| v.to_string()));
    let (lower, step, expected_rows) = if low_vhf { (80, 5, 135) } else { (150, 25, 25) };
    args.extend([
        "69.583".to_owned(),
        "19.21".to_owned(),
        lower.to_string(),
        "750".to_owned(),
        step.to_string(),
    ]);
    args.push(directory);
    let output = std::process::Command::new(driver).args(args).output()?;
    ensure!(
        output.status.success(),
        "IRI failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut profile = std::collections::BTreeMap::new();
    for line in String::from_utf8(output.stdout)?.lines() {
        let Ok(row) = line
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<std::result::Result<Vec<_>, _>>()
        else {
            continue;
        };
        if row.len() != 12 || !(lower as f64..=750.).contains(&row[0]) {
            continue;
        }
        let mut fractions = [5, 9, 8, 11, 6, 7].map(|i| row[i].max(0.));
        let total = fractions.iter().sum::<f64>();
        ensure!(
            total.is_finite() && total > 0.,
            "IRI returned invalid ion fractions"
        );
        fractions.iter_mut().for_each(|f| *f /= total);
        profile.insert(row[0] as i32, fractions);
    }
    ensure!(
        profile.len() == expected_rows,
        "Expected {expected_rows} IRI altitude rows, got {}",
        profile.len()
    );
    Ok(profile)
}
