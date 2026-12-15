//! Calibrate SPADE density using time-matched Tromsø ionosonde F2 peaks.
use anyhow::{ensure, Result};
use chrono::DateTime;
use hdf5::File;
use std::{collections::BTreeMap, fs};
const MIN_CONFIDENCE: u16 = 60;

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let n = values.len();
    (values[(n - 1) / 2] + values[n / 2]) / 2.
}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        a.len() == 3,
        "spade_ionosonde_calibrate WINDOW_DIR GIRO_TEXT OUTPUT.h5"
    );
    let mut paths: Vec<_> = fs::read_dir(&a[0])?
        .filter_map(Result::ok)
        .map(|p| p.path())
        .filter(|p| p.extension().is_some_and(|x| x == "h5"))
        .collect();
    paths.sort();
    ensure!(!paths.is_empty());
    let ranges = File::open(&paths[0])?
        .dataset("slant_range_km")?
        .read_raw::<f64>()?;
    let flagged: Vec<bool> = ranges
        .iter()
        .map(|r| {
            (815. ..842.).contains(r) || (930. ..992.).contains(r) || (1470. ..1625.).contains(r)
        })
        .collect();
    let mut peak = vec![];
    let mut density = vec![];
    let mut errors = vec![];
    let mut times = vec![];
    for path in paths {
        let f = File::open(path)?;
        let t = f.attr("utc_start_unix_s")?.read_scalar::<f64>()?;
        let end = f.attr("utc_end_unix_s")?.read_scalar::<f64>()?;
        let v = f.dataset("relative_density")?.read_raw::<f64>()?;
        let se = f.dataset("relative_density_se")?.read_raw::<f64>()?;
        let dt = f.dataset("fit_integration_s")?.read_raw::<f64>()?;
        let strongest = (0..ranges.len())
            .filter(|&i| {
                (210. ..520.).contains(&ranges[i]) && dt[i] == 300. && v[i].is_finite() && v[i] > 0.
            })
            .max_by(|&i, &j| v[i].total_cmp(&v[j]));
        peak.push(strongest.map(|i| {
            let r = ranges[i];
            let earth = 6371_f64;
            let height = (earth * earth + r * r + 2. * earth * r * 74.99_f64.to_radians().sin())
                .sqrt()
                - earth;
            (v[i], height)
        }));
        times.push([t, end]);
        density.extend(
            v.into_iter()
                .zip(&flagged)
                .map(|(v, &mask)| if mask { f64::NAN } else { v }),
        );
        errors.extend(
            se.into_iter()
                .zip(&flagged)
                .map(|(v, &mask)| if mask { f64::NAN } else { v }),
        );
    }
    let mut matches = Vec::new();
    let mut ratios: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut found = 0;
    for line in fs::read_to_string(&a[1])?.lines() {
        let p: Vec<_> = line.split_whitespace().collect();
        if p.len() < 5 {
            continue;
        }
        let (Ok(time), Ok(cs), Ok(fo), Ok(hm)) = (
            DateTime::parse_from_rfc3339(p[0]),
            p[1].parse::<u16>(),
            p[2].parse::<f64>(),
            p[4].parse::<f64>(),
        ) else {
            continue;
        };
        let t = time.timestamp_millis() as f64 / 1000.;
        if t < times[0][0] || t >= times.last().unwrap()[1] || !fo.is_finite() || fo <= 0. {
            continue;
        }
        found += 1;
        let bin = times.partition_point(|e| e[1] <= t);
        let Some((value, h)) = peak[bin].filter(|_| times[bin][0] <= t) else {
            continue;
        };
        if cs < MIN_CONFIDENCE || !hm.is_finite() || (hm - h).abs() > 90. {
            continue;
        }
        let nm = (fo * 1e6 / 8.978662).powi(2);
        let ratio = nm / value;
        matches.extend([t, f64::from(cs), fo, hm, value, h, nm, ratio]);
        ratios.entry(bin).or_default().push(ratio);
    }
    let mut per_bin: Vec<_> = ratios.values_mut().map(|r| median(r)).collect();
    ensure!(
        per_bin.len() >= 10,
        "Too few independent matched radar windows"
    );
    let factor = median(&mut per_bin);
    let interval = [per_bin[per_bin.len() / 4], per_bin[3 * per_bin.len() / 4]];
    let out = File::create_excl(&a[2])?;
    out.new_attr::<f64>()
        .create("density_scale_m3")?
        .write_scalar(&factor)?;
    out.new_dataset_builder()
        .with_data(&interval)
        .create("window_scale_interquartile_m3")?;
    out.new_dataset_builder()
        .with_data(&times)
        .create("utc_unix_bounds")?;
    out.new_dataset_builder()
        .with_data(&ranges)
        .create("slant_range_km")?;
    out.new_dataset_builder()
        .with_data(&flagged.iter().map(|&x| u8::from(x)).collect::<Vec<_>>())
        .create("stationary_artifact_excluded")?;
    for (name, data) in [("ne_m3", density), ("ne_fit_se_m3", errors)] {
        out.new_dataset::<f64>()
            .shape((times.len(), ranges.len()))
            .create(name)?
            .write_raw(&data.into_iter().map(|x| x * factor).collect::<Vec<_>>())?;
    }
    out.new_dataset::<f64>()
        .shape((matches.len() / 8, 8))
        .create("matched_sounding_time_cs_fof2_hmf2_radar_relative_peak_radar_height_nmf2_scale")?
        .write_raw(&matches)?;
    println!(
        "{found} positive in-run foF2 soundings, {} accepted matches in {} windows",
        matches.len() / 8,
        per_bin.len()
    );
    println!(
        "density scale {factor:.5e}, window IQR {:.5e}–{:.5e}",
        interval[0], interval[1]
    );
    Ok(())
}
