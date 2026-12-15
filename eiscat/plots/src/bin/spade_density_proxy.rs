//! Compare fitted and coherent proxy density on the fit's calibrated scale.
use anyhow::{ensure, Result};
use hdf5::File;
use rustplotlib::*;

fn median(values: &mut Vec<f64>) -> f64 {
    values.retain(|v| v.is_finite());
    let middle = values.len() / 2;
    if values.is_empty() {
        f64::NAN
    } else {
        *values.select_nth_unstable_by(middle, f64::total_cmp).1
    }
}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        a.len() == 4,
        "spade_density_proxy COHERENT.h5 FIT.h5 OUTPUT.h5 OUTPUT.png"
    );
    let trial = File::open(&a[0])?;
    let fit = File::open(&a[1])?;
    let range = trial.dataset("slant_range_km")?.read_raw::<f64>()?;
    let width = trial.dataset("gate_width_km")?.read_raw::<f64>()?;
    ensure!(range == fit.dataset("slant_range_km")?.read_raw::<f64>()?);
    let bounds = fit.dataset("utc_unix_bounds")?.read_raw::<[f64; 2]>()?;
    let start = bounds[0][0];
    let step = bounds[0][1] - start;
    let nt = bounds.len();
    let nr = range.len();
    ensure!(bounds
        .iter()
        .enumerate()
        .all(|(i, b)| (b[0] - (start + i as f64 * step)).abs() < 1e-3));
    let fit_ne = fit.dataset("ne_m3")?.read_raw::<f64>()?;
    ensure!(fit_ne.len() == nt * nr);
    let mut cells = vec![Vec::<[f64; 2]>::new(); nt * nr];
    for name in trial
        .member_names()?
        .into_iter()
        .filter(|n| n.starts_with("batch_"))
    {
        let g = trial.group(&name)?;
        let t = g.dataset("end_unix_s")?.read_raw::<f64>()?;
        let power = g.dataset("tx_power_w")?.read_raw::<f64>()?;
        let noise = g.dataset("receiver_power")?.read_raw::<f64>()?;
        let lag30 = g.dataset("hybrid_30us_lag_real")?.read_raw::<f32>()?;
        let lag60 = g.dataset("hybrid_60us_lag_real")?.read_raw::<f32>()?;
        for (i, time) in t.into_iter().enumerate() {
            if time < start || time >= bounds[nt - 1][1] || power[i] <= 0. || noise[i] <= 0. {
                continue;
            }
            let ti = ((time - start) / step) as usize;
            for (ri, &r) in range.iter().enumerate() {
                let k = i * nr + ri;
                let scale = r.powi(2) / (power[i] * noise[i]);
                let values = [lag30[k] as f64 * scale, lag60[k] as f64 * scale];
                if values.iter().all(|v| v.is_finite()) {
                    cells[ti * nr + ri].push(values);
                }
            }
        }
    }
    let out = File::create_excl(&a[2])?;
    out.new_dataset_builder()
        .with_data(&bounds)
        .create("utc_unix_bounds")?;
    out.new_dataset_builder()
        .with_data(&range)
        .create("slant_range_km")?;
    out.new_dataset::<f64>()
        .shape((nt, nr))
        .create("gated_fit_ne_m3")?
        .write_raw(&fit_ne)?;
    let mut fields = vec![fit_ne];
    for (j, window) in [30, 60].into_iter().enumerate() {
        let mut proxy: Vec<f64> = cells
            .iter()
            .map(|cell| {
                if cell.len() >= 6 {
                    median(&mut cell.iter().map(|v| v[j]).collect())
                } else {
                    f64::NAN
                }
            })
            .collect();
        let mut ratios: Vec<_> = proxy
            .iter()
            .zip(&fields[0])
            .enumerate()
            .filter_map(|(k, (&p, &n))| {
                ((250. ..450.).contains(&range[k % nr]) && p > 0. && n > 0.).then(|| (n / p).ln())
            })
            .collect();
        let count = ratios.len();
        let scale = median(&mut ratios).exp();
        ensure!(scale.is_finite() && scale > 0.);
        for v in &mut proxy {
            *v *= scale;
        }
        let dataset = out
            .new_dataset::<f64>()
            .shape((nt, nr))
            .create(format!("coherent_{window}us_ne_proxy_m3").as_str())?;
        dataset.write_raw(&proxy)?;
        dataset
            .new_attr::<f64>()
            .create("scale_from_gated_fit")?
            .write_scalar(&scale)?;
        dataset
            .new_attr::<f64>()
            .shape(2)
            .create("scale_reference_slant_range_km")?
            .write(&[250., 450.])?;
        println!("{window} µs calibration: {count} cells, coefficient {scale:.6e}");
        fields.push(proxy);
    }
    let hour = start.rem_euclid(86400.) / 3600.;
    let x: Vec<_> = (0..=nt).map(|i| hour + i as f64 * step / 3600.).collect();
    let mut y: Vec<_> = range.iter().zip(&width).map(|(r, w)| r - w / 2.).collect();
    y.push(range[nr - 1] + width[nr - 1] / 2.);
    let mut fig = Figure::new(IntendedUse::Custom {
        width_mm: 302.,
        font_pt: 10.,
    });
    fig.height_mm = 104.;
    fig.labels
        .push(Label::new("EISCAT UHF · 17–18 September 2023", 151., 7.));
    let scale = fig.scale(Scale::new(
        [9., 12.],
        Normalization::Linear,
        ColorMap::storm(),
    )?);
    for (k, title) in ["Gated fit", "30 µs coherent proxy", "60 µs coherent proxy"]
        .into_iter()
        .enumerate()
    {
        let left = 19. + k as f64 * 88.;
        fig.labels.push(Label::new(title, left + 40., 16.));
        let mut axes = Axes::new(
            [x[0], x[nt]],
            [200., 2000.],
            "Time (UTC)",
            if k == 0 { "Slant range (km)" } else { "" },
        );
        axes.yticks = if k == 0 {
            vec![200., 500., 1000., 1500., 2000.]
        } else {
            vec![]
        };
        axes.xticks = (0..=48)
            .step_by(6)
            .map(f64::from)
            .filter(|t| *t >= x[0] && *t <= x[nt])
            .collect();
        axes.xticklabels = Some(
            axes.xticks
                .iter()
                .map(|t| format!("{:02}:00", *t as usize % 24))
                .collect(),
        );
        let mut panel = Panel::new(Rect::new(left, 20., 80., 68.), axes);
        let field = &fields[k];
        let values = (0..nr)
            .flat_map(|r| (0..nt).map(move |t| field[t * nr + r].log10()))
            .collect();
        panel.pcolormesh(x.clone(), y.clone(), values, scale)?;
        fig.panels.push(panel);
    }
    fig.colorbars.push(Colorbar::new(
        Rect::new(279., 20., 3., 68.),
        scale,
        r"$\log_{10} N_e$ (m$^{-3}$)",
        vec![9., 10., 11., 12.],
    ));
    fig.save(&a[3])?;
    Ok(())
}
