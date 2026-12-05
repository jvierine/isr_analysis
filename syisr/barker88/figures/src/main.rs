//! Standalone scientific QA figures. Source provenance stays in code/HDF5 only.
use anyhow::Result;
use rustplotlib::*;
use std::path::Path;
mod storm;
fn read(h: &hdf5::File, k: &str) -> Result<Vec<f64>> {
    Ok(h.dataset(k)?.read_raw::<f64>()?)
}
fn edges(v: &[f64]) -> Vec<f64> {
    let d = v[1] - v[0];
    (0..=v.len())
        .map(|i| v[0] - d / 2. + i as f64 * d)
        .collect()
}
fn figure(out: &Path, height: f64) -> Figure {
    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.width_mm = 195.;
    f.height_mm = height;
    f.font_pt = 11.;
    f.latex.font_pt = 11.;
    f.raster_dpi = 500.;
    f.latex.cache = out.join("latex-cache");
    f
}
fn save(f: &Figure, out: &Path, name: &str) -> Result<()> {
    f.save(out.join(format!("{name}.pdf")))?;
    f.save(out.join(format!("{name}.png")))?;
    Ok(())
}
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    let root = Path::new(&a[1]);
    let out = Path::new(&a[2]);
    std::fs::create_dir_all(out)?;
    let h = hdf5::File::open(root.join("qa.h5"))?;
    let t = read(&h, "time_unix_UTC_s")?;
    let range = read(&h, "range_km")?;
    let sig = read(&h, "signed_signal")?;
    let snr = read(&h, "signed_snr")?;
    let lim = read(&h, "range_squared_power_db_limits")?;
    let day = (t[0] / 86400.).floor() * 86400.;
    let hours: Vec<_> = t.iter().map(|t| (t - day) / 3600.).collect();
    for (name, snr_view) in [("zenith_inverse_rti", false), ("zenith_inverse_snr", true)] {
        let mut f = figure(out, 118.);
        let limits = if snr_view {
            [-15., 15.]
        } else {
            [lim[0], lim[1]]
        };
        let scale = f.scale(Scale::new(
            limits,
            Normalization::Linear,
            storm::palette()?,
        )?);
        let lo=hours[0]-1./120.;let hi=hours[hours.len()-1]+1./120.;
        let date=a.get(3).map(|s|s.as_str()).unwrap_or("12 March 2023");
        let mut ax = Axes::new(
            [lo, hi],
            [100., 1100.],
            format!("UTC, {date} (Beijing = UTC + 8 h)"),
            "Slant range (km)",
        );
        let step=if hi-lo>3. {2.}else{1./12.};
        let mut x=(lo/step).ceil()*step;ax.xticks=vec![];
        while x<hi {ax.xticks.push(x);x+=step;}
        ax.xticklabels=Some(ax.xticks.iter().map(|x|{let m=(x*60.).round() as i32;format!("{:02}:{:02}",m/60,m%60)}).collect());
        ax.yticks = vec![200., 400., 600., 800., 1000.];
        let mut p = Panel::new(Rect::new(20., 7., 151., 91.), ax);
        let mut v = Vec::new();
        for (j, r) in range.iter().enumerate() {
            for i in 0..t.len() {
                let value = if snr_view {
                    snr[i * range.len() + j]
                } else {
                    sig[i * range.len() + j] * r * r
                };
                v.push(if !value.is_finite() {
                    f64::NAN
                } else if value > 0. {
                    10. * value.log10()
                } else {
                    limits[0]
                });
            }
        }
        p.pcolormesh(edges(&hours), edges(&range), v, scale)?;
        f.panels.push(p);
        f.colorbars.push(Colorbar::new(
            Rect::new(174., 7., 3., 91.),
            scale,
            if snr_view {
                "Signal / noise (dB)"
            } else {
                "Range-squared signal (dB, arbitrary)"
            },
            if snr_view {
                vec![-15., 0., 15.]
            } else {
                ((limits[0]/5.).ceil() as i32..=(limits[1]/5.).floor() as i32).map(|i|i as f64*5.).collect()
            },
        ));
        save(&f, out, name)?;
    }
    let check = hdf5::File::open(root.join("inverse_filter_validation.h5"))?;
    let x = read(&check, "ideal_range_offset_us")?;
    let inv = read(&check, "ideal_inverse_amplitude")?;
    let matched = read(&check, "ideal_matched_amplitude")?;
    let mut f = figure(out, 100.);
    let mut ax = Axes::new(
        [-65., 65.],
        [-140., 3.],
        "Range offset (km)",
        "Relative point-target power (dB)",
    );
    ax.xticks = vec![-60., -30., 0., 30., 60.];
    ax.yticks = vec![-120., -80., -40., 0.];
    let mut p = Panel::new(Rect::new(23., 7., 163., 72.), ax);
    for (_j, (label, y)) in [("Matched", &matched), ("Inverse", &inv)]
        .iter()
        .enumerate()
    {
        let points = x
            .iter()
            .zip(*y)
            .map(|(x, y)| [x * 0.149896229, (y * y).max(1e-16).log10() * 10.])
            .collect();
        p.plot(points, *label);
    }
    f.panels.push(p);
    save(&f, out, "ideal_decoder_response")?;
    let adc = read(&h, "adc_time_us")?;
    let weighted = read(&h, "spectrally_averaged_range_power_response")?;
    let widths = read(&h, "spectral_width_hz")?;
    let mut f = figure(out, 130.);
    for method in 0..2 {
        let mut ax = Axes::new(
            [-80., 80.],
            [-65., 3.],
            "Range offset (km)",
            if method == 0 {
                "Relative point-target power (dB)"
            } else {
                ""
            },
        );
        ax.xticks = vec![-60., 0., 60.];
        ax.yticks = vec![-60., -40., -20., 0.];
        let mut p = Panel::new(Rect::new(22. + method as f64 * 85., 42., 74., 72.), ax);
        let norm = weighted[method * adc.len()..(method + 1) * adc.len()]
            .iter()
            .copied()
            .fold(0., f64::max);
        for (k, sigma) in widths.iter().enumerate() {
            let values = &weighted[(k * 2 + method) * adc.len()..(k * 2 + method + 1) * adc.len()];
            let points = adc
                .iter()
                .zip(values)
                .map(|(t, v)| {
                    [
                        (t - 5000. - 131.) * 0.149896229,
                        (v / norm).max(1e-10).log10() * 10.,
                    ]
                })
                .collect();
            p.plot(points, format!("$\\sigma_f={:.1}$ kHz", sigma / 1000.));
        }
        p.legend.as_mut().unwrap().position = LegendPosition::OutsideAboveCenter;
        p.label_at(if method == 0 { "Inverse" } else { "Matched" }, [0., -61.])
            .background = Some("#ffffff".into());
        f.panels.push(p);
    }
    save(&f, out, "receiver_and_spectral_response")?;
    Ok(())
}
