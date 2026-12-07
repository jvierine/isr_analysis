use anyhow::{ensure, Result};
use rustplotlib::*;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() == 4, "expected OUTPUT MORNING EVENING UHF");
    let mut f = Figure::new(IntendedUse::Custom {
        width_mm: 253.,
        font_pt: 10.,
    });
    f.height_mm = 211.;
    for (row, (path, title)) in args[1..]
        .iter()
        .zip(["VHF morning", "VHF evening", "UHF CARES"])
        .enumerate()
    {
        let h = hdf5::File::open(path)?;
        let z = h.dataset("altitude_km")?.read_raw::<f64>()?;
        let bounds = h.dataset("active_bounds")?.read_raw::<f64>()?;
        let states: Vec<_> = z
            .iter()
            .map(|v| {
                h.dataset(&format!("gates/{v}/status_utf8"))
                    .and_then(|d| d.read_raw::<u8>())
            })
            .collect::<hdf5::Result<_>>()?;
        let y = 11. + row as f64 * 64.;
        f.labels.push(Label::new(title, 122., y - 4.));
        for (j, (name, label, limits)) in [
            ("ion_temperature_k", "Ion temperature (K)", [0., 6000.]),
            (
                "electron_temperature_k",
                "Electron temperature (K)",
                [0., 12000.],
            ),
            (
                "spectral_velocity_m_s",
                r"Spectral velocity (m s$^{-1}$)",
                [-2000., 2000.],
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let values = h.dataset(name)?.read_raw::<f64>()?;
            let mut p = Panel::new(
                Rect::new(23. + j as f64 * 78., y, 64., 46.),
                Axes::new(
                    limits,
                    [140., 510.],
                    label,
                    if j == 0 { "Altitude (km)" } else { "" },
                ),
            );
            for (i, (&x, &alt)) in values.iter().zip(&z).enumerate() {
                let good = states[i] == b"converged" && bounds[i] == 0.;
                let color = if good { "#007082" } else { "#b55032" };
                let errors = h
                    .dataset(&format!(
                        "gates/{alt}/conditional_standard_error_scaled_power_ti_te_v_h_he"
                    ))?
                    .read_raw::<f64>()?;
                let sigma = errors[j + 1];
                if good && sigma.is_finite() && sigma > 0. {
                    let ends = [x - sigma, x + sigma];
                    let mut bar = Line::new(
                        vec![[ends[0].max(limits[0]), alt], [ends[1].min(limits[1]), alt]],
                        color,
                    );
                    bar.width_pt = 0.75;
                    p.push(Layer::Line(bar));
                    for end in ends
                        .into_iter()
                        .filter(|end| (limits[0]..=limits[1]).contains(end))
                    {
                        let mut cap = Line::new(vec![[end, alt - 3.], [end, alt + 3.]], color);
                        cap.width_pt = 0.75;
                        p.push(Layer::Line(cap));
                    }
                }
                let mut mark = Line::new(vec![[x, alt - 3.5], [x, alt + 3.5]], color);
                mark.width_pt = 2.;
                p.push(Layer::Line(mark));
            }
            f.panels.push(p);
        }
    }
    f.labels.push(Label::new(
        r"Bars: conditional $\pm1\sigma$. Red: bound hit or failed convergence.",
        124.,
        203.,
    ));
    f.save(&args[0])?;
    Ok(())
}
