use anyhow::{ensure, Result};
use rustplotlib::*;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() == 4, "expected OUTPUT MORNING EVENING UHF");
    let mut f = Figure::new(IntendedUse::Custom {
        width_mm: 245.,
        font_pt: 10.,
    });
    f.height_mm = 205.;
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
                let w = (limits[1] - limits[0]) * 0.012;
                let mut mark = Line::new(
                    vec![[x - w, alt], [x + w, alt]],
                    if good { "#007082" } else { "#b55032" },
                );
                mark.width_pt = if good { 2.3 } else { 1.2 };
                p.push(Layer::Line(mark));
            }
            f.panels.push(p);
        }
    }
    f.labels.push(Label::new(
        "Blue: converged interior fit. Rust red: bound hit or failed convergence.",
        124.,
        203.,
    ));
    f.save(&args[0])?;
    Ok(())
}
