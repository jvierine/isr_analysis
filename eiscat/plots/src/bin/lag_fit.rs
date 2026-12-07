use anyhow::{ensure, Result};
use rustplotlib::*;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() == 4, "expected OUTPUT MORNING EVENING UHF");
    let mut figure = Figure::new(IntendedUse::Custom {
        width_mm: 246.,
        font_pt: 9.,
    });
    figure.height_mm = 185.;
    for (row, (path, label)) in args[1..]
        .iter()
        .zip(["VHF morning", "VHF evening", "UHF CARES"])
        .enumerate()
    {
        let file = hdf5::File::open(path)?;
        for (col, altitude) in [200, 300, 450].into_iter().enumerate() {
            let gate = file.group(&format!("gates/{altitude}"))?;
            let lag = gate.dataset("lag_seconds")?.read_raw::<f64>()?;
            let observed = gate
                .dataset("observed_re_im_scaled")?
                .read_raw::<[f64; 2]>()?;
            let prediction = gate
                .dataset("predicted_re_im_scaled")?
                .read_raw::<[f64; 2]>()?;
            let sigma = gate.dataset("sigma_re_im_scaled")?.read_raw::<[f64; 2]>()?;
            let maxlag = lag.iter().copied().fold(0., f64::max) * 1e6;
            let limit = observed
                .iter()
                .zip(&sigma)
                .zip(&prediction)
                .map(|((o, s), p)| {
                    (0..2)
                        .map(|k| (o[k].abs() + s[k]).max(p[k].abs()))
                        .fold(0., f64::max)
                })
                .fold(0., f64::max);
            let x = 21. + col as f64 * 79.;
            let y = 12. + row as f64 * 55.;
            let mut panel = Panel::new(
                Rect::new(x, y, 61., 38.),
                Axes::new(
                    [0., maxlag * 1.05],
                    [-limit, limit],
                    r"Lag ($\mu$s)",
                    if col == 0 { "Scaled ACF" } else { "" },
                ),
            );
            for k in 0..2 {
                let color = if k == 0 { "#007082" } else { "#ad5334" };
                for i in 0..lag.len() {
                    let t = lag[i] * 1e6;
                    let w = maxlag * 0.004;
                    let mut bar = Line::new(
                        vec![
                            [t, observed[i][k] - sigma[i][k]],
                            [t, observed[i][k] + sigma[i][k]],
                        ],
                        color,
                    );
                    bar.width_pt = 0.22;
                    bar.opacity = 0.4;
                    panel.push(Layer::Line(bar));
                    let mut mark = Line::new(
                        vec![[t - w, observed[i][k]], [t + w, observed[i][k]]],
                        color,
                    );
                    mark.width_pt = 0.8;
                    panel.push(Layer::Line(mark));
                    let mut fit = Line::new(
                        vec![
                            [t, prediction[i][k] - limit * 0.015],
                            [t, prediction[i][k] + limit * 0.015],
                        ],
                        "#171717",
                    );
                    fit.width_pt = 0.75;
                    panel.push(Layer::Line(fit));
                }
            }
            figure.panels.push(panel);
            figure.labels.push(Label::new(
                format!("{label}, {altitude} km"),
                x + 30.5,
                y - 3.5,
            ));
        }
    }
    figure.labels.push(Label::new(
        r"Measured: blue real, red imaginary ($\pm1\sigma$). Black ticks: predicted.",
        123.,
        180.,
    ));
    figure.save(&args[0])
}
