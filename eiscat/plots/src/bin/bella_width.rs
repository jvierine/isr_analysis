use anyhow::{ensure, Result};
use rustplotlib::*;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() == 2, "Usage: bella_width INPUT_HDF5 OUTPUT_PNG");
    let h = hdf5::File::open(&args[0])?;
    let z = h.dataset("altitude_km")?.read_raw::<f64>()?;
    let mut fig = Figure::new(IntendedUse::Custom {
        width_mm: 155.,
        font_pt: 11.,
    });
    fig.height_mm = 94.;
    let axes = Axes::new(
        [500., 600.],
        [0., 1.05],
        "Altitude (km)",
        "Relative density perturbation",
    );
    let mut panel = Panel::new(Rect::new(23., 12., 122., 63.), axes);
    let truth: Vec<_> = z
        .iter()
        .filter(|&&a| (500. ..=600.).contains(&a))
        .map(|&a| [a, (-0.5 * ((a - 550.) / (20. / 2.35482)).powi(2)).exp()])
        .collect();
    for (width, color, y) in [(25, "#027e8b", 23.), (50, "#9e421e", 30.)] {
        let response = h
            .dataset(&format!("550km/{width}km/response"))?
            .read_raw::<f64>()?;
        let sum: f64 = response.iter().sum();
        let points = truth
            .iter()
            .map(|&[a, _]| {
                let amplitude = z
                    .iter()
                    .zip(&response)
                    .map(|(&height, &w)| {
                        let shift = a - 550.;
                        w * (-0.5 * ((height + shift - 550.) / (20. / 2.35482)).powi(2)).exp()
                    })
                    .sum::<f64>()
                    / sum;
                [a, amplitude]
            })
            .collect();
        panel.push(Layer::Line(Line::new(points, color)));
        let mut label = Label::new(format!("{width} km gate"), 129., y);
        label.color = color.into();
        fig.labels.push(label);
    }
    let mut reference = Line::new(truth, "#525964");
    reference.dash = Some("4 3".into());
    panel.push(Layer::Line(reference));
    fig.labels.push(Label::new("20 km layer", 129., 16.));
    fig.panels.push(panel);
    fig.save(&args[1])
}
