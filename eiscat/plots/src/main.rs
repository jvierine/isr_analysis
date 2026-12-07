#[path = "../../src/mat4.rs"]
mod mat4;
use anyhow::{ensure, Context, Result};
use rustplotlib::*;
use std::{fs::File, io::Read};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() == 4, "expected OUTPUT MORNING EVENING UHF");
    let mut figure = Figure::new(IntendedUse::Custom {
        width_mm: 180.,
        font_pt: 10.,
    });
    figure.height_mm = 180.;
    for (i, (file, title)) in args[1..]
        .iter()
        .zip([
            "BELLA VHF, 5 Dec 08:59 UTC",
            "BELLA VHF, 5 Dec 17:30 UTC",
            "BEATA UHF, 4 Dec 10:11 UTC",
        ])
        .enumerate()
    {
        let mut bytes = Vec::new();
        bzip2::read::BzDecoder::new(File::open(file)?).read_to_end(&mut bytes)?;
        let data = mat4::parse(&bytes)?;
        let raw = data.get("d_raw").context("missing d_raw")?;
        let points: Vec<_> = raw
            .complex()
            .chunks(16)
            .enumerate()
            .map(|(i, values)| {
                let power = values.iter().map(|z| z.norm_sqr()).sum::<f64>() / values.len() as f64;
                [16. * i as f64, 10. * power.max(f64::MIN_POSITIVE).log10()]
            })
            .collect();
        let lo = points.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        let hi = points
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max);
        let y = 13. + 56. * i as f64;
        let mut panel = Panel::new(
            Rect::new(30., y, 138., 38.),
            Axes::new(
                [0., raw.rows.max(raw.cols) as f64],
                [lo - 1., hi + 1.],
                "Buffer index",
                "Power (dB re 1 count squared)",
            ),
        );
        panel.push(Layer::Line(Line::new(points, "#006981")));
        figure.panels.push(panel);
        figure.labels.push(Label::new(title, 99., y - 4.));
    }
    figure.save(&args[0])?;
    Ok(())
}
