use anyhow::Result;
use rustplotlib::*;

fn edges(x: &[f64]) -> Vec<f64> {
    let dx = x[1] - x[0];
    (0..=x.len()).map(|i| x[0] + (i as f64 - 0.5)*dx).collect()
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let file = hdf5::File::open(&args[1])?;
    let x: Vec<_> = file.dataset("doppler_hz")?.read_raw::<f64>()?
        .into_iter().map(|v| v/1000.).collect();
    let y = file.dataset("delay_us")?.read_raw::<f64>()?;
    let w = file.dataset("ambiguity")?.read_raw::<f64>()?;
    let peak = w.iter().copied().fold(0., f64::max);
    let power = w.into_iter().map(|p| 10.*(p/peak).max(1e-8).log10()).collect();
    let mut figure = Figure::new(IntendedUse::ArticleWide);
    let scale = figure.scale(Scale::new([-50.,0.], Normalization::Linear, ColorMap::inferno())?);
    let axes = Axes::new([-250.,250.], [-320.,320.], "Doppler offset (kHz)", "Delay offset (us)");
    let mut panel = Panel::new(Rect::new(26., 12., 140., 80.), axes);
    panel.push(Layer::Pcolormesh(Field::new(edges(&x), edges(&y), power, scale)?));
    figure.panels.push(panel);
    figure.labels.push(Label::new("Ideal power ambiguity (-50 to 0 dB relative to peak)", 96., 5.));
    figure.save(&args[2])?;
    Ok(())
}
